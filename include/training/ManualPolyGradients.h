#pragma once

#include <torch/torch.h>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "data/LoadedDomain.h"
#include "pdes/BoundaryOperators.h"
#include "pdes/PDEOperators.h"
#include "pdes/PDEUtils.h"
#include "training/TrainingStepContext.h"

// Closed-form gradients of the polynomial coefficients (Algorithm 2 of the paper).
//
// With --use_manual_poly_grads, the polynomial coefficients W are kept out of the
// autograd graph of the loss evaluation. While the loss is assembled
// (training/LossAssembly.h), each loss term k caches its gradient
//   dL_k/dW = (2 / N_k) * (K_k^2 .* r_k)^T D_k,
// where r_k is the term's residual (prediction - target), K_k its row weights, and
// D_k = dr_k/dW its design matrix. The design matrices are the precomputed polynomial
// bases, plus, for nonlinear residuals, the total solution values the forward pass
// already computed. The backward then forms
//   dL/dW = sum_k lambda_k dL_k/dW + d(orth E)/dW + d(L1 + L2)/dW
// without running another forward pass.
namespace manual_poly_gradients {

struct FinalLayerGrad {
    torch::Tensor weight_grad;
    torch::Tensor bias_grad;
};

enum class ActiveManualGradKind {
    None,
    Regression,
    PoissonDirichlet,
    AllenCahnDirichlet,
    KdvPeriodicIc,
    KuramotoPeriodicIc,
};

struct RoutingContext {
    bool use_manual_poly_grads = false;
    bool solving_pde = false;
    bool causal_training = false;
    bool initial_cond = false;
    std::string pde_problem;
    std::string bnd_typ;
};

inline ActiveManualGradKind resolveActiveManualGradKind(const RoutingContext& ctx) {
    if (!ctx.use_manual_poly_grads) {
        return ActiveManualGradKind::None;
    }
    if (!ctx.solving_pde) {
        return ActiveManualGradKind::Regression;
    }
    if (ctx.causal_training) {
        return ActiveManualGradKind::None;
    }
    if (ctx.pde_problem == "poisson" && ctx.bnd_typ == "dirichlet") {
        return ActiveManualGradKind::PoissonDirichlet;
    }
    if (ctx.pde_problem == "allencahn" && ctx.bnd_typ == "dirichlet") {
        return ActiveManualGradKind::AllenCahnDirichlet;
    }
    if (ctx.pde_problem == "kdv" && ctx.bnd_typ == "periodic" && ctx.initial_cond) {
        return ActiveManualGradKind::KdvPeriodicIc;
    }
    if (pde_utils::isKuramotoProblemName(ctx.pde_problem) && ctx.bnd_typ == "periodic" && ctx.initial_cond) {
        return ActiveManualGradKind::KuramotoPeriodicIc;
    }
    return ActiveManualGradKind::None;
}

inline bool supportsManualPolyNetOrthType(const std::string& orth_type) {
    return orth_type == "none" || orth_type == "E";
}

inline bool shouldUsePolyNetAutogradFallback(const RoutingContext& ctx,
                                             bool has_orth_regularization,
                                             const std::string& orth_type) {
    return resolveActiveManualGradKind(ctx) != ActiveManualGradKind::None &&
           has_orth_regularization &&
           !supportsManualPolyNetOrthType(orth_type);
}

template <typename ModelType>
inline constexpr bool kIsPolyModel = std::is_same_v<ModelType, VanillaPolyLayerImpl> ||
                                     std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>;

// Truncation mask of the polynomial weights. The forward uses the masked weight, so
// autograd's gradient is zero at truncated entries; cached gradients must match.
inline torch::Tensor polyWeightMask(VanillaPolyLayerImpl& polylayer) {
    return polylayer.getBasisSelection().to(polylayer.getRawWeightParameter().dtype());
}
inline torch::Tensor polyWeightMask(VanillaPolyNeuralNetImpl& polynet) {
    return polyWeightMask(*polynet.polylayer);
}

// --- Per-term gradients, cached during the loss evaluation --------------------------
//
// A design matrix is kept as its terms, D = sum_i scale_i * (c_i .* B_i), where B_i is
// a polynomial basis (value or derivative) and c_i an optional per-row coefficient.
// The gradient r^T D is then formed as sum_i scale_i * (r .* c_i)^T B_i: matrix-vector
// products on the stored bases only, with no N x m temporary. The bases must be the
// ones the forward pass uses, or the gradient would not be that of the evaluated loss.

struct PolyDesignTerm {
    const DataInputs* data = nullptr;  // point set (its value basis)
    const torch::Tensor* derivative_basis = nullptr;  // derivative basis; null = value basis P
    double scale = 1.0;
    torch::Tensor row_coeff{};         // [N, 1] or undefined (= 1)
};
using PolyDesign = std::vector<PolyDesignTerm>;

// scale * c .* P, with P the value basis of `data`.
inline PolyDesignTerm valueTerm(const DataInputs& data, double scale = 1.0, torch::Tensor row_coeff = {}) {
    return PolyDesignTerm{&data, nullptr, scale, std::move(row_coeff)};
}

// scale * c .* D.
inline PolyDesignTerm derivativeTerm(const torch::Tensor* D, const DataInputs& data, const char* name,
                                     double scale = 1.0, torch::Tensor row_coeff = {}) {
    TORCH_CHECK(D != nullptr, "Manual polynomial gradient requires precomputed ", name, ".");
    return PolyDesignTerm{&data, D, scale, std::move(row_coeff)};
}

// v^T D for v of shape [N, C].
inline torch::Tensor contractDesign(const torch::Tensor& v, const PolyDesign& design) {
    TORCH_CHECK(!design.empty(), "Empty polynomial design.");
    torch::Tensor out;
    for (const auto& term : design) {
        const torch::Tensor w = term.row_coeff.defined() ? v * term.row_coeff.detach() : v;
        const torch::Tensor& B = term.derivative_basis == nullptr
            ? pde_utils::polyBasis(*term.data)
            : *term.derivative_basis;
        torch::Tensor g = torch::matmul(w.transpose(0, 1), B);
        if (term.scale != 1.0) g = term.scale * g;
        out = out.defined() ? out + g : g;
    }
    return out;
}

// Gradient of L = mean(r_w^2) with respect to W, where r_w = K .* (A W^T + c - y) is
// the residual as the loss assembly already computed it (K-weighted once):
//   dL/dW = (2 / numel(r_w)) * (K .* r_w)^T A,
// with A = `design`, the derivative of the residual with respect to W.
inline torch::Tensor weightedResidualMSEWeightGrad(const torch::Tensor& weighted_residual,
                                                   const PolyDesign& design,
                                                   const torch::Tensor* K) {
    torch::NoGradGuard no_grad;
    const torch::Tensor r = pde_utils::applyOptionalRowWeight(weighted_residual.detach(), K);
    const double scale = 2.0 / static_cast<double>(weighted_residual.numel());
    return scale * contractDesign(r, design);
}

// D = dr/dW for the PDE residual r = f(u) - f*, with u = u_nn + P W^T (u_nn = 0 for
// PolyLayer). `terms` holds the total u and u_x the forward pass computed.
//   Poisson:      r = Lap(u)                         D = P_pde
//   Allen-Cahn:   r = Lap(u) + u (u^2 - 1)           D = P_pde + (3u^2 - 1) .* P
//   KdV:          r = u_t + v u u_x + mu^2 u_xxx     D = P_t + v (u_x .* P + u .* P_x) + mu^2 P_xxx
//   KS:           r = u_t + alpha u u_x + beta u_xx + gamma u_xxxx
//                 D = P_t + alpha (u_x .* P + u .* P_x) + beta P_xx + gamma P_xxxx
// The `pde` inputs must outlive the returned design.
inline PolyDesign pdeResidualPolyDesign(const std::string& pde_problem,
                                        const PDEInputs& pde,
                                        const pde_operators::PDEPredictionTerms& terms) {
    torch::NoGradGuard no_grad;
    const DataInputs& data = pde.data;
    if (pde_problem == "poisson") {
        return {derivativeTerm(pde.P_pde, data, "P_pde")};
    }
    TORCH_CHECK(terms.u.defined(), "Manual polynomial gradient for ", pde_problem,
                " requires the forward's solution values.");
    const torch::Tensor& u = terms.u;
    if (pde_problem == "allencahn") {
        return {derivativeTerm(pde.P_pde, data, "P_pde"),
                valueTerm(data, 1.0, 3.0 * u * u - 1.0)};
    }
    TORCH_CHECK(terms.u_x.defined(), "Manual polynomial gradient for ", pde_problem,
                " requires the forward's u_x.");
    const torch::Tensor& u_x = terms.u_x;
    if (pde_problem == "kdv") {
        constexpr double v = pde_utils::KdVCoefficients::v;
        constexpr double mu = pde_utils::KdVCoefficients::mu;
        return {derivativeTerm(pde.P_t, data, "P_t"),
                valueTerm(data, v, u_x),                      // v * d(u u_x)/dW = v (u_x P + u P_x)
                derivativeTerm(pde.P_x, data, "P_x", v, u),
                derivativeTerm(pde.P_xxx, data, "P_xxx", mu * mu)};
    }
    if (pde_utils::isKuramotoProblemName(pde_problem)) {
        using C = pde_utils::KuramotoCoefficients;
        return {derivativeTerm(pde.P_t, data, "P_t"),
                derivativeTerm(pde.P_xx, data, "P_xx", C::beta),
                derivativeTerm(pde.P_xxxx, data, "P_xxxx", C::gamma),
                valueTerm(data, C::alpha, u_x),               // alpha * d(u u_x)/dW = alpha (u_x P + u P_x)
                derivativeTerm(pde.P_x, data, "P_x", C::alpha, u)};
    }
    TORCH_CHECK(false, "No manual polynomial gradient for pde=", pde_problem);
    return {};
}

// dL_bnd/dW for the periodic boundary loss
//   L_bnd = mean((w .* (u_A - u_B))^2) + sum_j mean((w .* (d_j u_A - d_j u_B))^2),
// whose design matrices are P_A - P_B and (d_j P)_A - (d_j P)_B.
inline torch::Tensor periodicBoundaryWeightGrad(const BndInputs& inputs_a,
                                                const BndInputs& inputs_b,
                                                const PeriodicBoundaryResiduals& residuals) {
    torch::NoGradGuard no_grad;
    const torch::Tensor* w = residuals.weight.defined() ? &residuals.weight : nullptr;
    auto term = [&](const torch::Tensor& raw_residual, const PolyDesign& design) {
        return weightedResidualMSEWeightGrad(pde_utils::applyOptionalRowWeight(raw_residual, w), design, w);
    };
    torch::Tensor grad = term(residuals.value_residual,
                              {valueTerm(inputs_a.data), valueTerm(inputs_b.data, -1.0)});
    TORCH_CHECK(inputs_a.periodic_P_dx.size() == inputs_b.periodic_P_dx.size() &&
                    inputs_a.periodic_P_dx.size() == residuals.derivative_residuals.size(),
                "Manual periodic gradient requires one derivative basis per derivative residual.");
    for (size_t j = 0; j < residuals.derivative_residuals.size(); ++j) {
        grad += term(residuals.derivative_residuals[j],
                     {derivativeTerm(inputs_a.periodic_P_dx[j], inputs_a.data, "periodic P_dx"),
                      derivativeTerm(inputs_b.periodic_P_dx[j], inputs_b.data, "periodic P_dx", -1.0)});
    }
    return grad;
}

// --- Full polynomial gradient from the step's cache ---------------------------------

inline FinalLayerGrad makeZeroFinalLayerGrad(const torch::Tensor& weight, const torch::Tensor& bias) {
    // A bias-free layer gets an empty bias gradient, which setRawBiasGrad accepts.
    torch::Tensor bias_grad = bias.defined() ? torch::zeros_like(bias) : torch::zeros({0}, weight.options());
    return FinalLayerGrad{torch::zeros_like(weight), bias_grad};
}

inline FinalLayerGrad computePolyRegularizationGrad(const VanillaPolyLayerImpl& polylayer) {
    // Analytic gradient of the polynomial L1/L2 regularization terms.
    //
    // Only active polynomial coefficients are penalized. The selection masks match
    // the layer's truncation/active-basis logic, so the manual regularization path
    // stays consistent with the layer's effective parameterization.
    const auto& raw_weight = const_cast<VanillaPolyLayerImpl&>(polylayer).getRawWeightParameter();
    const auto& raw_bias = const_cast<VanillaPolyLayerImpl&>(polylayer).getRawBiasParameter();
    const auto weight_mask = const_cast<VanillaPolyLayerImpl&>(polylayer).getBasisSelection().to(raw_weight.dtype());

    FinalLayerGrad grad = makeZeroFinalLayerGrad(raw_weight, raw_bias);
    const double l1 = polylayer.getL1RegCoeff();
    const double l2 = polylayer.getL2RegCoeff();
    if (l1 == 0.0 && l2 == 0.0) {
        return grad;
    }

    const double weight_entries = static_cast<double>(raw_weight.numel());
    const torch::Tensor active_weight = raw_weight * weight_mask;

    if (l1 > 0.0) {
        grad.weight_grad += (l1 / weight_entries) * torch::sign(active_weight) * weight_mask;
    }
    if (l2 > 0.0) {
        grad.weight_grad += (2.0 * l2 / weight_entries) * active_weight;
    }

    if (raw_bias.defined()) {
        const auto bias_mask = const_cast<VanillaPolyLayerImpl&>(polylayer).getBiasSelection().to(raw_bias.dtype());
        const double bias_scale = static_cast<double>(raw_weight.size(1)) / weight_entries;
        const torch::Tensor active_bias = raw_bias * bias_mask;
        if (l1 > 0.0) {
            grad.bias_grad += (l1 * bias_scale) * torch::sign(active_bias) * bias_mask;
        }
        if (l2 > 0.0) {
            grad.bias_grad += (2.0 * l2 * bias_scale) * active_bias;
        }
    }
    return grad;
}

// Lambda weight of an unweighted loss term in the total loss.
inline double lossTermLambda(const std::string& key, double lambda_res, double lambda_bnd, double lambda_ic) {
    if (key == "pde_loss") return lambda_res;
    if (key == "bnd_loss") return lambda_bnd;
    if (key == "ic_loss") return lambda_ic;
    if (key == "data_loss") return 1.0;  // regression: total = data_loss + reg
    TORCH_CHECK(false, "Unknown loss term in the manual polynomial gradient cache: ", key);
    return 0.0;
}

// dL_total/dW_poly from the gradients cached during the loss evaluation:
//   sum_k lambda_k * dL_k/dW  +  d(orth E)/dW  +  d(L1 + L2)/dW.
// No forward pass is run. The cached terms are already masked; the L1/L2 term
// is masked by computePolyRegularizationGrad.
inline FinalLayerGrad computeCachedPolyGrad(VanillaPolyLayerImpl& polylayer,
                                            const ManualPolyGradCache& cache,
                                            double lambda_res,
                                            double lambda_bnd,
                                            double lambda_ic) {
    TORCH_CHECK(cache.active, "The manual polynomial gradient cache was not filled for this step.");
    TORCH_CHECK(!polylayer.getRawBiasParameter().defined(),
                "The cached manual polynomial gradient does not support a polynomial bias.");
    torch::NoGradGuard no_grad;
    FinalLayerGrad grad = makeZeroFinalLayerGrad(polylayer.getRawWeightParameter(), polylayer.getRawBiasParameter());
    for (const auto& [key, term_grad] : cache.term_weight_grads) {
        grad.weight_grad += lossTermLambda(key, lambda_res, lambda_bnd, lambda_ic) * term_grad;
    }
    if (cache.orth_weight_grad.defined()) {
        grad.weight_grad += cache.orth_weight_grad;
    }
    grad.weight_grad += computePolyRegularizationGrad(polylayer).weight_grad;
    return grad;
}

inline FinalLayerGrad computeCachedPolyGrad(VanillaPolyNeuralNetImpl& polynet,
                                            const ManualPolyGradCache& cache,
                                            double lambda_res,
                                            double lambda_bnd,
                                            double lambda_ic) {
    return computeCachedPolyGrad(*polynet.polylayer, cache, lambda_res, lambda_bnd, lambda_ic);
}

} // namespace manual_poly_gradients

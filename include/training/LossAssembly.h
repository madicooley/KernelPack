#ifndef PANN_LOSSASSEMBLY_H
#define PANN_LOSSASSEMBLY_H

#include <string>

#include <torch/torch.h>

#include "pdes/BoundaryOperators.h"
#include "data/LoadedDomain.h"
#include "pdes/PDEOperators.h"
#include "pdes/PDEUtils.h"
#include "training/ManualPolyGradients.h"
#include "training/TrainingStepContext.h"

struct TrainingStepAssemblyConfig {
    bool solving_pde = false;
    bool homogeneous_pde = false;
    bool initial_cond = false;
    bool causal_training = false;
    std::string pde_problem;
    std::string bnd_typ;
    float lambda_res = 1.0f;
    float lambda_bnd = 1.0f;
    float lambda_ic = 1.0f;
    // Cache closed-form polynomial-weight gradients in the step context. Set by
    // the trainer when the manual polynomial-gradient path is active for a PolyLayer
    // or PolyNet model.
    bool cache_manual_poly_grads = false;
};

namespace loss_assembly {

inline torch::Tensor computeCausalWeightedLoss(torch::Tensor residual,
                                               const torch::Tensor& X,
                                               int nt_steps,
                                               double causal_epsilon,
                                               torch::Tensor* cached_weights = nullptr) {
    TORCH_CHECK(nt_steps > 0, "Nt_steps must be > 0 for causal training.");
    if (residual.dim() > 1) {
        residual = residual.view({-1});
    }
    TORCH_CHECK(X.dim() == 2 && X.size(1) >= 1, "Causal training expects X with time in column 0.");

    auto t_col = X.index({torch::indexing::Slice(), 0});
    auto sorted_indices = std::get<1>(t_col.sort(0));
    auto r_sorted = residual.index_select(0, sorted_indices);

    TORCH_CHECK(r_sorted.numel() % nt_steps == 0,
                "Causal training requires N to be divisible by Nt_steps.");
    r_sorted = r_sorted.reshape({nt_steps, -1});
    auto l = torch::mean(r_sorted.pow(2), 1);

    auto cumulative = torch::cumsum(l, 0);
    // Treat the causal weighting schedule as fixed during this loss's backward pass.
    auto weights = torch::exp(-causal_epsilon * cumulative).detach();
    if (cached_weights != nullptr) {
        *cached_weights = weights;
    }
    return torch::mean(l * weights);
}

inline void loadTrainingStepInputs(LoadedPDEDomain& domain,
                                   const TrainingStepAssemblyConfig& cfg,
                                   TrainingStepContext& ctx) {
    if (!cfg.solving_pde) {
        ctx.train = domain.getTrainData();
        return;
    }

    ctx.pde = domain.getPDEData();
    if (cfg.bnd_typ == "dirichlet") {
        ctx.bnd = domain.getBndData();
    } else if (cfg.bnd_typ == "periodic") {
        ctx.bnd_a = domain.getBndData_A();
        ctx.bnd_b = domain.getBndData_B();
    }
    if (cfg.initial_cond) {
        ctx.ic = domain.getICData();
    }
}

// Stores dL_term/dW_poly (before lambda) for one loss term, masked by the polynomial
// truncation mask.
template <typename ModelType>
inline void storePolyTermGrad(ModelType& model,
                              TrainingStepContext& ctx,
                              const std::string& key,
                              const torch::Tensor& weight_grad) {
    if constexpr (manual_poly_gradients::kIsPolyModel<ModelType>) {
        ctx.manual_poly.term_weight_grads[key] = weight_grad * manual_poly_gradients::polyWeightMask(model);
    } else {
        (void)model; (void)ctx; (void)key; (void)weight_grad;
        TORCH_CHECK(false, "Cached polynomial gradients require a PolyLayer or PolyNet model.");
    }
}

// Caches dL_term/dW_poly for a term mean(r_w^2) whose K-weighted residual r_w has
// derivative `design` with respect to the polynomial weights.
template <typename ModelType>
inline void cachePolyTermGrad(ModelType& model,
                              TrainingStepContext& ctx,
                              const std::string& key,
                              const torch::Tensor& weighted_residual,
                              const manual_poly_gradients::PolyDesign& design,
                              const torch::Tensor* K) {
    storePolyTermGrad(model, ctx, key,
                      manual_poly_gradients::weightedResidualMSEWeightGrad(weighted_residual, design, K));
}

// `ctx` receives the cached orthogonality-E gradient when cfg.cache_manual_poly_grads
// is set and the model is a PolyNet with an orth-E term.
template <typename ModelType>
inline torch::Tensor computeRegularizationLoss(ModelType& model,
                                               LoadedPDEDomain& domain,
                                               const TrainingStepAssemblyConfig& cfg,
                                               TrainingStepContext* ctx = nullptr) {
    // Parameter penalties are input-independent, so count them once per step.
    // For PolyNet, getRegularizationLoss also includes the input-dependent
    // orthogonality term; for a PDE, use residual collocation points as its single
    // point set.
    const DataInputs inputs = cfg.solving_pde ? domain.getPDEData().data : domain.getTrainData().data;
    if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
        if (cfg.cache_manual_poly_grads && ctx != nullptr) {
            torch::Tensor orth_grad;
            torch::Tensor reg = model.getRegularizationLoss(inputs, &orth_grad);
            if (orth_grad.defined()) {
                ctx->manual_poly.orth_weight_grad = orth_grad * manual_poly_gradients::polyWeightMask(model);
            }
            return reg;
        }
    }
    return model.getRegularizationLoss(inputs);
}

template <typename ModelType>
inline void assembleRegressionLosses(ModelType& model,
                                     TrainingStepContext& ctx,
                                     const torch::Tensor& reg_loss,
                                     bool cache_manual_poly_grads = false) {
    TORCH_CHECK(ctx.train.u != nullptr, "TRAIN_DATA must contain Soln for regression.");
    const torch::Tensor u_train = model.forward(ctx.train.data);
    const torch::Tensor data_residual =
        pde_utils::applyOptionalRowWeight(u_train - *ctx.train.u, ctx.train.data.K);
    ctx.losses["data_loss"] = torch::mean(data_residual.pow(2));
    if (cache_manual_poly_grads) {
        // u = u_nn + P W^T, so d(u - y)/dW = P.
        cachePolyTermGrad(model, ctx, "data_loss", data_residual,
                          {manual_poly_gradients::valueTerm(ctx.train.data)}, ctx.train.data.K);
        ctx.manual_poly.active = true;
    }
    ctx.losses["reg"] = reg_loss;
    ctx.losses["total_loss"] = ctx.losses["data_loss"] + ctx.losses["reg"];
}

inline void applyPDELossWeights(const std::map<std::string, torch::Tensor>& unweighted_losses,
                               std::map<std::string, torch::Tensor>& losses,
                               float lambda_res, float lambda_bnd, float lambda_ic) {
    torch::Tensor total_loss = torch::zeros_like(unweighted_losses.at("pde_loss"));
    for (const auto& [key, loss] : unweighted_losses) {
        const float weight = key == "pde_loss" ? lambda_res :
                             key == "bnd_loss" ? lambda_bnd : lambda_ic;
        auto weighted = weight * loss;
        losses[key] = weighted;
        total_loss += weighted;
    }
    losses["total_loss"] = total_loss + losses.at("reg");
}

template <typename ModelType>
inline void assemblePDELosses(ModelType& model,
                              TrainingStepContext& ctx,
                              const TrainingConfig& args,
                              const TrainingStepAssemblyConfig& cfg,
                              torch::Tensor* cached_causal_weights,
                              const torch::Tensor& reg_loss) {
    // On the manual path the forward also hands back u and u_x, which the
    // nonlinear residuals' design matrices need.
    pde_operators::PDEPredictionTerms prediction_terms;
    const torch::Tensor f_pde = pde_operators::computePDEPrediction(
        model, ctx.pde, cfg.pde_problem, cfg.cache_manual_poly_grads ? &prediction_terms : nullptr);
    torch::Tensor pde_residual = f_pde;
    if (!cfg.homogeneous_pde) {
        TORCH_CHECK(ctx.pde.f != nullptr, "PDE_DATA must contain Soln for non-homogeneous PDEs.");
        pde_residual = f_pde - *ctx.pde.f;
    }
    pde_residual = pde_utils::applyOptionalRowWeight(pde_residual, ctx.pde.data.K);
    if (cfg.cache_manual_poly_grads) {
        TORCH_CHECK(!cfg.causal_training, "Cached polynomial gradients do not support causal training.");
        cachePolyTermGrad(model, ctx, "pde_loss", pde_residual,
                          manual_poly_gradients::pdeResidualPolyDesign(cfg.pde_problem, ctx.pde, prediction_terms),
                          ctx.pde.data.K);
    }

    if (cfg.causal_training) {
        TORCH_CHECK(ctx.pde.data.X != nullptr, "Causal training requires PDE_DATA X.");
        ctx.unweighted_pde_losses["pde_loss"] = computeCausalWeightedLoss(
            pde_residual, *ctx.pde.data.X, args.Nt_steps, args.causal_epsilon, cached_causal_weights);
    } else {
        ctx.unweighted_pde_losses["pde_loss"] = torch::mean(pde_residual.pow(2));
    }

    if (cfg.bnd_typ == "dirichlet") {
        const torch::Tensor bnd_residual = boundary_operators::computeDirichletResidual(model, ctx.bnd);
        ctx.unweighted_pde_losses["bnd_loss"] = boundary_operators::computeDirichletBoundaryLoss(bnd_residual);
        if (cfg.cache_manual_poly_grads) {
            // u = u_nn + P W^T on the boundary, so d(u - g)/dW = P_bnd.
            cachePolyTermGrad(model, ctx, "bnd_loss", bnd_residual,
                              {manual_poly_gradients::valueTerm(ctx.bnd.data)}, ctx.bnd.data.K);
        }
    } else if (cfg.bnd_typ == "periodic") {
        const auto periodic = boundary_operators::computePeriodicResiduals(model, ctx.bnd_a, ctx.bnd_b);
        ctx.unweighted_pde_losses["bnd_loss"] = boundary_operators::computePeriodicBoundaryLoss(periodic);
        if (cfg.cache_manual_poly_grads) {
            storePolyTermGrad(model, ctx, "bnd_loss",
                              manual_poly_gradients::periodicBoundaryWeightGrad(ctx.bnd_a, ctx.bnd_b, periodic));
        }
    }

    if (cfg.initial_cond) {
        const torch::Tensor u_ic = model.forward(ctx.ic.data);
        TORCH_CHECK(ctx.ic.u != nullptr, "IC_DATA must contain Soln.");
        const torch::Tensor ic_residual = pde_utils::applyOptionalRowWeight(u_ic - *ctx.ic.u, ctx.ic.data.K);
        ctx.unweighted_pde_losses["ic_loss"] = torch::mean(ic_residual.pow(2));
        if (cfg.cache_manual_poly_grads) {
            // u = u_nn + P W^T at the initial time, so d(u - u0)/dW = P_ic.
            cachePolyTermGrad(model, ctx, "ic_loss", ic_residual,
                              {manual_poly_gradients::valueTerm(ctx.ic.data)}, ctx.ic.data.K);
        }
    }

    ctx.manual_poly.active = cfg.cache_manual_poly_grads;
    ctx.losses["reg"] = reg_loss;
    applyPDELossWeights(ctx.unweighted_pde_losses, ctx.losses,
                        cfg.lambda_res, cfg.lambda_bnd, cfg.lambda_ic);
}

} // namespace loss_assembly

#endif

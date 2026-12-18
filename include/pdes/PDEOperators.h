#ifndef PANN_PDEOPERATORS_H
#define PANN_PDEOPERATORS_H

#include <string>

#include <torch/torch.h>

#include "models/CustomNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "data/DataBundle.h"
#include "pdes/PDEUtils.h"

namespace pde_operators {

// Intermediate values of a PDE prediction that the closed-form polynomial gradient
// needs for nonlinear residuals: the total solution u at the collocation points
// (Allen-Cahn, KdV, KS) and its x-derivative u_x (KdV, KS). Filled only when a
// non-null pointer is passed; tensors are detached.
struct PDEPredictionTerms {
    torch::Tensor u;
    torch::Tensor u_x;
};

inline void storePredictionTerms(PDEPredictionTerms* terms, const torch::Tensor& u,
                                 const torch::Tensor& u_x = {}) {
    if (terms == nullptr) return;
    terms->u = u.detach();
    terms->u_x = u_x.defined() ? u_x.detach() : torch::Tensor{};
}

inline torch::Tensor computeGenericModelPrediction(CustomNetwork& model,
                                                   const PDEInputs& inputs,
                                                   const std::string& pde_problem) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    torch::Tensor X = *inputs.data.X;
    TORCH_CHECK(X.dim() == 2, "PDE operators expect X shape [N,dim].");

    torch::Tensor u = model.forward(inputs.data);
    const int64_t input_dim = X.size(1);

    if (pde_problem == "poisson") {
        return pde_utils::laplacian(u, X, "Poisson");
    }

    if (pde_problem == "allencahn") {
        return pde_utils::laplacian(u, X, "Allen-Cahn") + u * (u * u - 1.0);
    }

    if (pde_problem == "kdv") {
        TORCH_CHECK(input_dim == 2, "kdv expects input_dim=2 (t, x).");
        const auto first = pde_utils::outputDerivativesWrtInputDims(u, X, {0, 1});
        const auto& u_t = first[0];
        const auto& u_x = first[1];
        auto u_xx = pde_utils::outputDerivativeWrtInputDim(u_x, X, 1);
        auto u_xxx = pde_utils::outputDerivativeWrtInputDim(u_xx, X, 1);
        return pde_utils::kdvResidual(u, u_t, u_x, u_xxx);
    }

    if (pde_utils::isKuramotoProblemName(pde_problem)) {
        TORCH_CHECK(input_dim == 2, "kuramoto_sivashinsky expects input_dim=2 (t, x).");
        auto u_t = pde_utils::outputDerivativeWrtInputDim(u, X, 0);
        auto u_x = pde_utils::outputDerivativeWrtInputDim(u, X, 1);
        auto u_xx = pde_utils::outputDerivativeWrtInputDim(u_x, X, 1);
        auto u_xxx = pde_utils::outputDerivativeWrtInputDim(u_xx, X, 1);
        auto u_xxxx = pde_utils::outputDerivativeWrtInputDim(u_xxx, X, 1);
        return pde_utils::kuramotoResidual(u, u_t, u_x, u_xx, u_xxxx);
    }

    if (pde_problem == "greyscott") {
        TORCH_CHECK(input_dim == 3, "greyscott expects input_dim=3 (t, x, y).");
        TORCH_CHECK(u.dim() == 2 && u.size(1) == 2, "greyscott expects output_dim=2.");

        auto u_t = pde_utils::outputDerivativeWrtInputDim(u, X, 0);
        auto u_x = pde_utils::outputDerivativeWrtInputDim(u, X, 1);
        auto u_y = pde_utils::outputDerivativeWrtInputDim(u, X, 2);
        auto u_xx = pde_utils::outputDerivativeWrtInputDim(u_x, X, 1);
        auto u_yy = pde_utils::outputDerivativeWrtInputDim(u_y, X, 2);
        auto lap = u_xx + u_yy;

        auto u_col = u.index({torch::indexing::Slice(), 0}).unsqueeze(1);
        auto v_col = u.index({torch::indexing::Slice(), 1}).unsqueeze(1);
        auto u_t_col = u_t.index({torch::indexing::Slice(), 0}).unsqueeze(1);
        auto v_t_col = u_t.index({torch::indexing::Slice(), 1}).unsqueeze(1);
        auto lap_u = lap.index({torch::indexing::Slice(), 0}).unsqueeze(1);
        auto lap_v = lap.index({torch::indexing::Slice(), 1}).unsqueeze(1);

        return pde_utils::grayScottResidual(u_col, v_col, u_t_col, v_t_col, lap_u, lap_v);
    }

    TORCH_CHECK(false, "Unsupported PDE operator for pde=", pde_problem);
}

// PolyLayer PDE evaluation is a pure basis-design application for the currently
// supported extracted cases. These helpers let the trainer build PDE residuals
// directly from the extracted operator layer.
inline torch::Tensor computePolyLayerPoissonPrediction(VanillaPolyLayerImpl& polylayer,
                                                       const PDEInputs& inputs) {
    TORCH_CHECK(inputs.P_pde != nullptr, "PDEInputs requires precomputed P_pde basis.");
    torch::Tensor P_pde = *inputs.P_pde;
    return polylayer.forwardBasis(P_pde);
}

inline torch::Tensor computePolyLayerAllenCahnPrediction(VanillaPolyLayerImpl& polylayer,
                                                         const PDEInputs& inputs,
                                                         PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(inputs.P_pde != nullptr, "PDEInputs requires precomputed P_pde basis.");
    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_pde = *inputs.P_pde;
    torch::Tensor u_pred = polylayer.forwardBasis(P);
    storePredictionTerms(terms, u_pred);
    return polylayer.forwardBasis(P_pde) + u_pred * (u_pred * u_pred - 1.0);
}

inline torch::Tensor computePolyLayerKdvPrediction(VanillaPolyLayerImpl& polylayer,
                                                   const PDEInputs& inputs,
                                                   PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.data.X->dim() == 2 && inputs.data.X->size(1) == 2,
                "kdv expects input_dim=2 (t, x).");
    TORCH_CHECK(inputs.P_t != nullptr && inputs.P_x != nullptr && inputs.P_xxx != nullptr,
                "PDEInputs requires precomputed P_t/P_x/P_xxx basis.");

    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_t = *inputs.P_t;
    torch::Tensor P_x = *inputs.P_x;
    torch::Tensor P_xxx = *inputs.P_xxx;

    torch::Tensor u = polylayer.forwardBasis(P);
    torch::Tensor u_t = polylayer.forwardBasis(P_t);
    torch::Tensor u_x = polylayer.forwardBasis(P_x);
    torch::Tensor u_xxx = polylayer.forwardBasis(P_xxx);
    storePredictionTerms(terms, u, u_x);

    return pde_utils::kdvResidual(u, u_t, u_x, u_xxx);
}

inline torch::Tensor computePolyLayerKuramotoPrediction(VanillaPolyLayerImpl& polylayer,
                                                        const PDEInputs& inputs,
                                                        PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.data.X->dim() == 2 && inputs.data.X->size(1) == 2,
                "kuramoto_sivashinsky expects input_dim=2 (t, x).");
    TORCH_CHECK(inputs.P_t != nullptr && inputs.P_x != nullptr &&
                    inputs.P_xx != nullptr && inputs.P_xxxx != nullptr,
                "PDEInputs requires precomputed P_t/P_x/P_xx/P_xxxx basis.");

    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_t = *inputs.P_t;
    torch::Tensor P_x = *inputs.P_x;
    torch::Tensor P_xx = *inputs.P_xx;
    torch::Tensor P_xxxx = *inputs.P_xxxx;

    torch::Tensor u = polylayer.forwardBasis(P);
    torch::Tensor u_t = polylayer.forwardBasis(P_t);
    torch::Tensor u_x = polylayer.forwardBasis(P_x);
    torch::Tensor u_xx = polylayer.forwardBasis(P_xx);
    torch::Tensor u_xxxx = polylayer.forwardBasis(P_xxxx);
    storePredictionTerms(terms, u, u_x);

    return pde_utils::kuramotoResidual(u, u_t, u_x, u_xx, u_xxxx);
}

inline torch::Tensor computePolyLayerGreyscottPrediction(VanillaPolyLayerImpl& polylayer,
                                                         const PDEInputs& inputs) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.data.X->dim() == 2 && inputs.data.X->size(1) == 3,
                "greyscott expects input_dim=3 (t, x, y).");
    TORCH_CHECK(inputs.P_t != nullptr && inputs.P_xx != nullptr && inputs.P_yy != nullptr,
                "PDEInputs requires precomputed P_t/P_xx/P_yy basis.");

    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_t = *inputs.P_t;
    torch::Tensor P_xx = *inputs.P_xx;
    torch::Tensor P_yy = *inputs.P_yy;

    auto uv = polylayer.forwardBasis(P);
    TORCH_CHECK(uv.dim() == 2 && uv.size(1) == 2,
                "greyscott expects output_dim=2.");

    auto u_t = polylayer.forwardBasis(P_t);
    auto u_xx = polylayer.forwardBasis(P_xx);
    auto u_yy = polylayer.forwardBasis(P_yy);
    auto lap = u_xx + u_yy;

    auto u = uv.index({torch::indexing::Slice(), 0}).unsqueeze(1);
    auto v = uv.index({torch::indexing::Slice(), 1}).unsqueeze(1);
    auto u_t_col = u_t.index({torch::indexing::Slice(), 0}).unsqueeze(1);
    auto v_t_col = u_t.index({torch::indexing::Slice(), 1}).unsqueeze(1);
    auto lap_u = lap.index({torch::indexing::Slice(), 0}).unsqueeze(1);
    auto lap_v = lap.index({torch::indexing::Slice(), 1}).unsqueeze(1);

    return pde_utils::grayScottResidual(u, v, u_t_col, v_t_col, lap_u, lap_v);
}

inline torch::Tensor computePolyLayerPrediction(VanillaPolyLayerImpl& polylayer,
                                                const PDEInputs& inputs,
                                                const std::string& pde_problem,
                                                PDEPredictionTerms* terms = nullptr) {
    if (pde_problem == "poisson") {
        return computePolyLayerPoissonPrediction(polylayer, inputs);
    }
    if (pde_problem == "allencahn") {
        return computePolyLayerAllenCahnPrediction(polylayer, inputs, terms);
    }
    if (pde_problem == "kdv") {
        return computePolyLayerKdvPrediction(polylayer, inputs, terms);
    }
    if (pde_utils::isKuramotoProblemName(pde_problem)) {
        return computePolyLayerKuramotoPrediction(polylayer, inputs, terms);
    }
    if (pde_problem == "greyscott") {
        return computePolyLayerGreyscottPrediction(polylayer, inputs);
    }
    TORCH_CHECK(false, "Unsupported extracted PolyLayer PDE operator for pde=", pde_problem);
}

inline torch::Tensor computePDEPrediction(VanillaPolyLayerImpl& polylayer,
                                          const PDEInputs& inputs,
                                          const std::string& pde_problem,
                                          PDEPredictionTerms* terms = nullptr) {
    if (polylayer.usesNaiveBasis()) {
        // Naive PANN baseline: no derivative bases; autograd differentiates the whole output.
        TORCH_CHECK(terms == nullptr, "The naive PANN baseline does not support manual polynomial gradients.");
        return computeGenericModelPrediction(polylayer, inputs, pde_problem);
    }
    return computePolyLayerPrediction(polylayer, inputs, pde_problem, terms);
}

inline torch::Tensor computePolyNetPoissonPrediction(VanillaPolyNeuralNetImpl& polynet,
                                                     const PDEInputs& inputs) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.P_pde != nullptr, "PDEInputs requires precomputed P_pde basis.");

    torch::Tensor X = *inputs.data.X;
    torch::Tensor P_pde = *inputs.P_pde;
    torch::Tensor f_pred_poly = polynet.polylayer->forwardBasis(P_pde);
    torch::Tensor u_pred_nn = polynet.neuralnet->forward(X);
    // Differentiate with respect to the physical coordinates, including for embedded networks.
    torch::Tensor f_pred_nn = pde_utils::laplacian(u_pred_nn, X, "PolyNet Poisson");
    return f_pred_poly + f_pred_nn;
}

inline torch::Tensor computePolyNetAllenCahnPrediction(VanillaPolyNeuralNetImpl& polynet,
                                                       const PDEInputs& inputs,
                                                       PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.P_pde != nullptr, "PDEInputs requires precomputed P_pde basis.");

    torch::Tensor X = *inputs.data.X;
    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_pde = *inputs.P_pde;
    torch::Tensor u_pred_poly = polynet.polylayer->forwardBasis(P);
    torch::Tensor f_pred_poly = polynet.polylayer->forwardBasis(P_pde);
    torch::Tensor u_pred_nn = polynet.neuralnet->forward(X);
    // Differentiate with respect to the physical coordinates, including for embedded networks.
    torch::Tensor lap_nn = pde_utils::laplacian(u_pred_nn, X, "PolyNet Allen-Cahn");
    // Residual on the total u = u_poly + u_nn: Δu + u(u^2 - 1). The reaction term is
    // nonlinear, so it is applied once to the total, never per branch.
    torch::Tensor u_pred = u_pred_poly + u_pred_nn;
    storePredictionTerms(terms, u_pred);
    return (f_pred_poly + lap_nn) + u_pred * (u_pred * u_pred - 1.0);
}

inline torch::Tensor computePolyNetKdvPrediction(VanillaPolyNeuralNetImpl& polynet,
                                                 const PDEInputs& inputs,
                                                 PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.data.X->dim() == 2 && inputs.data.X->size(1) == 2,
                "kdv expects input_dim=2 (t, x).");
    TORCH_CHECK(inputs.P_t != nullptr && inputs.P_x != nullptr && inputs.P_xxx != nullptr,
                "PDEInputs requires precomputed P_t/P_x/P_xxx basis.");

    torch::Tensor X = *inputs.data.X;
    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_t = *inputs.P_t;
    torch::Tensor P_x = *inputs.P_x;
    torch::Tensor P_xxx = *inputs.P_xxx;

    torch::Tensor u_poly = polynet.polylayer->forwardBasis(P);
    torch::Tensor u_t_poly = polynet.polylayer->forwardBasis(P_t);
    torch::Tensor u_x_poly = polynet.polylayer->forwardBasis(P_x);
    torch::Tensor u_xxx_poly = polynet.polylayer->forwardBasis(P_xxx);

    torch::Tensor u_nn = polynet.neuralnet->forward(X);
    const auto first_nn = pde_utils::outputDerivativesWrtInputDims(u_nn, X, {0, 1});
    torch::Tensor u_t_nn = first_nn[0];
    torch::Tensor u_x_nn = first_nn[1];
    torch::Tensor u_xx_nn = pde_utils::outputDerivativeWrtInputDim(u_x_nn, X, 1);
    torch::Tensor u_xxx_nn = pde_utils::outputDerivativeWrtInputDim(u_xx_nn, X, 1);

    torch::Tensor u = u_poly + u_nn;
    torch::Tensor u_t = u_t_poly + u_t_nn;
    torch::Tensor u_x = u_x_poly + u_x_nn;
    torch::Tensor u_xxx = u_xxx_poly + u_xxx_nn;
    storePredictionTerms(terms, u, u_x);

    return pde_utils::kdvResidual(u, u_t, u_x, u_xxx);
}

inline torch::Tensor computePolyNetKuramotoPrediction(VanillaPolyNeuralNetImpl& polynet,
                                                      const PDEInputs& inputs,
                                                      PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.data.X->dim() == 2 && inputs.data.X->size(1) == 2,
                "kuramoto_sivashinsky expects input_dim=2 (t, x).");
    TORCH_CHECK(inputs.P_t != nullptr && inputs.P_x != nullptr &&
                    inputs.P_xx != nullptr && inputs.P_xxxx != nullptr,
                "PDEInputs requires precomputed P_t/P_x/P_xx/P_xxxx basis.");

    torch::Tensor X = *inputs.data.X;
    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_t = *inputs.P_t;
    torch::Tensor P_x = *inputs.P_x;
    torch::Tensor P_xx = *inputs.P_xx;
    torch::Tensor P_xxxx = *inputs.P_xxxx;

    torch::Tensor u_poly = polynet.polylayer->forwardBasis(P);
    torch::Tensor u_t_poly = polynet.polylayer->forwardBasis(P_t);
    torch::Tensor u_x_poly = polynet.polylayer->forwardBasis(P_x);
    torch::Tensor u_xx_poly = polynet.polylayer->forwardBasis(P_xx);
    torch::Tensor u_xxxx_poly = polynet.polylayer->forwardBasis(P_xxxx);

    torch::Tensor u_nn = polynet.neuralnet->forward(X);
    torch::Tensor u_t_nn = pde_utils::outputDerivativeWrtInputDim(u_nn, X, 0);
    torch::Tensor u_x_nn = pde_utils::outputDerivativeWrtInputDim(u_nn, X, 1);
    torch::Tensor u_xx_nn = pde_utils::outputDerivativeWrtInputDim(u_x_nn, X, 1);
    torch::Tensor u_xxx_nn = pde_utils::outputDerivativeWrtInputDim(u_xx_nn, X, 1);
    torch::Tensor u_xxxx_nn = pde_utils::outputDerivativeWrtInputDim(u_xxx_nn, X, 1);

    torch::Tensor u = u_poly + u_nn;
    torch::Tensor u_t = u_t_poly + u_t_nn;
    torch::Tensor u_x = u_x_poly + u_x_nn;
    torch::Tensor u_xx = u_xx_poly + u_xx_nn;
    torch::Tensor u_xxxx = u_xxxx_poly + u_xxxx_nn;
    storePredictionTerms(terms, u, u_x);

    return pde_utils::kuramotoResidual(u, u_t, u_x, u_xx, u_xxxx);
}

inline torch::Tensor computePolyNetGreyscottPrediction(VanillaPolyNeuralNetImpl& polynet,
                                                       const PDEInputs& inputs) {
    TORCH_CHECK(inputs.data.X != nullptr, "PDEInputs requires X.");
    TORCH_CHECK(inputs.data.X->dim() == 2 && inputs.data.X->size(1) == 3,
                "greyscott expects input_dim=3 (t, x, y).");
    TORCH_CHECK(inputs.P_t != nullptr && inputs.P_xx != nullptr && inputs.P_yy != nullptr,
                "PDEInputs requires precomputed P_t/P_xx/P_yy basis.");

    torch::Tensor X = *inputs.data.X;
    torch::Tensor P = pde_utils::polyBasis(inputs.data);
    torch::Tensor P_t = *inputs.P_t;
    torch::Tensor P_xx = *inputs.P_xx;
    torch::Tensor P_yy = *inputs.P_yy;

    auto u_poly = polynet.polylayer->forwardBasis(P);
    auto u_t_poly = polynet.polylayer->forwardBasis(P_t);
    auto u_xx_poly = polynet.polylayer->forwardBasis(P_xx);
    auto u_yy_poly = polynet.polylayer->forwardBasis(P_yy);

    auto u_nn = polynet.neuralnet->forward(X);
    auto u_t_nn = pde_utils::outputDerivativeWrtInputDim(u_nn, X, 0);
    auto u_x_nn = pde_utils::outputDerivativeWrtInputDim(u_nn, X, 1);
    auto u_y_nn = pde_utils::outputDerivativeWrtInputDim(u_nn, X, 2);
    auto u_xx_nn = pde_utils::outputDerivativeWrtInputDim(u_x_nn, X, 1);
    auto u_yy_nn = pde_utils::outputDerivativeWrtInputDim(u_y_nn, X, 2);

    auto uv = u_poly + u_nn;
    TORCH_CHECK(uv.dim() == 2 && uv.size(1) == 2,
                "greyscott expects output_dim=2.");

    auto u_t = u_t_poly + u_t_nn;
    auto lap = (u_xx_poly + u_xx_nn) + (u_yy_poly + u_yy_nn);

    auto u = uv.index({torch::indexing::Slice(), 0}).unsqueeze(1);
    auto v = uv.index({torch::indexing::Slice(), 1}).unsqueeze(1);
    auto u_t_col = u_t.index({torch::indexing::Slice(), 0}).unsqueeze(1);
    auto v_t_col = u_t.index({torch::indexing::Slice(), 1}).unsqueeze(1);
    auto lap_u = lap.index({torch::indexing::Slice(), 0}).unsqueeze(1);
    auto lap_v = lap.index({torch::indexing::Slice(), 1}).unsqueeze(1);

    return pde_utils::grayScottResidual(u, v, u_t_col, v_t_col, lap_u, lap_v);
}

inline torch::Tensor computePolyNetPrediction(VanillaPolyNeuralNetImpl& polynet,
                                              const PDEInputs& inputs,
                                              const std::string& pde_problem,
                                              PDEPredictionTerms* terms = nullptr) {
    if (pde_problem == "poisson") {
        return computePolyNetPoissonPrediction(polynet, inputs);
    }
    if (pde_problem == "allencahn") {
        return computePolyNetAllenCahnPrediction(polynet, inputs, terms);
    }
    if (pde_problem == "kdv") {
        return computePolyNetKdvPrediction(polynet, inputs, terms);
    }
    if (pde_utils::isKuramotoProblemName(pde_problem)) {
        return computePolyNetKuramotoPrediction(polynet, inputs, terms);
    }
    if (pde_problem == "greyscott") {
        return computePolyNetGreyscottPrediction(polynet, inputs);
    }
    TORCH_CHECK(false, "Unsupported extracted PolyNet PDE operator for pde=", pde_problem);
}

inline torch::Tensor computePDEPrediction(VanillaPolyNeuralNetImpl& polynet,
                                          const PDEInputs& inputs,
                                          const std::string& pde_problem,
                                          PDEPredictionTerms* terms = nullptr) {
    if (polynet.usesNaiveBasis()) {
        // Naive PANN baseline: no derivative bases; autograd differentiates the whole output.
        TORCH_CHECK(terms == nullptr, "The naive PANN baseline does not support manual polynomial gradients.");
        return computeGenericModelPrediction(polynet, inputs, pde_problem);
    }
    return computePolyNetPrediction(polynet, inputs, pde_problem, terms);
}

inline torch::Tensor computePDEPrediction(CustomNetwork& model,
                                          const PDEInputs& inputs,
                                          const std::string& pde_problem,
                                          PDEPredictionTerms* terms = nullptr) {
    TORCH_CHECK(terms == nullptr, "PDE prediction terms are only provided for PolyLayer and PolyNet.");
    return computeGenericModelPrediction(model, inputs, pde_problem);
}

} // namespace pde_operators

#endif

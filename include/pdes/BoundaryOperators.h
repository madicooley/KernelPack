#ifndef PANN_BOUNDARYOPERATORS_H
#define PANN_BOUNDARYOPERATORS_H

#include <utility>
#include <vector>

#include <torch/torch.h>

#include "models/CustomNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "data/DataBundle.h"
#include "pdes/PDEUtils.h"

// Periodic boundary mismatch between the paired boundary sets A and B: the value
// difference, one difference per periodic derivative dimension, and the pair weight.
struct PeriodicBoundaryResiduals {
    torch::Tensor value_residual;
    std::vector<torch::Tensor> derivative_residuals{};
    torch::Tensor weight;
};

namespace boundary_operators {

inline torch::Tensor computeDirichletResidual(CustomNetwork& model, const BndInputs& inputs) {
    TORCH_CHECK(inputs.u != nullptr, "BND_DATA must contain Soln.");
    torch::Tensor u_pred = model.forward(inputs.data);
    return pde_utils::applyOptionalRowWeight(u_pred - *inputs.u, inputs.data.K);
}

inline torch::Tensor computeDirichletBoundaryLoss(const torch::Tensor& residual) {
    TORCH_CHECK(residual.defined(), "Dirichlet boundary residual must be defined.");
    return torch::mean(residual.pow(2));
}

inline std::vector<std::pair<torch::Tensor, torch::Tensor>> getPeriodicDerivativeBases(
    const BndInputs& inputs_a,
    const BndInputs& inputs_b) {
    std::vector<std::pair<torch::Tensor, torch::Tensor>> periodic_dx_bases;
    if (!inputs_a.periodic_P_dx.empty() && !inputs_b.periodic_P_dx.empty()) {
        TORCH_CHECK(inputs_a.periodic_P_dx.size() == inputs_b.periodic_P_dx.size(),
                    "Periodic derivative basis counts must match.");
        for (size_t i = 0; i < inputs_a.periodic_P_dx.size(); ++i) {
            TORCH_CHECK(inputs_a.periodic_P_dx[i] != nullptr && inputs_b.periodic_P_dx[i] != nullptr,
                        "Periodic derivative basis pointers must be non-null.");
            periodic_dx_bases.emplace_back(*inputs_a.periodic_P_dx[i], *inputs_b.periodic_P_dx[i]);
        }
    } else {
        TORCH_CHECK(false, "Periodic boundary operators require precomputed derivative basis.");
    }
    return periodic_dx_bases;
}

// Any model, with the normal derivatives from autograd. Defined below.
inline PeriodicBoundaryResiduals computePeriodicResiduals(CustomNetwork& model,
                                                          const BndInputs& inputs_a,
                                                          const BndInputs& inputs_b);

inline PeriodicBoundaryResiduals computePeriodicResiduals(VanillaPolyLayerImpl& polylayer,
                                                          const BndInputs& inputs_a,
                                                          const BndInputs& inputs_b) {
    if (polylayer.usesNaiveBasis()) {
        return computePeriodicResiduals(static_cast<CustomNetwork&>(polylayer), inputs_a, inputs_b);
    }
    torch::Tensor P_a = pde_utils::polyBasis(inputs_a.data);
    torch::Tensor P_b = pde_utils::polyBasis(inputs_b.data);

    PeriodicBoundaryResiduals residuals;
    residuals.weight = pde_utils::periodicPairWeight(inputs_a, inputs_b);
    residuals.value_residual = polylayer.forwardBasis(P_a) - polylayer.forwardBasis(P_b);

    auto periodic_dx_bases = getPeriodicDerivativeBases(inputs_a, inputs_b);
    for (const auto& [P_a_x, P_b_x] : periodic_dx_bases) {
        residuals.derivative_residuals.push_back(
            polylayer.forwardBasis(P_a_x) - polylayer.forwardBasis(P_b_x));
    }
    return residuals;
}

inline PeriodicBoundaryResiduals computePeriodicResiduals(CustomNetwork& model,
                                                          const BndInputs& inputs_a,
                                                          const BndInputs& inputs_b) {
    TORCH_CHECK(inputs_a.data.X != nullptr, "BndInputs A requires X.");
    TORCH_CHECK(inputs_b.data.X != nullptr, "BndInputs B requires X.");
    TORCH_CHECK(inputs_a.data.X->dim() == 2 && inputs_b.data.X->dim() == 2,
                "Periodic boundary operators expect X shape [N,dim].");
    TORCH_CHECK(inputs_a.data.X->size(1) == inputs_b.data.X->size(1),
                "Periodic boundary operators expect matching X dimensions.");

    torch::Tensor Xa = *inputs_a.data.X;
    torch::Tensor Xb = *inputs_b.data.X;
    torch::Tensor u_a = model.forward(inputs_a.data);
    torch::Tensor u_b = model.forward(inputs_b.data);

    PeriodicBoundaryResiduals residuals;
    residuals.weight = pde_utils::periodicPairWeight(inputs_a, inputs_b);
    residuals.value_residual = u_a - u_b;

    std::vector<int> deriv_dims;
    if (!inputs_a.periodic_deriv_dims.empty()) {
        deriv_dims = inputs_a.periodic_deriv_dims;
    } else {
        deriv_dims.push_back(static_cast<int>(Xa.size(1)) - 1);
    }

    for (int deriv_dim : deriv_dims) {
        residuals.derivative_residuals.push_back(
            pde_utils::outputDerivativeWrtInputDim(u_a, Xa, deriv_dim) -
            pde_utils::outputDerivativeWrtInputDim(u_b, Xb, deriv_dim));
    }
    return residuals;
}

inline PeriodicBoundaryResiduals computePeriodicResiduals(VanillaPolyNeuralNetImpl& polynet,
                                                          const BndInputs& inputs_a,
                                                          const BndInputs& inputs_b) {
    if (polynet.usesNaiveBasis()) {
        return computePeriodicResiduals(static_cast<CustomNetwork&>(polynet), inputs_a, inputs_b);
    }
    TORCH_CHECK(inputs_a.data.X != nullptr, "BndInputs A requires X.");
    TORCH_CHECK(inputs_b.data.X != nullptr, "BndInputs B requires X.");
    TORCH_CHECK(inputs_a.data.X->dim() == 2 && inputs_b.data.X->dim() == 2,
                "Periodic boundary operators expect X shape [N,dim].");
    TORCH_CHECK(inputs_a.data.X->size(1) == inputs_b.data.X->size(1),
                "Periodic boundary operators expect matching X dimensions.");

    torch::Tensor Xa = *inputs_a.data.X;
    torch::Tensor Xb = *inputs_b.data.X;
    torch::Tensor P_a = pde_utils::polyBasis(inputs_a.data);
    torch::Tensor P_b = pde_utils::polyBasis(inputs_b.data);

    torch::Tensor u_a_poly = polynet.polylayer->forwardBasis(P_a);
    torch::Tensor u_b_poly = polynet.polylayer->forwardBasis(P_b);
    torch::Tensor u_a_nn = polynet.neuralnet->forward(Xa);
    torch::Tensor u_b_nn = polynet.neuralnet->forward(Xb);

    PeriodicBoundaryResiduals residuals;
    residuals.weight = pde_utils::periodicPairWeight(inputs_a, inputs_b);
    residuals.value_residual = (u_a_poly + u_a_nn) - (u_b_poly + u_b_nn);

    std::vector<int> deriv_dims;
    if (!inputs_a.periodic_deriv_dims.empty()) {
        deriv_dims = inputs_a.periodic_deriv_dims;
    } else {
        deriv_dims.push_back(static_cast<int>(Xa.size(1)) - 1);
    }

    auto periodic_dx_bases = getPeriodicDerivativeBases(inputs_a, inputs_b);
    TORCH_CHECK(periodic_dx_bases.size() == deriv_dims.size(),
                "Derivative basis count and periodic derivative dims must match.");

    for (size_t i = 0; i < deriv_dims.size(); ++i) {
        const int deriv_dim = deriv_dims[i];
        const torch::Tensor& P_a_x = periodic_dx_bases[i].first;
        const torch::Tensor& P_b_x = periodic_dx_bases[i].second;

        torch::Tensor u_xa_poly = polynet.polylayer->forwardBasis(P_a_x);
        torch::Tensor u_xb_poly = polynet.polylayer->forwardBasis(P_b_x);
        torch::Tensor u_xa_nn = pde_utils::outputDerivativeWrtInputDim(u_a_nn, Xa, deriv_dim);
        torch::Tensor u_xb_nn = pde_utils::outputDerivativeWrtInputDim(u_b_nn, Xb, deriv_dim);

        residuals.derivative_residuals.push_back((u_xa_poly + u_xa_nn) - (u_xb_poly + u_xb_nn));
    }

    return residuals;
}

inline torch::Tensor computePeriodicBoundaryLoss(const PeriodicBoundaryResiduals& residuals) {
    TORCH_CHECK(residuals.value_residual.defined(),
                "PeriodicBoundaryResiduals requires a value residual.");

    auto apply_weight = [&](const torch::Tensor& diff) {
        if (residuals.weight.defined()) {
            return diff * residuals.weight;
        }
        return diff;
    };

    torch::Tensor loss = torch::mean(apply_weight(residuals.value_residual).pow(2));
    for (const auto& diff : residuals.derivative_residuals) {
        loss += torch::mean(apply_weight(diff).pow(2));
    }
    return loss;
}

} // namespace boundary_operators

#endif

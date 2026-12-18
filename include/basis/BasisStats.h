#pragma once

#include <torch/torch.h>

#include "utils/NumericalConstants.h"

// Row preconditioner K_i = sqrt(m / ||P_i||^2) for an [N, m] basis, as an [N, 1] tensor. P must
// be the basis the model actually uses, restricted to the active columns after truncation.
inline torch::Tensor polyPreconditioner(const torch::Tensor& P) {
    auto denom = P.pow(2).sum(1, /*keepdim=*/true);
    auto eps = torch::full_like(denom, kPolyPreconditionerEpsilon);
    denom = torch::where(denom.abs() < eps, eps, denom);
    return torch::sqrt(torch::full_like(denom, static_cast<double>(P.size(1))) / denom);
}

#pragma once

#include <cmath>
#include <limits>

#include <torch/torch.h>

inline double relativeL2Error(const torch::Tensor& pred, const torch::Tensor& truth) {
    TORCH_CHECK(pred.sizes() == truth.sizes(), "Prediction/target size mismatch in relativeL2Error.");
    if (!(torch::isfinite(pred).all().item<bool>() && torch::isfinite(truth).all().item<bool>())) {
        return std::numeric_limits<double>::infinity();
    }
    double denom = torch::norm(truth.reshape({-1})).item<double>();
    if (denom < 1e-12) denom = 1e-12;
    return torch::norm((pred - truth).reshape({-1})).item<double>() / denom;
}

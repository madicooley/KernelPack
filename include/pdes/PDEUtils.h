#ifndef PANN_PDEUTILS_H
#define PANN_PDEUTILS_H

// Small helpers shared by the PDE operators, the boundary operators, loss assembly
// and the manual polynomial gradients.

#include <string>
#include <vector>

#include <torch/torch.h>

#include "data/DataBundle.h"

namespace pde_utils {

// The canonical name is "kuramoto_sivashinsky"; the parser maps the aliases to it.
// The former en-dash name is still accepted here for code that bypasses the parser.
inline bool isKuramotoProblemName(const std::string& pde_problem) {
    return pde_problem == "kuramoto_sivashinsky" ||
           pde_problem == "kuramoto–sivashinsky_chaotic";
}

// d outputs[:, c] / d X[:, d] for every output column c, as one [N, C] tensor per entry d of
// `deriv_dims`. All of them come from one gradient per output column, so ask for several
// dimensions in one call rather than one call each.
// Outputs that do not depend on X get a zero derivative.
inline std::vector<torch::Tensor> outputDerivativesWrtInputDims(const torch::Tensor& outputs,
                                                                const torch::Tensor& X,
                                                                const std::vector<int>& deriv_dims) {
    TORCH_CHECK(outputs.dim() == 2, "Expected outputs with shape [N, C] for derivative computation.");
    TORCH_CHECK(X.dim() == 2, "Expected X with shape [N, dim] for derivative computation.");
    for (int deriv_dim : deriv_dims) {
        TORCH_CHECK(deriv_dim >= 0 && deriv_dim < X.size(1),
                    "Invalid derivative dimension: ", deriv_dim, " for X shape ", X.sizes(), ".");
    }

    if (!outputs.requires_grad() && X.requires_grad()) {
        // Constant in X, e.g. the second derivative of a degree-1 polynomial.
        return std::vector<torch::Tensor>(deriv_dims.size(), torch::zeros_like(outputs));
    }

    std::vector<std::vector<torch::Tensor>> columns(deriv_dims.size());
    for (int64_t col = 0; col < outputs.size(1); ++col) {
        auto u_col = outputs.index({torch::indexing::Slice(), col});
        auto g_full = torch::autograd::grad(
            {u_col},
            {X},
            {torch::ones_like(u_col)},
            /*retain_graph=*/true,
            /*create_graph=*/true,
            /*allow_unused=*/true)[0];
        if (!g_full.defined()) {
            g_full = torch::zeros_like(X);
        }
        for (size_t k = 0; k < deriv_dims.size(); ++k) {
            columns[k].push_back(g_full.index({torch::indexing::Slice(), deriv_dims[k]}).unsqueeze(1));
        }
    }
    std::vector<torch::Tensor> out;
    out.reserve(deriv_dims.size());
    for (const auto& cols : columns) out.push_back(torch::cat(cols, 1));
    return out;
}

// d outputs[:, c] / d X[:, deriv_dim] for every output column c, as [N, C].
inline torch::Tensor outputDerivativeWrtInputDim(const torch::Tensor& outputs,
                                                 const torch::Tensor& X,
                                                 int deriv_dim) {
    return outputDerivativesWrtInputDims(outputs, X, {deriv_dim})[0];
}

// Laplacian of u with respect to the physical coordinates X, for 1-D or 2-D inputs.
// The gradient of u is computed once and shared by all dimensions.
// `operator_name` only labels the error for unsupported dimensions.
inline torch::Tensor laplacian(const torch::Tensor& u,
                               const torch::Tensor& X,
                               const std::string& operator_name) {
    const int64_t input_dim = X.size(1);
    TORCH_CHECK(input_dim == 1 || input_dim == 2,
                operator_name, " PDE operator only supports input_dim=1 or 2.");
    if (!u.requires_grad() && X.requires_grad()) return torch::zeros_like(u);  // constant in X

    std::vector<torch::Tensor> columns;
    columns.reserve(u.size(1));
    for (int64_t col = 0; col < u.size(1); ++col) {
        auto u_col = u.select(1, col);
        auto grad_u = torch::autograd::grad(
            {u_col},
            {X},
            {torch::ones_like(u_col)},
            /*retain_graph=*/true,
            /*create_graph=*/true,
            /*allow_unused=*/true)[0];
        if (!grad_u.defined()) {
            grad_u = torch::zeros_like(X);
        }
        torch::Tensor lap;
        for (int64_t d = 0; d < input_dim; ++d) {
            auto u_dd = outputDerivativeWrtInputDim(grad_u.select(1, d).unsqueeze(1), X, static_cast<int>(d));
            lap = lap.defined() ? lap + u_dd : u_dd;
        }
        columns.push_back(lap);
    }
    return torch::cat(columns, 1);
}

// The precomputed polynomial value basis P of a point set.
inline const torch::Tensor& polyBasis(const DataInputs& data) {
    TORCH_CHECK(data.P.basis != nullptr,
                "Polynomial basis operators require precomputed basis (inputs.P.basis).");
    return *data.P.basis;
}

// Multiplies each row of `residual` by its preconditioner weight K (if any).
inline torch::Tensor applyOptionalRowWeight(const torch::Tensor& residual, const torch::Tensor* K) {
    if (K == nullptr) {
        return residual;
    }
    torch::Tensor weights = *K;
    if (weights.dim() == 1) {
        weights = weights.unsqueeze(1);
    }
    return residual * weights;
}

// Row weights for a periodic pair (A, B): the average of both sides' K when both
// exist, otherwise whichever exists, otherwise undefined (no weighting).
inline torch::Tensor periodicPairWeight(const BndInputs& inputs_a, const BndInputs& inputs_b) {
    if (inputs_a.data.K == nullptr && inputs_b.data.K == nullptr) {
        return torch::Tensor();
    }
    torch::Tensor Ka = inputs_a.data.K ? *inputs_a.data.K : torch::Tensor();
    torch::Tensor Kb = inputs_b.data.K ? *inputs_b.data.K : torch::Tensor();
    if (Ka.defined() && Ka.dim() == 1) Ka = Ka.unsqueeze(1);
    if (Kb.defined() && Kb.dim() == 1) Kb = Kb.unsqueeze(1);

    if (Ka.defined() && Kb.defined()) return 0.5 * (Ka + Kb);
    if (Ka.defined()) return Ka;
    return Kb;
}

// PDE coefficients, defined once and shared by the generic, PolyLayer and PolyNet operators
// and the manual polynomial gradients.
struct KdVCoefficients {           // u_t + v u u_x + mu^2 u_xxx = f
    static constexpr double v = 1.0;
    static constexpr double mu = 0.022;
};

struct KuramotoCoefficients {      // u_t + alpha u u_x + beta u_xx + gamma u_xxxx = f
    static constexpr double alpha = 100.0 / 16.0;
    static constexpr double beta = 100.0 / (16.0 * 16.0);
    static constexpr double gamma = 100.0 / (16.0 * 16.0 * 16.0 * 16.0);
};

struct GrayScottCoefficients {     // u_t - eps1 lap u - b1 (1 - u) + c1 u v^2,  v_t - eps2 lap v + b2 v - c2 u v^2
    static constexpr double eps1 = 0.2;
    static constexpr double eps2 = 0.1;
    static constexpr double b1 = 40.0;
    static constexpr double b2 = 100.0;
    static constexpr double c1 = 1000.0;
    static constexpr double c2 = 1000.0;
};

inline torch::Tensor kdvResidual(const torch::Tensor& u, const torch::Tensor& u_t,
                                 const torch::Tensor& u_x, const torch::Tensor& u_xxx) {
    using C = KdVCoefficients;
    return u_t + C::v * u * u_x + (C::mu * C::mu) * u_xxx;
}

inline torch::Tensor kuramotoResidual(const torch::Tensor& u, const torch::Tensor& u_t,
                                      const torch::Tensor& u_x, const torch::Tensor& u_xx,
                                      const torch::Tensor& u_xxxx) {
    using C = KuramotoCoefficients;
    return u_t + C::alpha * u * u_x + C::beta * u_xx + C::gamma * u_xxxx;
}

// Returns [f_u, f_v] as an [N, 2] tensor.
inline torch::Tensor grayScottResidual(const torch::Tensor& u, const torch::Tensor& v,
                                       const torch::Tensor& u_t, const torch::Tensor& v_t,
                                       const torch::Tensor& lap_u, const torch::Tensor& lap_v) {
    using C = GrayScottCoefficients;
    auto uv2 = u * v * v;
    auto f_u = u_t - C::eps1 * lap_u - C::b1 * (1.0 - u) + C::c1 * uv2;
    auto f_v = v_t - C::eps2 * lap_v + C::b2 * v - C::c2 * uv2;
    return torch::cat({f_u, f_v}, 1);
}

} // namespace pde_utils

#endif

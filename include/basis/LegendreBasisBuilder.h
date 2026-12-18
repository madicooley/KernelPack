#pragma once

#include <torch/torch.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "config/Args.h"
#include "utils/utils.h"

/**
 * Periodic Legendre basis by basis recombination (Shen-style).
 *
 * In each periodic dimension the 1-D Legendre family P_0..P_M is replaced by phi_0..phi_M,
 *     phi_k = P_k + sum_{i=1..r_k} a_{k,i} P_{k+2i},
 * with the a_{k,i} chosen so that phi_k^(j)(-1) = phi_k^(j)(1) for every j = 0..order-1.
 * Every basis function, and hence every model built from them, is then periodic to that
 * order by construction, so periodicity needs no boundary samples or penalty weight.
 *
 * Why the systems are small: P_n^(j)(+-1) = (+-1)^(n+j) g_j(n), with
 * g_j(n) = P_n^(j)(1) = prod_{l<j} (n(n+1) - l(l+1)) / (2^j j!). The jump across [-1, 1] in
 * the j-th derivative is nonzero only when n + j is odd, so a function of one parity only
 * has to satisfy the constraints of the other parity: r_k = #{j < order : k + j odd} equations
 * in r_k unknowns, and only same-parity terms P_{k+2i} are needed.
 *
 * The total-degree index set is unchanged: index k in a periodic dimension selects phi_k, so
 * nPoly is the same as for the plain basis. phi_k has degree up to k + 2 ceil(order/2), so a
 * periodic dimension evaluates Legendre polynomials up to degree M + 2 ceil(order/2).
 */
struct PeriodicRecombination {
    std::vector<int> dims;  // input dimensions on which the basis is periodic
    int order = 0;          // derivatives 0..order-1 match at the two ends; 0 = plain Legendre

    bool enabled() const { return order > 0 && !dims.empty(); }
    bool isPeriodicDim(int d) const {
        return enabled() && std::find(dims.begin(), dims.end(), d) != dims.end();
    }
    // Extra Legendre degree a periodic dimension needs: 2 ceil(order / 2).
    static int degreeShiftFor(int order) { return order > 0 ? 2 * ((order + 1) / 2) : 0; }
    int degreeShift() const { return degreeShiftFor(order); }
};

class LegendreBasisBuilder {
public:
    LegendreBasisBuilder(int input_dim,
                         int max_degree,
                         BasisGenType basis_gen,
                         std::string totaldegree_inds_dir,
                         std::vector<std::vector<double>> domain_bounds,
                         torch::Device device,
                         torch::Dtype dtype,
                         PeriodicRecombination periodic = {})
    : inputDim_(input_dim),
      maxDegree_(max_degree),
      basisGenTyp_(basis_gen),
      indsDir_(std::move(totaldegree_inds_dir)),
      domainBounds_(std::move(domain_bounds)),
      device_(device),
      dtype_(dtype),
      periodic_(std::move(periodic)) {
        init();
    }

    int64_t getNPoly() const { return nPoly_; }
    torch::Tensor getIndices() const { return indices_; }
    const PeriodicRecombination& getPeriodicRecombination() const { return periodic_; }

    // g_j(n) = d^j P_n / dx^j at x = 1, which is 0 for n < j.
    static double legendreDerivativeAtOne(int j, int n) {
        const double s = static_cast<double>(n) * (n + 1);
        double value = 1.0;
        for (int l = 0; l < j; ++l) {
            value *= (s - static_cast<double>(l) * (l + 1)) / (2.0 * (l + 1));
        }
        return value;
    }

    // Recombination matrix R, [max_degree + 1 + shift, max_degree + 1] in float64 on the CPU:
    // column k holds the Legendre coefficients of phi_k (see PeriodicRecombination), so a
    // table of P_0..P_{M+shift} times R is the table of phi_0..phi_M. order = 0 gives the
    // identity.
    static torch::Tensor periodicRecombinationMatrix(int max_degree, int order) {
        TORCH_CHECK(max_degree >= 0, "periodicRecombinationMatrix requires max_degree >= 0.");
        TORCH_CHECK(order >= 0, "periodicRecombinationMatrix requires order >= 0.");
        const int shift = PeriodicRecombination::degreeShiftFor(order);
        auto R = torch::zeros({max_degree + 1 + shift, max_degree + 1}, torch::kFloat64);
        auto acc = R.accessor<double, 2>();
        for (int k = 0; k <= max_degree; ++k) {
            acc[k][k] = 1.0;
            std::vector<int> J;  // derivative orders whose jump P_k (and P_{k+2i}) can have
            for (int j = 0; j < order; ++j) {
                if ((k + j) % 2 == 1) J.push_back(j);
            }
            const int r = static_cast<int>(J.size());
            if (r == 0) continue;
            // sum_i a_i g_j(k + 2i) = -g_j(k) for j in J.
            auto G = torch::empty({r, r}, torch::kFloat64);
            auto b = torch::empty({r, 1}, torch::kFloat64);
            for (int row = 0; row < r; ++row) {
                b[row][0] = -legendreDerivativeAtOne(J[row], k);
                for (int i = 1; i <= r; ++i) {
                    G[row][i - 1] = legendreDerivativeAtOne(J[row], k + 2 * i);
                }
            }
            torch::Tensor a;
            try {
                a = torch::linalg_solve(G, b);
            } catch (const c10::Error& e) {
                TORCH_CHECK(false, "Periodic Legendre recombination: singular system for degree ", k,
                            " and order ", order, ": ", e.what_without_backtrace());
            }
            TORCH_CHECK(torch::isfinite(a).all().item<bool>(),
                        "Periodic Legendre recombination produced non-finite coefficients for degree ",
                        k, " and order ", order, ".");
            for (int i = 1; i <= r; ++i) {
                acc[k + 2 * i][k] = a[i - 1][0].item<double>();
            }
        }
        return R;
    }

    // Inputs mapped to the reference box [-1, 1]^dim with the domain bounds.
    torch::Tensor scaleInputs(const torch::Tensor& X) const {
        TORCH_CHECK(X.dim() == 2 && X.size(1) == inputDim_,
                    "scaleInputs expects [N, ", inputDim_, "] inputs, got ", X.sizes(), ".");
        auto X_in = X.to(device_, dtype_);
        return X_in * scale_.to(X_in.dtype()) + shift_.to(X_in.dtype());
    }

    // A periodic basis is periodic on [-1, 1] after scaling, so the periodic boundary pairs
    // must land there: row i of X_min on the face x_d = -1 and row i of X_max on x_d = +1 of
    // the same periodic dimension d. Otherwise domain_bounds do not match the data's period,
    // and the basis would be periodic on the wrong interval.
    void checkPeriodicBoundaryPairs(const torch::Tensor& X_min, const torch::Tensor& X_max,
                                    double tol = 1e-4) const {
        if (!periodic_.enabled()) return;
        TORCH_CHECK(X_min.sizes() == X_max.sizes(),
                    "Periodic boundary pairs must have matching shapes, got ", X_min.sizes(),
                    " and ", X_max.sizes(), ".");
        auto a = scaleInputs(X_min.detach()).to(torch::kFloat64);
        auto b = scaleInputs(X_max.detach()).to(torch::kFloat64);
        auto on_faces = torch::zeros({a.size(0)}, torch::TensorOptions().dtype(torch::kBool).device(a.device()));
        for (int d : periodic_.dims) {
            auto ad = a.index({torch::indexing::Slice(), d});
            auto bd = b.index({torch::indexing::Slice(), d});
            on_faces = on_faces.logical_or(((ad + 1.0).abs() <= tol).logical_and((bd - 1.0).abs() <= tol));
        }
        TORCH_CHECK(on_faces.all().item<bool>(),
                    "basis_typ=periodic_legendre: some periodic boundary pairs do not map to opposite faces "
                    "x = -1 and x = +1 of a periodic dimension. The basis is periodic on the domain_bounds "
                    "interval, so domain_bounds must equal the period of the data.");
    }

    torch::Tensor buildBasis(const torch::Tensor& X) const {
        auto X_in = validateAndScaleInputs(X);
        auto P_per_dim = computeLegendreValues(X_in, /*need_first=*/false, /*need_second=*/false);
        auto out = applyIndices(P_per_dim.values);
        validateBasisOutput(out, "P");
        return out;
    }

    // P(X) as a differentiable function of X, for the naive PANN baseline (--naive_pann), which
    // rebuilds the basis in every forward pass and lets autograd form its derivatives. Same
    // values as buildBasis, but the recurrence stacks new columns instead of writing into one
    // table (in-place writes would invalidate autograd's saved tensors). The finite-value
    // checks are left out: each would force a device sync on every training step.
    torch::Tensor evaluateDifferentiable(const torch::Tensor& X) const {
        const auto X_scaled = scaleInputs(X);
        std::vector<torch::Tensor> per_dim;
        per_dim.reserve(inputDim_);
        for (int d = 0; d < inputDim_; ++d) {
            const auto x = X_scaled.select(1, d);
            const bool periodic_dim = periodic_.isPeriodicDim(d);
            const int degree = maxDegree_ + (periodic_dim ? periodic_.degreeShift() : 0);

            std::vector<torch::Tensor> columns{torch::ones_like(x)};
            columns.reserve(degree + 1);
            if (degree >= 1) columns.push_back(x);
            for (int n = 1; n < degree; ++n) {
                const double n_f = n;
                columns.push_back(((2.0 * n_f + 1.0) * x * columns[n] - n_f * columns[n - 1]) / (n_f + 1.0));
            }
            auto P = torch::stack(columns, /*dim=*/1);
            if (periodic_dim) P = torch::matmul(P, recombination_.to(P.dtype()));
            per_dim.push_back(P);
        }
        return applyIndices(per_dim);
    }

    torch::Tensor buildBasisPDE(const torch::Tensor& X) const {
        auto X_in = validateAndScaleInputs(X);
        auto P_per_dim = computeLegendreValues(X_in, /*need_first=*/false, /*need_second=*/true);
        torch::Tensor out;
        for (int d = 0; d < inputDim_; ++d) {
            auto term = applyIndicesWithDerivative(P_per_dim.values, P_per_dim.second, d);
            if (d == 0) {
                out = term;
            } else {
                out = out + term;
            }
        }
        validateBasisOutput(out, "P_pde");
        return out;
    }

    torch::Tensor buildBasisDx(const torch::Tensor& X, int deriv_dim) const {
        auto X_in = validateAndScaleInputs(X);
        int d = checkDerivDim(deriv_dim);
        auto P_per_dim = computeLegendreValues(X_in, /*need_first=*/true, /*need_second=*/false);
        auto out = applyIndicesWithDerivative(P_per_dim.values, P_per_dim.first, d);
        validateBasisOutput(out, "P_dx");
        return out;
    }

    torch::Tensor buildBasisDxx(const torch::Tensor& X, int deriv_dim) const {
        auto X_in = validateAndScaleInputs(X);
        int d = checkDerivDim(deriv_dim);
        auto P_per_dim = computeLegendreValues(X_in, /*need_first=*/false, /*need_second=*/true);
        auto out = applyIndicesWithDerivative(P_per_dim.values, P_per_dim.second, d);
        validateBasisOutput(out, "P_dxx");
        return out;
    }

    torch::Tensor buildBasisDxxx(const torch::Tensor& X, int deriv_dim) const {
        auto X_in = validateAndScaleInputs(X);
        int d = checkDerivDim(deriv_dim);
        auto P_per_dim = computeLegendreValues(X_in, /*need_first=*/false, /*need_second=*/false,
                                               /*need_third=*/true, /*need_fourth=*/false);
        auto out = applyIndicesWithDerivative(P_per_dim.values, P_per_dim.third, d);
        validateBasisOutput(out, "P_dxxx");
        return out;
    }

    torch::Tensor buildBasisDxxxx(const torch::Tensor& X, int deriv_dim) const {
        auto X_in = validateAndScaleInputs(X);
        int d = checkDerivDim(deriv_dim);
        auto P_per_dim = computeLegendreValues(X_in, /*need_first=*/false, /*need_second=*/false,
                                               /*need_third=*/false, /*need_fourth=*/true);
        auto out = applyIndicesWithDerivative(P_per_dim.values, P_per_dim.fourth, d);
        validateBasisOutput(out, "P_dxxxx");
        return out;
    }

    void printConfiguredSummary() const {
        std::cout << "\n==================== LegendreBasisBuilder Configured Summary ====================\n";
        std::cout << "input_dim          : " << inputDim_ << "\n";
        std::cout << "max_degree         : " << maxDegree_ << "\n";
        std::cout << "basis_gen_typ      : totaldegree\n";
        std::cout << "totaldegree_inds   : " << indsDir_ << "\n";
        std::cout << "device             : " << device_ << "\n";
        std::cout << "dtype              : " << dtype_ << "\n";
        std::cout << "nPoly              : " << nPoly_ << "\n";
        if (periodic_.enabled()) {
            std::cout << "periodic dims      : " << formatIntList(periodic_.dims) << "\n";
            std::cout << "periodic order     : " << periodic_.order
                      << " (derivatives 0.." << periodic_.order - 1 << " match; Legendre degree up to "
                      << maxDegree_ + periodic_.degreeShift() << " in periodic dims)\n";
        }
        std::cout << "warned_out_of_range: " << warned_out_of_range_ << "\n";

        std::cout << "\n[Domain Bounds]\n";
        if (domainBounds_.empty()) {
            std::cout << "  (empty) -> identity scaling used\n";
        } else {
            for (size_t d = 0; d < domainBounds_.size(); ++d) {
                if (domainBounds_[d].size() == 2) {
                    std::cout << "  d" << d << ": [" << domainBounds_[d][0]
                              << ", " << domainBounds_[d][1] << "]\n";
                } else {
                    std::cout << "  d" << d << ": [invalid bounds entry]\n";
                }
            }
        }

        std::cout << "\n[Scaling]\n";
        std::cout << "  Formula per dim  : x_scaled = scale[d] * x + shift[d]\n";
        std::cout << "  scale            : " << formatTensorValues(scale_) << "\n";
        std::cout << "  shift            : " << formatTensorValues(shift_) << "\n";
        std::cout << "  endpoint mapping :\n";
        for (int d = 0; d < inputDim_; ++d) {
            if (d < static_cast<int>(domainBounds_.size()) && domainBounds_[d].size() == 2) {
                const double a = domainBounds_[d][0];
                const double b = domainBounds_[d][1];
                const double scale = scale_.index({d}).item<double>();
                const double shift = shift_.index({d}).item<double>();
                const double a_scaled = scale * a + shift;
                const double b_scaled = scale * b + shift;
                std::cout << "    d" << d << ": [" << a << ", " << b << "] -> ["
                          << a_scaled << ", " << b_scaled << "]\n";
            } else {
                std::cout << "    d" << d << ": identity/no valid bounds metadata\n";
            }
        }

        std::cout << "\n[Indices]\n";
        std::cout << "  indices shape    : " << indices_.sizes() << "\n";
        if (indices_.defined() && indices_.numel() > 0) {
            auto idx_f = indices_.to(dtype_);
            std::cout << "  indices min/max  : "
                      << torch::min(idx_f).item<double>() << " / "
                      << torch::max(idx_f).item<double>() << "\n";
        }

        std::cout << "==================================================================================\n";
    }

private:
    struct LegendreValues {
        std::vector<torch::Tensor> values;  // P_n(x) per dim [N, maxDegree+1]
        std::vector<torch::Tensor> first;   // dP_n/dx per dim [N, maxDegree+1]
        std::vector<torch::Tensor> second;  // d2P_n/dx2 per dim [N, maxDegree+1]
        std::vector<torch::Tensor> third;   // d3P_n/dx3 per dim [N, maxDegree+1]
        std::vector<torch::Tensor> fourth;  // d4P_n/dx4 per dim [N, maxDegree+1]
    };

    void init() {
        TORCH_CHECK(inputDim_ > 0, "LegendreBasisBuilder requires input_dim > 0.");
        TORCH_CHECK(maxDegree_ >= 0, "LegendreBasisBuilder requires max_degree >= 0.");
        TORCH_CHECK(basisGenTyp_ == BasisGenType::TotalDegree,
                    "LegendreBasisBuilder expects basis_gen_typ='totaldegree'.");

        initScaling();
        indices_ = loadTotalDegreeIndices();
        TORCH_CHECK(indices_.dim() == 2 && indices_.size(1) == inputDim_,
                    "Total-degree indices must be rank-2 [nPoly, inputDim].");
        TORCH_CHECK(torch::isfinite(indices_.to(dtype_)).all().item<bool>(),
                    "Total-degree indices contain non-finite values.");
        TORCH_CHECK((indices_ >= 0).all().item<bool>(),
                    "Total-degree indices contain negative values.");
        TORCH_CHECK((indices_ <= maxDegree_).all().item<bool>(),
                    "Total-degree indices exceed max_degree=", maxDegree_, ".");
        nPoly_ = indices_.size(0);

        TORCH_CHECK(periodic_.order >= 0, "Periodic recombination order must be >= 0.");
        for (int d : periodic_.dims) {
            TORCH_CHECK(d >= 0 && d < inputDim_, "Periodic dimension ", d,
                        " is out of range for input_dim ", inputDim_, ".");
        }
        if (periodic_.enabled()) {
            recombination_ = periodicRecombinationMatrix(maxDegree_, periodic_.order).to(device_, dtype_);
        }
    }

    static std::string formatIntList(const std::vector<int>& values) {
        std::ostringstream os;
        os << "[";
        for (size_t i = 0; i < values.size(); ++i) {
            os << (i ? ", " : "") << values[i];
        }
        os << "]";
        return os.str();
    }

    void initScaling() {
        auto opts = torch::TensorOptions().dtype(dtype_).device(device_);
        auto ones = torch::ones({inputDim_}, opts);
        auto zeros = torch::zeros({inputDim_}, opts);

        if (domainBounds_.empty()) {
            scale_ = ones;
            shift_ = zeros;
            return;
        }

        std::vector<double> scales;
        std::vector<double> shifts;
        scales.reserve(inputDim_);
        shifts.reserve(inputDim_);
        for (int d = 0; d < inputDim_; ++d) {
            if (d >= static_cast<int>(domainBounds_.size()) || domainBounds_[d].size() != 2) {
                scales.push_back(1.0);
                shifts.push_back(0.0);
                continue;
            }
            double a = domainBounds_[d][0];
            double b = domainBounds_[d][1];
            double denom = (b - a);
            if (denom == 0.0) {
                scales.push_back(1.0);
                shifts.push_back(0.0);
                continue;
            }
            double scale = 2.0 / denom;
            double shift = -(a + b) / denom;
            scales.push_back(scale);
            shifts.push_back(shift);
        }
        scale_ = torch::tensor(scales, opts);
        shift_ = torch::tensor(shifts, opts);
        TORCH_CHECK(scale_.dim() == 1 && shift_.dim() == 1,
                    "scale/shift must be rank-1 tensors.");
        TORCH_CHECK(scale_.size(0) == inputDim_ && shift_.size(0) == inputDim_,
                    "scale/shift size mismatch with input_dim.");
        TORCH_CHECK(torch::isfinite(scale_).all().item<bool>() && torch::isfinite(shift_).all().item<bool>(),
                    "scale/shift contain non-finite values.");
    }

    torch::Tensor loadTotalDegreeIndices() const {
        std::string fname = "totaldegree_inds_D" + std::to_string(inputDim_) + "_M" + std::to_string(maxDegree_) + ".txt";
        std::filesystem::path file_path = std::filesystem::path(indsDir_) / fname;
        std::ifstream file(file_path);
        TORCH_CHECK(file.good(), "Failed to open total-degree index file: ", file_path.string());

        std::vector<int64_t> values;
        int64_t count = 0;
        std::string line;
        while (std::getline(file, line)) {
            if (line.empty()) {
                continue;
            }
            std::istringstream iss(line);
            double val;
            int dim_read = 0;
            while (iss >> val) {
                values.push_back(static_cast<int64_t>(val));
                ++dim_read;
            }
            TORCH_CHECK(dim_read == inputDim_,
                        "Total-degree index file has incorrect dimension. Expected ",
                        inputDim_, ", got ", dim_read, " in line: ", line);
            ++count;
        }

        TORCH_CHECK(count > 0, "Total-degree index file is empty: ", file_path.string());
        auto opts = torch::TensorOptions().dtype(torch::kLong).device(device_);
        return torch::tensor(values, opts).view({count, inputDim_});
    }

    // A bad dimension is a caller bug; don't silently differentiate along another one.
    int checkDerivDim(int deriv_dim) const {
        TORCH_CHECK(deriv_dim >= 0 && deriv_dim < inputDim_,
                    "LegendreBasisBuilder: derivative dimension ", deriv_dim,
                    " is out of range for input_dim ", inputDim_, ".");
        return deriv_dim;
    }

    torch::Tensor validateAndScaleInputs(const torch::Tensor& X) const {
        TORCH_CHECK(X.sizes().size() == 2, "LegendreBasisBuilder expects 2D input [N, dim], got ", X.sizes().size());
        TORCH_CHECK(X.sizes()[1] == inputDim_, "Input dim mismatch: expected ", inputDim_, ", got ", X.sizes()[1]);
        auto X_in = X.to(device_, dtype_);
        TORCH_CHECK(torch::isfinite(X_in).all().item<bool>(),
                    "Input contains NaN/Inf before basis scaling.");
        auto scale = scale_.to(X_in.dtype());
        auto shift = shift_.to(X_in.dtype());
        auto X_scaled = X_in * scale + shift;
        TORCH_CHECK(torch::isfinite(X_scaled).all().item<bool>(),
                    "Scaled input contains NaN/Inf. Check domain_bounds and input tensors.");
        maybeWarnIfOutOfLegendreRange(X_scaled);
        return X_scaled;
    }

    void maybeWarnIfOutOfLegendreRange(const torch::Tensor& X_scaled) const {
        if (warned_out_of_range_) {
            return;
        }
        const double max_abs = X_scaled.abs().max().item<double>();
        if (!std::isfinite(max_abs)) {
            return;
        }
        if (max_abs > 1.1) {
            warned_out_of_range_ = true;
            std::cerr
                << "WARNING: LegendreBasisBuilder scaled inputs are outside [-1,1] "
                << "(max |x|=" << max_abs
                << "). High polynomial degrees may become numerically unstable. "
                << "Check domain_bounds and input coordinates.\n";
        }
    }

    void validateBasisOutput(const torch::Tensor& out, const char* name) const {
        TORCH_CHECK(out.defined(), "Generated basis ", name, " is undefined.");
        TORCH_CHECK(out.dim() == 2, "Generated basis ", name, " must be 2D [N, nPoly], got dim=", out.dim(), ".");
        TORCH_CHECK(out.size(1) == nPoly_,
                    "Generated basis ", name, " has wrong nPoly. expected=", nPoly_, ", got=", out.size(1), ".");
        TORCH_CHECK(torch::isfinite(out).all().item<bool>(),
                    "Generated basis ", name, " contains NaN/Inf. "
                    "Check input range, domain_bounds, and polynomial degree.");
    }

    LegendreValues computeLegendreValues(const torch::Tensor& X_scaled,
                                         bool need_first,
                                         bool need_second,
                                         bool need_third = false,
                                         bool need_fourth = false) const {
        LegendreValues out;
        out.values.reserve(inputDim_);

        const bool need_first_local  = need_first || need_second || need_third || need_fourth;
        const bool need_second_local = need_second || need_third || need_fourth;
        const bool need_third_local  = need_third || need_fourth;

        if (need_first_local)  out.first.reserve(inputDim_);
        if (need_second_local) out.second.reserve(inputDim_);
        if (need_third_local)  out.third.reserve(inputDim_);
        if (need_fourth)       out.fourth.reserve(inputDim_);

        auto opts = torch::TensorOptions().dtype(dtype_).device(device_);

        for (int d = 0; d < inputDim_; ++d) {
            auto x = X_scaled.index({torch::indexing::Slice(), d}).unsqueeze(1);
            auto x_dtype = x.dtype();
            auto x1 = x.squeeze(1);

            // A periodic dimension needs P_0..P_{M+shift} to form phi_0..phi_M.
            const bool periodic_dim = periodic_.isPeriodicDim(d);
            const int degree = maxDegree_ + (periodic_dim ? periodic_.degreeShift() : 0);

            auto P = torch::zeros({x.size(0), degree + 1}, opts);
            P.index_put_({torch::indexing::Slice(), 0}, torch::ones({x.size(0)}, opts));
            if (degree >= 1) {
                P.index_put_({torch::indexing::Slice(), 1}, x1);
            }

            torch::Tensor dP;
            torch::Tensor d2P;
            torch::Tensor d3P;
            torch::Tensor d4P;

            if (need_first_local) {
                dP = torch::zeros_like(P);
                if (degree >= 1) {
                    dP.index_put_({torch::indexing::Slice(), 1}, torch::ones({x.size(0)}, opts));
                }
            }
            if (need_second_local) {
                d2P = torch::zeros_like(P);
            }
            if (need_third_local) {
                d3P = torch::zeros_like(P);
            }
            if (need_fourth) {
                d4P = torch::zeros_like(P);
            }

            for (int n = 1; n < degree; ++n) {
                auto n_f = static_cast<double>(n);
                auto n1 = n_f + 1.0;
                auto coeff = 2.0 * n_f + 1.0;

                auto next = (coeff * x1 * P.index({torch::indexing::Slice(), n})
                             - n_f * P.index({torch::indexing::Slice(), n - 1})) / n1;
                P.index_put_({torch::indexing::Slice(), n + 1}, next);

                if (need_first_local) {
                    auto next_d1 = (coeff * (x1 * dP.index({torch::indexing::Slice(), n})
                                             + P.index({torch::indexing::Slice(), n}))
                                    - n_f * dP.index({torch::indexing::Slice(), n - 1})) / n1;
                    dP.index_put_({torch::indexing::Slice(), n + 1}, next_d1);
                }
                if (need_second_local) {
                    auto next_d2 = (coeff * (x1 * d2P.index({torch::indexing::Slice(), n})
                                             + 2.0 * dP.index({torch::indexing::Slice(), n}))
                                    - n_f * d2P.index({torch::indexing::Slice(), n - 1})) / n1;
                    d2P.index_put_({torch::indexing::Slice(), n + 1}, next_d2);
                }
                if (need_third_local) {
                    auto next_d3 = (coeff * (x1 * d3P.index({torch::indexing::Slice(), n})
                                             + 3.0 * d2P.index({torch::indexing::Slice(), n}))
                                    - n_f * d3P.index({torch::indexing::Slice(), n - 1})) / n1;
                    d3P.index_put_({torch::indexing::Slice(), n + 1}, next_d3);
                }
                if (need_fourth) {
                    auto next_d4 = (coeff * (x1 * d4P.index({torch::indexing::Slice(), n})
                                             + 4.0 * d3P.index({torch::indexing::Slice(), n}))
                                    - n_f * d4P.index({torch::indexing::Slice(), n - 1})) / n1;
                    d4P.index_put_({torch::indexing::Slice(), n + 1}, next_d4);
                }
            }

            if (periodic_dim) {
                // Recombination is linear, so derivatives recombine the same way.
                const auto R = recombination_.to(P.dtype());
                P = torch::matmul(P, R);
                if (need_first_local)  dP  = torch::matmul(dP, R);
                if (need_second_local) d2P = torch::matmul(d2P, R);
                if (need_third_local)  d3P = torch::matmul(d3P, R);
                if (need_fourth)       d4P = torch::matmul(d4P, R);
            }

            out.values.push_back(P.to(x_dtype));

            auto scale = scale_.index({d}).to(x_dtype);
            if (need_first_local) {
                out.first.push_back(dP * scale);
            }
            if (need_second_local) {
                out.second.push_back(d2P * scale * scale);
            }
            if (need_third_local) {
                out.third.push_back(d3P * scale * scale * scale);
            }
            if (need_fourth) {
                out.fourth.push_back(d4P * scale * scale * scale * scale);
            }
        }

        return out;
    }

    torch::Tensor applyIndices(const std::vector<torch::Tensor>& per_dim_values) const {
        torch::Tensor out;
        for (int d = 0; d < inputDim_; ++d) {
            auto idx = indices_.index({torch::indexing::Slice(), d});
            auto selected = per_dim_values[d].index_select(1, idx);
            if (d == 0) {
                out = selected;
            } else {
                out = out * selected;
            }
        }
        return out;
    }

    torch::Tensor applyIndicesWithDerivative(const std::vector<torch::Tensor>& per_dim_values,
                                             const std::vector<torch::Tensor>& per_dim_derivs,
                                             int deriv_dim) const {
        torch::Tensor out;
        for (int d = 0; d < inputDim_; ++d) {
            auto idx = indices_.index({torch::indexing::Slice(), d});
            const auto& base = (d == deriv_dim) ? per_dim_derivs[d] : per_dim_values[d];
            auto selected = base.index_select(1, idx);
            if (d == 0) {
                out = selected;
            } else {
                out = out * selected;
            }
        }
        return out;
    }

    int inputDim_;
    int maxDegree_;
    BasisGenType basisGenTyp_;
    std::string indsDir_;
    std::vector<std::vector<double>> domainBounds_;
    torch::Device device_;
    torch::Dtype dtype_;
    PeriodicRecombination periodic_;
    torch::Tensor recombination_;  // [M + 1 + shift, M + 1]; defined when periodic_ is enabled

    int64_t nPoly_ = 0;
    torch::Tensor indices_;
    torch::Tensor scale_;
    torch::Tensor shift_;
    mutable bool warned_out_of_range_ = false;
};

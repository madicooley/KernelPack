#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "solvers/Solver.h"
#include "config/ArgParser.h"
#include "basis/PolyBasisUtils.h"
#include "utils/NumericalConstants.h"
#include "training/utils_trainer.h"
#include "utils/Metrics.h"

// Closed-form weighted least-squares projection of an analytic target onto the Legendre basis,
// on a tensor-product quadrature grid: the "L2" baseline of the paper sweeps. Regression only,
// dim=2, and test_func test1 or test2 (both checked in solveProjection). There is no training,
// so --load_pretrn_model is rejected.
class L2ProjectionSolver : public DomainSolver {
private:
    Args args_;
    torch::Tensor coefficients_;
    torch::Tensor basis_indices_;
    torch::Tensor u_test_pred_;
    torch::Tensor u_quad_pred_;
    torch::Tensor u_quad_true_;
    torch::Tensor quad_nodes_;
    torch::Tensor quad_weights_;
    double train_l2_error_ = std::numeric_limits<double>::infinity();
    double test_l2_error_ = std::numeric_limits<double>::infinity();
    double weighted_mse_ = std::numeric_limits<double>::infinity();
    float compute_time_ms_ = 0.0f;

    static std::string formatValue(double value, int precision = 6) {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(precision) << value;
        return oss.str();
    }

    static std::string formatValueFullPrecision(double value) {
        std::ostringstream oss;
        oss << std::scientific
            << std::setprecision(std::numeric_limits<double>::max_digits10)
            << value;
        return oss.str();
    }

    static double computeRelativeL2Error(const torch::Tensor& pred, const torch::Tensor& truth) {
        return relativeL2Error(pred, truth);
    }

    std::pair<torch::Tensor, torch::Tensor> gaussLegendre1D(int n, double a, double b) const {
        TORCH_CHECK(n > 0, "Gauss-Legendre requires n > 0.");
        auto opts = torch::TensorOptions().dtype(dtype_).device(device_);

        auto J = torch::zeros({n, n}, opts);
        for (int i = 1; i < n; ++i) {
            const double ii = static_cast<double>(i);
            const double beta = ii / std::sqrt(4.0 * ii * ii - 1.0);
            J.index_put_({i - 1, i}, beta);
            J.index_put_({i, i - 1}, beta);
        }

        auto eigh = torch::linalg_eigh(J);
        torch::Tensor nodes = std::get<0>(eigh);
        torch::Tensor vecs = std::get<1>(eigh);
        torch::Tensor weights = 2.0 * vecs.index({0, torch::indexing::Slice()}).pow(2);

        const double mid = 0.5 * (a + b);
        const double half = 0.5 * (b - a);
        nodes = mid + half * nodes;
        weights = half * weights;

        return {nodes.reshape({-1}), weights.reshape({-1})};
    }

    std::pair<torch::Tensor, torch::Tensor> makeQuadratureGrid2D(int n_total) const {
        TORCH_CHECK(args_.domain_args.dim == 2, "l2projection currently supports dim=2 only.");
        TORCH_CHECK(n_total > 0, "Ncol_pts must be > 0 for l2projection.");

        const int n_side = static_cast<int>(std::llround(std::sqrt(static_cast<double>(n_total))));
        TORCH_CHECK(n_side * n_side == n_total,
                    "For dim=2 l2projection, Ncol_pts must be a perfect square; got ", n_total, ".");

        TORCH_CHECK(args_.model_args.domain_bounds.size() >= 2,
                    "l2projection requires 2D domain bounds.");
        const auto& b0 = args_.model_args.domain_bounds[0];
        const auto& b1 = args_.model_args.domain_bounds[1];
        TORCH_CHECK(b0.size() == 2 && b1.size() == 2,
                    "Each domain bound must contain exactly 2 values [min, max].");

        auto nodes_w0 = gaussLegendre1D(n_side, b0[0], b0[1]);
        auto nodes_w1 = gaussLegendre1D(n_side, b1[0], b1[1]);
        const auto x = nodes_w0.first.to(torch::kCPU);
        const auto y = nodes_w1.first.to(torch::kCPU);
        const auto wx = nodes_w0.second.to(torch::kCPU);
        const auto wy = nodes_w1.second.to(torch::kCPU);

        std::vector<double> grid;
        grid.reserve(static_cast<size_t>(n_total) * 2);
        std::vector<double> w;
        w.reserve(static_cast<size_t>(n_total));

        for (int i = 0; i < n_side; ++i) {
            const double xi = x.index({i}).item<double>();
            const double wi = wx.index({i}).item<double>();
            for (int j = 0; j < n_side; ++j) {
                const double yj = y.index({j}).item<double>();
                const double wj = wy.index({j}).item<double>();
                grid.push_back(xi);
                grid.push_back(yj);
                w.push_back(wi * wj);
            }
        }

        auto opts = torch::TensorOptions().dtype(dtype_).device(device_);
        auto X = torch::tensor(grid, opts).view({n_total, 2});
        auto W = torch::tensor(w, opts).view({n_total, 1});
        return {X, W};
    }

    static torch::Tensor evaluateTest2Analytic(const torch::Tensor& X, double eps = 1e-12) {
        TORCH_CHECK(X.dim() == 2 && X.size(1) == 2,
                    "evaluateTest2Analytic expects X shaped [N,2].");
        auto x = X.index({torch::indexing::Slice(), 0}).unsqueeze(1);
        auto y = X.index({torch::indexing::Slice(), 1}).unsqueeze(1);

        auto mask_x = x.abs() > eps;
        auto mask_y = y.abs() > eps;

        auto safe_x = torch::where(mask_x, x, torch::ones_like(x));
        auto safe_y = torch::where(mask_y, y, torch::ones_like(y));
        auto term_x = torch::where(mask_x, x.pow(2) * torch::sin(1.0 / safe_x), torch::zeros_like(x));
        auto term_y = torch::where(mask_y, y.pow(2) * torch::sin(1.0 / safe_y), torch::zeros_like(y));
        return term_x * term_y;
    }

    static torch::Tensor evaluateTest1Analytic(const torch::Tensor& X) {
        TORCH_CHECK(X.dim() == 2 && X.size(1) == 2,
                    "evaluateTest1Analytic expects X shaped [N,2].");

        auto legendreP10 = [](const torch::Tensor& x) {
            auto p_nm2 = torch::ones_like(x);
            auto p_nm1 = x;
            for (int n = 2; n <= 10; ++n) {
                auto p_n = ((2.0 * n - 1.0) * x * p_nm1 - (n - 1.0) * p_nm2) /
                           static_cast<double>(n);
                p_nm2 = p_nm1;
                p_nm1 = p_n;
            }
            return p_nm1;
        };

        auto x = X.index({torch::indexing::Slice(), 0}).unsqueeze(1);
        auto y = X.index({torch::indexing::Slice(), 1}).unsqueeze(1);
        return legendreP10(x) * legendreP10(y);
    }

    torch::Tensor solveWeightedLeastSquares(const torch::Tensor& P,
                                            const torch::Tensor& y,
                                            const torch::Tensor& weights) const {
        TORCH_CHECK(P.dim() == 2, "P must be [N, M].");
        TORCH_CHECK(y.dim() == 2 && y.size(1) == 1, "y must be [N, 1].");
        TORCH_CHECK(weights.dim() == 2 && weights.size(1) == 1, "weights must be [N, 1].");
        TORCH_CHECK(P.size(0) == y.size(0) && P.size(0) == weights.size(0),
                    "P/y/weights row mismatch in solveWeightedLeastSquares.");

        auto sqrt_w = torch::sqrt(torch::clamp_min(weights, 0.0));
        auto A = P * sqrt_w;
        auto b = y * sqrt_w;

        torch::Tensor coeffs;
        try {
            auto lstsq_result = torch::linalg_lstsq(A, b);
            coeffs = std::get<0>(lstsq_result);
            if (coeffs.size(0) != P.size(1)) {
                coeffs = coeffs.index({torch::indexing::Slice(0, P.size(1)), torch::indexing::Slice()});
            }
        } catch (const c10::Error& e) {
            // Not silent: the normal-equations fallback squares the condition number.
            std::cerr << "WARNING: l2projection lstsq failed (" << e.what_without_backtrace()
                      << "); falling back to pinv of the normal equations.\n";
            auto G = torch::matmul(P.transpose(0, 1), P * weights);
            auto rhs = torch::matmul(P.transpose(0, 1), y * weights);
            coeffs = torch::matmul(torch::linalg_pinv(G), rhs);
        }
        return coeffs;
    }

    void solveProjection() {
        const PolyLayerArgs* polyargs = std::get_if<PolyLayerArgs>(&args_.model_args.arch);
        TORCH_CHECK(polyargs != nullptr,
                    "l2projection expects PolyLayerArgs in ModelConfig.arch.");

        TORCH_CHECK(args_.training_args.problem == "regression",
                    "l2projection currently supports problem=regression.");
        TORCH_CHECK(polyargs->basis_typ == BasisType::Legendre,
                    "l2projection supports only basis_typ=legendre.");
        TORCH_CHECK(args_.domain_args.test_func == "test1" ||
                    args_.domain_args.test_func == "test2",
                    "l2projection analytic target is currently implemented only for test1 and test2.");

        auto start = std::chrono::high_resolution_clock::now();
        auto quad = makeQuadratureGrid2D(args_.domain_args.Ncol_pts);
        quad_nodes_ = quad.first;
        quad_weights_ = quad.second;

        const int input_dim = static_cast<int>(args_.model_args.domain_bounds.size());
        LegendreBasisBuilder basis_builder(input_dim,
                                           polyargs->ell,
                                           polyargs->basis_gen_typ,
                                           polyargs->totaldegree_inds_dir,
                                           args_.model_args.domain_bounds,
                                           device_,
                                           dtype_);
        basis_indices_ = basis_builder.getIndices().detach().to(torch::kLong).cpu();

        auto P_quad = basis_builder.buildBasis(quad_nodes_).detach().to(device_, dtype_);
        auto P_test = basis_builder.buildBasis(domain->getTestingNodes()).detach().to(device_, dtype_);

        torch::Tensor K = torch::ones({P_quad.size(0), 1},
                                      torch::TensorOptions().dtype(dtype_).device(device_));
        if (args_.training_args.poly_precond) {
            K = polyPreconditioner(P_quad);
        }

        if (args_.domain_args.test_func == "test1") {
            u_quad_true_ = evaluateTest1Analytic(quad_nodes_).detach().to(device_, dtype_);
        } else if (args_.domain_args.test_func == "test2") {
            u_quad_true_ = evaluateTest2Analytic(quad_nodes_).detach().to(device_, dtype_);
        } else {
            TORCH_CHECK(false, "Unsupported analytic target for l2projection: ", args_.domain_args.test_func);
        }
        auto weighted_rows = quad_weights_ * K.pow(2);
        coefficients_ = solveWeightedLeastSquares(P_quad, u_quad_true_, weighted_rows);

        u_quad_pred_ = torch::matmul(P_quad, coefficients_);
        u_test_pred_ = torch::matmul(P_test, coefficients_);

        auto u_test = domain->getTestingSolution().detach().to(device_, dtype_);
        train_l2_error_ = computeRelativeL2Error(u_quad_pred_, u_quad_true_);
        test_l2_error_ = computeRelativeL2Error(u_test_pred_, u_test);
        weighted_mse_ = torch::mean(weighted_rows * (u_quad_pred_ - u_quad_true_).pow(2)).item<double>();

        auto end = std::chrono::high_resolution_clock::now();
        compute_time_ms_ = static_cast<float>(
            std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count());
    }

    void saveCoefficientTensor(const std::string& filename_root, const std::string& datadir) const {
        const std::string filename = datadir + "models/models_" + filename_root + ".pt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        torch::save(coefficients_.detach().cpu(), filename);
        std::cout << "Projection coefficients have been saved to " << filename << "\n";
    }

    void saveCoefficientBundlePt(const std::string& filename_root, const std::string& datadir) const {
        const std::string filename = datadir + "coefficients/coefficients_" + filename_root + ".pt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        std::map<std::string, torch::Tensor> payload;
        payload["poly_coeffs"] = coefficients_.detach().cpu();
        if (basis_indices_.defined() && basis_indices_.numel() > 0) {
            payload["basis_indices"] = basis_indices_.detach().cpu();
        }
        payload["quad_nodes"] = quad_nodes_.detach().cpu();
        payload["quad_weights"] = quad_weights_.detach().cpu();
        saveTensorMap(payload, filename);
        std::cout << "Projection coefficient bundle has been written to " << filename << "\n";
    }

    void savePredictionTensor(const std::string& filename_root, const std::string& datadir) const {
        const std::string filename = datadir + "predictions/predictions_u_" + filename_root + ".pt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        std::map<std::string, torch::Tensor> payload;
        payload["finalprediction"] = u_test_pred_.detach().cpu();
        saveTensorMap(payload, filename);
        std::cout << "Projection predictions have been written to " << filename << "\n";
    }

    void saveStatsText(const std::string& filename_root, const std::string& datadir) const {
        const std::string filename = datadir + "stats/stats_" + filename_root + ".txt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());

        std::ofstream out(filename);
        if (!out.is_open()) {
            throw std::runtime_error("Could not open stats file for writing: " + filename);
        }

        out << "TEST_ERRORS\n" << formatValueFullPrecision(test_l2_error_) << "\n";
        out << "\nTRAIN_ERRORS\n" << formatValueFullPrecision(train_l2_error_) << "\n";
        out << "\nTRAIN_LOSSES\n" << formatValueFullPrecision(weighted_mse_) << "\n";
        out << "\nTRAIN_TIMES\n" << formatValueFullPrecision(compute_time_ms_) << "\n";
        out << "\nTRAIN_WALL_TIMES\n" << formatValueFullPrecision(compute_time_ms_) << "\n";
        out << "\nTRAIN_ITERS\n0\n";

        out << "\nPOLYNOMIAL_COEFFICIENTS\n";
        out << "L2Projection Active Polynomial Coefficients\n";
        auto coeffs = coefficients_.reshape({-1}).detach().cpu();
        auto abs_coeffs = coeffs.abs();
        auto sorted = torch::argsort(abs_coeffs, /*dim=*/0, /*descending=*/true).to(torch::kCPU);
        bool wrote_any = false;
        int rank_out = 0;
        for (int64_t rank = 0; rank < sorted.numel(); ++rank) {
            const int64_t idx = sorted[rank].item<int64_t>();
            const double coeff = coeffs.index({idx}).item<double>();
            if (std::abs(coeff) <= 1e-12) {
                continue;
            }
            wrote_any = true;
            out << "[" << rank_out++ << "] idx=" << idx
                << " | coeff=" << formatValueFullPrecision(coeff)
                << " | abs=" << formatValueFullPrecision(std::abs(coeff));
            if (basis_indices_.defined() && basis_indices_.numel() > 0) {
                out << " | degrees=(";
                for (int64_t d = 0; d < basis_indices_.size(1); ++d) {
                    if (d > 0) out << ", ";
                    out << basis_indices_.index({idx, d}).item<int64_t>();
                }
                out << ")";
            }
            out << "\n";
        }
        if (!wrote_any) {
            out << "(no active polynomial coefficients above 1.00000000000000000e-12)\n";
        }

        out.close();
        if (!out) throw std::runtime_error("Failed writing stats file: " + filename);
        std::cout << "Projection stats have been written to " << filename << "\n";
    }

public:
    L2ProjectionSolver(const Args& args,
                       torch::Device device,
                       torch::Dtype dtype)
    : DomainSolver(args.domain_args, args.seed, device, dtype),
      args_(args) {}

    static constexpr bool needs_poly_basis = false;  // builds its own basis on quadrature nodes

    // The projection is a closed-form solve that recomputes the coefficients, so a loaded set
    // would be overwritten immediately; refuse rather than pretend to "retrain".
    void loadModel(const std::string& /*modelfname*/) {
        throw std::invalid_argument("--load_pretrn_model is not supported for --model=l2projection: "
                                    "the projection is recomputed in closed form on every run.");
    }

    template <typename TrainingConfig, typename ParserType>
    void solveRegression(const TrainingConfig& /*unused*/,
                         ParserType& parser,
                         bool saveStats,
                         std::string filename_root,
                         std::string datadir) {
        solveProjection();
        std::cout << "L2Projection finished | train_l2error: " << formatValue(train_l2_error_)
                  << " | test_l2error: " << formatValue(test_l2_error_)
                  << " | weighted_mse: " << formatValue(weighted_mse_)
                  << " | compute(ms): " << formatValue(compute_time_ms_) << "\n";

        if (saveStats) {
            // Each save throws on an I/O failure.
            saveStatsText(filename_root, datadir);
            savePredictionTensor(filename_root, datadir);
            parser.saveArgCSVLine(test_l2_error_, weighted_mse_, compute_time_ms_, 0, filename_root, datadir);
            saveCoefficientTensor(filename_root, datadir);
            saveCoefficientBundlePt(filename_root, datadir);
        }
    }

    template <typename TrainingConfig, typename ParserType>
    void solvePDE(const TrainingConfig& args,
                  ParserType& parser,
                  bool saveStats,
                  std::string filename_root,
                  std::string datadir) {
        solveRegression(args, parser, saveStats, std::move(filename_root), std::move(datadir));
    }
};

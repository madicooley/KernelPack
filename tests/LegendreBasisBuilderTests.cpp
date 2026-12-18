#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "basis/LegendreBasisBuilder.h"
#include "TestDataFixtures.h"

namespace {

// Writes totaldegree_inds_D<dim>_M<max_degree>.txt with every multi-index of total degree
// <= max_degree.
void writeTotalDegreeIndices(const std::filesystem::path& root, int dim, int max_degree) {
    std::filesystem::create_directories(root);
    std::ofstream out(root / ("totaldegree_inds_D" + std::to_string(dim) + "_M" +
                              std::to_string(max_degree) + ".txt"));
    REQUIRE(out.is_open());
    std::vector<int> idx(dim, 0);
    std::function<void(int, int)> rec = [&](int d, int remaining) {
        if (d == dim) {
            for (int i = 0; i < dim; ++i) out << (i ? " " : "") << idx[i];
            out << "\n";
            return;
        }
        for (int n = 0; n <= remaining; ++n) {
            idx[d] = n;
            rec(d + 1, remaining - n);
        }
    };
    rec(0, max_degree);
}

LegendreBasisBuilder makePeriodicBuilder(const std::filesystem::path& inds, int dim, int max_degree,
                                         PeriodicRecombination periodic) {
    return LegendreBasisBuilder(dim, max_degree, BasisGenType::TotalDegree, inds.string(),
                                std::vector<std::vector<double>>(dim, {-1.0, 1.0}),
                                torch::kCPU, torch::kDouble, std::move(periodic));
}

// The k-th derivative basis along dim d (k = 0..4).
torch::Tensor derivativeBasis(const LegendreBasisBuilder& b, const torch::Tensor& X, int d, int k) {
    switch (k) {
        case 0: return b.buildBasis(X);
        case 1: return b.buildBasisDx(X, d);
        case 2: return b.buildBasisDxx(X, d);
        case 3: return b.buildBasisDxxx(X, d);
        default: return b.buildBasisDxxxx(X, d);
    }
}

} // namespace

// Test: LegendreBasisBuilder builds basis and derivatives
TEST_CASE("LegendreBasisBuilder builds basis and derivatives", "[legendre]") {
    const auto root = makeTempRoot("legendre_basis");
    writeTotalDegreeIndicesD2M2(root);

    LegendreBasisBuilder builder(/*input_dim=*/2, /*max_degree=*/2, BasisGenType::TotalDegree,
                                 root.string(), {{-1.0, 1.0}, {-1.0, 1.0}},
                                 torch::kCPU, torch::kFloat32);
    auto X = torch::tensor({{0.0f, 0.0f}, {0.2f, -0.1f}}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P = builder.buildBasis(X);
    auto Pdx = builder.buildBasisDx(X, 1);
    auto Pdxx = builder.buildBasisDxx(X, 1);
    REQUIRE(P.sizes()[0] == 2);
    REQUIRE(Pdx.sizes()[0] == 2);
    REQUIRE(Pdxx.sizes()[0] == 2);
}

// Test: LegendreBasisBuilder throws when total-degree index file is missing
TEST_CASE("LegendreBasisBuilder throws when total-degree index file is missing", "[legendre]") {
    const auto root = makeTempRoot("legendre_missing_inds");

    REQUIRE_THROWS_WITH(
        LegendreBasisBuilder(/*input_dim=*/2, /*max_degree=*/2, BasisGenType::TotalDegree,
                             root.string(), {{-1.0, 1.0}, {-1.0, 1.0}},
                             torch::kCPU, torch::kFloat32),
        Catch::Matchers::ContainsSubstring("Failed to open total-degree index file"));
}

// Test: LegendreBasisBuilder throws on input dimension mismatch
TEST_CASE("LegendreBasisBuilder throws on input dimension mismatch", "[legendre]") {
    const auto root = makeTempRoot("legendre_bad_input_dim");
    writeTotalDegreeIndicesD2M2(root);

    LegendreBasisBuilder builder(/*input_dim=*/2, /*max_degree=*/2, BasisGenType::TotalDegree,
                                 root.string(), {{-1.0, 1.0}, {-1.0, 1.0}},
                                 torch::kCPU, torch::kFloat32);

    auto badX = torch::tensor({{0.0f, 0.0f, 0.1f}}, torch::TensorOptions().dtype(torch::kFloat32));
    REQUIRE_THROWS_WITH(builder.buildBasis(badX), Catch::Matchers::ContainsSubstring("Input dim mismatch"));
}

// An out-of-range derivative dimension used to be redirected silently to the last one.
// Test: LegendreBasisBuilder rejects an out-of-range derivative dimension
TEST_CASE("LegendreBasisBuilder rejects an out-of-range derivative dimension", "[legendre]") {
    const auto root = makeTempRoot("legendre_basis_bad_deriv_dim");
    writeTotalDegreeIndicesD2M2(root);
    LegendreBasisBuilder builder(/*input_dim=*/2, /*max_degree=*/2, BasisGenType::TotalDegree,
                                 root.string(), {{-1.0, 1.0}, {-1.0, 1.0}},
                                 torch::kCPU, torch::kFloat32);
    auto X = torch::tensor({{0.0f, 0.0f}, {0.2f, -0.1f}});
    REQUIRE_NOTHROW(builder.buildBasisDx(X, 1));
    for (int bad : {-1, 2, 5}) {
        INFO(bad);
        REQUIRE_THROWS_WITH(builder.buildBasisDx(X, bad), Catch::Matchers::ContainsSubstring("out of range"));
        REQUIRE_THROWS(builder.buildBasisDxx(X, bad));
        REQUIRE_THROWS(builder.buildBasisDxxx(X, bad));
        REQUIRE_THROWS(builder.buildBasisDxxxx(X, bad));
    }
}

// --- Periodic Legendre basis (basis recombination) ------------------------------------

// Test: periodic recombination matrix has the closed forms for orders 0 and 2
TEST_CASE("periodic recombination matrix has the closed forms for orders 0 and 2", "[legendre][periodic]") {
    const int M = 6;
    REQUIRE(torch::equal(LegendreBasisBuilder::periodicRecombinationMatrix(M, 0),
                         torch::eye(M + 1, torch::kFloat64)));

    // Order 2 (u and u_x periodic): odd k -> P_k - P_{k+2}; even k -> P_k + a P_{k+2} with
    // a = -k(k+1) / ((k+2)(k+3)), which makes P_0 its own (constant, periodic) function.
    const auto R = LegendreBasisBuilder::periodicRecombinationMatrix(M, 2);
    REQUIRE(R.sizes() == torch::IntArrayRef({M + 3, M + 1}));
    auto expected = torch::zeros({M + 3, M + 1}, torch::kFloat64);
    for (int k = 0; k <= M; ++k) {
        expected[k][k] = 1.0;
        expected[k + 2][k] = (k % 2 == 1) ? -1.0 : -static_cast<double>(k * (k + 1)) / ((k + 2) * (k + 3));
    }
    REQUIRE(torch::allclose(R, expected, 1e-14, 1e-14));
}

// Test: periodic Legendre basis matches derivatives 0..order-1 at the two ends, and not order
TEST_CASE("periodic Legendre basis matches derivatives 0..order-1 at the two ends, and not order", "[legendre][periodic]") {
    const auto inds = makeTempRoot("legendre_periodic_ends");
    const int M = 10;
    writeTotalDegreeIndices(inds, /*dim=*/1, M);
    const auto X = torch::tensor({{-1.0}, {1.0}}, torch::kFloat64);

    for (int order = 1; order <= 4; ++order) {
        auto b = makePeriodicBuilder(inds, 1, M, PeriodicRecombination{{0}, order});
        REQUIRE(b.getNPoly() == M + 1);  // the index set, and so nPoly, is unchanged
        for (int k = 0; k <= 4; ++k) {
            INFO("order=" << order << " derivative=" << k);
            const auto D = derivativeBasis(b, X, 0, k);
            const auto jump = (D[1] - D[0]).abs().max().item<double>();
            const auto scale = std::max(1.0, D.abs().max().item<double>());
            if (k < order) {
                REQUIRE(jump <= 1e-11 * scale);
            } else if (k == order) {
                // Only the requested orders are imposed; order `order` still jumps.
                REQUIRE(jump > 1e-3);
            }
        }
    }

    // The plain Legendre basis is not periodic: P_1 jumps by 2.
    LegendreBasisBuilder plain(1, M, BasisGenType::TotalDegree, inds.string(), {{-1.0, 1.0}},
                               torch::kCPU, torch::kDouble);
    const auto P = plain.buildBasis(X);
    REQUIRE((P[1] - P[0]).abs().max().item<double>() > 1.0);
}

// Test: periodic Legendre derivative bases match finite differences
TEST_CASE("periodic Legendre derivative bases match finite differences", "[legendre][periodic]") {
    const auto inds = makeTempRoot("legendre_periodic_fd");
    writeTotalDegreeIndices(inds, /*dim=*/2, /*max_degree=*/5);
    // (t, x) with x periodic, as for KdV; the order-3 recombination uses Legendre degree 9 in x.
    auto b = makePeriodicBuilder(inds, 2, 5, PeriodicRecombination{{1}, 3});
    const auto X = torch::tensor({{-0.7, 0.2}, {0.1, -0.4}, {0.5, 0.6}, {-0.3, -0.8}, {0.8, -0.1}}, torch::kFloat64);
    const double h = 1e-5;
    for (int d : {0, 1}) {
        auto step = torch::zeros({1, 2}, torch::kFloat64);
        step.index_put_({0, d}, h);
        for (int k = 1; k <= 4; ++k) {
            INFO("dim=" << d << " derivative=" << k);
            // Central difference of the analytic (k-1)-th derivative basis.
            const auto fd = (derivativeBasis(b, X + step, d, k - 1) - derivativeBasis(b, X - step, d, k - 1)) / (2 * h);
            const auto exact = derivativeBasis(b, X, d, k);
            const double scale = std::max(1.0, exact.abs().max().item<double>());
            REQUIRE((fd - exact).abs().max().item<double>() <= 1e-6 * scale);
        }
    }
}

// Test: periodic Legendre basis spans the periodic polynomials and excludes non-periodic ones
TEST_CASE("periodic Legendre basis spans the periodic polynomials and excludes non-periodic ones", "[legendre][periodic]") {
    const auto inds = makeTempRoot("legendre_periodic_span");
    const int M = 4;
    writeTotalDegreeIndices(inds, /*dim=*/1, M);
    auto b = makePeriodicBuilder(inds, 1, M, PeriodicRecombination{{0}, 2});
    const auto x = torch::linspace(-1.0, 1.0, 41, torch::kFloat64).unsqueeze(1);
    const auto P = b.buildBasis(x);
    REQUIRE(torch::linalg_matrix_rank(P).item<int64_t>() == M + 1);

    auto fitResidual = [&](const torch::Tensor& y) {
        const auto c = std::get<0>(torch::linalg_lstsq(P, y));
        return (torch::matmul(P, c) - y).abs().max().item<double>();
    };
    // (1 + x)(1 - x^2)^2 matches its value and slope at x = -1 and x = 1, and has degree 5.
    const auto w = (1.0 - x * x).pow(2);
    REQUIRE(fitResidual(w + x * w) < 1e-10);
    // x and x^2 + x^3 are not periodic, so they are not in the span.
    REQUIRE(fitResidual(x) > 1e-2);
    REQUIRE(fitResidual(x * x + x * x * x) > 1e-2);
}

// Test: periodic recombination of order 0 leaves the Legendre basis unchanged
TEST_CASE("periodic recombination of order 0 leaves the Legendre basis unchanged", "[legendre][periodic]") {
    const auto inds = makeTempRoot("legendre_periodic_off");
    writeTotalDegreeIndices(inds, /*dim=*/2, /*max_degree=*/3);
    LegendreBasisBuilder plain(2, 3, BasisGenType::TotalDegree, inds.string(), {{-1.0, 1.0}, {-1.0, 1.0}},
                               torch::kCPU, torch::kDouble);
    auto off = makePeriodicBuilder(inds, 2, 3, PeriodicRecombination{{1}, 0});
    REQUIRE_FALSE(off.getPeriodicRecombination().enabled());
    const auto X = torch::tensor({{-0.7, 0.2}, {0.1, -0.4}, {0.5, 1.0}}, torch::kFloat64);
    REQUIRE(torch::equal(plain.buildBasis(X), off.buildBasis(X)));
    REQUIRE(torch::equal(plain.buildBasisDxxxx(X, 1), off.buildBasisDxxxx(X, 1)));
}

// Test: periodic Legendre basis checks that boundary pairs lie on the reference faces
TEST_CASE("periodic Legendre basis checks that boundary pairs lie on the reference faces", "[legendre][periodic]") {
    const auto inds = makeTempRoot("legendre_periodic_faces");
    writeTotalDegreeIndices(inds, /*dim=*/2, /*max_degree=*/2);
    auto b = makePeriodicBuilder(inds, 2, 2, PeriodicRecombination{{1}, 2});
    const auto X_min = torch::tensor({{0.0, -1.0}, {0.5, -1.0}}, torch::kFloat64);
    const auto X_max = torch::tensor({{0.0, 1.0}, {0.5, 1.0}}, torch::kFloat64);
    REQUIRE_NOTHROW(b.checkPeriodicBoundaryPairs(X_min, X_max));

    // Pairs off the faces, e.g. domain_bounds that don't match the data's period.
    const auto X_inner = torch::tensor({{0.0, 0.5}, {0.5, 0.5}}, torch::kFloat64);
    REQUIRE_THROWS_WITH(b.checkPeriodicBoundaryPairs(X_min, X_inner),
                        Catch::Matchers::ContainsSubstring("opposite faces"));
    // Swapped faces would pair x = +1 with x = -1.
    REQUIRE_THROWS(b.checkPeriodicBoundaryPairs(X_max, X_min));

    LegendreBasisBuilder wide(2, 2, BasisGenType::TotalDegree, inds.string(), {{-1.0, 1.0}, {-2.0, 2.0}},
                              torch::kCPU, torch::kDouble, PeriodicRecombination{{1}, 2});
    REQUIRE_THROWS(wide.checkPeriodicBoundaryPairs(X_min, X_max));
}

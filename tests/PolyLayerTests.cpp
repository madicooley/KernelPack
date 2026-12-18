#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>

#include "models/PolyLayer.h"
#include "pdes/BoundaryOperators.h"
#include "basis/LegendreBasisBuilder.h"
#include "pdes/PDEOperators.h"

#include "TestDataFixtures.h"

namespace {

ModelConfig makePolyLayerConfig(const std::string& totaldegree_inds_dir,
                                int input_dim = 2,
                                int output_dim = 1) {
    ModelConfig cfg;
    cfg.model_type = "polylayer";
    cfg.input_dim = input_dim;
    cfg.output_dim = output_dim;
    cfg.input_norm_type = "none";
    cfg.fourier_feat_embedd = false;
    cfg.periodic_feat_embedd = false;
    cfg.domain_bounds.assign(static_cast<size_t>(input_dim), {-1.0, 1.0});

    PolyLayerArgs poly_args;
    poly_args.ell = 2;
    poly_args.basis_typ = BasisType::Legendre;
    poly_args.basis_gen_typ = BasisGenType::TotalDegree;
    poly_args.totaldegree_inds_dir = totaldegree_inds_dir;
    poly_args.pn_truncate = false;
    poly_args.pn_l1_reg_coeff = 0.0f;
    poly_args.pn_l2_reg_coeff = 0.0f;
    cfg.arch = poly_args;
    return cfg;
}

LegendreBasisBuilder makeLegendreBuilder(const ModelConfig& cfg) {
    const auto* poly_args = std::get_if<PolyLayerArgs>(&cfg.arch);
    if (!poly_args) {
        throw std::runtime_error("makeLegendreBuilder requires PolyLayerArgs.");
    }
    return LegendreBasisBuilder(cfg.input_dim,
                                poly_args->ell,
                                poly_args->basis_gen_typ,
                                poly_args->totaldegree_inds_dir,
                                cfg.domain_bounds,
                                torch::kCPU,
                                torch::kFloat32);
}

int computeNPoly(const ModelConfig& cfg) {
    return static_cast<int>(makeLegendreBuilder(cfg).getNPoly());
}

VanillaPolyLayer makePolyLayer(const ModelConfig& cfg,
                               const std::string& pde_problem) {
    return VanillaPolyLayer(cfg,
                            computeNPoly(cfg),
                            pde_problem,
                            torch::kCPU,
                            torch::kFloat32);
}

} // namespace

// Test: PolyLayer constructor rejects a non-PolyLayer architecture
TEST_CASE("PolyLayer constructor rejects a non-PolyLayer architecture", "[polylayer]") {
    SECTION("rejects non-PolyLayer architecture") {
        ModelConfig cfg;
        cfg.model_type = "neuralnet";
        cfg.input_dim = 2;
        cfg.output_dim = 1;
        cfg.domain_bounds = {{-1.0, 1.0}, {-1.0, 1.0}};
        cfg.arch = NeuralNetArgs{};

        REQUIRE_THROWS_WITH(
            VanillaPolyLayer(cfg, /*nPoly=*/1, "poisson", torch::kCPU, torch::kFloat32),
            Catch::Matchers::ContainsSubstring("ModelConfig.arch is not PolyLayerArgs"));
    }
}

// Test: PolyLayer forward routes require precomputed basis
TEST_CASE("PolyLayer forward routes require precomputed basis", "[polylayer]") {
    const auto root = makeTempRoot("polylayer_forward");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyLayerConfig(inds_dir.string());
    auto layer = makePolyLayer(cfg, "poisson");

    torch::Tensor X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    const int64_t npoly = layer->getNRemainingBases();
    torch::Tensor P = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

    SECTION("forward(X) overload is disabled") {
        REQUIRE_THROWS_WITH(
            layer->forward(X),
            Catch::Matchers::ContainsSubstring("requires precomputed basis"));
    }

    SECTION("forward(DataInputs) works with basis") {
        DataInputs in;
        in.P.basis = &P;
        auto out = layer->forward(in);
        REQUIRE(out.sizes() == torch::IntArrayRef({4, 1}));
    }

    SECTION("forward(DataInputs) without basis throws") {
        DataInputs in;
        in.X = &X;
        REQUIRE_THROWS_WITH(
            layer->forward(in),
            Catch::Matchers::ContainsSubstring("requires precomputed basis"));
    }
}

// Test: PolyLayer PDE operators validate required basis tensors
TEST_CASE("PolyLayer PDE operators validate required basis tensors", "[polylayer]") {
    const auto root = makeTempRoot("polylayer_pde");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyLayerConfig(inds_dir.string());
    const int64_t n = 3;
    auto layer_poisson = makePolyLayer(cfg, "poisson");
    const int64_t npoly = layer_poisson->getNRemainingBases();
    auto P = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

    SECTION("poisson requires P_pde") {
        PDEInputs pde_in;
        REQUIRE_THROWS_WITH(
            pde_operators::computePolyLayerPrediction(*layer_poisson, pde_in, "poisson"),
            Catch::Matchers::ContainsSubstring("requires precomputed P_pde"));
    }

    SECTION("poisson returns expected shape when P_pde exists") {
        PDEInputs pde_in;
        pde_in.P_pde = &P;
        auto out = pde_operators::computePolyLayerPrediction(*layer_poisson, pde_in, "poisson");
        REQUIRE(out.sizes() == torch::IntArrayRef({n, 1}));
    }

    SECTION("allencahn requires both basis and P_pde") {
        auto layer_ac = makePolyLayer(cfg, "allencahn");
        PDEInputs pde_in;
        pde_in.P_pde = &P;
        REQUIRE_THROWS_WITH(
            pde_operators::computePolyLayerPrediction(*layer_ac, pde_in, "allencahn"),
            Catch::Matchers::ContainsSubstring("require precomputed basis"));

        pde_in.data.P.basis = &P;
        pde_in.P_pde = nullptr;
        REQUIRE_THROWS_WITH(
            pde_operators::computePolyLayerPrediction(*layer_ac, pde_in, "allencahn"),
            Catch::Matchers::ContainsSubstring("requires precomputed P_pde"));
    }
}

// Test: PolyLayer periodic boundary operators are validated
TEST_CASE("PolyLayer periodic boundary operators are validated", "[polylayer]") {
    const auto root = makeTempRoot("polylayer_periodic");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyLayerConfig(inds_dir.string());
    auto layer = makePolyLayer(cfg, "poisson");

    const int64_t n = 3;
    const int64_t npoly = layer->getNRemainingBases();
    auto P_a = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_b = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_ax = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_bx = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto K = torch::ones({n, 1}, torch::TensorOptions().dtype(torch::kFloat32));

    BndInputs a;
    BndInputs b;
    a.data.P.basis = &P_a;
    b.data.P.basis = &P_b;
    a.periodic_P_dx = {&P_ax};
    b.periodic_P_dx = {&P_bx};
    a.data.K = &K;
    b.data.K = &K;

    SECTION("periodic loss computes with full inputs") {
        auto residuals = boundary_operators::computePeriodicResiduals(*layer, a, b);
        auto loss = boundary_operators::computePeriodicBoundaryLoss(residuals);
        REQUIRE(loss.defined());
        REQUIRE(loss.dim() == 0);
    }

    SECTION("missing boundary basis throws") {
        a.data.P.basis = nullptr;
        REQUIRE_THROWS_WITH(
            boundary_operators::computePeriodicResiduals(*layer, a, b),
            Catch::Matchers::ContainsSubstring("require precomputed basis"));
    }

    SECTION("missing derivative basis throws") {
        a.periodic_P_dx.clear();
        REQUIRE_THROWS_WITH(
            boundary_operators::computePeriodicResiduals(*layer, a, b),
            Catch::Matchers::ContainsSubstring("require precomputed derivative basis"));
    }

    SECTION("periodic loss computes with only one-sided 1D weights") {
        auto K1d = torch::ones({n}, torch::TensorOptions().dtype(torch::kFloat32));
        a.data.K = &K1d;
        b.data.K = nullptr;
        auto residuals = boundary_operators::computePeriodicResiduals(*layer, a, b);
        auto loss = boundary_operators::computePeriodicBoundaryLoss(residuals);
        REQUIRE(loss.defined());
        REQUIRE(loss.dim() == 0);
    }
}

// Test: PolyLayer regularization branch with nonzero coeffs returns a scalar loss without bias
TEST_CASE("PolyLayer regularization branch with nonzero coeffs returns a scalar loss without bias", "[polylayer]") {
    const auto root = makeTempRoot("polylayer_regloss");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyLayerConfig(inds_dir.string());
    auto* args = std::get_if<PolyLayerArgs>(&cfg.arch);
    REQUIRE(args != nullptr);
    args->pn_l1_reg_coeff = 0.2f;
    args->pn_l2_reg_coeff = 0.1f;

    auto layer = makePolyLayer(cfg, "poisson");
    DataInputs in;
    auto reg = layer->getRegularizationLoss(in);
    REQUIRE(reg.defined());
    REQUIRE(reg.dim() == 0);
}

// Test: PolyLayer utility methods
TEST_CASE("PolyLayer utility methods", "[polylayer]") {
    const auto root = makeTempRoot("polylayer_util_methods");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyLayerConfig(inds_dir.string());
    cfg.verbose = true;
    auto layer = makePolyLayer(cfg, "poisson");

    auto reg = layer->getRegularizationLoss(DataInputs{});
    REQUIRE(reg.defined());
    REQUIRE(reg.dim() == 0);

    layer->printTrainingInfo();
}

// Test: PolyLayer PDE operators cover kdv/kuramoto/greyscott/unknown branches
TEST_CASE("PolyLayer PDE operators cover kdv/kuramoto/greyscott/unknown branches", "[polylayer]") {
    const auto root = makeTempRoot("polylayer_pde_extra");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);
    const int64_t n = 4;

    SECTION("kdv returns Nx1 with complete derivative bases") {
        auto cfg = makePolyLayerConfig(inds_dir.string());
        auto layer = makePolyLayer(cfg, "kdv");
        const int64_t npoly = layer->getNRemainingBases();

        auto P = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pt = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Px = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pxxx = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto X = torch::randn({n, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_t = &Pt;
        in.P_x = &Px;
        in.P_xxx = &Pxxx;

        auto out = pde_operators::computePolyLayerPrediction(*layer, in, "kdv");
        REQUIRE(out.sizes() == torch::IntArrayRef({n, 1}));
    }

    SECTION("kuramoto returns Nx1 with complete derivative bases") {
        auto cfg = makePolyLayerConfig(inds_dir.string());
        auto layer = makePolyLayer(cfg, "kuramoto_sivashinsky");
        const int64_t npoly = layer->getNRemainingBases();

        auto P = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pt = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Px = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pxx = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pxxxx = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto X = torch::randn({n, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_t = &Pt;
        in.P_x = &Px;
        in.P_xx = &Pxx;
        in.P_xxxx = &Pxxxx;

        auto out = pde_operators::computePolyLayerPrediction(*layer, in, "kuramoto_sivashinsky");
        REQUIRE(out.sizes() == torch::IntArrayRef({n, 1}));
    }

    SECTION("greyscott requires output_dim=2") {
        writePolyLayerTotalDegreeIndicesD3M2(inds_dir);
        auto cfg = makePolyLayerConfig(inds_dir.string(), /*input_dim=*/3, /*output_dim=*/1);
        auto layer = makePolyLayer(cfg, "greyscott");
        const int64_t npoly = layer->getNRemainingBases();

        auto P = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pt = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pxx = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto Pyy = torch::randn({n, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto X = torch::randn({n, 3}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_t = &Pt;
        in.P_xx = &Pxx;
        in.P_yy = &Pyy;

        REQUIRE_THROWS_WITH(
            pde_operators::computePolyLayerPrediction(*layer, in, "greyscott"),
            Catch::Matchers::ContainsSubstring("greyscott expects output_dim=2"));
    }

    SECTION("greyscott returns Nx2 when output_dim=2") {
        writePolyLayerTotalDegreeIndicesD3M2(inds_dir);
        auto cfg = makePolyLayerConfig(inds_dir.string(), /*input_dim=*/3, /*output_dim=*/2);
        auto layer = makePolyLayer(cfg, "greyscott");
        auto basis = makeLegendreBuilder(cfg);
        auto X = torch::randn({n, 3}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        auto P = basis.buildBasis(X);
        auto Pt = basis.buildBasisDx(X, 0);
        auto Pxx = basis.buildBasisDxx(X, 1);
        auto Pyy = basis.buildBasisDxx(X, 2);

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_t = &Pt;
        in.P_xx = &Pxx;
        in.P_yy = &Pyy;

        auto out = pde_operators::computePolyLayerPrediction(*layer, in, "greyscott");
        REQUIRE(out.sizes() == torch::IntArrayRef({n, 2}));
    }

    SECTION("unknown pde branch throws explicit message") {
        auto cfg = makePolyLayerConfig(inds_dir.string());
        auto layer = makePolyLayer(cfg, "unknown_problem");
        PDEInputs in;
        REQUIRE_THROWS_WITH(
            pde_operators::computePolyLayerPrediction(*layer, in, "unknown_problem"),
            Catch::Matchers::ContainsSubstring("Unsupported extracted PolyLayer PDE operator"));
    }
}

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <fstream>
#include <string>
#include <vector>

#include "models/NeuralNet.h"
#include "models/PolyNet.h"
#include "pdes/BoundaryOperators.h"
#include "basis/LegendreBasisBuilder.h"
#include "pdes/PDEOperators.h"

#include "TestDataFixtures.h"

namespace {

ModelConfig makePolyNetConfigCustom(const std::string& totaldegree_inds_dir, int input_dim, int output_dim) {
    ModelConfig cfg;
    cfg.model_type = "polynn";
    cfg.input_dim = input_dim;
    cfg.output_dim = output_dim;
    cfg.input_norm_type = "none";
    cfg.fourier_feat_embedd = false;
    cfg.periodic_feat_embedd = false;
    cfg.domain_bounds = std::vector<std::vector<double>>(static_cast<size_t>(input_dim), std::vector<double>{-1.0, 1.0});

    NeuralNetArgs nn_args;
    nn_args.depth = 1;
    nn_args.width = 4;
    nn_args.layers = {input_dim, 4, output_dim};
    nn_args.net_act = "tanh";
    nn_args.nn_truncate = false;
    nn_args.nn_l1_reg_coeff = 0.0f;
    nn_args.nn_l2_reg_coeff = 0.0f;

    PolyLayerArgs poly_args;
    poly_args.ell = 2;
    poly_args.basis_typ = BasisType::Legendre;
    poly_args.basis_gen_typ = BasisGenType::TotalDegree;
    poly_args.totaldegree_inds_dir = totaldegree_inds_dir;
    poly_args.pn_truncate = false;
    poly_args.pn_l1_reg_coeff = 0.0f;
    poly_args.pn_l2_reg_coeff = 0.0f;

    PolyNetArgs polynet_args;
    polynet_args.neuralnet_args = nn_args;
    polynet_args.polylayer_args = poly_args;
    polynet_args.orth_typ = "none";
    polynet_args.orth_strength = 0.0f;

    cfg.arch = polynet_args;
    cfg.layers = nn_args.layers;
    return cfg;
}

ModelConfig makePolyNetConfig(const std::string& totaldegree_inds_dir) {
    return makePolyNetConfigCustom(totaldegree_inds_dir, /*input_dim=*/2, /*output_dim=*/1);
}

LegendreBasisBuilder makeLegendreBuilder(const ModelConfig& cfg) {
    const auto* netargs = std::get_if<PolyNetArgs>(&cfg.arch);
    if (!netargs) {
        throw std::runtime_error("makeLegendreBuilder requires PolyNetArgs.");
    }
    const auto& poly_args = netargs->polylayer_args;
    return LegendreBasisBuilder(cfg.input_dim,
                                poly_args.ell,
                                poly_args.basis_gen_typ,
                                poly_args.totaldegree_inds_dir,
                                cfg.domain_bounds,
                                torch::kCPU,
                                torch::kFloat32);
}

int computeNPoly(const ModelConfig& cfg) {
    return static_cast<int>(makeLegendreBuilder(cfg).getNPoly());
}

VanillaPolyNeuralNet makePolyNet(const ModelConfig& cfg,
                                 const std::string& pde_problem) {
    return VanillaPolyNeuralNet(cfg,
                                computeNPoly(cfg),
                                pde_problem,
                                torch::kCPU,
                                torch::kFloat32);
}

std::filesystem::path writeTotalDegreeIndicesD1M2(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    const auto path = root / "totaldegree_inds_D1_M2.txt";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("writeTotalDegreeIndicesD1M2: failed to open file.");
    }
    out << "0\n";
    out << "1\n";
    out.close();
    return path;
}

std::filesystem::path writeTotalDegreeIndicesD3M2(const std::filesystem::path& root) {
    std::filesystem::create_directories(root);
    const auto path = root / "totaldegree_inds_D3_M2.txt";
    std::ofstream out(path);
    if (!out.is_open()) {
        throw std::runtime_error("writeTotalDegreeIndicesD3M2: failed to open file.");
    }
    out << "0 0 0\n";
    out << "1 0 0\n";
    out << "0 1 0\n";
    out << "0 0 1\n";
    out.close();
    return path;
}

} // namespace

// Test: PolyNet constructor rejects non-PolyNet architecture
TEST_CASE("PolyNet constructor rejects non-PolyNet architecture", "[polynet]") {
    ModelConfig cfg;
    cfg.model_type = "neuralnet";
    cfg.input_dim = 2;
    cfg.output_dim = 1;
    cfg.layers = {2, 4, 1};
    cfg.domain_bounds = {{-1.0, 1.0}, {-1.0, 1.0}};
    cfg.arch = NeuralNetArgs{};

    REQUIRE_THROWS_WITH(
        VanillaPolyNeuralNet(cfg, /*nPoly=*/1, "poisson", torch::kCPU, torch::kFloat32),
        Catch::Matchers::ContainsSubstring("ModelConfig.arch is not PolyNetArgs"));
}

// Test: PolyNet forward(DataInputs) uses the precomputed basis
TEST_CASE("PolyNet forward(DataInputs) uses the precomputed basis", "[polynet]") {
    const auto root = makeTempRoot("polynet_forward_basis");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto net = makePolyNet(cfg, "poisson");

    torch::Tensor X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    const int64_t npoly = net->polylayer->getNRemainingBases();
    torch::Tensor P = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

    DataInputs in;
    in.X = &X;
    in.P.basis = &P;

    auto out = net->forward(in);
    auto expected = net->forward(X, P);
    REQUIRE(torch::allclose(out, expected));
}

// Test: PolyNet disabled forward(X) overload throws
TEST_CASE("PolyNet disabled forward(X) overload throws", "[polynet]") {
    const auto root = makeTempRoot("polynet_forward_x_disabled");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto net = makePolyNet(cfg, "poisson");

    torch::Tensor X = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    REQUIRE_THROWS_WITH(
        net->forward(X),
        Catch::Matchers::ContainsSubstring("forward(X) overload is disabled"));
}

// Test: PolyNet orthogonality regularization requires both X and basis
TEST_CASE("PolyNet orthogonality regularization requires both X and basis", "[polynet]") {
    const auto root = makeTempRoot("polynet_orth_requirements");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto* args = std::get_if<PolyNetArgs>(&cfg.arch);
    REQUIRE(args != nullptr);
    args->orth_typ = "A";
    args->orth_strength = 1.0f;

    auto net = makePolyNet(cfg, "poisson");

    torch::Tensor X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    const int64_t npoly = net->polylayer->getNRemainingBases();
    torch::Tensor P = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

    DataInputs missing_x;
    missing_x.P.basis = &P;
    REQUIRE_THROWS_WITH(
        net->getRegularizationLoss(missing_x),
        Catch::Matchers::ContainsSubstring("Orthogonality loss requires inputs.X."));

    DataInputs missing_basis;
    missing_basis.X = &X;
    REQUIRE_THROWS_WITH(
        net->getRegularizationLoss(missing_basis),
        Catch::Matchers::ContainsSubstring("Orthogonality loss requires precomputed basis."));
}

// Test: PolyNet forward(DataInputs) enforces basis for polynomial branch
TEST_CASE("PolyNet forward(DataInputs) enforces basis for polynomial branch", "[polynet]") {
    const auto root = makeTempRoot("polynet_forward_datainputs");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto net = makePolyNet(cfg, "poisson");

    torch::Tensor X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    DataInputs missing_basis;
    missing_basis.X = &X;

    REQUIRE_THROWS_WITH(
        net->forward(missing_basis),
        Catch::Matchers::ContainsSubstring("requires precomputed basis"));
}

// Test: PolyNet supports all orthogonality modes B-H with valid inputs
TEST_CASE("PolyNet supports all orthogonality modes B-H with valid inputs", "[polynet]") {
    const auto root = makeTempRoot("polynet_orth_modes");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    const std::vector<std::string> modes = {"B", "C", "D", "E", "F", "G", "H"};
    for (const auto& mode : modes) {
        auto cfg = makePolyNetConfig(inds_dir.string());
        auto* args = std::get_if<PolyNetArgs>(&cfg.arch);
        REQUIRE(args != nullptr);
        args->orth_typ = mode;
        args->orth_strength = 0.5f;

        auto net = makePolyNet(cfg, "poisson");
        const int64_t batch = 4;
        torch::Tensor X = torch::randn({batch, 2}, torch::TensorOptions().dtype(torch::kFloat32));
        const int64_t npoly = net->polylayer->getNRemainingBases();
        torch::Tensor P = torch::randn({batch, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

        DataInputs in;
        in.X = &X;
        in.P.basis = &P;

        auto reg = net->getRegularizationLoss(in);
        REQUIRE(reg.defined());
        REQUIRE(reg.dim() == 0);
        REQUIRE(torch::isfinite(reg).item<bool>());
    }
}

// Test: PolyNet supports orthogonality mode A with valid inputs
TEST_CASE("PolyNet supports orthogonality mode A with valid inputs", "[polynet]") {
    const auto root = makeTempRoot("polynet_orth_mode_a");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto* args = std::get_if<PolyNetArgs>(&cfg.arch);
    REQUIRE(args != nullptr);
    args->orth_typ = "A";
    args->orth_strength = 0.5f;

    auto net = makePolyNet(cfg, "poisson");
    torch::Tensor X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    const int64_t npoly = net->polylayer->getNRemainingBases();
    torch::Tensor P = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

    DataInputs in;
    in.X = &X;
    in.P.basis = &P;
    auto reg = net->getRegularizationLoss(in);
    REQUIRE(reg.defined());
    REQUIRE(torch::isfinite(reg).item<bool>());
}

// Test: PolyNet periodic boundary checks for missing inputs
TEST_CASE("PolyNet periodic boundary checks for missing inputs", "[polynet]") {
    const auto root = makeTempRoot("polynet_periodic_checks");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto net = makePolyNet(cfg, "poisson");
    const int64_t npoly = net->polylayer->getNRemainingBases();
    {
        torch::NoGradGuard no_grad;
        for (auto& p : net->neuralnet->parameters()) {
            p.fill_(0.1f);
        }
    }

    auto Xa = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto Xb = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto P_a = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_b = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_ax = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_bx = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

    BndInputs a;
    BndInputs b;
    a.data.X = &Xa;
    b.data.X = &Xb;
    a.data.P.basis = &P_a;
    b.data.P.basis = &P_b;
    a.periodic_P_dx = {&P_ax};
    b.periodic_P_dx = {&P_bx};

    SECTION("requires X in both boundary inputs") {
        a.data.X = nullptr;
        REQUIRE_THROWS_WITH(
            boundary_operators::computePeriodicResiduals(*net, a, b),
            Catch::Matchers::ContainsSubstring("BndInputs A requires X"));
    }

    SECTION("requires precomputed basis for boundary inputs") {
        a.data.P.basis = nullptr;
        REQUIRE_THROWS_WITH(
            boundary_operators::computePeriodicResiduals(*net, a, b),
            Catch::Matchers::ContainsSubstring("require precomputed basis"));
    }

    SECTION("requires precomputed derivative basis for boundary inputs") {
        a.periodic_P_dx.clear();
        REQUIRE_THROWS_WITH(
            boundary_operators::computePeriodicResiduals(*net, a, b),
            Catch::Matchers::ContainsSubstring("require precomputed derivative basis"));
    }

    SECTION("requires matching X dimensions") {
        auto Xb_bad = torch::randn({3, 1}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        b.data.X = &Xb_bad;
        REQUIRE_THROWS_WITH(
            boundary_operators::computePeriodicResiduals(*net, a, b),
            Catch::Matchers::ContainsSubstring("matching X dimensions"));
    }
}

// Test: PolyNet periodic boundary weighted path computes successfully
TEST_CASE("PolyNet periodic boundary weighted path computes successfully", "[polynet]") {
    const auto root = makeTempRoot("polynet_periodic_weighted");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto net = makePolyNet(cfg, "poisson");
    const int64_t npoly = net->polylayer->getNRemainingBases();

    auto Xa = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto Xb = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto P_a = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_b = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_ax = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_bx = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto K_a = torch::ones({3}, torch::TensorOptions().dtype(torch::kFloat32)); // 1D to hit unsqueeze path

    BndInputs a;
    BndInputs b;
    a.data.X = &Xa;
    b.data.X = &Xb;
    a.data.P.basis = &P_a;
    b.data.P.basis = &P_b;
    a.periodic_P_dx = {&P_ax};
    b.periodic_P_dx = {&P_bx};
    a.data.K = &K_a;

    auto residuals = boundary_operators::computePeriodicResiduals(*net, a, b);
    auto loss = boundary_operators::computePeriodicBoundaryLoss(residuals);
    REQUIRE(loss.defined());
    REQUIRE(std::isfinite(loss.item<float>()));
}

// Test: PolyNet PDE operators validate problem-specific preconditions
TEST_CASE("PolyNet PDE operators validate problem-specific preconditions", "[polynet]") {
    const auto root = makeTempRoot("polynet_pde_operator_checks");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    SECTION("poisson requires P_pde") {
        auto cfg = makePolyNetConfig(inds_dir.string());
        auto net = makePolyNet(cfg, "poisson");
        torch::Tensor X = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));

        PDEInputs pde_in;
        pde_in.data.X = &X;
        REQUIRE_THROWS_WITH(
            pde_operators::computePolyNetPrediction(*net, pde_in, "poisson"),
            Catch::Matchers::ContainsSubstring("requires precomputed P_pde"));
    }

    SECTION("kdv uses runtime input coordinates for dimensional validation") {
        auto cfg = makePolyNetConfig(inds_dir.string());
        cfg.input_dim = 1; // force mismatch
        writeTotalDegreeIndicesD1M2(inds_dir);
        auto net = makePolyNet(cfg, "kdv");
        const int64_t npoly = net->polylayer->getNRemainingBases();

        torch::Tensor X = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        torch::Tensor P = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        torch::Tensor Pt = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        torch::Tensor Px = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        torch::Tensor Pxxx = torch::randn({3, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

        PDEInputs pde_in;
        pde_in.data.X = &X;
        pde_in.data.P.basis = &P;
        pde_in.P_t = &Pt;
        pde_in.P_x = &Px;
        pde_in.P_xxx = &Pxxx;

        auto out = pde_operators::computePolyNetPrediction(*net, pde_in, "kdv");
        REQUIRE(out.defined());
        REQUIRE(out.sizes() == torch::IntArrayRef({3, 1}));
    }

    SECTION("unknown problem throws explicit operator error") {
        auto cfg = makePolyNetConfig(inds_dir.string());
        auto net = makePolyNet(cfg, "unknown_problem");
        torch::Tensor X = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));

        PDEInputs pde_in;
        pde_in.data.X = &X;
        REQUIRE_THROWS_WITH(
            pde_operators::computePolyNetPrediction(*net, pde_in, "unknown_problem"),
            Catch::Matchers::ContainsSubstring("Unsupported extracted PolyNet PDE operator"));
    }
}

// Test: PolyNet PDE operators return valid output for poisson and allencahn
TEST_CASE("PolyNet PDE operators return valid output for poisson and allencahn", "[polynet]") {
    const auto root = makeTempRoot("polynet_pde_operator_success");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    SECTION("poisson operator with P_pde") {
        auto cfg = makePolyNetConfig(inds_dir.string());
        auto net = makePolyNet(cfg, "poisson");
        const int64_t npoly = net->polylayer->getNRemainingBases();

        auto X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        auto P_pde = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

        PDEInputs in;
        in.data.X = &X;
        in.P_pde = &P_pde;
        auto out = pde_operators::computePolyNetPrediction(*net, in, "poisson");
        REQUIRE(out.defined());
        REQUIRE(out.sizes() == torch::IntArrayRef({4, 1}));
        REQUIRE(torch::isfinite(out).all().item<bool>());
    }

    SECTION("allencahn operator with basis and P_pde") {
        auto cfg = makePolyNetConfig(inds_dir.string());
        auto net = makePolyNet(cfg, "allencahn");
        const int64_t npoly = net->polylayer->getNRemainingBases();

        auto X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        auto P = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
        auto P_pde = torch::randn({4, npoly}, torch::TensorOptions().dtype(torch::kFloat32));

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_pde = &P_pde;
        auto out = pde_operators::computePolyNetPrediction(*net, in, "allencahn");
        REQUIRE(out.defined());
        REQUIRE(out.sizes() == torch::IntArrayRef({4, 1}));
        REQUIRE(torch::isfinite(out).all().item<bool>());
    }
}

// The Allen-Cahn residual is Δu + u(u^2 - 1) on the total u = u_poly + u_nn. The nonlinear
// reaction term must be applied once to the total, not also to the NN branch on its own.
// Test: PolyNet Allen-Cahn residual applies the reaction term once to the total output
TEST_CASE("PolyNet Allen-Cahn residual applies the reaction term once to the total output", "[polynet]") {
    const auto root = makeTempRoot("polynet_allencahn_residual");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    std::get<PolyNetArgs>(cfg.arch).neuralnet_args.nn_init = "torch_default";  // non-trivial u_nn
    torch::manual_seed(7);
    auto net = makePolyNet(cfg, "allencahn");
    const int64_t npoly = net->polylayer->getNRemainingBases();

    auto X = torch::randn({6, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto P = torch::randn({6, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    auto P_pde = torch::randn({6, npoly}, torch::TensorOptions().dtype(torch::kFloat32));
    PDEInputs in;
    in.data.X = &X;
    in.data.P.basis = &P;
    in.P_pde = &P_pde;

    // The NN branch must contribute a non-negligible reaction term, or the check is vacuous.
    auto u_nn = net->neuralnet->forward(X);
    REQUIRE((u_nn * (u_nn * u_nn - 1.0)).abs().max().item<float>() > 1e-2f);

    SECTION("zero polynomial weights reduce to the plain NN Allen-Cahn residual") {
        {
            torch::NoGradGuard no_grad;
            net->getRawPolyWeightParameter().zero_();
        }
        auto out = pde_operators::computePolyNetPrediction(*net, in, "allencahn");
        PDEInputs nn_in;
        nn_in.data.X = &X;
        auto expected = pde_operators::computeGenericModelPrediction(*net->neuralnet, nn_in, "allencahn");
        REQUIRE(torch::allclose(out, expected, 1e-5, 1e-5));
    }

    SECTION("general weights give Δu_poly + Δu_nn + u(u^2 - 1)") {
        auto out = pde_operators::computePolyNetPrediction(*net, in, "allencahn");
        PDEInputs nn_in;
        nn_in.data.X = &X;
        auto lap_nn = pde_operators::computeGenericModelPrediction(*net->neuralnet, nn_in, "poisson");
        auto lap_poly = net->polylayer->forwardBasis(P_pde);
        auto u = net->forward(in.data);
        auto expected = lap_poly + lap_nn + u * (u * u - 1.0);
        REQUIRE(torch::allclose(out, expected, 1e-5, 1e-5));
    }
}

// Test: PolyNet PDE operators support kdv, kuramoto_sivashinsky, and greyscott branches
TEST_CASE("PolyNet PDE operators support kdv, kuramoto_sivashinsky, and greyscott branches", "[polynet]") {
    SECTION("kdv operator") {
        const auto root = makeTempRoot("polynet_pde_operator_kdv");
        const auto inds_dir = root / "inds";
        writeTotalDegreeIndicesD2M2(inds_dir);

        auto cfg = makePolyNetConfigCustom(inds_dir.string(), /*input_dim=*/2, /*output_dim=*/2);
        auto net = makePolyNet(cfg, "kdv");
        auto basis = makeLegendreBuilder(cfg);
        {
            torch::NoGradGuard no_grad;
            for (auto& p : net->neuralnet->parameters()) {
                p.fill_(0.1f);
            }
        }

        auto X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        auto P = basis.buildBasis(X);
        auto Pt = basis.buildBasisDx(X, 0);
        auto Px = basis.buildBasisDx(X, 1);
        auto Pxxx = basis.buildBasisDxxx(X, 1);

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_t = &Pt;
        in.P_x = &Px;
        in.P_xxx = &Pxxx;

        auto out = pde_operators::computePolyNetPrediction(*net, in, "kdv");
        REQUIRE(out.defined());
        REQUIRE(out.sizes() == torch::IntArrayRef({4, 2}));
        REQUIRE(torch::isfinite(out).all().item<bool>());
    }

    SECTION("kuramoto_sivashinsky operator") {
        const auto root = makeTempRoot("polynet_pde_operator_kuramoto");
        const auto inds_dir = root / "inds";
        writeTotalDegreeIndicesD2M2(inds_dir);

        auto cfg = makePolyNetConfigCustom(inds_dir.string(), /*input_dim=*/2, /*output_dim=*/1);
        auto net = makePolyNet(cfg, "kuramoto_sivashinsky");
        auto basis = makeLegendreBuilder(cfg);
        {
            torch::NoGradGuard no_grad;
            for (auto& p : net->neuralnet->parameters()) {
                p.fill_(0.1f);
            }
        }

        auto X = torch::randn({4, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
        auto P = basis.buildBasis(X);
        auto Pt = basis.buildBasisDx(X, 0);
        auto Px = basis.buildBasisDx(X, 1);
        auto Pxx = basis.buildBasisDxx(X, 1);
        auto Pxxxx = basis.buildBasisDxxxx(X, 1);

        PDEInputs in;
        in.data.X = &X;
        in.data.P.basis = &P;
        in.P_t = &Pt;
        in.P_x = &Px;
        in.P_xx = &Pxx;
        in.P_xxxx = &Pxxxx;

        auto out = pde_operators::computePolyNetPrediction(*net, in, "kuramoto_sivashinsky");
        REQUIRE(out.defined());
        REQUIRE(out.sizes() == torch::IntArrayRef({4, 1}));
        REQUIRE(torch::isfinite(out).all().item<bool>());
    }

    SECTION("greyscott operator") {
        const auto root = makeTempRoot("polynet_pde_operator_greyscott");
        const auto inds_dir = root / "inds";
        writeTotalDegreeIndicesD3M2(inds_dir);

        auto cfg = makePolyNetConfigCustom(inds_dir.string(), /*input_dim=*/3, /*output_dim=*/2);
        auto net = makePolyNet(cfg, "greyscott");
        auto basis = makeLegendreBuilder(cfg);
        {
            torch::NoGradGuard no_grad;
            for (auto& p : net->neuralnet->parameters()) {
                p.fill_(0.1f);
            }
        }

        auto X = torch::randn({4, 3}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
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

        auto out = pde_operators::computePolyNetPrediction(*net, in, "greyscott");
        REQUIRE(out.defined());
        REQUIRE(out.sizes() == torch::IntArrayRef({4, 2}));
    }
}

// Test: PolyNet utilities cover training info and truncation helpers
TEST_CASE("PolyNet utilities cover training info and truncation helpers", "[polynet]") {
    const auto root = makeTempRoot("polynet_utils");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    auto* args = std::get_if<PolyNetArgs>(&cfg.arch);
    REQUIRE(args != nullptr);
    args->neuralnet_args.nn_truncate = true;
    args->polylayer_args.pn_truncate = true;
    cfg.verbose = true;

    auto net = makePolyNet(cfg, "poisson");
    REQUIRE(net->getPolyBasisCoeffs().defined());
    REQUIRE(net->getNNetBasisCoeffs().defined());
    REQUIRE(net->getNNetBias().defined());
    REQUIRE_FALSE(net->getPolyNetGrad().defined());
    REQUIRE_FALSE(net->getNeuralNetGrad().defined());
    REQUIRE_NOTHROW(net->getNNBiasGrad());
    REQUIRE(net->getPolyBasisSelection().defined());
    REQUIRE_NOTHROW(net->getPolyBiasSelection());
    REQUIRE(net->getNNBasisSelection().defined());
    REQUIRE(net->getNNBiasSelection().defined());

    torch::Tensor X = torch::randn({3, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    REQUIRE(net->getNNetBasis(X).defined());
    REQUIRE_NOTHROW(net->printTrainingInfo());
    REQUIRE_NOTHROW(net->truncateCoeffs());
}

// Input normalization must reach the NN branch: PDE and boundary operators call
// neuralnet->forward directly, so the statistics set on the PolyNet wrapper have to be
// applied inside the NN branch.
// Test: PolyNet passes input normalization statistics to the NN branch
TEST_CASE("PolyNet passes input normalization statistics to the NN branch", "[polynet]") {
    const auto root = makeTempRoot("polynet_input_norm");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    auto cfg = makePolyNetConfig(inds_dir.string());
    cfg.input_norm_type = "standardize";
    auto net = makePolyNet(cfg, "poisson");
    REQUIRE(net->neuralnet->getInputNormType() == "standardize");

    const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    auto X = torch::tensor({{0.2f, -0.4f}, {0.9f, 0.1f}, {-0.6f, 0.7f}}, opts);
    auto mu = torch::tensor({0.3f, -0.1f}, opts);
    auto sigma = torch::tensor({2.0f, 0.5f}, opts);

    // Reference: the NN branch with identity statistics, evaluated on normalized inputs.
    net->setInputNormMean(torch::zeros({2}, opts));
    net->setInputNormStd(torch::ones({2}, opts));
    const auto expected = net->neuralnet->forward((X - mu) / sigma).detach();

    net->setInputNormMean(mu);
    net->setInputNormStd(sigma);
    REQUIRE(torch::allclose(net->neuralnet->getInputNormMean(), mu));
    REQUIRE(torch::allclose(net->neuralnet->getInputNormStd(), sigma));
    REQUIRE(torch::allclose(net->neuralnet->forward(X), expected, /*rtol=*/1e-5, /*atol=*/1e-6));
}

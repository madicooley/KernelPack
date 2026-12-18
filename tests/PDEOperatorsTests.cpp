#include <catch2/catch_test_macros.hpp>

#include <catch2/catch_approx.hpp>

#include <filesystem>

#include "models/NeuralNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "basis/LegendreBasisBuilder.h"
#include "pdes/PDEOperators.h"

#include "TestSupport.h"
#include "TestDataFixtures.h"

namespace {

template <typename ModuleHolder>
void zeroParameters(ModuleHolder& module) {
    torch::NoGradGuard no_grad;
    for (auto& param : module->parameters()) {
        param.zero_();
    }
}

Args makeParsedArgs(const std::filesystem::path& datadir,
                    const std::string& model,
                    const std::string& expid,
                    const std::vector<std::string>& extra = {}) {
    auto argv = makeBaseArgv(datadir.string() + "/", model, expid);
    argv.insert(argv.end(), extra.begin(), extra.end());
    return parseArgs(argv);
}

void setPolyLayerWeight(VanillaPolyLayer& net, const torch::Tensor& weight) {
    torch::NoGradGuard no_grad;
    net->getRawWeightParameter().copy_(weight);
}

void setPolyNetPolyWeight(VanillaPolyNeuralNet& net, const torch::Tensor& weight) {
    torch::NoGradGuard no_grad;
    net->getRawPolyWeightParameter().copy_(weight);
}

} // namespace

// Test: generic PDE operator path returns zero Poisson residual for a zero network
TEST_CASE("PDEOperators generic poisson prediction is zero for zero network", "[pdeoperators]") {
    const auto root = makeTempRoot("pdeops_generic_poisson");
    auto args = makeParsedArgs(root, "neuralnet", "pdeops_generic_poisson");
    auto net = VanillaNeuralNet(args.model_args, "poisson", torch::kCPU, torch::kFloat32);
    zeroParameters(net);

    auto X = torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    DataInputs data;
    data.X = &X;
    PDEInputs pde;
    pde.data = data;

    auto pred = pde_operators::computePDEPrediction(*net, pde, "poisson");
    REQUIRE(torch::allclose(pred, torch::zeros_like(pred)));
}

// Test: PolyLayer Poisson operator applies the precomputed derivative basis directly
TEST_CASE("PDEOperators polylayer poisson prediction uses derivative basis", "[pdeoperators]") {
    const auto root = makeTempRoot("pdeops_polylayer_poisson");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);
    auto args = makeParsedArgs(root, "polylayer", "pdeops_polylayer_poisson",
                               {"--totaldegree_inds_dir=" + inds_dir.string()});

    auto net = VanillaPolyLayer(args.model_args, /*nPoly=*/2, "poisson", torch::kCPU, torch::kFloat32);
    const auto weight = torch::tensor({{0.3f, -0.2f}}, torch::TensorOptions().dtype(torch::kFloat32));
    setPolyLayerWeight(net, weight);

    auto X = torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto P_pde = torch::tensor({{1.0f, 2.0f}, {3.0f, 4.0f}}, torch::TensorOptions().dtype(torch::kFloat32));
    DataInputs data;
    data.X = &X;
    PDEInputs pde;
    pde.data = data;
    pde.P_pde = &P_pde;

    auto pred = pde_operators::computePDEPrediction(*net, pde, "poisson");
    auto expected = torch::matmul(P_pde, weight.t());
    REQUIRE(torch::allclose(pred, expected));
}

// Test: PolyNet Poisson operator reduces to the polynomial branch when NN parameters are zero
TEST_CASE("PDEOperators polynet poisson prediction reduces to poly branch for zero NN", "[pdeoperators]") {
    const auto root = makeTempRoot("pdeops_polynet_poisson");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);
    auto args = makeParsedArgs(root, "polynn", "pdeops_polynet_poisson",
                               {"--totaldegree_inds_dir=" + inds_dir.string()});

    auto net = VanillaPolyNeuralNet(args.model_args, /*nPoly=*/2, "poisson", torch::kCPU, torch::kFloat32);
    zeroParameters(net);
    const auto poly_weight = torch::tensor({{0.25f, -0.15f}}, torch::TensorOptions().dtype(torch::kFloat32));
    setPolyNetPolyWeight(net, poly_weight);

    auto X = torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto P_pde = torch::tensor({{2.0f, -1.0f}, {0.5f, 1.5f}}, torch::TensorOptions().dtype(torch::kFloat32));
    DataInputs data;
    data.X = &X;
    PDEInputs pde;
    pde.data = data;
    pde.P_pde = &P_pde;

    auto pred = pde_operators::computePDEPrediction(*net, pde, "poisson");
    auto expected = torch::matmul(P_pde, poly_weight.t());
    REQUIRE(torch::allclose(pred, expected));
}

// The KdV and Gray-Scott coefficients live in one place. Pin their values and the
// residual formulas, so an edit there can't silently change the PDEs.
// Test: PDE coefficients and residual formulas match the published equations
TEST_CASE("PDE coefficients and residual formulas match the published equations", "[pdeoperators]") {
    REQUIRE(pde_utils::KdVCoefficients::v == 1.0);
    REQUIRE(pde_utils::KdVCoefficients::mu == 0.022);
    using KS = pde_utils::KuramotoCoefficients;
    REQUIRE((KS::alpha == 6.25 && KS::beta == 0.390625 && KS::gamma == 0.00152587890625));
    using GS = pde_utils::GrayScottCoefficients;
    REQUIRE((GS::eps1 == 0.2 && GS::eps2 == 0.1 && GS::b1 == 40.0 && GS::b2 == 100.0 &&
             GS::c1 == 1000.0 && GS::c2 == 1000.0));

    auto r = [](double lo, double hi) { return torch::rand({5, 1}, torch::kDouble) * (hi - lo) + lo; };
    const auto u = r(-1, 1), v = r(-1, 1), u_t = r(-1, 1), v_t = r(-1, 1), u_x = r(-1, 1), u_xxx = r(-1, 1);
    const auto lap_u = r(-1, 1), lap_v = r(-1, 1);

    REQUIRE(torch::allclose(pde_utils::kdvResidual(u, u_t, u_x, u_xxx),
                            u_t + u * u_x + 0.022 * 0.022 * u_xxx));
    const auto u_xx = r(-1, 1), u_xxxx = r(-1, 1);
    REQUIRE(torch::allclose(pde_utils::kuramotoResidual(u, u_t, u_x, u_xx, u_xxxx),
                            u_t + 6.25 * u * u_x + 0.390625 * u_xx + 0.00152587890625 * u_xxxx));
    const auto gs = pde_utils::grayScottResidual(u, v, u_t, v_t, lap_u, lap_v);
    REQUIRE(torch::allclose(gs.index({torch::indexing::Slice(), 0}).unsqueeze(1),
                            u_t - 0.2 * lap_u - 40.0 * (1.0 - u) + 1000.0 * u * v * v));
    REQUIRE(torch::allclose(gs.index({torch::indexing::Slice(), 1}).unsqueeze(1),
                            v_t - 0.1 * lap_v + 100.0 * v - 1000.0 * u * v * v));
}


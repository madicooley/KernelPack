#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <algorithm>
#include <string>

#include "models/NeuralNet.h"
#include "config/ArgParser.h"
#include "training/LossAssembly.h"
#include "data/LoadedDomain.h"

#include "TestDataFixtures.h"
#include "TestSupport.h"

namespace {

struct LossAssemblyFixture {
    Args args;
    LoadedPDEDomain domain;
    VanillaNeuralNet net;

    explicit LossAssemblyFixture(const std::string& name,
                                 const std::vector<std::string>& extra_argv = {})
        : args([&] {
            const auto root = makeTempRoot(name);
            const auto datadir = root / "data";
            const bool is_regression = std::find(extra_argv.begin(), extra_argv.end(), "--test_func=test4") != extra_argv.end();
            const bool is_kdv = std::find(extra_argv.begin(), extra_argv.end(), "--pde_problem=kdv") != extra_argv.end();
            const bool is_kuramoto = std::find(extra_argv.begin(), extra_argv.end(),
                                               "--pde_problem=kuramoto_sivashinsky") != extra_argv.end();
            if (is_regression) {
                writeRegressionFixtureDir(datadir / "data");
            } else if (is_kdv) {
                writeKdvFixtureDir(datadir / "data");
            } else if (is_kuramoto) {
                writeKuramotoFixtureDir(datadir / "data");
            } else {
                writeForwardPDEFixtureDir(datadir / "data");
            }
            const std::string datadir_str = datadir.string() + "/";
            auto argv = makeBaseArgv(datadir_str, "neuralnet", name);
            argv.insert(argv.end(), extra_argv.begin(), extra_argv.end());
            return parseArgs(argv);
        }()),
          domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                 args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                 args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                 args.domain_args.initial_cond, args.domain_args.domain_bounds,
                 args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32),
          net(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32) {
        const auto root = makeTempRoot(name);
        const auto datadir = root / "data";
        const std::string datadir_str = datadir.string() + "/";
        domain.loadDomainsFromFile(datadir_str);
    }
};

} // namespace

// Test: LossAssembly loads only regression inputs when solving_pde is false
TEST_CASE("LossAssembly loads regression inputs only for regression", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_regression", {"--problem=regression", "--pde_problem=none", "--bnd_typ=none", "--test_func=test4"});
    TrainingStepContext ctx;
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = false;
    cfg.bnd_typ = "none";

    loss_assembly::loadTrainingStepInputs(fx.domain, cfg, ctx);

    REQUIRE(ctx.train.u != nullptr);
    REQUIRE(ctx.pde.data.X == nullptr);
    REQUIRE(ctx.bnd.data.X == nullptr);
}

// Test: LossAssembly assembles regression loss terms and total loss
TEST_CASE("LossAssembly assembles regression losses", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_regression_terms", {"--problem=regression", "--pde_problem=none", "--bnd_typ=none", "--test_func=test4"});
    TrainingStepContext ctx;
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = false;
    cfg.bnd_typ = "none";

    loss_assembly::loadTrainingStepInputs(fx.domain, cfg, ctx);
    const auto reg = loss_assembly::computeRegularizationLoss(*fx.net, fx.domain, cfg);
    loss_assembly::assembleRegressionLosses(*fx.net, ctx, reg);

    REQUIRE(ctx.has_loss("data_loss"));
    REQUIRE(ctx.has_loss("reg"));
    REQUIRE(ctx.has_loss("total_loss"));
    REQUIRE(torch::allclose(ctx.losses.at("total_loss"), ctx.losses.at("data_loss") + ctx.losses.at("reg")));
}

// Test: LossAssembly assembles PDE, boundary, and total losses for dirichlet PDEs
TEST_CASE("LossAssembly assembles PDE losses for dirichlet problems", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_pde_terms");
    TrainingStepContext ctx;
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = true;
    cfg.homogeneous_pde = false;
    cfg.initial_cond = false;
    cfg.causal_training = false;
    cfg.pde_problem = "poisson";
    cfg.bnd_typ = "dirichlet";
    cfg.lambda_res = 1.0f;
    cfg.lambda_bnd = 100.0f;

    loss_assembly::loadTrainingStepInputs(fx.domain, cfg, ctx);
    const auto reg = loss_assembly::computeRegularizationLoss(*fx.net, fx.domain, cfg);
    torch::Tensor cached_causal_weights;
    loss_assembly::assemblePDELosses(*fx.net, ctx, fx.args.training_args, cfg, &cached_causal_weights, reg);

    REQUIRE(ctx.has_loss("pde_loss"));
    REQUIRE(ctx.has_loss("bnd_loss"));
    REQUIRE(ctx.has_loss("reg"));
    REQUIRE(ctx.has_loss("total_loss"));
    // total = lambda_res * pde + lambda_bnd * bnd + reg, with the weighted terms stored in losses.
    REQUIRE(ctx.losses.at("pde_loss").item<double>() ==
            Catch::Approx(1.0 * ctx.unweighted_pde_losses.at("pde_loss").item<double>()));
    REQUIRE(ctx.losses.at("bnd_loss").item<double>() ==
            Catch::Approx(100.0 * ctx.unweighted_pde_losses.at("bnd_loss").item<double>()));
    REQUIRE(ctx.losses.at("total_loss").item<double>() ==
            Catch::Approx((ctx.losses.at("pde_loss") + ctx.losses.at("bnd_loss") + ctx.losses.at("reg")).item<double>()));
}

TEST_CASE("LossAssembly counts PDE parameter regularization once per step", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_pde_regularization_once", {"--nn_l1_reg_coeff=0.25"});
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = true;
    cfg.bnd_typ = "dirichlet";

    const auto actual = loss_assembly::computeRegularizationLoss(*fx.net, fx.domain, cfg);
    const auto pde = fx.domain.getPDEData();
    const auto expected = fx.net->getRegularizationLoss(pde.data);

    REQUIRE(expected.item<float>() > 0.0f);
    REQUIRE(torch::allclose(actual, expected));
}

// Test: LossAssembly applies causal weighting when requested for PDE losses
TEST_CASE("LossAssembly assembles causal PDE losses", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_causal_terms", {"--Nt_steps=1"});
    TrainingStepContext ctx;
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = true;
    cfg.homogeneous_pde = false;
    cfg.initial_cond = false;
    cfg.causal_training = true;
    cfg.pde_problem = "poisson";
    cfg.bnd_typ = "dirichlet";
    cfg.lambda_res = 1.0f;
    cfg.lambda_bnd = 100.0f;

    loss_assembly::loadTrainingStepInputs(fx.domain, cfg, ctx);
    const auto reg = loss_assembly::computeRegularizationLoss(*fx.net, fx.domain, cfg);
    torch::Tensor cached_causal_weights;
    loss_assembly::assemblePDELosses(*fx.net, ctx, fx.args.training_args, cfg, &cached_causal_weights, reg);

    REQUIRE(ctx.has_loss("pde_loss"));
    REQUIRE(cached_causal_weights.defined());
    REQUIRE(cached_causal_weights.sizes().size() == 1);
    REQUIRE(cached_causal_weights.size(0) == fx.args.training_args.Nt_steps);
}

// Test: LossAssembly loads periodic boundary and IC inputs for periodic PDE setups
TEST_CASE("LossAssembly loads periodic and IC inputs for periodic problems", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_periodic_inputs",
                           {"--pde_problem=kdv", "--bnd_typ=periodic", "--test_func=test7", "--initial_cond=true",
                            "--Ncol_pts=2", "--Nbnd_pts=2", "--Nic_pts=2"});
    TrainingStepContext ctx;
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = true;
    cfg.initial_cond = true;
    cfg.pde_problem = "kdv";
    cfg.bnd_typ = "periodic";

    loss_assembly::loadTrainingStepInputs(fx.domain, cfg, ctx);

    REQUIRE(ctx.pde.data.X != nullptr);
    REQUIRE(ctx.bnd_a.data.X != nullptr);
    REQUIRE(ctx.bnd_b.data.X != nullptr);
    REQUIRE(ctx.ic.data.X != nullptr);
}

// Test: LossAssembly assembles PDE, periodic boundary, and IC losses for periodic PDEs
TEST_CASE("LossAssembly assembles PDE losses for periodic IC problems", "[lossassembly]") {
    LossAssemblyFixture fx("lossassembly_periodic_terms",
                           {"--pde_problem=kdv", "--bnd_typ=periodic", "--test_func=test7", "--initial_cond=true",
                            "--Ncol_pts=2", "--Nbnd_pts=2", "--Nic_pts=2"});
    TrainingStepContext ctx;
    TrainingStepAssemblyConfig cfg;
    cfg.solving_pde = true;
    cfg.homogeneous_pde = false;
    cfg.initial_cond = true;
    cfg.causal_training = false;
    cfg.pde_problem = "kdv";
    cfg.bnd_typ = "periodic";
    cfg.lambda_res = 1.0f;
    cfg.lambda_bnd = 100.0f;
    cfg.lambda_ic = 100.0f;

    loss_assembly::loadTrainingStepInputs(fx.domain, cfg, ctx);
    const auto reg = loss_assembly::computeRegularizationLoss(*fx.net, fx.domain, cfg);
    torch::Tensor cached_causal_weights;
    loss_assembly::assemblePDELosses(*fx.net, ctx, fx.args.training_args, cfg, &cached_causal_weights, reg);

    REQUIRE(ctx.has_loss("pde_loss"));
    REQUIRE(ctx.has_loss("bnd_loss"));
    REQUIRE(ctx.has_loss("ic_loss"));
    REQUIRE(ctx.has_loss("reg"));
    REQUIRE(ctx.has_loss("total_loss"));
    // The boundary loss includes the periodic derivative mismatch, not only the values.
    const auto periodic = boundary_operators::computePeriodicResiduals(*fx.net, ctx.bnd_a, ctx.bnd_b);
    REQUIRE_FALSE(periodic.derivative_residuals.empty());
    REQUIRE(ctx.unweighted_pde_losses.at("bnd_loss").item<double>() ==
            Catch::Approx(boundary_operators::computePeriodicBoundaryLoss(periodic).item<double>()));

    const auto& raw = ctx.unweighted_pde_losses;
    REQUIRE(torch::allclose(ctx.losses.at("bnd_loss"), 100 * raw.at("bnd_loss")));
    REQUIRE(torch::allclose(ctx.losses.at("ic_loss"), 100 * raw.at("ic_loss")));
    loss_assembly::applyPDELossWeights(raw, ctx.losses, 2, 3, 4);
    REQUIRE(torch::allclose(ctx.losses.at("total_loss"),
                           reg + 2 * raw.at("pde_loss") + 3 * raw.at("bnd_loss") + 4 * raw.at("ic_loss")));
}

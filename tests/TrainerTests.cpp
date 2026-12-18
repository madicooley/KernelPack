#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <string>

#include "models/NeuralNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "utils/utils.h"
#include "data/LoadedDomain.h"
#include "basis/PolyBasisUtils.h"
#include "training/Trainer.h"
#include "TestSupport.h"
#include "TestDataFixtures.h"
#include "TrainerTestProbe.h"

namespace {

template <typename ModuleHolder>
using ContainedT = typename ModuleHolder::ContainedType;

struct MiniAdamArgs {
    int epochs = 1;
};

struct MiniTrainingConfig {
    MiniAdamArgs adam_args;
};

struct FakeOptimizer {
    std::vector<bool> zero_grad_calls;
    void zero_grad(bool set_to_none = false) { zero_grad_calls.push_back(set_to_none); }
    void step() {}
};

struct TrainerFixture {
    Args args;
    LoadedPDEDomain domain;
    VanillaNeuralNet net;

    explicit TrainerFixture(const std::string& name,
                            std::vector<std::string> extra_argv = {})
        : args([&] {
            const auto root = makeTempRoot(name);
            const auto datadir = root / "data";
            writeForwardPDEFixtureDir(datadir / "data");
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

void writeForwardPDEPeriodicFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 1) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-poisson_tstfunc-test5_bndtyp-periodic_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMin.pt"), ncol, 2, std::vector<double>(2 * ncol, -1.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMax.pt"), ncol, 2, std::vector<double>(2 * ncol, 1.0));
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
}

void writeForwardPDEInitialCondFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 1) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-poisson_tstfunc-test5_bndtyp-dirichlet_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XicTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uicTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"), ncol, 2, std::vector<double>(2 * ncol, 0.0));
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
}

std::map<std::string, torch::Tensor> makeSimplePolyBasisForPoisson(std::int64_t ncol, bool with_initial_cond) {
    auto mk = [&](std::int64_t m, float v) {
        return torch::full({ncol, m}, v, torch::TensorOptions().dtype(torch::kFloat32));
    };
    std::map<std::string, torch::Tensor> basis{
        {"P_col", mk(2, 1.0f)},
        {"P_pde", mk(2, 0.0f)},
        {"P_bnd", mk(2, 1.0f)},
        {"P_test", mk(2, 1.0f)},
        {"K_col", torch::ones({ncol}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"K_bnd", torch::ones({ncol}, torch::TensorOptions().dtype(torch::kFloat32))}
    };
    if (with_initial_cond) {
        basis["P_ic"] = mk(2, 1.0f);
        basis["K_ic"] = torch::ones({ncol}, torch::TensorOptions().dtype(torch::kFloat32));
    }
    return basis;
}

bool archiveContainsTensor(const std::filesystem::path& filename, const std::string& key) {
    std::ifstream in(filename, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto ivalue = torch::pickle_load(bytes);
    if (!ivalue.isGenericDict()) {
        return false;
    }
    auto dict = ivalue.toGenericDict();
    auto found = dict.find(c10::IValue(key));
    return found != dict.end() && found->value().isTensor();
}

std::map<std::string, torch::Tensor> makePoissonDirichletPolyBasis(std::int64_t ncol,
                                                                   std::int64_t ntest,
                                                                   bool with_k) {
    TORCH_CHECK(ncol == 2, "makePoissonDirichletPolyBasis currently expects ncol=2 for tests.");
    TORCH_CHECK(ntest == 2, "makePoissonDirichletPolyBasis currently expects ntest=2 for tests.");
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::tensor({{1.0f, -1.0f},
                                  {0.5f,  2.0f}}, opts)},
        {"P_pde", torch::tensor({{2.0f, -0.5f},
                                  {-1.0f, 1.5f}}, opts)},
        {"P_bnd", torch::tensor({{1.0f,  0.0f},
                                  {0.5f, -1.0f}}, opts)},
        {"P_test", torch::tensor({{0.0f, 1.0f},
                                   {1.0f, 0.0f}}, opts)}
    };
    if (with_k) {
        basis["K_col"] = torch::tensor({1.5f, 0.75f}, opts);
        basis["K_bnd"] = torch::tensor({2.0f, 0.5f}, opts);
    }
    return basis;
}

std::map<std::string, torch::Tensor> makeAllenCahnDirichletPolyBasis(std::int64_t ncol,
                                                                     std::int64_t ntest,
                                                                     bool with_k) {
    TORCH_CHECK(ncol == 2, "makeAllenCahnDirichletPolyBasis currently expects ncol=2 for tests.");
    TORCH_CHECK(ntest == 2, "makeAllenCahnDirichletPolyBasis currently expects ntest=2 for tests.");
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::tensor({{0.5f, -1.0f},
                                  {1.5f,  0.25f}}, opts)},
        {"P_pde", torch::tensor({{1.0f,  0.5f},
                                  {-0.5f, 2.0f}}, opts)},
        {"P_bnd", torch::tensor({{1.0f, -0.5f},
                                  {0.0f,  1.0f}}, opts)},
        {"P_test", torch::tensor({{0.0f, 1.0f},
                                   {1.0f, 0.0f}}, opts)}
    };
    if (with_k) {
        basis["K_col"] = torch::tensor({1.25f, 0.6f}, opts);
        basis["K_bnd"] = torch::tensor({1.75f, 0.8f}, opts);
    }
    return basis;
}

std::map<std::string, torch::Tensor> makeKdvPeriodicIcPolyBasis(std::int64_t ncol,
                                                                std::int64_t ntest,
                                                                bool with_k) {
    TORCH_CHECK(ncol == 2, "makeKdvPeriodicIcPolyBasis currently expects ncol=2 for tests.");
    TORCH_CHECK(ntest == 2, "makeKdvPeriodicIcPolyBasis currently expects ntest=2 for tests.");
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::tensor({{1.0f, -1.0f},
                                  {2.0f,  0.5f}}, opts)},
        {"P_col_dx", torch::tensor({{0.25f,  1.5f},
                                     {-0.75f, 0.5f}}, opts)},
        {"P_col_dy", torch::tensor({{1.0f,  0.5f},
                                     {-0.5f, 1.25f}}, opts)},
        {"P_col_dxxx", torch::tensor({{-0.25f, 0.75f},
                                       {1.5f,  -1.0f}}, opts)},
        {"P_bnd_min", torch::tensor({{0.5f, -1.0f},
                                      {1.25f, 0.25f}}, opts)},
        {"P_bnd_max", torch::tensor({{-0.75f, 0.5f},
                                      {0.25f,  1.5f}}, opts)},
        {"P_bnd_min_d1", torch::tensor({{1.0f,  0.0f},
                                         {0.5f, -0.5f}}, opts)},
        {"P_bnd_max_d1", torch::tensor({{-0.5f, 1.0f},
                                         {1.5f, 0.25f}}, opts)},
        {"P_ic", torch::tensor({{1.0f,  0.25f},
                                 {-0.5f, 1.5f}}, opts)},
        {"P_test", torch::tensor({{0.0f, 1.0f},
                                   {1.0f, 0.0f}}, opts)}
    };
    if (with_k) {
        basis["K_col"] = torch::tensor({1.4f, 0.8f}, opts);
        basis["K_bnd_min"] = torch::tensor({1.2f, 0.7f}, opts);
        basis["K_bnd_max"] = torch::tensor({1.6f, 0.9f}, opts);
        basis["K_ic"] = torch::tensor({1.1f, 0.6f}, opts);
    }
    return basis;
}

std::map<std::string, torch::Tensor> makeKuramotoPeriodicIcPolyBasis(std::int64_t ncol,
                                                                     std::int64_t ntest,
                                                                     bool with_k) {
    TORCH_CHECK(ncol == 2, "makeKuramotoPeriodicIcPolyBasis currently expects ncol=2 for tests.");
    TORCH_CHECK(ntest == 2, "makeKuramotoPeriodicIcPolyBasis currently expects ntest=2 for tests.");
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::tensor({{0.5f, -1.25f},
                                  {1.75f, 0.4f}}, opts)},
        {"P_col_dx", torch::tensor({{1.0f,  0.5f},
                                     {-0.25f, 1.25f}}, opts)},
        {"P_col_dy", torch::tensor({{-0.5f, 1.0f},
                                     {0.75f, -1.5f}}, opts)},
        {"P_col_dyy", torch::tensor({{1.25f, -0.75f},
                                      {-0.5f, 0.6f}}, opts)},
        {"P_col_dxxxx", torch::tensor({{-1.0f, 0.25f},
                                        {0.5f,  1.4f}}, opts)},
        {"P_bnd_min", torch::tensor({{1.0f,  0.25f},
                                      {-0.75f, 0.5f}}, opts)},
        {"P_bnd_max", torch::tensor({{-0.5f, 1.25f},
                                      {1.1f, -0.4f}}, opts)},
        {"P_bnd_min_d1", torch::tensor({{0.75f, -0.25f},
                                         {1.2f,   0.5f}}, opts)},
        {"P_bnd_max_d1", torch::tensor({{-1.0f, 0.75f},
                                         {0.6f,  -0.2f}}, opts)},
        {"P_ic", torch::tensor({{1.0f,  -0.5f},
                                 {0.25f,  1.5f}}, opts)},
        {"P_test", torch::tensor({{0.0f, 1.0f},
                                   {1.0f, 0.0f}}, opts)}
    };
    if (with_k) {
        basis["K_col"] = torch::tensor({1.3f, 0.7f}, opts);
        basis["K_bnd_min"] = torch::tensor({1.0f, 0.6f}, opts);
        basis["K_bnd_max"] = torch::tensor({1.4f, 0.8f}, opts);
        basis["K_ic"] = torch::tensor({1.2f, 0.9f}, opts);
    }
    return basis;
}

void setPolyLayerWeight(VanillaPolyLayer& net, const torch::Tensor& weight) {
    torch::NoGradGuard no_grad;
    net->getRawWeightParameter().copy_(weight);
}

void setPolyNetPolyWeight(VanillaPolyNeuralNet& net, const torch::Tensor& weight) {
    torch::NoGradGuard no_grad;
    net->getRawPolyWeightParameter().copy_(weight);
}

std::map<std::string, torch::Tensor> makeRegressionPolyBasis(std::int64_t ncol,
                                                             std::int64_t ntest,
                                                             bool with_k) {
    auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::tensor({{1.0f, -1.0f},
                                  {2.0f,  0.5f}}, opts)},
        {"P_test", torch::tensor({{0.0f, 1.0f},
                                   {1.0f, 0.0f}}, opts)}
    };
    TORCH_CHECK(ncol == 2, "makeRegressionPolyBasis currently expects ncol=2 for tests.");
    TORCH_CHECK(ntest == 2, "makeRegressionPolyBasis currently expects ntest=2 for tests.");
    if (with_k) {
        basis["K_col"] = torch::tensor({2.0f, 0.5f}, opts);
    }
    return basis;
}

double readFirstValueInStatsSection(const std::filesystem::path& stats_file, const std::string& section) {
    std::ifstream in(stats_file);
    REQUIRE(in.is_open());

    std::string line;
    bool in_section = false;
    while (std::getline(in, line)) {
        if (line == section) {
            in_section = true;
            continue;
        }
        if (!in_section) {
            continue;
        }
        if (line.empty()) {
            continue;
        }
        return std::stod(line);
    }

    FAIL("Section/value not found in stats file: " + section);
    return 0.0;
}

std::string readWholeFile(const std::filesystem::path& path) {
    std::ifstream in(path);
    REQUIRE(in.is_open());
    std::ostringstream oss;
    oss << in.rdbuf();
    return oss.str();
}

} // namespace

// Test: runAdamTrainingStage uses default zero_grad behavior each epoch
TEST_CASE("runAdamTrainingStage uses default zero_grad behavior each epoch", "[trainer]") {
    MiniTrainingConfig cfg;
    cfg.adam_args.epochs = 2;
    FakeOptimizer opt;
    int curr_epoch = 0;
    float total_compute_time = 0.0f;
    float total_wall_time = 0.0f;

    runAdamTrainingStage(
        cfg,
        opt,
        curr_epoch,
        total_compute_time,
        total_wall_time,
        [](int, int) {},
        [](int) {},
        [](int) {},
        []() {},
        []() {},
        [](FakeOptimizer&) {
            std::map<std::string, torch::Tensor> losses;
            losses["total_loss"] = torch::ones({}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
            return losses;
        },
        [](int, std::map<std::string, torch::Tensor>&, FakeOptimizer&) {},
        [](int, std::map<std::string, torch::Tensor>&, const torch::Tensor&) {},
        [](int, std::map<std::string, torch::Tensor>&, float, float) {},
        [](const torch::Tensor&) { return false; });

    REQUIRE(opt.zero_grad_calls.size() == 3);
    for (bool set_to_none : opt.zero_grad_calls) {
        REQUIRE(set_to_none == false);
    }
}

// Test: ModelTrainer rejects invalid training order
TEST_CASE("ModelTrainer rejects invalid training order", "[trainer]") {
    TrainerFixture fx("trainer_invalid_order");
    fx.args.training_args.training_order = "invalid-order";

    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);

    REQUIRE_THROWS_WITH(
        trainer.trainModel(),
        Catch::Matchers::ContainsSubstring("Invalid training order option."));
}

// Test: ModelTrainer throws when boundary labels are undefined
TEST_CASE("ModelTrainer throws when boundary labels are undefined", "[trainer]") {
    TrainerFixture fx("trainer_missing_bnd_labels", {
        "--training_order=adamonly",
        "--adam_max_epochs=0"
    });

    fx.domain.getBndSolution() = torch::Tensor();

    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    REQUIRE_THROWS(trainer.trainModel());
}

// Test: Trainer fixture setup rejects invalid causal settings
TEST_CASE("Trainer fixture setup rejects invalid causal settings", "[trainer]") {
    REQUIRE_THROWS_WITH(
        TrainerFixture("trainer_bad_causal", {
            "--causal_training=true",
            "--Nt_steps=0"
        }),
        Catch::Matchers::ContainsSubstring("causal_training requires Nt_steps > 0"));
}

// Test: ModelTrainer runs a minimal regression step with regression fixtures
TEST_CASE("ModelTrainer runs a minimal regression step with regression fixtures", "[trainer]") {
    const auto root = makeTempRoot("trainer_regression_minimal");
    const auto datadir = root / "data";
    writeRegressionFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_regression_minimal");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);

    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(trainer.stats_logger.getFinalIter() == 0);

    const auto final_loss = trainer.stats_logger.getFinalLoss();
    const auto final_error = trainer.stats_logger.getFinalError();
    const auto final_time = trainer.stats_logger.getFinalTrainTime();

    REQUIRE(std::isfinite(final_loss));
    REQUIRE(final_loss >= 0.0);
    REQUIRE(std::isfinite(final_error));
    REQUIRE(final_error >= 0.0);
    REQUIRE(std::isfinite(final_time));
    REQUIRE(final_time >= 0.0);
}


// Test: PolyNet keeps the full backward path on autograd when orthogonality regularization is enabled,
// even if manual polynomial gradients are requested.
TEST_CASE("PolyNet regression manual flag preserves autograd with orthogonality loss", "[trainer][polynet]") {
    const auto root = makeTempRoot("trainer_polynet_manual_grad_orth_match");
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeRegressionFixtureDir(datadir / "data", /*ncol=*/2);
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polynn", "trainer_polynet_manual_grad_orth_match");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    argv.push_back("--Ncol_pts=2");
    argv.push_back("--orth_typ=A");
    argv.push_back("--orth_strength=0.2");
    argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
    argv.push_back("--use_manual_poly_grads=true");
    auto args = parseArgs(argv);

    torch::manual_seed(0);
    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    {
        auto train_data = domain.getTrainData();
        REQUIRE(train_data.data.X != nullptr);
        torch::NoGradGuard no_grad;
        train_data.data.X->copy_(torch::tensor({{0.1f, -0.2f}, {0.3f, 0.4f}},
                                               torch::TensorOptions().dtype(torch::kFloat32)));
    }
    domain.setPolyBasis(makeRegressionPolyBasis(/*ncol=*/2, /*ntest=*/2, /*with_k=*/false));

    auto net = VanillaPolyNeuralNet(args.model_args, /*nPoly=*/2, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    setPolyNetPolyWeight(net, torch::tensor({{0.2f, -0.4f}}, torch::TensorOptions().dtype(torch::kFloat32)));
    ModelTrainer<VanillaPolyNeuralNetImpl> trainer(args.training_args, net.get(), &domain);

    auto losses = ModelTrainerTestProbe<ContainedT<decltype(net)>>::getLosses(trainer);
    losses.at("total_loss").backward();
    auto autograd_poly_weight = net->getRawPolyWeightParameter().grad().detach().clone();
    auto nn_named_params = net->neuralnet->named_parameters(/*recurse=*/true);
    REQUIRE(!nn_named_params.is_empty());
    const std::string nn_param_name = nn_named_params.begin()->key();
    auto autograd_nn_weight = nn_named_params.begin()->value().grad().detach().clone();

    net->zero_grad(true);
    auto manual_losses = ModelTrainerTestProbe<ContainedT<decltype(net)>>::getLosses(trainer);
    ModelTrainerTestProbe<ContainedT<decltype(net)>>::backwardLoss(trainer, manual_losses, manual_losses.at("total_loss"));

    INFO("autograd_poly_weight=" << autograd_poly_weight);
    INFO("manual_poly_weight=" << net->getRawPolyWeightParameter().grad());
    INFO("poly_grad_defined=" << net->getRawPolyWeightParameter().grad().defined());
    REQUIRE(torch::allclose(net->getRawPolyWeightParameter().grad(), autograd_poly_weight, 1e-6, 1e-6));
    REQUIRE(torch::allclose(net->neuralnet->named_parameters(/*recurse=*/true)[nn_param_name].grad(),
                            autograd_nn_weight, 1e-6, 1e-6));
}

// Test: StatsLogger saveStats creates missing stats directory
TEST_CASE("StatsLogger saveStats creates missing stats directory", "[trainer]") {
    TrainerFixture fx("trainer_stats_save_missing_dir");
    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);

    const auto bad_root = makeTempRoot("trainer_stats_save_missing_dir_bad");
    const std::string bad_datadir = (bad_root / "does_not_exist").string() + "/";

    REQUIRE_NOTHROW(trainer.stats_logger.saveStats("stats_missing_dir", bad_datadir, false));
    REQUIRE(std::filesystem::exists(std::filesystem::path(bad_datadir) / "stats" / "stats_stats_missing_dir.txt"));
}

// Test: StatsLogger savePDEPredictions creates missing predictions directory
TEST_CASE("StatsLogger savePDEPredictions creates missing predictions directory", "[trainer]") {
    TrainerFixture fx("trainer_save_pde_preds_missing_dir");
    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);

    const auto bad_root = makeTempRoot("trainer_save_pde_preds_missing_dir_bad");
    const std::string bad_datadir = (bad_root / "does_not_exist").string() + "/";

    REQUIRE_NOTHROW(trainer.stats_logger.savePDEPredictions("poisson", "pde_preds_missing_dir", bad_datadir));
    REQUIRE(std::filesystem::exists(std::filesystem::path(bad_datadir) / "predictions" / "predictions_u_pde_preds_missing_dir.pt"));
}

// Test: StatsLogger saveRgrPredictions creates missing predictions directory
TEST_CASE("StatsLogger saveRgrPredictions creates missing predictions directory", "[trainer]") {
    TrainerFixture fx("trainer_save_rgr_preds_missing_dir");
    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);

    const auto bad_root = makeTempRoot("trainer_save_rgr_preds_missing_dir_bad");
    const std::string bad_datadir = (bad_root / "does_not_exist").string() + "/";

    REQUIRE_NOTHROW(trainer.stats_logger.saveRgrPredictions("rgr_preds_missing_dir", bad_datadir));
    REQUIRE(std::filesystem::exists(std::filesystem::path(bad_datadir) / "predictions" / "predictions_u_rgr_preds_missing_dir.pt"));
}

TEST_CASE("StatsLogger saves PolyNet branch predictions", "[trainer]") {
    const auto root = makeTempRoot("trainer_polynet_branch_predictions");
    const auto datadir = root / "data";
    writeRegressionFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polynn", "trainer_polynet_branch_predictions");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    const auto ncol = domain.getColNodes().size(0);
    const auto ntest = domain.getTestingNodes().size(0);
    REQUIRE(ntest == 1);
    domain.setPolyBasis({
        {"P_col", torch::ones({ncol, 2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_test", torch::ones({ntest, 2}, torch::TensorOptions().dtype(torch::kFloat32))}
    });

    auto net = VanillaPolyNeuralNet(args.model_args, /*nPoly=*/2, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);

    ModelTrainer<VanillaPolyNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.stats_logger.saveRgrPredictions("trainer_polynet_branch_predictions", datadir_str));

    const auto pred_file = datadir / "predictions" / "predictions_u_trainer_polynet_branch_predictions.pt";
    REQUIRE(std::filesystem::exists(pred_file));
    REQUIRE(archiveContainsTensor(pred_file, "finalprediction"));
    REQUIRE(archiveContainsTensor(pred_file, "finalprediction_poly"));
    REQUIRE(archiveContainsTensor(pred_file, "finalprediction_nn"));
}

// Test: ModelTrainer runs periodic boundary branch without throwing
TEST_CASE("ModelTrainer runs periodic boundary branch without throwing", "[trainer]") {
    const auto root = makeTempRoot("trainer_periodic_bnd");
    const auto datadir = root / "data";
    writeForwardPDEPeriodicFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_periodic_bnd");
    argv.push_back("--bnd_typ=periodic");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);

    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
}

// Test: ModelTrainer runs initial-condition and causal branches
TEST_CASE("ModelTrainer runs initial-condition and causal branches", "[trainer]") {
    const auto root = makeTempRoot("trainer_ic_causal");
    const auto datadir = root / "data";
    writeForwardPDEInitialCondFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_ic_causal");
    argv.push_back("--initial_cond=true");
    argv.push_back("--causal_training=true");
    argv.push_back("--Nt_steps=1");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);

    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
    REQUIRE(trainer.stats_logger.getFinalIter() == 0);
}

// Test: ModelTrainer runs Adam with collocation mini-batches
TEST_CASE("ModelTrainer runs Adam with collocation mini-batches", "[trainer]") {
    const auto root = makeTempRoot("trainer_adam_batching");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data", /*ncol=*/2);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_adam_batching");
    argv.push_back("--Ncol_pts=2");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    argv.push_back("--col_batch_size=1");
    argv.push_back("--col_batch_shuffle=false");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);

    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
}

// Regression with collocation mini-batches used to crash on data without fTrain.
// Test: ModelTrainer runs regression Adam with collocation mini-batches
TEST_CASE("ModelTrainer runs regression Adam with collocation mini-batches", "[trainer]") {
    const auto root = makeTempRoot("trainer_regression_batching");
    const auto datadir = root / "data";
    writeDistinctRegressionFixtureDir(datadir / "data", /*ncol=*/3);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_regression_batching");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--Ncol_pts=3");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=2");
    argv.push_back("--col_batch_size=2");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
}

// Test: ModelTrainer runs LBFGS-only schedule
TEST_CASE("ModelTrainer runs LBFGS-only schedule", "[trainer]") {
    TrainerFixture fx("trainer_lbfgs_only", {
        "--training_order=lbfgsonly",
        "--lbfgs_outer_steps=1",
        "--lbfgs_max_iters_per_step=1"
    });
    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
}

// Test: ModelTrainer applies K-weighted losses when poly basis preconditioners are provided
TEST_CASE("ModelTrainer applies K-weighted losses when poly basis preconditioners are provided", "[trainer]") {
    const auto root = makeTempRoot("trainer_weighted_losses_with_k");
    const auto datadir = root / "data";
    writeForwardPDEInitialCondFixtureDir(datadir / "data", /*ncol=*/1);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_weighted_losses_with_k");
    argv.push_back("--initial_cond=true");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    domain.setPolyBasis(makeSimplePolyBasisForPoisson(/*ncol=*/1, /*with_initial_cond=*/true));

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);

    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
}

// Test: ModelTrainer PDE total loss equals sum of component losses
TEST_CASE("ModelTrainer PDE total loss equals sum of component losses", "[trainer]") {
    const auto root = makeTempRoot("trainer_total_loss_components");
    const auto datadir = root / "data";
    writeForwardPDEInitialCondFixtureDir(datadir / "data", /*ncol=*/1);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_total_loss_components");
    argv.push_back("--initial_cond=true");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);

    REQUIRE_NOTHROW(trainer.trainModel());
    REQUIRE_NOTHROW(trainer.stats_logger.saveStats("trainer_total_loss_components", datadir_str, false));

    const auto stats_file = datadir / "stats" / "stats_trainer_total_loss_components.txt";
    const double total_loss = readFirstValueInStatsSection(stats_file, "TRAIN_LOSSES");
    const double pde_loss = readFirstValueInStatsSection(stats_file, "PDE_LOSSES");
    const double bnd_loss = readFirstValueInStatsSection(stats_file, "BND_LOSSES");
    const double ic_loss = readFirstValueInStatsSection(stats_file, "IC_LOSSES");

    REQUIRE(total_loss == Catch::Approx(pde_loss + bnd_loss + ic_loss).epsilon(1e-5));
}

// Test: StatsLogger writes the active polynomial coefficient summary into the saved stats file.
TEST_CASE("StatsLogger saves polynomial coefficient summary with degree tuples", "[trainer]") {
    const auto root = makeTempRoot("trainer_polylayer_stats_coeffs");
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeRegressionFixtureDir(datadir / "data");
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polylayer", "trainer_polylayer_stats_coeffs");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    argv.push_back("--ell=2");
    argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    const auto* poly_args = std::get_if<PolyLayerArgs>(&args.model_args.arch);
    REQUIRE(poly_args != nullptr);

    auto poly_build = buildPolyBases(&domain,
                                     *poly_args,
                                     args.domain_args.domain_bounds,
                                     torch::kCPU,
                                     torch::kFloat32,
                                     args.training_args.poly_precond,
                                     false);
    const int npoly = static_cast<int>(poly_build.basis_indices.size(0));
    domain.setPolyBasis(std::move(poly_build.bases));
    domain.setBasisIndices(std::move(poly_build.basis_indices));

    auto net = VanillaPolyLayer(args.model_args, npoly, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    setPolyLayerWeight(net, torch::tensor({{0.0f, 1.25f, -0.5f}},
                                          torch::TensorOptions().dtype(torch::kFloat32)));

    ModelTrainer<VanillaPolyLayerImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.stats_logger.saveStats("trainer_polylayer_coeff_summary", datadir_str, true));

    const auto stats_file = datadir / "stats" / "stats_trainer_polylayer_coeff_summary.txt";
    const auto contents = readWholeFile(stats_file);
    REQUIRE(contents.find("POLYNOMIAL_COEFFICIENTS") != std::string::npos);
    REQUIRE(contents.find("PolyLayer Active Polynomial Coefficients") != std::string::npos);
    REQUIRE(contents.find("coeff=1.25000000000000000e+00") != std::string::npos);
    REQUIRE(contents.find("degrees=(1, 0)") != std::string::npos);
}

// Test: StatsLogger writes the neural final-layer coefficient summary into the saved stats file.
TEST_CASE("StatsLogger saves neural coefficient summary", "[trainer]") {
    const auto root = makeTempRoot("trainer_neural_stats_coeffs");
    const auto datadir = root / "data";
    writeRegressionFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_neural_stats_coeffs");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    {
        torch::NoGradGuard no_grad;
        net->named_parameters()["trunc_neuralnet.weight"].copy_(
            torch::tensor({{0.0f, 2.0f, -0.5f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f}}, torch::TensorOptions().dtype(torch::kFloat32)));
    }

    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.stats_logger.saveStats("trainer_neural_coeff_summary", datadir_str, true));

    const auto stats_file = datadir / "stats" / "stats_trainer_neural_coeff_summary.txt";
    const auto contents = readWholeFile(stats_file);
    REQUIRE(contents.find("NEURAL_COEFFICIENTS") != std::string::npos);
    REQUIRE(contents.find("NeuralNet Active Final-Layer Coefficients") != std::string::npos);
    REQUIRE(contents.find("coeff=2.00000000000000000e+00") != std::string::npos);
}

// Test: ModelTrainer constructor covers non-default training orders
TEST_CASE("ModelTrainer constructor covers non-default training orders", "[trainer]") {
    TrainerFixture adamfirst_fx("trainer_ctor_adamfirst");
    adamfirst_fx.args.training_args.training_order = "adamfirst";
    adamfirst_fx.args.training_args.adam_args.epochs = 0;
    adamfirst_fx.args.training_args.lbfgs_args.outer_steps = 1;
    adamfirst_fx.args.training_args.lbfgs_args.max_iters_per_step = 1;
    ModelTrainer<VanillaNeuralNetImpl> adamfirst_trainer(
        adamfirst_fx.args.training_args, adamfirst_fx.net.get(), &adamfirst_fx.domain);
    REQUIRE_NOTHROW(adamfirst_trainer.trainModel());

    TrainerFixture lbfgsfirst_fx("trainer_ctor_lbfgsfirst");
    lbfgsfirst_fx.args.training_args.training_order = "lbfgsfirst";
    lbfgsfirst_fx.args.training_args.adam_args.epochs = 0;
    lbfgsfirst_fx.args.training_args.lbfgs_args.outer_steps = 1;
    lbfgsfirst_fx.args.training_args.lbfgs_args.max_iters_per_step = 1;
    ModelTrainer<VanillaNeuralNetImpl> lbfgsfirst_trainer(
        lbfgsfirst_fx.args.training_args, lbfgsfirst_fx.net.get(), &lbfgsfirst_fx.domain);
    REQUIRE_NOTHROW(lbfgsfirst_trainer.trainModel());
}

// Test: ModelTrainer counts poly-only LBFGS warm-start steps in total epoch accounting
TEST_CASE("ModelTrainer constructor counts polycoeff LBFGS init steps", "[trainer][polylayer]") {
    const auto root = makeTempRoot("trainer_ctor_polycoeff_lbfgs_init_steps");
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeRegressionFixtureDir(datadir / "data", /*ncol=*/2);
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polylayer", "trainer_ctor_polycoeff_lbfgs_init_steps");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--training_order=adamonly");
    argv.push_back("--adam_max_epochs=0");
    argv.push_back("--Ncol_pts=2");
    argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
    argv.push_back("--polycoeff_lbfgs_init=true");
    argv.push_back("--polycoeff_lbfgs_init_steps=2");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    domain.setPolyBasis(makeRegressionPolyBasis(/*ncol=*/2, /*ntest=*/2, /*with_k=*/true));

    auto net = VanillaPolyLayer(args.model_args, /*nPoly=*/2, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaPolyLayerImpl> trainer(args.training_args, net.get(), &domain);

    REQUIRE(ModelTrainerTestProbe<VanillaPolyLayerImpl>::getTotalEpochs(trainer) == 3);
}

// Test: ModelTrainer constructor covers loss reweight initialization path
TEST_CASE("ModelTrainer constructor covers loss reweight initialization path", "[trainer]") {
    TrainerFixture fx("trainer_ctor_loss_reweight_grad");
    fx.args.training_args.reglr_args.loss_reweight_scheme = "grad";
    fx.args.training_args.training_order = "adamonly";
    fx.args.training_args.adam_args.epochs = 0;

    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    REQUIRE_NOTHROW(trainer.trainModel());
}

// Test: Poly-only LBFGS warm-start can run as the sole optimization stage for PolyLayer regression
TEST_CASE("ModelTrainer polycoeff LBFGS init updates PolyLayer weights", "[trainer][polylayer]") {
    const auto root = makeTempRoot("trainer_polylayer_polycoeff_lbfgs_init");
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeRegressionFixtureDir(datadir / "data", /*ncol=*/2);
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polylayer", "trainer_polylayer_polycoeff_lbfgs_init");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--training_order=lbfgsonly");
    argv.push_back("--lbfgs_outer_steps=0");
    argv.push_back("--lbfgs_max_iters_per_step=1");
    argv.push_back("--Ncol_pts=2");
    argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
    argv.push_back("--polycoeff_lbfgs_init=true");
    argv.push_back("--polycoeff_lbfgs_init_steps=1");
    argv.push_back("--polycoeff_lbfgs_init_max_iters_per_step=1");
    auto args = parseArgs(argv);

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    domain.setPolyBasis(makeRegressionPolyBasis(/*ncol=*/2, /*ntest=*/2, /*with_k=*/true));

    auto net = VanillaPolyLayer(args.model_args, /*nPoly=*/2, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    setPolyLayerWeight(net, torch::tensor({{0.2f, -0.4f}}, torch::TensorOptions().dtype(torch::kFloat32)));
    torch::Tensor before = net->getRawWeightParameter().detach().clone();

    ModelTrainer<VanillaPolyLayerImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());

    torch::Tensor after = net->getRawWeightParameter().detach().clone();
    REQUIRE_FALSE(torch::allclose(after, before));
    REQUIRE(ModelTrainerTestProbe<VanillaPolyLayerImpl>::getCurrentEpoch(trainer) == 1);
}

// Test: ModelTrainer truncates coefficients in Adam loop when enabled
TEST_CASE("ModelTrainer truncates coefficients in Adam loop when enabled", "[trainer]") {
    TrainerFixture fx("trainer_truncate_adam");
    fx.args.training_args.training_order = "adamonly";
    fx.args.training_args.adam_args.epochs = 1;
    fx.args.training_args.adam_args.truncate_interval = 1;
    fx.net->setTruncateModel();

    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    REQUIRE_NOTHROW(trainer.trainModel());
}

// Test: ModelTrainer truncates coefficients in LBFGS loop when enabled
TEST_CASE("ModelTrainer truncates coefficients in LBFGS loop when enabled", "[trainer]") {
    TrainerFixture fx("trainer_truncate_lbfgs");
    fx.args.training_args.training_order = "lbfgsonly";
    fx.args.training_args.lbfgs_args.outer_steps = 2;
    fx.args.training_args.lbfgs_args.max_iters_per_step = 1;
    fx.args.training_args.lbfgs_args.truncate_interval = 1;
    fx.net->setTruncateModel();

    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    REQUIRE_NOTHROW(trainer.trainModel());
}

// Test: ModelTrainer Adam loop now throws immediately when regression evaluation produces NaN/Inf
TEST_CASE("ModelTrainer Adam loop stops early when regression loss is NaN", "[trainer]") {
    const auto root = makeTempRoot("trainer_regression_nan_adam");
    const auto datadir = root / "data";
    writeRegressionFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_regression_nan_adam");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    auto args = parseArgs(argv);
    args.training_args.training_order = "adamonly";
    args.training_args.adam_args.epochs = 1;

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    domain.getBndSolution() = torch::full_like(domain.getBndSolution(), std::numeric_limits<float>::quiet_NaN());

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_THROWS_WITH(trainer.trainModel(),
                        Catch::Matchers::ContainsSubstring("model prediction contains NaN/Inf"));
}

// Test: ModelTrainer LBFGS loop stops when regression loss is NaN
TEST_CASE("ModelTrainer LBFGS loop stops when regression loss is NaN", "[trainer]") {
    const auto root = makeTempRoot("trainer_regression_nan_lbfgs");
    const auto datadir = root / "data";
    writeRegressionFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_regression_nan_lbfgs");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    auto args = parseArgs(argv);
    args.training_args.training_order = "lbfgsonly";
    args.training_args.lbfgs_args.outer_steps = 1;
    args.training_args.lbfgs_args.max_iters_per_step = 1;

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);
    domain.getBndSolution() = torch::full_like(domain.getBndSolution(), std::numeric_limits<float>::quiet_NaN());

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
}

// Test: ModelTrainer regression loss handles 1D K preconditioner via unsqueeze
TEST_CASE("ModelTrainer regression loss handles 1D K preconditioner via unsqueeze", "[trainer]") {
    const auto root = makeTempRoot("trainer_regression_k_unsqueeze");
    const auto datadir = root / "data";
    writeRegressionFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "neuralnet", "trainer_regression_k_unsqueeze");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    auto args = parseArgs(argv);
    args.training_args.training_order = "adamonly";
    args.training_args.adam_args.epochs = 0;

    LoadedPDEDomain domain(args.domain_args.dim, args.domain_args.Ncol_pts, args.domain_args.Nbnd_pts,
                           args.domain_args.Ntest_pts, args.domain_args.Nic_pts, args.domain_args.test_func,
                           args.domain_args.pde_problem, args.domain_args.bnd_typ, args.domain_args.point_sampling, args.domain_args.homogeneous_pde,
                           args.domain_args.initial_cond, args.domain_args.domain_bounds,
                           args.domain_args.input_norm_type, torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir_str);

    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::ones({args.domain_args.Ncol_pts, 2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_test", torch::ones({args.domain_args.Ntest_pts, 2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"K_col", torch::ones({args.domain_args.Ncol_pts}, torch::TensorOptions().dtype(torch::kFloat32))}
    };
    domain.setPolyBasis(std::move(basis));

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    ModelTrainer<VanillaNeuralNetImpl> trainer(args.training_args, net.get(), &domain);
    REQUIRE_NOTHROW(trainer.trainModel());
}

// Saving used to report success regardless; saveTensorMap never checked that the file
// opened, so a failed prediction write went unnoticed. Block each target path with a
// directory of the same name so the file can't be opened.
// Test: StatsLogger saves throw when the file cannot be written
TEST_CASE("StatsLogger saves throw when the file cannot be written", "[trainer]") {
    TrainerFixture fx("trainer_save_failures");
    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    const auto root = std::filesystem::temp_directory_path() / "pann_smoke_tests" / "trainer_save_failures_out";
    std::filesystem::remove_all(root);
    const std::string datadir = root.string() + "/";
    std::filesystem::create_directories(root / "stats" / "stats_blocked.txt");
    std::filesystem::create_directories(root / "predictions" / "predictions_u_blocked.pt");

    REQUIRE_THROWS_WITH(trainer.stats_logger.saveStats("blocked", datadir, false),
                        Catch::Matchers::ContainsSubstring("stats_blocked.txt"));
    REQUIRE_THROWS_WITH(trainer.stats_logger.savePDEPredictions("poisson", "blocked", datadir),
                        Catch::Matchers::ContainsSubstring("predictions_u_blocked.pt"));
    REQUIRE_THROWS_WITH(trainer.stats_logger.saveRgrPredictions("blocked", datadir),
                        Catch::Matchers::ContainsSubstring("predictions_u_blocked.pt"));
}

// Before any stats are recorded (a run that stops on a non-finite loss before its first
// print), the final-value getters must not read past an empty vector. The stats file has no
// always-empty sections.
// Test: StatsLogger final values are NaN before anything is recorded and the file has no empty sections
TEST_CASE("StatsLogger final values are NaN before anything is recorded and the file has no empty sections", "[trainer]") {
    TrainerFixture fx("trainer_stats_empty_final");
    ModelTrainer<VanillaNeuralNetImpl> trainer(fx.args.training_args, fx.net.get(), &fx.domain);
    auto& log = trainer.stats_logger;
    REQUIRE(std::isnan(log.getFinalError()));
    REQUIRE(std::isnan(log.getFinalLoss()));
    REQUIRE(std::isnan(log.getFinalTrainTime()));
    REQUIRE(log.getFinalIter() == -1);

    const auto root = std::filesystem::temp_directory_path() / "pann_smoke_tests" / "trainer_stats_sections";
    std::filesystem::remove_all(root);
    log.saveStats("sections", root.string() + "/", /*regressionStats=*/false);
    std::ifstream in(root / "stats" / "stats_sections.txt");
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    for (const std::string gone : {"TRAIN_ERRORS", "TEST_LOSSES", "STRBND_ALPHAS"}) {
        INFO(gone);
        REQUIRE(text.find(gone) == std::string::npos);
    }
    REQUIRE(text.find("TEST_ERRORS") != std::string::npos);
}

namespace {
struct FakeLBFGS {  // one closure call per step, like an LBFGS step that converges at once
    void zero_grad() {}
    template <typename Closure> torch::Tensor step(Closure&& closure) { return closure(); }
};
} // namespace

// After each LBFGS step the losses at the new iterate are evaluated only when the step is
// printed/recorded, and a non-finite loss seen by the closure stops the stage.
// Test: LBFGS stage evaluates post-step losses only when printing and stops on a non-finite loss
TEST_CASE("LBFGS stage evaluates post-step losses only when printing and stops on a non-finite loss", "[trainer]") {
    auto run = [](int steps, int nan_at_call, int print_every, int& loss_calls, int& printed) {
        TrainingConfig cfg;
        cfg.lbfgs_args.outer_steps = steps;
        FakeLBFGS opt;
        int curr_epoch = 0;
        float compute_time = 0.0f, wall_time = 0.0f;
        loss_calls = 0;
        printed = 0;
        runLBFGSTrainingStage(
            cfg, opt, curr_epoch, compute_time, wall_time,
            [&](FakeLBFGS&) {
                ++loss_calls;
                const double v = (loss_calls == nan_at_call) ? std::numeric_limits<double>::quiet_NaN() : 1.0;
                return std::map<std::string, torch::Tensor>{{"total_loss", torch::tensor(v)}};
            },
            [](int, int, FakeLBFGS&) {},
            [](int, std::map<std::string, torch::Tensor>&, FakeLBFGS&) {},
            [](int, std::map<std::string, torch::Tensor>&, const torch::Tensor&) {},
            [](int) {},
            [&](int step, int, auto&& losses_after_step, float, float) {
                if ((step + 1) % print_every == 0) { (void)losses_after_step(); ++printed; }
            },
            []() {},
            [](const torch::Tensor& loss) { return !torch::isfinite(loss).all().item<bool>(); });
        return curr_epoch;
    };

    int loss_calls = 0, printed = 0;
    REQUIRE(run(/*steps=*/10, /*nan_at_call=*/-1, /*print_every=*/5, loss_calls, printed) == 10);
    REQUIRE(printed == 2);
    REQUIRE(loss_calls == 10 + 2);  // one closure call per step, plus one per printed step

    // The third loss evaluation is NaN: the stage stops after that step.
    REQUIRE(run(/*steps=*/10, /*nan_at_call=*/3, /*print_every=*/100, loss_calls, printed) == 2);
    REQUIRE(loss_calls == 3);
}

// ---------------------------------------------------------------------------
// With --use_manual_poly_grads, the closed-form polynomial gradient must
// replace autograd for the PolyNet polynomial coefficients b (Algorithm 2 of the
// paper), not be computed on top of it.
//
// For PolyNet and PolyLayer, on regression and on the Poisson, Allen-Cahn, KdV and
// Kuramoto-Sivashinsky PDE cases, these tests check that:
//   - b is not in the autograd graph of the evaluated loss;
//   - every parameter gradient still matches plain autograd (polynomial entries
//     compared after the truncation mask);
//   - the polynomial gradient comes from the residuals of the loss evaluation,
//     not from a fresh forward pass;
//   - gradient annealing ("grad" reweighting) sets the same lambda on both paths.
//
// Use REQUIRE/CHECK_FALSE here, not plain CHECK: in this file CHECK resolves to
// glog's macro (pulled in by libtorch), which aborts the whole run on failure.
// ---------------------------------------------------------------------------
namespace {

enum class ProblemCase { Regression, PoissonDirichlet, AllenCahnDirichlet, KdvPeriodicIc, KuramotoPeriodicIc };

const std::vector<ProblemCase> kAllCases{ProblemCase::Regression, ProblemCase::PoissonDirichlet,
                                         ProblemCase::AllenCahnDirichlet, ProblemCase::KdvPeriodicIc,
                                         ProblemCase::KuramotoPeriodicIc};
const std::vector<ProblemCase> kPdeCases{ProblemCase::PoissonDirichlet, ProblemCase::AllenCahnDirichlet,
                                         ProblemCase::KdvPeriodicIc, ProblemCase::KuramotoPeriodicIc};

const char* caseName(ProblemCase c) {
    switch (c) {
        case ProblemCase::Regression: return "regression";
        case ProblemCase::PoissonDirichlet: return "poisson_dirichlet";
        case ProblemCase::AllenCahnDirichlet: return "allencahn_dirichlet";
        case ProblemCase::KdvPeriodicIc: return "kdv_periodic_ic";
        case ProblemCase::KuramotoPeriodicIc: return "kuramoto_periodic_ic";
    }
    return "unknown";
}

bool isPeriodicCase(ProblemCase c) {
    return c == ProblemCase::KdvPeriodicIc || c == ProblemCase::KuramotoPeriodicIc;
}

struct ManualGradOptions {
    bool regularized = false;  // pn/nn L1 + pn L2 + orthogonality E
    bool truncated = false;    // truncate one polynomial coefficient before the step
    std::vector<std::string> extra{};
    bool polylayer = false;    // build a PolyLayer instead of a PolyNet
    bool with_k = true;        // include the poly_precond row weights K in the bases
};

struct ManualGradFixture {
    Args auto_args;    // --use_manual_poly_grads=false
    Args manual_args;  // --use_manual_poly_grads=true
    std::unique_ptr<LoadedPDEDomain> domain;
    VanillaPolyNeuralNet net{nullptr};  // set unless ManualGradOptions::polylayer
    VanillaPolyLayer layer{nullptr};    // set if ManualGradOptions::polylayer

    // A target that the loss compares against: regression data, Dirichlet values, or
    // the initial condition for the periodic cases.
    torch::Tensor& target() {
        if (manual_args.training_args.problem == "regression") return *domain->getTrainData().u;
        if (manual_args.domain_args.bnd_typ == "periodic") return *domain->getICData().u;
        return *domain->getBndData().u;
    }
};

std::string fixtureName(const std::string& base, ProblemCase c, const ManualGradOptions& opt) {
    return base + (opt.polylayer ? "_pl_" : "_pn_") + caseName(c) +
           (opt.regularized ? "_reg" : "_noreg") + (opt.truncated ? "_trunc" : "") +
           (opt.with_k ? "" : "_nok");
}

ManualGradFixture makeManualGradFixture(ProblemCase c, const std::string& name, const ManualGradOptions& opt) {
    const auto root = makeTempRoot(name);
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    switch (c) {
        case ProblemCase::Regression: writeRegressionFixtureDir(datadir / "data", /*ncol=*/2); break;
        case ProblemCase::PoissonDirichlet: writeForwardPDEFixtureDir(datadir / "data", /*ncol=*/2); break;
        case ProblemCase::AllenCahnDirichlet: writeAllenCahnFixtureDir(datadir / "data", /*ncol=*/2); break;
        case ProblemCase::KdvPeriodicIc: writeKdvFixtureDir(datadir / "data", /*ncol=*/2); break;
        case ProblemCase::KuramotoPeriodicIc: writeKuramotoFixtureDir(datadir / "data", /*ncol=*/2); break;
    }
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    auto argv_for = [&](bool manual) {
        auto argv = makeBaseArgv(datadir_str, opt.polylayer ? "polylayer" : "polynn", name);
        if (c == ProblemCase::Regression) {
            argv.push_back("--problem=regression");
            argv.push_back("--pde_problem=none");
            argv.push_back("--bnd_typ=none");
            argv.push_back("--test_func=test4");
        } else if (c == ProblemCase::AllenCahnDirichlet) {
            argv.push_back("--test_func=test6");
            argv.push_back("--pde_problem=allencahn");
        } else if (isPeriodicCase(c)) {
            argv.push_back(c == ProblemCase::KdvPeriodicIc ? "--test_func=test7" : "--test_func=test8");
            argv.push_back(c == ProblemCase::KdvPeriodicIc ? "--pde_problem=kdv" : "--pde_problem=kuramoto_sivashinsky");
            argv.push_back("--bnd_typ=periodic");
            argv.push_back("--initial_cond=true");
            argv.push_back("--Nbnd_pts=2");
            argv.push_back("--Nic_pts=2");
        }
        argv.push_back("--training_order=adamonly");
        argv.push_back("--adam_max_epochs=0");
        argv.push_back("--Ncol_pts=2");
        argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
        argv.push_back("--pn_trunc_thresh=0.3");
        if (opt.regularized) {
            argv.push_back("--pn_l1_reg_coeff=0.25");
            argv.push_back("--pn_l2_reg_coeff=0.1");
            if (!opt.polylayer) {
                argv.push_back("--nn_l1_reg_coeff=0.05");
                argv.push_back("--orth_typ=E");
                argv.push_back("--orth_strength=0.2");
            }
        }
        argv.insert(argv.end(), opt.extra.begin(), opt.extra.end());
        argv.push_back(std::string("--use_manual_poly_grads=") + (manual ? "true" : "false"));
        return argv;
    };

    ManualGradFixture fx;
    fx.auto_args = parseArgs(argv_for(false));
    fx.manual_args = parseArgs(argv_for(true));
    const auto& d = fx.manual_args.domain_args;

    torch::manual_seed(0);
    fx.domain = std::make_unique<LoadedPDEDomain>(
        d.dim, d.Ncol_pts, d.Nbnd_pts, d.Ntest_pts, d.Nic_pts, d.test_func, d.pde_problem, d.bnd_typ,
        d.point_sampling, d.homogeneous_pde, d.initial_cond, d.domain_bounds, d.input_norm_type,
        torch::kCPU, torch::kFloat32);
    fx.domain->loadDomainsFromFile(datadir_str);

    // The fixture files are all zeros; use distinct points and targets so every
    // gradient term is nonzero.
    const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    {
        torch::NoGradGuard no_grad;
        const auto X_col = torch::tensor({{0.1f, -0.2f}, {0.3f, 0.4f}}, opts);
        if (c == ProblemCase::Regression) {
            fx.domain->getTrainData().data.X->copy_(X_col);
            fx.domain->getTrainData().u->copy_(torch::tensor({{0.5f}, {-0.3f}}, opts));
        } else if (isPeriodicCase(c)) {
            // The KdV/KS fixtures already have distinct points; give the IC a target.
            fx.domain->getICData().u->copy_(torch::tensor({{0.3f}, {-0.2f}}, opts));
        } else {
            fx.domain->getPDEData().data.X->copy_(X_col);
            fx.domain->getBndData().data.X->copy_(torch::tensor({{-1.0f, 0.5f}, {1.0f, -0.25f}}, opts));
            fx.domain->getBndData().u->copy_(torch::tensor({{0.2f}, {-0.1f}}, opts));
        }
    }
    switch (c) {
        case ProblemCase::Regression: fx.domain->setPolyBasis(makeRegressionPolyBasis(2, 2, opt.with_k)); break;
        case ProblemCase::PoissonDirichlet: fx.domain->setPolyBasis(makePoissonDirichletPolyBasis(2, 2, opt.with_k)); break;
        case ProblemCase::AllenCahnDirichlet: fx.domain->setPolyBasis(makeAllenCahnDirichletPolyBasis(2, 2, opt.with_k)); break;
        case ProblemCase::KdvPeriodicIc: fx.domain->setPolyBasis(makeKdvPeriodicIcPolyBasis(2, 2, opt.with_k)); break;
        case ProblemCase::KuramotoPeriodicIc: fx.domain->setPolyBasis(makeKuramotoPeriodicIcPolyBasis(2, 2, opt.with_k)); break;
    }

    torch::manual_seed(0);
    const auto poly_weight = torch::tensor({{0.2f, -0.4f}}, opts);
    VanillaPolyLayerImpl* polylayer = nullptr;
    if (opt.polylayer) {
        fx.layer = VanillaPolyLayer(fx.manual_args.model_args, /*nPoly=*/2, d.pde_problem, torch::kCPU, torch::kFloat32);
        setPolyLayerWeight(fx.layer, poly_weight);
        polylayer = fx.layer.get();
    } else {
        fx.net = VanillaPolyNeuralNet(fx.manual_args.model_args, /*nPoly=*/2, d.pde_problem, torch::kCPU, torch::kFloat32);
        setPolyNetPolyWeight(fx.net, poly_weight);
        polylayer = fx.net->polylayer.get();
    }
    if (opt.truncated) {
        // |0.2| < pn_trunc_thresh = 0.3: the first coefficient is truncated.
        polylayer->truncateCoeffs();
        REQUIRE(polylayer->getBasisSelection().sum().item<int>() == 1);
    }
    return fx;
}

// Gradients of every parameter. Polynomial entries are masked by the truncation
// mask, since only those reach the optimizer.
std::map<std::string, torch::Tensor> snapshotGrads(VanillaPolyNeuralNet& net) {
    std::map<std::string, torch::Tensor> out;
    const auto& poly_w = net->getRawPolyWeightParameter();
    const auto poly_mask = net->polylayer->getBasisSelection().to(poly_w.dtype());
    for (const auto& p : net->named_parameters(/*recurse=*/true)) {
        const auto& g = p.value().grad();
        torch::Tensor grad = g.defined() ? g.detach().clone() : torch::zeros_like(p.value());
        if (p.value().is_same(poly_w)) {
            grad = grad * poly_mask;
        }
        out[p.key()] = grad;
    }
    return out;
}

// The PolyLayer's only parameter is its polynomial weight, masked like the PolyNet's.
std::map<std::string, torch::Tensor> snapshotGrads(VanillaPolyLayer& layer) {
    const auto& w = layer->getRawWeightParameter();
    const auto& g = w.grad();
    torch::Tensor grad = g.defined() ? g.detach().clone() : torch::zeros_like(w);
    return {{"poly_weight", grad * manual_poly_gradients::polyWeightMask(*layer)}};
}

void requireGradsMatch(const std::map<std::string, torch::Tensor>& got,
                       const std::map<std::string, torch::Tensor>& ref) {
    REQUIRE(got.size() == ref.size());
    for (const auto& [name, ref_grad] : ref) {
        const auto& got_grad = got.at(name);
        const double err = (got_grad - ref_grad).norm().item<double>();
        const double scale = ref_grad.norm().item<double>();
        INFO("param=" << name << " |got-ref|=" << err << " |ref|=" << scale);
        INFO("got=" << got_grad << "\nref=" << ref_grad);
        REQUIRE(err <= 1e-5 * scale + 1e-7);
    }
}

using PolyNetProbe = ModelTrainerTestProbe<VanillaPolyNeuralNetImpl>;

// Plain-autograd reference gradients for the current state of fx.net.
std::map<std::string, torch::Tensor> autogradReferenceGrads(ManualGradFixture& fx) {
    ModelTrainer<VanillaPolyNeuralNetImpl> trainer(fx.auto_args.training_args, fx.net.get(), fx.domain.get());
    fx.net->zero_grad(/*set_to_none=*/true);
    auto losses = PolyNetProbe::getLosses(trainer);
    losses.at("total_loss").backward();
    auto ref = snapshotGrads(fx.net);
    fx.net->zero_grad(/*set_to_none=*/true);
    return ref;
}

} // namespace

TEST_CASE("PolyNet manual path keeps the polynomial weight out of the autograd graph", "[trainer][polynet][manual-grad]") {
    for (ProblemCase c : kAllCases) {
        for (bool regularized : {false, true}) {
            const ManualGradOptions opt{regularized, /*truncated=*/false};
            INFO("case=" << caseName(c) << " regularized=" << regularized);
            auto fx = makeManualGradFixture(c, fixtureName("manual_grad_b_not_in_graph", c, opt), opt);
            ModelTrainer<VanillaPolyNeuralNetImpl> trainer(fx.manual_args.training_args, fx.net.get(), fx.domain.get());

            auto losses = PolyNetProbe::getLosses(trainer);
            auto& poly_w = fx.net->getRawPolyWeightParameter();
            std::vector<torch::Tensor> inputs{poly_w};
            for (const auto& p : fx.net->neuralnet->parameters()) inputs.push_back(p);

            const auto grads = torch::autograd::grad({losses.at("total_loss")}, inputs, {},
                                                     /*retain_graph=*/true, /*create_graph=*/false,
                                                     /*allow_unused=*/true);
            CHECK_FALSE(grads[0].defined());
            bool any_nn_grad = false;
            for (size_t i = 1; i < grads.size(); ++i) any_nn_grad = any_nn_grad || grads[i].defined();
            REQUIRE(any_nn_grad);
            // Freezing b is scoped to the loss evaluation; the optimizer still owns it.
            REQUIRE(poly_w.requires_grad());
        }
    }
}

// What the optimizer receives on the manual path, i.e. the lambda-weighted sum of the loss
// terms plus the L1/L2 (and orthogonality) gradients, must equal plain autograd's gradient
// of the total loss, for every parameter. The regularization term itself must equal the
// models' own regularization losses.
TEST_CASE("Manual backward matches plain autograd for every parameter", "[trainer][manual-grad]") {
    for (bool polylayer : {false, true}) {
    for (ProblemCase c : kAllCases) {
        for (bool regularized : {false, true}) {
            for (bool truncated : {false, true}) {
            for (bool with_k : {true, false}) {
                ManualGradOptions opt{regularized, truncated};
                opt.polylayer = polylayer;
                opt.with_k = with_k;
                INFO("model=" << (polylayer ? "polylayer" : "polynn") << " case=" << caseName(c)
                     << " regularized=" << regularized << " truncated=" << truncated << " with_k=" << with_k);
                auto fx = makeManualGradFixture(c, fixtureName("manual_grad_grad_parity", c, opt), opt);
                const DataInputs reg_inputs = c == ProblemCase::Regression ? fx.domain->getTrainData().data
                                                                       : fx.domain->getPDEData().data;

                if (polylayer) {
                    using Probe = ModelTrainerTestProbe<VanillaPolyLayerImpl>;
                    ModelTrainer<VanillaPolyLayerImpl> autograd_trainer(fx.auto_args.training_args, fx.layer.get(), fx.domain.get());
                    fx.layer->zero_grad(/*set_to_none=*/true);
                    auto ref_losses = Probe::getLosses(autograd_trainer);
                    REQUIRE(torch::allclose(ref_losses.at("reg"), fx.layer->getRegularizationLoss(reg_inputs), 1e-6, 1e-6));
                    ref_losses.at("total_loss").backward();
                    const auto ref = snapshotGrads(fx.layer);
                    fx.layer->zero_grad(/*set_to_none=*/true);

                    ModelTrainer<VanillaPolyLayerImpl> trainer(fx.manual_args.training_args, fx.layer.get(), fx.domain.get());
                    auto losses = Probe::getLosses(trainer);
                    Probe::backwardCurrentStep(trainer, losses, losses.at("total_loss"));
                    requireGradsMatch(snapshotGrads(fx.layer), ref);
                    continue;
                }

                const auto ref = autogradReferenceGrads(fx);
                ModelTrainer<VanillaPolyNeuralNetImpl> trainer(fx.manual_args.training_args, fx.net.get(), fx.domain.get());
                auto losses = PolyNetProbe::getLosses(trainer);
                auto expected_reg = fx.net->polylayer->getRegularizationLoss(reg_inputs) +
                                    fx.net->neuralnet->getRegularizationLoss(reg_inputs);
                if (regularized) expected_reg = expected_reg + fx.net->getOrthLossForInputs(reg_inputs);
                REQUIRE(torch::allclose(losses.at("reg").detach(), expected_reg.detach(), 1e-6, 1e-6));
                PolyNetProbe::backwardCurrentStep(trainer, losses, losses.at("total_loss"));
                requireGradsMatch(snapshotGrads(fx.net), ref);
            }
            }
        }
    }
    }
}

TEST_CASE("PolyNet manual polynomial gradient reuses the loss evaluation's residuals", "[trainer][polynet][manual-grad]") {
    // Perturb the targets after the loss evaluation. A backward that reuses the
    // evaluated residuals still matches the reference; one that re-runs the forward
    // pass picks up the perturbed targets and does not.
    for (ProblemCase c : kAllCases) {
        const ManualGradOptions opt{/*regularized=*/true, /*truncated=*/false};
        INFO("case=" << caseName(c));
        auto fx = makeManualGradFixture(c, fixtureName("manual_grad_no_refwd", c, opt), opt);
        const auto ref = autogradReferenceGrads(fx);

        ModelTrainer<VanillaPolyNeuralNetImpl> trainer(fx.manual_args.training_args, fx.net.get(), fx.domain.get());
        auto losses = PolyNetProbe::getLosses(trainer);
        {
            torch::NoGradGuard no_grad;
            fx.target().add_(1.0);
        }
        PolyNetProbe::backwardCurrentStep(trainer, losses, losses.at("total_loss"));
        {
            torch::NoGradGuard no_grad;
            fx.target().sub_(1.0);
        }
        requireGradsMatch(snapshotGrads(fx.net), ref);
    }
}

TEST_CASE("Grad annealing sets the same lambda on the PolyNet manual and autograd paths", "[trainer][polynet][manual-grad]") {
    for (ProblemCase c : kPdeCases) {
    for (bool regularized : {false, true}) {
        for (bool truncated : {false, true}) {
            const ManualGradOptions opt{regularized, truncated,
                                        {"--loss_reweight_scheme=grad", "--lambda_upd_interval=1"}};
            INFO("case=" << caseName(c) << " regularized=" << regularized << " truncated=" << truncated);
            auto fx = makeManualGradFixture(c, fixtureName("manual_grad_grad_anneal", c, opt), opt);

            auto annealed_lambda_bnd = [&](const Args& a) {
                ModelTrainer<VanillaPolyNeuralNetImpl> trainer(a.training_args, fx.net.get(), fx.domain.get());
                torch::optim::Adam optimizer(fx.net->parameters(), torch::optim::AdamOptions(1e-3));
                fx.net->zero_grad(/*set_to_none=*/true);
                auto losses = PolyNetProbe::getLosses(trainer);
                PolyNetProbe::updateTrainingLambdas(trainer, /*epoch=*/1, losses, optimizer);
                return std::make_pair(PolyNetProbe::getLambdaBnd(trainer), PolyNetProbe::getLambdaIc(trainer));
            };
            const auto [autograd_bnd, autograd_ic] = annealed_lambda_bnd(fx.auto_args);
            const auto [manual_bnd, manual_ic] = annealed_lambda_bnd(fx.manual_args);
            // The update must actually move lambda_bnd away from its initial value of 1.
            REQUIRE(autograd_bnd != Catch::Approx(1.0f));
            REQUIRE(manual_bnd == Catch::Approx(autograd_bnd).epsilon(1e-5));
            if (isPeriodicCase(c)) {
                REQUIRE(autograd_ic != Catch::Approx(1.0f));
            }
            REQUIRE(manual_ic == Catch::Approx(autograd_ic).epsilon(1e-5));
        }
    }
    }
}

namespace {

// Each cached dL_k/dW_poly must equal autograd's gradient of that single loss term k
// (masked), taken on a plain-autograd trainer.
template <typename Impl>
void requireCachedTermGradsMatchAutograd(ModelTrainer<Impl>& autograd_trainer,
                                         ModelTrainer<Impl>& manual_trainer,
                                         torch::Tensor& poly_w,
                                         const torch::Tensor& mask,
                                         bool solving_pde) {
    using Probe = ModelTrainerTestProbe<Impl>;
    (void)Probe::getLosses(autograd_trainer);
    const auto& ref_ctx = Probe::getStepContext(autograd_trainer);
    CHECK_FALSE(ref_ctx.manual_poly.active);
    const std::map<std::string, torch::Tensor> ref_terms =
        solving_pde ? ref_ctx.unweighted_pde_losses
                    : std::map<std::string, torch::Tensor>{{"data_loss", ref_ctx.losses.at("data_loss")}};

    (void)Probe::getLosses(manual_trainer);
    const auto& ctx = Probe::getStepContext(manual_trainer);
    REQUIRE(ctx.manual_poly.active);
    REQUIRE(ctx.manual_poly.term_weight_grads.size() == ref_terms.size());
    for (const auto& [key, term] : ref_terms) {
        INFO("term=" << key);
        REQUIRE(ctx.manual_poly.term_weight_grads.count(key) == 1);
        const auto ref = torch::autograd::grad({term}, {poly_w}, {}, /*retain_graph=*/true,
                                               /*create_graph=*/false, /*allow_unused=*/true)[0];
        REQUIRE(ref.defined());
        requireGradsMatch({{key, ctx.manual_poly.term_weight_grads.at(key)}}, {{key, ref * mask}});
    }
}

} // namespace

TEST_CASE("Cached per-term polynomial gradients match autograd of each loss term", "[trainer][manual-grad]") {
    for (bool polylayer : {false, true}) {
        for (ProblemCase c : kAllCases) {
            for (bool regularized : {false, true}) {
                for (bool truncated : {false, true}) {
                    ManualGradOptions opt{regularized, truncated};
                    opt.polylayer = polylayer;
                    INFO("model=" << (polylayer ? "polylayer" : "polynn") << " case=" << caseName(c)
                         << " regularized=" << regularized << " truncated=" << truncated);
                    auto fx = makeManualGradFixture(c, fixtureName("manual_grad_cached_terms", c, opt), opt);
                    const bool solving_pde = c != ProblemCase::Regression;

                    if (polylayer) {
                        ModelTrainer<VanillaPolyLayerImpl> autograd_trainer(fx.auto_args.training_args, fx.layer.get(), fx.domain.get());
                        ModelTrainer<VanillaPolyLayerImpl> manual_trainer(fx.manual_args.training_args, fx.layer.get(), fx.domain.get());
                        requireCachedTermGradsMatchAutograd(autograd_trainer, manual_trainer,
                                                            fx.layer->getRawWeightParameter(),
                                                            manual_poly_gradients::polyWeightMask(*fx.layer),
                                                            solving_pde);
                        CHECK_FALSE(ModelTrainerTestProbe<VanillaPolyLayerImpl>::getStepContext(manual_trainer).manual_poly.orth_weight_grad.defined());
                        continue;
                    }

                    ModelTrainer<VanillaPolyNeuralNetImpl> autograd_trainer(fx.auto_args.training_args, fx.net.get(), fx.domain.get());
                    ModelTrainer<VanillaPolyNeuralNetImpl> manual_trainer(fx.manual_args.training_args, fx.net.get(), fx.domain.get());
                    auto& poly_w = fx.net->getRawPolyWeightParameter();
                    const auto mask = manual_poly_gradients::polyWeightMask(*fx.net);
                    requireCachedTermGradsMatchAutograd(autograd_trainer, manual_trainer, poly_w, mask, solving_pde);

                    const auto& orth_grad = PolyNetProbe::getStepContext(manual_trainer).manual_poly.orth_weight_grad;
                    if (!regularized) {
                        CHECK_FALSE(orth_grad.defined());
                        continue;
                    }
                    REQUIRE(orth_grad.defined());
                    const DataInputs orth_inputs = solving_pde ? fx.domain->getPDEData().data
                                                               : fx.domain->getTrainData().data;
                    const auto ref = torch::autograd::grad({fx.net->getOrthLossForInputs(orth_inputs)}, {poly_w})[0];
                    requireGradsMatch({{"orth_E", orth_grad}}, {{"orth_E", ref * mask}});
                }
            }
        }
    }
}

TEST_CASE("PolyNet polycoeff LBFGS warm start runs on the manual path", "[trainer][polynet][manual-grad]") {
    // The warm start freezes every parameter except the polynomial coefficients, and
    // the manual path also keeps those out of the graph, so the loss has no autograd
    // path at all. The backward must still apply the closed-form gradient.
    for (ProblemCase c : kAllCases) {
        ManualGradOptions opt{/*regularized=*/true, /*truncated=*/false,
                              {"--training_order=lbfgsonly", "--lbfgs_outer_steps=0", "--lbfgs_max_iters_per_step=1",
                               "--polycoeff_lbfgs_init=true", "--polycoeff_lbfgs_init_steps=1",
                               "--polycoeff_lbfgs_init_max_iters_per_step=1"}};
        INFO("case=" << caseName(c));
        auto fx = makeManualGradFixture(c, fixtureName("manual_grad_polycoeff_init", c, opt), opt);
        auto& poly_w = fx.net->getRawPolyWeightParameter();
        const torch::Tensor before = poly_w.detach().clone();

        ModelTrainer<VanillaPolyNeuralNetImpl> trainer(fx.manual_args.training_args, fx.net.get(), fx.domain.get());
        REQUIRE_NOTHROW(trainer.trainModel());

        REQUIRE_FALSE(torch::allclose(poly_w.detach(), before));
        REQUIRE(poly_w.requires_grad());
        for (const auto& p : fx.net->parameters()) REQUIRE(p.requires_grad());
    }
}

// Runs the full trainModel loop on the manual-gradient path for every case, model and
// optimizer: the backward must hand the optimizer a usable closed-form gradient, so the
// polynomial weights move and the loss stays finite.
TEST_CASE("Manual gradient path runs the full training loop for every case", "[trainer][manual-grad]") {
    const std::vector<std::string> adam{"--training_order=adamonly", "--adam_max_epochs=1"};
    const std::vector<std::string> lbfgs{"--training_order=lbfgsonly", "--lbfgs_outer_steps=1",
                                         "--lbfgs_max_iters_per_step=1"};
    for (bool polylayer : {false, true}) {
        for (ProblemCase c : kAllCases) {
            for (const auto* optimizer : {&adam, &lbfgs}) {
                const bool is_adam = optimizer == &adam;
                ManualGradOptions opt{/*regularized=*/false, /*truncated=*/false, *optimizer};
                opt.polylayer = polylayer;
                INFO("model=" << (polylayer ? "polylayer" : "polynn") << " case=" << caseName(c)
                     << " optimizer=" << (is_adam ? "adam" : "lbfgs"));
                auto fx = makeManualGradFixture(c, fixtureName(is_adam ? "manual_grad_train_adam" : "manual_grad_train_lbfgs", c, opt), opt);

                auto run = [&](auto& model, torch::Tensor& poly_w) {
                    using Impl = typename std::remove_reference_t<decltype(model)>::ContainedType;
                    const torch::Tensor before = poly_w.detach().clone();
                    ModelTrainer<Impl> trainer(fx.manual_args.training_args, model.get(), fx.domain.get());
                    REQUIRE_NOTHROW(trainer.trainModel());
                    REQUIRE(std::isfinite(trainer.stats_logger.getFinalLoss()));
                    REQUIRE_FALSE(torch::allclose(poly_w.detach(), before));
                };
                if (polylayer) {
                    run(fx.layer, fx.layer->getRawWeightParameter());
                } else {
                    run(fx.net, fx.net->getRawPolyWeightParameter());
                }
            }
        }
    }
}

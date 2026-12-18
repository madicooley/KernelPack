#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include "solvers/SolverRunner.h"

#include "config/ArgParser.h"
#include "utils/utils.h"

#include "TestDataFixtures.h"
#include "TestSupport.h"

using pann::ModelKind;
using pann::SolverRunContext;
using pann::modelKindFromName;
using pann::runSolver;

namespace {

ArgParser makeParsedArgParser(const std::vector<std::string>& argv_like) {
    std::vector<std::string> storage = argv_like;
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (std::string& s : storage) {
        argv.push_back(const_cast<char*>(s.c_str()));
    }
    ArgParser parser;
    generateMyExperimentArgs(parser);
    parser.parse(static_cast<int>(argv.size()), argv.data());
    return parser;
}

} // namespace

// Test: modelKindFromName maps supported model names
TEST_CASE("modelKindFromName maps supported model names", "[Factory]") {
    REQUIRE(modelKindFromName("neuralnet") == ModelKind::NeuralNet);
    REQUIRE(modelKindFromName("polylayer") == ModelKind::PolyLayer);
    REQUIRE(modelKindFromName("polynn") == ModelKind::PolyNet);
    REQUIRE(modelKindFromName("l2projection") == ModelKind::L2Projection);
}

// Test: modelKindFromName rejects unsupported model names
TEST_CASE("modelKindFromName rejects unsupported model names", "[Factory]") {
    REQUIRE_THROWS_WITH(
        modelKindFromName("unknown_model"),
        Catch::Matchers::ContainsSubstring("Unsupported --model"));
}

// Test: runSolver rejects unsupported model kinds
TEST_CASE("runSolver rejects unsupported model kinds", "[Factory]") {
    Args args;
    ArgParser parser;
    REQUIRE_THROWS_AS(runSolver(static_cast<ModelKind>(999), args, torch::kCPU, torch::kFloat32, parser, SolverRunContext{}),
                      std::invalid_argument);
}

// Without run_solver, each model loads data (and builds its basis) but does not train.
// Test: runSolver executes the load-only path for every model
TEST_CASE("runSolver executes the load-only path for every model", "[Factory]") {
    const auto root = makeTempRoot("factory_runner_paths");
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeForwardPDEFixtureDir(datadir / "data");
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    SECTION("NeuralNet runner") {
        auto argv = makeBaseArgv(datadir_str, "neuralnet", "factory_neuralnet");
        auto args = parseArgs(argv);
        ArgParser parser = makeParsedArgParser(argv);
        SolverRunContext ctx{
            datadir_str,
            "forwardpde",
            "factory_neuralnet",
            "",
            false,
            false,
            false
        };
        REQUIRE_NOTHROW(runSolver(ModelKind::NeuralNet, args, torch::kCPU, torch::kFloat32, parser, ctx));
    }

    SECTION("PolyLayer runner") {
        auto argv = makeBaseArgv(datadir_str, "polylayer", "factory_polylayer");
        argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
        auto args = parseArgs(argv);
        ArgParser parser = makeParsedArgParser(argv);
        SolverRunContext ctx{
            datadir_str,
            "forwardpde",
            "factory_polylayer",
            "",
            false,
            false,
            false
        };
        REQUIRE_NOTHROW(runSolver(ModelKind::PolyLayer, args, torch::kCPU, torch::kFloat32, parser, ctx));
    }

    SECTION("PolyNet runner") {
        auto argv = makeBaseArgv(datadir_str, "polynn", "factory_polynet");
        argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
        auto args = parseArgs(argv);
        ArgParser parser = makeParsedArgParser(argv);
        SolverRunContext ctx{
            datadir_str,
            "forwardpde",
            "factory_polynet",
            "",
            false,
            false,
            false
        };
        REQUIRE_NOTHROW(runSolver(ModelKind::PolyNet, args, torch::kCPU, torch::kFloat32, parser, ctx));
    }

    SECTION("L2Projection runner") {
        auto argv = makeBaseArgv(datadir_str, "l2projection", "factory_l2projection");
        argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
        auto args = parseArgs(argv);
        ArgParser parser = makeParsedArgParser(argv);
        SolverRunContext ctx{
            datadir_str,
            "forwardpde",
            "factory_l2projection",
            "",
            false,
            false,
            false
        };
        REQUIRE_NOTHROW(runSolver(ModelKind::L2Projection, args, torch::kCPU, torch::kFloat32, parser, ctx));
    }
}

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <fstream>

#include "TestSupport.h"
#include "TestDataFixtures.h"

#include "utils/utils.h"
#include "config/ArgParser.h"
#include "data/LoadedDomain.h"
#include "models/CustomNet.h"
#include "training/Trainer.h"
#include "models/NeuralNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "solvers/TrainedSolver.h"

// Test: DomainSolver probe throws with missing datadir
TEST_CASE("DomainSolver probe throws with missing datadir", "[solver]") {
    const auto root = makeTempRoot("std_solver_missing_datadir");
    const std::string datadir_str = (root / "does_not_exist").string() + "/";

    auto args = parseArgs(makeBaseArgv(datadir_str, "neuralnet", "std_solver_missing_datadir"));
    DomainSolverProbe probe(args.domain_args, args.seed, torch::kCPU, torch::kFloat32);

    REQUIRE_THROWS_WITH(
        probe.loadDomainsFromFile(datadir_str),
        Catch::Matchers::ContainsSubstring("Failed to list data directory"));
}

// Test: StandardNetSolver loadModel throws for missing model path
TEST_CASE("StandardNetSolver loadModel throws for missing model path", "[solver]") {
    const auto root = makeTempRoot("std_solver_missing_model");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto args = parseArgs(makeBaseArgv(datadir_str, "neuralnet", "std_solver_missing_model"));
    StandardNetSolver solver(args, torch::kCPU, torch::kFloat32);

    REQUIRE_THROWS(solver.loadModel((root / "does_not_exist.pt").string()));
}

// Test: PolyLayerSolver can save all configured polynomial/domain tensors into one .pt bundle
TEST_CASE("PolyLayerSolver saves polynomial basis bundle when requested", "[solver]") {
    const auto root = makeTempRoot("polylayer_solver_save_poly_bases");
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeForwardPDEFixtureDir(datadir / "data");
    writeTotalDegreeIndicesD2M2(inds_dir);
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polylayer", "polylayer_solver_save_poly_bases");
    argv.push_back("--totaldegree_inds_dir=" + inds_dir.string());
    argv.push_back("--save_poly_bases=true");
    auto args = parseArgs(argv);

    const auto bundle_dir = datadir / "poly_bases";
    std::filesystem::remove_all(bundle_dir);
    PolyLayerSolver solver(args, torch::kCPU, torch::kFloat32);
    solver.loadDomainsFromFile(datadir_str);
    REQUIRE_NOTHROW(solver.setPolyBasis(args, datadir_str, /*saveBases=*/true));

    REQUIRE(std::filesystem::is_directory(bundle_dir));
    auto entry = std::filesystem::directory_iterator(bundle_dir);
    REQUIRE(entry != std::filesystem::directory_iterator{});
    const auto bundle_path = entry->path();
    REQUIRE(bundle_path.extension() == ".pt");
    REQUIRE(bundle_path.filename().string().find(
        "poly_bases_polylayer_pde-poisson_test-test5_ell-2_") == 0);
    REQUIRE(++entry == std::filesystem::directory_iterator{});

    std::ifstream in(bundle_path, std::ios::binary);
    REQUIRE(in.is_open());
    const std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    auto ivalue = torch::pickle_load(bytes);
    auto bundle = ivalue.to<c10::Dict<std::string, torch::Tensor>>();
    REQUIRE(bundle.find("data/XcolTrain") != bundle.end());
    REQUIRE(bundle.find("data/XTest") != bundle.end());
    REQUIRE(bundle.find("basis/P_col") != bundle.end());
    REQUIRE(bundle.find("meta/basis_indices") != bundle.end());
    REQUIRE(bundle.find("meta/domain_bounds") != bundle.end());
}

// Test: PolyLayerSolver throws when totaldegree_inds_dir does not exist
TEST_CASE("PolyLayerSolver throws when totaldegree_inds_dir does not exist", "[solver]") {
    const auto root = makeTempRoot("polylayer_missing_inds");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polylayer", "polylayer_missing_inds");
    argv.push_back("--totaldegree_inds_dir=" + (root / "missing_inds").string());
    auto args = parseArgs(argv);

    PolyLayerSolver solver(args, torch::kCPU, torch::kFloat32);
    solver.loadDomainsFromFile(datadir_str);
    REQUIRE_THROWS_WITH(
        solver.setPolyBasis(args, datadir_str, /*saveBases=*/false),
        Catch::Matchers::ContainsSubstring("Failed to open total-degree index file"));
}

// Test: PolyLayerSolver rejects mismatched model architecture
TEST_CASE("PolyLayerSolver rejects mismatched model architecture", "[solver]") {
    const auto root = makeTempRoot("polylayer_wrong_arch");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto args = parseArgs(makeBaseArgv(datadir_str, "neuralnet", "polylayer_wrong_arch"));
    PolyLayerSolver solver(args, torch::kCPU, torch::kFloat32);
    solver.loadDomainsFromFile(datadir_str);

    REQUIRE_THROWS_WITH(
        solver.setPolyBasis(args, datadir_str, /*saveBases=*/false),
        Catch::Matchers::ContainsSubstring("Expected PolyLayerArgs"));
}

// Test: PolyNetSolver rejects mismatched model architecture
TEST_CASE("PolyNetSolver rejects mismatched model architecture", "[solver]") {
    const auto root = makeTempRoot("polynet_wrong_arch");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto args = parseArgs(makeBaseArgv(datadir_str, "neuralnet", "polynet_wrong_arch"));
    PolyNetSolver solver(args, torch::kCPU, torch::kFloat32);
    solver.loadDomainsFromFile(datadir_str);

    REQUIRE_THROWS_WITH(
        solver.setPolyBasis(args, datadir_str, /*saveBases=*/false),
        Catch::Matchers::ContainsSubstring("Expected PolyNetArgs"));
}

// Test: PolyNetSolver loadModel throws for missing model path
TEST_CASE("PolyNetSolver loadModel throws for missing model path", "[solver]") {
    const auto root = makeTempRoot("polynet_solver_missing_model");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data");
    const std::string datadir_str = datadir.string() + "/";

    auto argv = makeBaseArgv(datadir_str, "polynn", "polynet_solver_missing_model");
    auto args = parseArgs(argv);
    PolyNetSolver solver(args, torch::kCPU, torch::kFloat32);

    REQUIRE_THROWS(solver.loadModel((root / "does_not_exist.pt").string()));
}


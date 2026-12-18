#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <cmath>
#include <limits>
#include <map>

#include "utils/utils.h"
#include <torch/script.h>

#include "data/LoadedDomain.h"
#include "TestDataFixtures.h"
#include "TestSupport.h"

namespace {

LoadedPDEDomain makeDefaultDomain(int ncol = 1) {
    return LoadedPDEDomain(/*dim=*/2, /*Ncol=*/ncol, /*Nbnd=*/1, /*Ntest=*/1, /*Nic=*/1,
                           /*test_func=*/"test5",
                           /*pde_problem=*/"poisson",
                           /*bnd_typ=*/"dirichlet",
                           /*point_sampling=*/"equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           {{-1.0, 1.0}, {-1.0, 1.0}},
                           /*input_norm_type=*/"none",
                           torch::kCPU, torch::kFloat32);
}

LoadedPDEDomain makeDomainWithNorm(const std::string& norm, int ncol = 2) {
    return LoadedPDEDomain(/*dim=*/2, /*Ncol=*/ncol, /*Nbnd=*/ncol, /*Ntest=*/ncol, /*Nic=*/ncol,
                           /*test_func=*/"test5",
                           /*pde_problem=*/"poisson",
                           /*bnd_typ=*/"dirichlet",
                           /*point_sampling=*/"equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           {{-1.0, 1.0}, {-1.0, 1.0}},
                           norm,
                           torch::kCPU, torch::kFloat32);
}

void writeForwardPDEPeriodicFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 2) {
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

void writeForwardPDEInitialCondFixtureDir(const std::filesystem::path& loader_dir, std::uint32_t ncol = 2) {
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

} // namespace

// Test: LoadedPDEDomain loads minimal fixture and serves data bundles
TEST_CASE("LoadedPDEDomain loads minimal fixture and serves data bundles", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data");

    auto domain = makeDefaultDomain(/*ncol=*/1);
    domain.loadDomainsFromFile(datadir.string() + "/");

    auto pde_data = domain.getPDEData();
    auto bnd_data = domain.getBndData();
    auto test_data = domain.getTestData();

    REQUIRE(pde_data.data.X != nullptr);
    REQUIRE(bnd_data.data.X != nullptr);
    REQUIRE(test_data.data.X != nullptr);
    REQUIRE(domain.getNcol() == 1);
}

// Test: LoadedPDEDomain throws when a required tensor file is missing
TEST_CASE("LoadedPDEDomain throws when a required tensor file is missing", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_missing_tensor");
    const auto datadir = root / "data";
    const auto loader_dir = datadir / "data";
    writeForwardPDEFixtureDir(loader_dir);

    const auto ftrain = loader_dir /
        "fixture_pdeproblem-poisson_tstfunc-test5_bndtyp-dirichlet_smpl-equispaced_domtyp-box_N-1_fTrain.pt";
    REQUIRE(std::filesystem::exists(ftrain));
    std::filesystem::remove(ftrain);

    auto domain = makeDefaultDomain(/*ncol=*/1);
    REQUIRE_THROWS_WITH(
        domain.loadDomainsFromFile(datadir.string() + "/"),
        Catch::Matchers::ContainsSubstring("Missing required domain tensors") &&
        Catch::Matchers::ContainsSubstring("fTrain"));
}

// Test: LoadedPDEDomain throws when Ncol does not match fixture suffix
TEST_CASE("LoadedPDEDomain throws when Ncol does not match fixture suffix", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_ncol_mismatch");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data", /*ncol=*/2);

    auto domain = makeDefaultDomain(/*ncol=*/1);
    REQUIRE_THROWS_WITH(
        domain.loadDomainsFromFile(datadir.string() + "/"),
        Catch::Matchers::ContainsSubstring("Missing required domain tensors"));
}

// Test: LoadedPDEDomain throws when data directory is missing
TEST_CASE("LoadedPDEDomain throws when data directory is missing", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_missing_dir");
    const auto datadir = root / "does_not_exist";

    auto domain = makeDefaultDomain(/*ncol=*/1);
    REQUIRE_THROWS_WITH(
        domain.loadDomainsFromFile(datadir.string() + "/"),
        Catch::Matchers::ContainsSubstring("Failed to list data directory"));
}

// Test: LoadedPDEDomain supports normalization modes and fallback behavior
TEST_CASE("LoadedPDEDomain supports normalization modes and fallback behavior", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_norm_modes");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data", /*ncol=*/2);
    const auto datadir_str = datadir.string() + "/";

    SECTION("minmax sets deterministic domain-bound stats") {
        auto domain = makeDomainWithNorm("minmax", /*ncol=*/2);
        domain.loadDomainsFromFile(datadir_str);
        REQUIRE(domain.getInputNormMean().numel() == 2);
        REQUIRE(domain.getInputNormStd().numel() == 2);
        REQUIRE(domain.getInputNormMean()[0].item<float>() == 0.0f);
        REQUIRE(domain.getInputNormMean()[1].item<float>() == 0.0f);
        REQUIRE(domain.getInputNormStd()[0].item<float>() == 1.0f);
        REQUIRE(domain.getInputNormStd()[1].item<float>() == 1.0f);
    }

    SECTION("standardize sets finite stats from loaded data") {
        auto domain = makeDomainWithNorm("standardize", /*ncol=*/2);
        domain.loadDomainsFromFile(datadir_str);
        REQUIRE(domain.getInputNormMean().numel() == 2);
        REQUIRE(domain.getInputNormStd().numel() == 2);
        REQUIRE(torch::isfinite(domain.getInputNormMean()).all().item<bool>());
        REQUIRE(torch::isfinite(domain.getInputNormStd()).all().item<bool>());
    }

    SECTION("unknown normalization falls back to zeros/ones") {
        auto domain = makeDomainWithNorm("unsupported_norm", /*ncol=*/2);
        domain.loadDomainsFromFile(datadir_str);
        REQUIRE(torch::allclose(domain.getInputNormMean(), torch::zeros_like(domain.getInputNormMean())));
        REQUIRE(torch::allclose(domain.getInputNormStd(), torch::ones_like(domain.getInputNormStd())));
    }

    SECTION("standardize with no loaded tensors falls back to zeros/ones") {
        auto domain = makeDomainWithNorm("standardize", /*ncol=*/2);
        domain.setNormalizationStats();
        REQUIRE(torch::allclose(domain.getInputNormMean(), torch::zeros_like(domain.getInputNormMean())));
        REQUIRE(torch::allclose(domain.getInputNormStd(), torch::ones_like(domain.getInputNormStd())));
    }
}

// Test: LoadedPDEDomain batch APIs handle explicit and random batching
TEST_CASE("LoadedPDEDomain batch APIs handle explicit and random batching", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_batching");
    const auto datadir = root / "data";
    writeForwardPDEFixtureDir(datadir / "data", /*ncol=*/3);

    auto domain = makeDefaultDomain(/*ncol=*/3);
    domain.loadDomainsFromFile(datadir.string() + "/");

    domain.setRandomCollocationBatch(/*batch_size=*/1, /*shuffle=*/false);
    REQUIRE(domain.getColNodes().size(0) == 1);
    REQUIRE(domain.getPDESolution().size(0) == 1);

    domain.setRandomCollocationBatch(/*batch_size=*/0, /*shuffle=*/false);
    REQUIRE(domain.getColNodes().size(0) == 3);
    REQUIRE(domain.getPDESolution().size(0) == 3);

    REQUIRE_THROWS_WITH(
        domain.setBatchIndices(torch::Tensor()),
        Catch::Matchers::ContainsSubstring("Batch indices must be defined"));
}

// Test: LoadedPDEDomain periodic basis wiring exposes derivative and K pointers
TEST_CASE("LoadedPDEDomain periodic basis wiring exposes derivative and K pointers", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_periodic_basis");
    const auto datadir = root / "data";
    writeForwardPDEPeriodicFixtureDir(datadir / "data", /*ncol=*/2);

    LoadedPDEDomain domain(/*dim=*/2, /*Ncol=*/2, /*Nbnd=*/2, /*Ntest=*/2, /*Nic=*/0,
                           /*test_func=*/"test5",
                           /*pde_problem=*/"poisson",
                           /*bnd_typ=*/"periodic",
                           /*point_sampling=*/"equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           {{-1.0, 1.0}, {-1.0, 1.0}},
                           /*input_norm_type=*/"none",
                           torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir.string() + "/");

    auto mk = [](std::int64_t n, std::int64_t m, float v) {
        return torch::full({n, m}, v, torch::TensorOptions().dtype(torch::kFloat32));
    };
    std::map<std::string, torch::Tensor> basis{
        {"P_col", mk(2, 2, 1.0f)},
        {"K_col", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_pde", mk(2, 2, 0.0f)},
        {"P_test", mk(2, 2, 1.0f)},
        {"P_bnd_min", mk(2, 2, -1.0f)},
        {"P_bnd_max", mk(2, 2, 1.0f)},
        {"K_bnd_min", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"K_bnd_max", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_bnd_min_d1", mk(2, 2, 1.0f)},
        {"P_bnd_max_d1", mk(2, 2, 2.0f)}
    };
    domain.setPolyBasis(std::move(basis));

    auto bnd_a = domain.getBndData_A();
    auto bnd_b = domain.getBndData_B();
    auto pde_data = domain.getPDEData();

    // dim 2: coordinate 0 is time, so only dimension 1 is periodic.
    REQUIRE(bnd_a.data.K != nullptr);
    REQUIRE(bnd_a.periodic_deriv_dims == std::vector<int>{1});
    REQUIRE(bnd_a.periodic_P_dx.size() == 1);
    REQUIRE(bnd_a.periodic_P_dx[0]->allclose(torch::full({2, 2}, 1.0f)));

    REQUIRE(bnd_b.data.K != nullptr);
    REQUIRE(bnd_b.periodic_deriv_dims == std::vector<int>{1});
    REQUIRE(bnd_b.periodic_P_dx.size() == 1);
    REQUIRE(bnd_b.periodic_P_dx[0]->allclose(torch::full({2, 2}, 2.0f)));

    REQUIRE(pde_data.data.K != nullptr);
    REQUIRE(pde_data.P_pde != nullptr);
}

// Test: LoadedPDEDomain periodic basis access fails fast when required derivative basis is missing
TEST_CASE("LoadedPDEDomain periodic basis access fails fast when required derivative basis is missing", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_periodic_basis_missing_required");
    const auto datadir = root / "data";
    writeForwardPDEPeriodicFixtureDir(datadir / "data", /*ncol=*/2);

    LoadedPDEDomain domain(/*dim=*/2, /*Ncol=*/2, /*Nbnd=*/2, /*Ntest=*/2, /*Nic=*/0,
                           /*test_func=*/"test5",
                           /*pde_problem=*/"poisson",
                           /*bnd_typ=*/"periodic",
                           /*point_sampling=*/"equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           {{-1.0, 1.0}, {-1.0, 1.0}},
                           /*input_norm_type=*/"none",
                           torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir.string() + "/");

    auto mk = [](std::int64_t n, std::int64_t m, float v) {
        return torch::full({n, m}, v, torch::TensorOptions().dtype(torch::kFloat32));
    };
    std::map<std::string, torch::Tensor> basis{
        {"P_col", mk(2, 2, 1.0f)},
        {"K_col", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_pde", mk(2, 2, 0.0f)},
        {"P_test", mk(2, 2, 1.0f)},
        {"P_bnd_min", mk(2, 2, -1.0f)},
        {"P_bnd_max", mk(2, 2, 1.0f)},
        {"K_bnd_min", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"K_bnd_max", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_bnd_max_d1", mk(2, 2, 1.0f)}
    };
    domain.setPolyBasis(std::move(basis));

    REQUIRE_THROWS_WITH(
        domain.getBndData_A(),
        Catch::Matchers::ContainsSubstring("Missing periodic basis: P_bnd_min_d1"));
    REQUIRE_NOTHROW(domain.getBndData_B());
}

// Test: LoadedPDEDomain dirichlet basis wiring covers IC/train/PDE K paths
TEST_CASE("LoadedPDEDomain dirichlet basis wiring covers IC/train/PDE K paths", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_dirichlet_basis");
    const auto datadir = root / "data";
    writeForwardPDEInitialCondFixtureDir(datadir / "data", /*ncol=*/2);

    LoadedPDEDomain domain(/*dim=*/2, /*Ncol=*/2, /*Nbnd=*/2, /*Ntest=*/2, /*Nic=*/2,
                           /*test_func=*/"test5",
                           /*pde_problem=*/"poisson",
                           /*bnd_typ=*/"dirichlet",
                           /*point_sampling=*/"equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/true,
                           {{-1.0, 1.0}, {-1.0, 1.0}},
                           /*input_norm_type=*/"none",
                           torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir.string() + "/");

    auto mk = [](std::int64_t n, std::int64_t m, float v) {
        return torch::full({n, m}, v, torch::TensorOptions().dtype(torch::kFloat32));
    };
    std::map<std::string, torch::Tensor> basis{
        {"P_col", mk(2, 2, 1.0f)},
        {"K_col", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_pde", mk(2, 2, 0.0f)},
        {"P_bnd", mk(2, 2, 1.0f)},
        {"K_bnd", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_ic", mk(2, 2, 1.0f)},
        {"K_ic", torch::ones({2}, torch::TensorOptions().dtype(torch::kFloat32))},
        {"P_test", mk(2, 2, 1.0f)}
    };
    domain.setPolyBasis(std::move(basis));

    auto train = domain.getTrainData();
    auto bnd = domain.getBndData();
    auto ic = domain.getICData();
    auto pde = domain.getPDEData();
    auto test = domain.getTestData();

    REQUIRE(train.data.K != nullptr);
    REQUIRE(bnd.data.K != nullptr);
    REQUIRE(ic.data.K != nullptr);
    REQUIRE(pde.data.K != nullptr);
    REQUIRE(test.data.P.basis != nullptr);

    domain.updateICDataForTesting(torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.updateICSolnForTesting(torch::zeros({2, 1}, torch::TensorOptions().dtype(torch::kFloat32)));
    auto updated_ic = domain.getICData();
    REQUIRE(updated_ic.data.X->requires_grad());
    REQUIRE_FALSE(updated_ic.u->requires_grad());
}

// Regression mini-batches must slice inputs, basis, K and targets with the same rows,
// and must not require fTrain (the bundled regression datasets have none).
// Test: LoadedPDEDomain regression batches keep inputs, basis and targets aligned
TEST_CASE("LoadedPDEDomain regression batches keep inputs, basis and targets aligned", "[loadeddomain]") {
    const auto root = makeTempRoot("loaded_domain_regression_batch");
    const auto datadir = root / "data";
    writeDistinctRegressionFixtureDir(datadir / "data", /*ncol=*/3);

    LoadedPDEDomain domain(/*dim=*/2, /*Ncol=*/3, /*Nbnd=*/3, /*Ntest=*/3, /*Nic=*/0,
                           /*test_func=*/"test4",
                           /*pde_problem=*/"none",
                           /*bnd_typ=*/"none",
                           /*point_sampling=*/"equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           {{-1.0, 1.0}, {-1.0, 1.0}},
                           /*input_norm_type=*/"none",
                           torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir.string() + "/");

    const auto opts = torch::TensorOptions().dtype(torch::kFloat32);
    std::map<std::string, torch::Tensor> basis{
        {"P_col", torch::tensor({{1.0f, 0.0f}, {2.0f, 0.5f}, {3.0f, 1.0f}}, opts)},
        {"K_col", torch::tensor({0.1f, 0.2f, 0.3f}, opts)},
        {"P_test", torch::tensor({{1.0f, 0.0f}, {2.0f, 0.5f}, {3.0f, 1.0f}}, opts)}
    };
    domain.setPolyBasis(std::move(basis));

    REQUIRE_NOTHROW(domain.setBatchIndices(torch::tensor({2, 0}, torch::kLong)));
    auto train = domain.getTrainData();

    REQUIRE(torch::equal(*train.data.X, torch::tensor({{2.0f, -2.0f}, {0.0f, 0.0f}}, opts)));
    REQUIRE(torch::equal(*train.u, torch::tensor({{12.0f}, {10.0f}}, opts)));
    REQUIRE(torch::equal(*train.data.P.basis, torch::tensor({{3.0f, 1.0f}, {1.0f, 0.0f}}, opts)));
    REQUIRE(torch::equal(*train.data.K, torch::tensor({0.3f, 0.1f}, opts)));

    domain.clearBatch();
    auto full = domain.getTrainData();
    REQUIRE(full.data.X->size(0) == 3);
    REQUIRE(full.u->size(0) == 3);
    REQUIRE(full.data.P.basis->size(0) == 3);
}

namespace {

// A fresh fixture root: makeTempRoot reuses directories, and stale files would change what matches.
std::filesystem::path freshRoot(const std::string& name) {
    const auto root = std::filesystem::temp_directory_path() / "pann_smoke_tests" / name;
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root / "data");
    return root;
}

// One poisson/dirichlet dataset whose every tensor is filled with `fill`, written as
// <prefix>_N-<ncol>_<typ>.pt (test files use `test_tag`, e.g. "_N-50" or "").
void writePoissonSet(const std::filesystem::path& dir, const std::string& prefix, std::uint32_t ncol,
                     double fill, const std::string& test_tag = "") {
    const std::string n = "_N-" + std::to_string(ncol);
    writeMatrixFixture(dir / (prefix + n + "_XcolTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, fill));
    writeMatrixFixture(dir / (prefix + n + "_fTrain.pt"),    ncol, 1, std::vector<double>(ncol, fill));
    writeMatrixFixture(dir / (prefix + n + "_XbndTrain.pt"), ncol, 2, std::vector<double>(2 * ncol, fill));
    writeMatrixFixture(dir / (prefix + n + "_uTrain.pt"),    ncol, 1, std::vector<double>(ncol, fill));
    writeMatrixFixture(dir / (prefix + test_tag + "_XTest.pt"), 1, 2, {fill, fill});
    writeMatrixFixture(dir / (prefix + test_tag + "_uTest.pt"), 1, 1, {fill});
}

const std::string kPoissonPrefix =
    "fixture_pdeproblem-poisson_tstfunc-test5_bndtyp-dirichlet_smpl-equispaced_domtyp-box";

} // namespace

// Test: parseDataFilename splits key-value tags and keeps underscores inside values
TEST_CASE("parseDataFilename splits key-value tags and keeps underscores inside values", "[loadeddomain]") {
    const auto ks = parseDataFilename(
        "data_pdeproblem-kuramoto_sivashinsky_tstfunc-test8_bndtyp-periodic_smpl-equispaced"
        "_domtyp-box_minval--1.0_maxval-1.00_fold-10_N-1024_XcolTrain");
    REQUIRE(ks.data_typ == "XcolTrain");
    REQUIRE(*ks.find("pdeproblem") == "kuramoto_sivashinsky");
    REQUIRE(*ks.find("tstfunc") == "test8");
    REQUIRE(*ks.find("minval") == "-1.0");
    REQUIRE(*ks.find("fold") == "10");
    REQUIRE(*ks.find("N") == "1024");
    REQUIRE(ks.find("dim") == nullptr);
}

// Tags must match exactly. With substring matching "N-1" also matched "N-10", and the
// file read last (in unspecified directory order) silently won.
// Test: LoadedPDEDomain matches the collocation count exactly
TEST_CASE("LoadedPDEDomain matches the collocation count exactly", "[loadeddomain]") {
    const auto root = freshRoot("loaded_domain_exact_n");
    writePoissonSet(root / "data", kPoissonPrefix, /*ncol=*/1, /*fill=*/1.0, "_N-7");
    // Same settings with N-10: shares the "N-1" prefix. Its test files carry a different tag.
    writePoissonSet(root / "data", kPoissonPrefix, /*ncol=*/10, /*fill=*/10.0, "_N-8");
    std::filesystem::remove(root / "data" / (kPoissonPrefix + "_N-8_XTest.pt"));
    std::filesystem::remove(root / "data" / (kPoissonPrefix + "_N-8_uTest.pt"));

    auto domain = makeDefaultDomain(/*ncol=*/1);
    domain.loadDomainsFromFile(root.string() + "/");
    REQUIRE(domain.getNcol() == 1);
    REQUIRE(domain.getColNodes().allclose(torch::ones({1, 2})));
    REQUIRE(domain.getBndSolution().allclose(torch::ones({1, 1})));

    // Order-independent check: with fTrain present only for N-10, N-1 must report it missing.
    std::filesystem::remove(root / "data" / (kPoissonPrefix + "_N-1_fTrain.pt"));
    auto missing_f = makeDefaultDomain(/*ncol=*/1);
    REQUIRE_THROWS_WITH(missing_f.loadDomainsFromFile(root.string() + "/"),
                        Catch::Matchers::ContainsSubstring("Missing required domain tensors: fTrain"));
}

// Test: LoadedPDEDomain rejects several files matching the same data type
TEST_CASE("LoadedPDEDomain rejects several files matching the same data type", "[loadeddomain]") {
    SECTION("two test sets") {
        const auto root = freshRoot("loaded_domain_duplicate_test_files");
        writePoissonSet(root / "data", kPoissonPrefix, 1, 1.0, "_N-50");
        writeMatrixFixture(root / "data" / (kPoissonPrefix + "_N-60_XTest.pt"), 1, 2, {2.0, 2.0});
        auto domain = makeDefaultDomain(1);
        REQUIRE_THROWS_WITH(domain.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("Several data files match") &&
                            Catch::Matchers::ContainsSubstring("'XTest'"));
    }

    SECTION("folds: fold_id selects exactly one, and no fold_id is ambiguous") {
        const auto root = freshRoot("loaded_domain_folds");
        writePoissonSet(root / "data", kPoissonPrefix + "_fold-1", 1, 1.0);
        writePoissonSet(root / "data", kPoissonPrefix + "_fold-10", 1, 10.0);

        auto fold1 = makeDefaultDomain(1);
        fold1.setFoldId(1);
        fold1.loadDomainsFromFile(root.string() + "/");
        REQUIRE(fold1.getColNodes().allclose(torch::ones({1, 2})));

        auto any_fold = makeDefaultDomain(1);
        REQUIRE_THROWS_WITH(any_fold.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("Several data files match") &&
                            Catch::Matchers::ContainsSubstring("--fold_id"));
    }
}

// Regression needs its targets at load time, and getters report a missing tensor by name
// instead of inserting an empty one.
// Test: LoadedPDEDomain reports missing tensors by name
TEST_CASE("LoadedPDEDomain reports missing tensors by name", "[loadeddomain]") {
    SECTION("regression without uTrain fails at load time") {
        const auto root = freshRoot("loaded_domain_regression_missing_u");
        writeDistinctRegressionFixtureDir(root / "data", 3);
        std::filesystem::remove(root / "data" /
            "fixture_pdeproblem-none_tstfunc-test4_bndtyp-none_smpl-equispaced_domtyp-box_N-3_uTrain.pt");
        LoadedPDEDomain domain(2, 3, 1, 3, 1, "test4", "none", "none", "equispaced",
                               false, false, {{-1.0, 1.0}, {-1.0, 1.0}}, "none", torch::kCPU, torch::kFloat32);
        REQUIRE_THROWS_WITH(domain.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("Missing required domain tensors: uTrain"));
    }

    SECTION("a getter for data that was never loaded throws with its name") {
        const auto root = freshRoot("loaded_domain_missing_getter");
        writeForwardPDEFixtureDir(root / "data", 1);
        auto domain = makeDefaultDomain(1);
        domain.loadDomainsFromFile(root.string() + "/");
        REQUIRE_THROWS_WITH(domain.getICNodes(), Catch::Matchers::ContainsSubstring("no 'XicTrain' tensor"));
        REQUIRE_THROWS_WITH(domain.getBndNodesA(), Catch::Matchers::ContainsSubstring("no 'XbndTrainMin' tensor"));
    }
}

// Every shipped experiment config must find exactly one file per tensor in its bundled data.
// Test: LoadedPDEDomain loads the bundled data for every shipped experiment config
TEST_CASE("LoadedPDEDomain loads the bundled data for every shipped experiment config", "[loadeddomain]") {
    const auto experiments = std::filesystem::path(PANN_SOURCE_DIR) / "experiments";
    int n_configs = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(experiments)) {
        if (entry.path().extension() != ".json") continue;
        const auto test_dir = entry.path().parent_path().parent_path();  // experiments/testN/
        INFO(entry.path().string());
        std::vector<std::string> argv = {"pann_cli", "--config=" + entry.path().string(),
                                         "--datadir=" + test_dir.string() + "/", "--expid=bundled_data_check"};
        if (test_dir.filename() == "test4") argv.push_back("--fold_id=0");  // the runner sweeps folds
        const Args args = parseArgs(argv);
        const auto& d = args.domain_args;
        LoadedPDEDomain domain(d.dim, d.Ncol_pts, d.Nbnd_pts, d.Ntest_pts, d.Nic_pts, d.test_func,
                               d.pde_problem, d.bnd_typ, d.point_sampling, d.homogeneous_pde,
                               d.initial_cond, d.domain_bounds, d.input_norm_type, torch::kCPU, torch::kFloat64);
        domain.setFoldId(d.fold_id);
        REQUIRE_NOTHROW(domain.loadDomainsFromFile(test_dir.string() + "/"));
        // The N- tag (and Ncol_pts) must be the real row count.
        REQUIRE(domain.getNcol() == d.Ncol_pts);
        REQUIRE(domain.getTestingNodes().size(0) == domain.getTestingSolution().size(0));
        ++n_configs;
    }
    REQUIRE(n_configs == 16);
}

// Only training coordinates require gradients; targets and the test set do not.
// Test: LoadedPDEDomain marks only training coordinates as requiring gradients
TEST_CASE("LoadedPDEDomain marks only training coordinates as requiring gradients", "[loadeddomain]") {
    SECTION("dirichlet") {
        const auto root = freshRoot("loaded_domain_requires_grad_dirichlet");
        writeForwardPDEFixtureDir(root / "data", 1);
        auto domain = makeDefaultDomain(1);
        domain.loadDomainsFromFile(root.string() + "/");
        REQUIRE(domain.getColNodes().requires_grad());
        REQUIRE(domain.getBndNodes().requires_grad());
        REQUIRE_FALSE(domain.getBndSolution().requires_grad());
        REQUIRE_FALSE(domain.getPDESolution().requires_grad());
        REQUIRE_FALSE(domain.getTestingNodes().requires_grad());
        REQUIRE_FALSE(domain.getTestingSolution().requires_grad());
    }
    SECTION("periodic with initial condition") {
        const auto root = freshRoot("loaded_domain_requires_grad_periodic_ic");
        writeKdvFixtureDir(root / "data", 2);
        LoadedPDEDomain domain(2, 2, 2, 2, 2, "test7", "kdv", "periodic", "equispaced",
                               /*homogeneous_pde=*/false, /*initial_cond=*/true,
                               {{0.0, 1.0}, {-1.0, 1.0}}, "none", torch::kCPU, torch::kFloat32);
        domain.loadDomainsFromFile(root.string() + "/");
        REQUIRE(domain.getBndNodesA().requires_grad());
        REQUIRE(domain.getBndNodesB().requires_grad());
        REQUIRE(domain.getICNodes().requires_grad());
        REQUIRE_FALSE(domain.getICData().u->requires_grad());
        REQUIRE_FALSE(domain.getPDESolution().requires_grad());
    }
}

// "uTrain" is the Dirichlet values for a PDE and the regression targets for regression.
// Each must have one row per coordinate row; a mismatch used to broadcast into a wrong loss.
// Test: LoadedPDEDomain rejects targets that do not line up with their coordinates
TEST_CASE("LoadedPDEDomain rejects targets that do not line up with their coordinates", "[loadeddomain]") {
    SECTION("regression: uTrain against XcolTrain") {
        const auto root = freshRoot("loaded_domain_rows_regression");
        writeDistinctRegressionFixtureDir(root / "data", 3);
        writeMatrixFixture(root / "data" /
            "fixture_pdeproblem-none_tstfunc-test4_bndtyp-none_smpl-equispaced_domtyp-box_N-3_uTrain.pt",
            2, 1, {1.0, 2.0});
        LoadedPDEDomain domain(2, 3, 1, 3, 1, "test4", "none", "none", "equispaced",
                               false, false, {{-1.0, 1.0}, {-1.0, 1.0}}, "none", torch::kCPU, torch::kFloat32);
        REQUIRE_THROWS_WITH(domain.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("'uTrain' has 2 rows but 'XcolTrain' has 3"));
    }
    SECTION("dirichlet: uTrain against XbndTrain") {
        const auto root = freshRoot("loaded_domain_rows_dirichlet");
        writeForwardPDEFixtureDir(root / "data", 2);
        writeMatrixFixture(root / "data" / (kPoissonPrefix + "_N-2_uTrain.pt"), 1, 1, {0.0});
        auto domain = makeDefaultDomain(2);
        REQUIRE_THROWS_WITH(domain.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("'uTrain' has 1 rows but 'XbndTrain' has 2"));
    }
}

// Data is checked for NaN/Inf once at load time instead of on every forward pass.
// Test: LoadedPDEDomain rejects data files containing NaN or Inf
TEST_CASE("LoadedPDEDomain rejects data files containing NaN or Inf", "[loadeddomain]") {
    for (const double bad : {std::nan(""), std::numeric_limits<double>::infinity()}) {
        const auto root = freshRoot("loaded_domain_nonfinite");
        writeForwardPDEFixtureDir(root / "data", 2);
        writeMatrixFixture(root / "data" / (kPoissonPrefix + "_N-2_XcolTrain.pt"), 2, 2, {0.0, 0.0, bad, 0.0});
        auto domain = makeDefaultDomain(2);
        REQUIRE_THROWS_WITH(domain.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("contains NaN/Inf"));
    }
}

// The bundled data are TorchScript "TensorContainer" archives (one buffer, `value`). The
// loader accepts exactly that, or a plain torch::save tensor; it no longer picks the largest
// tensor out of an arbitrary module.
// Test: LoadedPDEDomain loads TensorContainer archives and rejects ambiguous modules
TEST_CASE("LoadedPDEDomain loads TensorContainer archives and rejects ambiguous modules", "[loadeddomain]") {
    auto write_module = [](const std::filesystem::path& path, const std::vector<std::pair<std::string, torch::Tensor>>& buffers) {
        torch::jit::Module m("TensorContainer");
        for (const auto& [name, t] : buffers) m.register_buffer(name, t);
        m.save(path.string());
    };
    const auto xcol = torch::tensor({{0.25, -0.5}, {0.75, 0.5}}, torch::kDouble);

    SECTION("a single `value` buffer is read") {
        const auto root = freshRoot("loaded_domain_tensor_container");
        writeForwardPDEFixtureDir(root / "data", 2);
        write_module(root / "data" / (kPoissonPrefix + "_N-2_XcolTrain.pt"), {{"value", xcol}});
        auto domain = makeDefaultDomain(2);
        domain.loadDomainsFromFile(root.string() + "/");
        REQUIRE(domain.getColNodes().allclose(xcol.to(torch::kFloat32)));
    }
    SECTION("a module with two tensors is rejected") {
        const auto root = freshRoot("loaded_domain_tensor_container_ambiguous");
        writeForwardPDEFixtureDir(root / "data", 2);
        write_module(root / "data" / (kPoissonPrefix + "_N-2_XcolTrain.pt"),
                     {{"value", xcol}, {"bigger", torch::zeros({10, 2}, torch::kDouble)}});
        auto domain = makeDefaultDomain(2);
        REQUIRE_THROWS_WITH(domain.loadDomainsFromFile(root.string() + "/"),
                            Catch::Matchers::ContainsSubstring("not a TensorContainer"));
    }
}

#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "utils/utils.h"
#include "data/LoadedDomain.h"
#include "basis/PolyBasisUtils.h"

#include "TestDataFixtures.h"

namespace {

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

void writeDomainFixtureDir(const std::filesystem::path& loader_dir,
                           const std::string& pde_problem,
                           const std::string& bnd_typ,
                           const std::string& test_func,
                           int dim,
                           bool initial_cond,
                           bool homogeneous_pde,
                           std::uint32_t ncol = 2) {
    std::filesystem::create_directories(loader_dir);
    const std::string prefix =
        "fixture_pdeproblem-" + pde_problem +
        "_tstfunc-" + test_func +
        "_bndtyp-" + bnd_typ +
        "_smpl-equispaced_domtyp-box";
    const std::string n = std::to_string(ncol);
    const std::vector<double> zeros_x(static_cast<size_t>(ncol) * static_cast<size_t>(dim), 0.0);

    writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XcolTrain.pt"), ncol, static_cast<std::uint32_t>(dim), zeros_x);
    if (!homogeneous_pde) {
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_fTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    }

    if (bnd_typ == "periodic") {
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMin.pt"), ncol, static_cast<std::uint32_t>(dim), zeros_x);
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrainMax.pt"), ncol, static_cast<std::uint32_t>(dim), std::vector<double>(zeros_x.size(), 1.0));
    } else {
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XbndTrain.pt"), ncol, static_cast<std::uint32_t>(dim), zeros_x);
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    }

    if (initial_cond) {
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_XicTrain.pt"), ncol, static_cast<std::uint32_t>(dim), zeros_x);
        writeMatrixFixture(loader_dir / (prefix + "_N-" + n + "_uicTrain.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
    }

    writeMatrixFixture(loader_dir / (prefix + "_XTest.pt"), ncol, static_cast<std::uint32_t>(dim), zeros_x);
    writeMatrixFixture(loader_dir / (prefix + "_uTest.pt"), ncol, 1, std::vector<double>(ncol, 0.0));
}

PolyBasisBuildResult buildBasesForCase(const std::filesystem::path& root,
                                       const std::string& pde_problem,
                                       const std::string& bnd_typ,
                                       int dim,
                                       bool initial_cond,
                                       bool poly_precond,
                                       BasisType basis_typ = BasisType::Legendre) {
    const std::string test_func = "basisutils";
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    writeDomainFixtureDir(datadir / "data", pde_problem, bnd_typ, test_func, dim, initial_cond, /*homogeneous_pde=*/false);
    if (dim == 2) {
        writeTotalDegreeIndicesD2M2(inds_dir);
    } else if (dim == 3) {
        writeTotalDegreeIndicesD3M2(inds_dir);
    } else {
        throw std::runtime_error("Unsupported dim in buildBasesForCase.");
    }

    std::vector<std::vector<double>> bounds(dim, std::vector<double>{-1.0, 1.0});
    LoadedPDEDomain domain(dim,
                           /*Ncol=*/2,
                           /*Nbnd=*/2,
                           /*Ntest=*/2,
                           /*Nic=*/2,
                           test_func,
                           pde_problem,
                           bnd_typ,
                           "equispaced",
                           /*homogeneous_pde=*/false,
                           initial_cond,
                           bounds,
                           "none",
                           torch::kCPU,
                           torch::kFloat32);
    domain.loadDomainsFromFile(datadir.string() + "/");

    PolyLayerArgs poly_args;
    poly_args.ell = 2;
    poly_args.basis_typ = basis_typ;
    poly_args.basis_gen_typ = BasisGenType::TotalDegree;
    poly_args.totaldegree_inds_dir = inds_dir.string();
    return buildPolyBases(&domain, poly_args, bounds, torch::kCPU, torch::kFloat32, poly_precond);
}

// Bases for the KdV (test7) or Kuramoto-Sivashinsky (test8) periodic fixture, (t, x) on
// [-1, 1]^2 with x periodic: the boundary pairs are (t, -1) and (t, 1).
PolyBasisBuildResult buildPeriodicFixtureBases(const std::filesystem::path& root,
                                               const std::string& pde_problem,
                                               BasisType basis_typ,
                                               int periodic_basis_order = 0) {
    const auto datadir = root / "data";
    const auto inds_dir = root / "inds";
    const bool kdv = pde_problem == "kdv";
    if (kdv) {
        writeKdvFixtureDir(datadir / "data");
    } else {
        writeKuramotoFixtureDir(datadir / "data");
    }
    // The full total-degree-2 set, so x-degree 2 is present (writeTotalDegreeIndicesD2M2 has
    // only the constant and linear terms, whose recombinations happen to have periodic u_x).
    std::filesystem::create_directories(inds_dir);
    {
        std::ofstream out(inds_dir / "totaldegree_inds_D2_M2.txt");
        out << "0 0\n1 0\n0 1\n2 0\n1 1\n0 2\n";
    }

    std::vector<std::vector<double>> bounds(2, std::vector<double>{-1.0, 1.0});
    LoadedPDEDomain domain(/*dim=*/2, /*Ncol=*/2, /*Nbnd=*/2, /*Ntest=*/2, /*Nic=*/2,
                           kdv ? "test7" : "test8", pde_problem, "periodic", "equispaced",
                           /*homogeneous_pde=*/false, /*initial_cond=*/true, bounds, "none",
                           torch::kCPU, torch::kFloat32);
    domain.loadDomainsFromFile(datadir.string() + "/");

    PolyLayerArgs poly_args;
    poly_args.ell = 2;
    poly_args.basis_typ = basis_typ;
    poly_args.periodic_basis_order = periodic_basis_order;
    poly_args.totaldegree_inds_dir = inds_dir.string();
    return buildPolyBases(&domain, poly_args, bounds, torch::kCPU, torch::kFloat32, /*poly_precond=*/true);
}

double maxAbsDiff(const torch::Tensor& a, const torch::Tensor& b) {
    return (a - b).abs().max().item<double>();
}

} // namespace

// Test: buildPolyBases creates poisson/allencahn PDE and preconditioner keys
TEST_CASE("buildPolyBases creates poisson/allencahn PDE and preconditioner keys", "[polybasis]") {
    for (const std::string& pde_problem : {"poisson", "allencahn"}) {
        const auto root = makeTempRoot("polybasis_" + pde_problem);
        auto build = buildBasesForCase(root, pde_problem, "dirichlet", /*dim=*/2, /*initial_cond=*/true, /*poly_precond=*/true);
        auto& bases = build.bases;

        REQUIRE(bases.count("P_col") == 1);
        REQUIRE(bases.count("P_pde") == 1);
        REQUIRE(bases.count("P_bnd") == 1);
        REQUIRE(bases.count("P_ic") == 1);
        REQUIRE(bases.count("P_test") == 1);
        REQUIRE(bases.count("K_col") == 1);
        REQUIRE(bases.count("K_bnd") == 1);
        REQUIRE(bases.count("K_ic") == 1);
        REQUIRE(build.basis_indices.defined());
    }
}

// Test: buildPolyBases creates kdv and kuramoto derivative keys
TEST_CASE("buildPolyBases creates kdv and kuramoto derivative keys", "[polybasis]") {
    SECTION("kdv derivative basis keys are present") {
        const auto root = makeTempRoot("polybasis_kdv");
        auto build = buildBasesForCase(root, "kdv", "periodic", /*dim=*/2, /*initial_cond=*/false, /*poly_precond=*/true);
        auto& bases = build.bases;
        REQUIRE(bases.count("P_col_dx") == 1);
        REQUIRE(bases.count("P_col_dy") == 1);
        REQUIRE(bases.count("P_col_dxxx") == 1);
        REQUIRE(bases.count("P_bnd_min_d1") == 1);
        REQUIRE(bases.count("P_bnd_max_d1") == 1);
    }

    SECTION("poisson periodic basis path builds derivative-basis aliases") {
        const auto root = makeTempRoot("polybasis_poisson_periodic");
        auto build = buildBasesForCase(root, "poisson", "periodic", /*dim=*/2, /*initial_cond=*/false, /*poly_precond=*/true);
        auto& bases = build.bases;
        REQUIRE(bases.count("P_bnd_min") == 1);
        REQUIRE(bases.count("P_bnd_max") == 1);
        REQUIRE(bases.count("P_bnd_min_d1") == 1);
        REQUIRE(bases.count("P_bnd_max_d1") == 1);
    }

    SECTION("kuramoto_sivashinsky derivative basis keys are present") {
        const auto root = makeTempRoot("polybasis_kuramoto");
        auto build = buildBasesForCase(root, "kuramoto_sivashinsky", "dirichlet", /*dim=*/2, /*initial_cond=*/false, /*poly_precond=*/false);
        auto& bases = build.bases;

        REQUIRE(bases.count("P_col_dx") == 1);
        REQUIRE(bases.count("P_col_dy") == 1);
        REQUIRE(bases.count("P_col_dyy") == 1);
        REQUIRE(bases.count("P_col_dxxxx") == 1);
        REQUIRE(bases.count("K_col") == 0);
    }
}

TEST_CASE("buildPolyBases builds 3D Gray-Scott bases from fixture files", "[polybasis]") {
    const auto root = makeTempRoot("polybasis_greyscott");
    const auto build =
        buildBasesForCase(root, "greyscott", "periodic", /*dim=*/3, /*initial_cond=*/false, /*poly_precond=*/true);
    REQUIRE(build.basis_indices.defined());
    REQUIRE(build.bases.count("P_col_dx") == 1);
    REQUIRE(build.bases.count("P_col_dxx") == 1);
    REQUIRE(build.bases.count("P_col_dyy") == 1);
}

// Test: buildPolyBases supports periodic boundary basis keys when periodic nodes are provided
TEST_CASE("buildPolyBases supports periodic boundary basis keys when periodic nodes are provided", "[polybasis]") {
    const auto root = makeTempRoot("polybasis_manual_periodic");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD2M2(inds_dir);

    std::vector<std::vector<double>> bounds(2, std::vector<double>{-1.0, 1.0});
    LoadedPDEDomain domain(/*dim=*/2,
                           /*Ncol=*/2,
                           /*Nbnd=*/2,
                           /*Ntest=*/2,
                           /*Nic=*/0,
                           "basisutils",
                           "poisson",
                           "periodic",
                           "equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           bounds,
                           "none",
                           torch::kCPU,
                           torch::kFloat32);

    domain.setDataForTesting("XcolTrain", torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.setDataForTesting("XbndTrain", torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.setDataForTesting("XbndTrainMin", torch::full({2, 2}, -1.0, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.setDataForTesting("XbndTrainMax", torch::full({2, 2}, 1.0, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.setDataForTesting("XTest", torch::zeros({2, 2}, torch::TensorOptions().dtype(torch::kFloat32)));

    PolyLayerArgs poly_args;
    poly_args.ell = 2;
    poly_args.basis_typ = BasisType::Legendre;
    poly_args.basis_gen_typ = BasisGenType::TotalDegree;
    poly_args.totaldegree_inds_dir = inds_dir.string();
    auto build = buildPolyBases(&domain, poly_args, bounds, torch::kCPU, torch::kFloat32, /*poly_precond=*/true);
    auto& bases = build.bases;

    REQUIRE(bases.count("P_bnd_min") == 1);
    REQUIRE(bases.count("P_bnd_max") == 1);
    REQUIRE(bases.count("P_bnd_min_d1") == 1);
    REQUIRE(bases.count("P_bnd_max_d1") == 1);
    REQUIRE(bases.count("K_bnd_min") == 1);
    REQUIRE(bases.count("K_bnd_max") == 1);
    REQUIRE(build.basis_indices.defined());
}

// Test: buildPolyBases greyscott 3D derivative keys with manual domain tensors
TEST_CASE("buildPolyBases greyscott 3D derivative keys with manual domain tensors", "[polybasis]") {
    const auto root = makeTempRoot("polybasis_manual_greyscott");
    const auto inds_dir = root / "inds";
    writeTotalDegreeIndicesD3M2(inds_dir);

    std::vector<std::vector<double>> bounds(3, std::vector<double>{-1.0, 1.0});
    LoadedPDEDomain domain(/*dim=*/3,
                           /*Ncol=*/2,
                           /*Nbnd=*/2,
                           /*Ntest=*/2,
                           /*Nic=*/0,
                           "basisutils",
                           "greyscott",
                           "dirichlet",
                           "equispaced",
                           /*homogeneous_pde=*/false,
                           /*initial_cond=*/false,
                           bounds,
                           "none",
                           torch::kCPU,
                           torch::kFloat32);

    domain.setDataForTesting("XcolTrain", torch::zeros({2, 3}, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.setDataForTesting("XbndTrain", torch::zeros({2, 3}, torch::TensorOptions().dtype(torch::kFloat32)));
    domain.setDataForTesting("XTest", torch::zeros({2, 3}, torch::TensorOptions().dtype(torch::kFloat32)));

    PolyLayerArgs poly_args;
    poly_args.ell = 2;
    poly_args.basis_typ = BasisType::Legendre;
    poly_args.basis_gen_typ = BasisGenType::TotalDegree;
    poly_args.totaldegree_inds_dir = inds_dir.string();
    auto build = buildPolyBases(&domain, poly_args, bounds, torch::kCPU, torch::kFloat32, /*poly_precond=*/false);
    auto& bases = build.bases;

    REQUIRE(bases.count("P_col_dx") == 1);
    REQUIRE(bases.count("P_col_dxx") == 1);
    REQUIRE(bases.count("P_col_dyy") == 1);
    REQUIRE(build.basis_indices.defined());
}

// Test: the row preconditioner follows its definition
TEST_CASE("poly preconditioner follows its definition", "[polybasis]") {
    const auto P = torch::tensor({{1.0, 2.0, -1.0}, {1.0, 4.0, 0.0}, {1.0, 6.0, 1.0}}, torch::kDouble);
    const auto K = polyPreconditioner(P);
    REQUIRE(K.sizes() == torch::IntArrayRef({3, 1}));
    REQUIRE(torch::allclose(K, torch::sqrt(3.0 / P.pow(2).sum(1, true))));
    // A zero row is floored instead of dividing by zero.
    REQUIRE(std::isfinite(polyPreconditioner(torch::zeros({1, 3}, torch::kDouble)).item<double>()));
}


// Test: periodic_legendre makes the polynomial boundary bases equal on the two periodic faces
TEST_CASE("periodic_legendre makes the polynomial boundary bases equal on the two periodic faces", "[polybasis][periodic]") {
    for (const std::string pde : {"kdv", "kuramoto_sivashinsky"}) {
        INFO("pde=" << pde);
        const auto plain = buildPeriodicFixtureBases(makeTempRoot("polybasis_periodic_plain_" + pde), pde,
                                                     BasisType::Legendre);
        const auto periodic = buildPeriodicFixtureBases(makeTempRoot("polybasis_periodic_recomb_" + pde), pde,
                                                        BasisType::PeriodicLegendre);
        const auto& pb = periodic.bases;

        // Same index set and number of basis functions as the plain basis.
        REQUIRE(torch::equal(plain.basis_indices, periodic.basis_indices));
        REQUIRE(pb.at("P_col").sizes() == plain.bases.at("P_col").sizes());

        // u and u_x of any polynomial model agree at x = -1 and x = 1, so the polynomial
        // part of the periodic boundary residual is zero for every coefficient vector.
        REQUIRE(maxAbsDiff(pb.at("P_bnd_min"), pb.at("P_bnd_max")) < 1e-5);
        REQUIRE(maxAbsDiff(pb.at("P_bnd_min_d1"), pb.at("P_bnd_max_d1")) < 1e-5);
        // ...which the plain Legendre basis does not do.
        REQUIRE(maxAbsDiff(plain.bases.at("P_bnd_min"), plain.bases.at("P_bnd_max")) > 0.5);
    }
}

// Test: periodic_legendre resolves the order from the PDE and rejects mismatched domains
TEST_CASE("periodic_legendre resolves the order from the PDE and rejects mismatched domains", "[polybasis][periodic]") {
    REQUIRE(resolvePeriodicBasisOrder("kdv", 0) == 3);
    REQUIRE(resolvePeriodicBasisOrder("kuramoto_sivashinsky", 0) == 4);
    REQUIRE(resolvePeriodicBasisOrder("greyscott", 0) == 2);
    REQUIRE(resolvePeriodicBasisOrder("allencahn", 0) == 2);
    REQUIRE(resolvePeriodicBasisOrder("kdv", 1) == 1);  // an explicit order wins

    // An explicit order 1 only makes u periodic: u_x still differs across the boundary.
    const auto order1 = buildPeriodicFixtureBases(makeTempRoot("polybasis_periodic_order1"), "kdv",
                                                  BasisType::PeriodicLegendre, /*periodic_basis_order=*/1);
    REQUIRE(maxAbsDiff(order1.bases.at("P_bnd_min"), order1.bases.at("P_bnd_max")) < 1e-5);
    REQUIRE(maxAbsDiff(order1.bases.at("P_bnd_min_d1"), order1.bases.at("P_bnd_max_d1")) > 0.5);

    // A periodic basis needs a periodic boundary.
    REQUIRE_THROWS_WITH(buildBasesForCase(makeTempRoot("polybasis_periodic_dirichlet"), "poisson", "dirichlet",
                                          /*dim=*/2, /*initial_cond=*/false, /*poly_precond=*/false,
                                          BasisType::PeriodicLegendre),
                        Catch::Matchers::ContainsSubstring("requires bnd_typ=periodic"));
    // The generic fixture's boundary pairs sit at x = 0 and x = 1, not on the faces x = -1, 1.
    REQUIRE_THROWS_WITH(buildBasesForCase(makeTempRoot("polybasis_periodic_off_faces"), "greyscott", "periodic",
                                          /*dim=*/3, /*initial_cond=*/false, /*poly_precond=*/false,
                                          BasisType::PeriodicLegendre),
                        Catch::Matchers::ContainsSubstring("opposite faces"));
}

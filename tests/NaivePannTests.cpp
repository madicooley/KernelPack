// The naive PANN baseline (--naive_pann) must train the same model as the optimized code:
// same losses and same parameter gradients, with the basis rebuilt in every forward pass and
// everything differentiated by autograd. Only the cost may differ.
//
// Use REQUIRE here, not plain CHECK: with the trainer headers CHECK resolves to glog's macro.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "CLI.h"
#include "basis/PolyBasisUtils.h"
#include "data/LoadedDomain.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "training/Trainer.h"
#include "TestDataFixtures.h"
#include "TestSupport.h"
#include "TrainerTestProbe.h"

namespace {

constexpr int kEll = 5;
constexpr int kNcol = 12;
constexpr int kNbnd = 4;

struct NaiveCase {
    std::string pde;       // "none" = regression
    std::string bnd;
    bool initial_cond;
    int dim;
    int output_dim;
    bool manual_grads;     // the closed-form gradient path supports this case
};

const std::vector<NaiveCase> kCases{
    {"none", "none", false, 2, 1, true},
    {"poisson", "dirichlet", false, 2, 1, true},
    {"poisson", "periodic", false, 2, 1, false},
    {"allencahn", "dirichlet", false, 2, 1, true},
    {"kdv", "periodic", true, 2, 1, true},
    {"kuramoto_sivashinsky", "periodic", true, 2, 1, true},
    {"greyscott", "periodic", true, 3, 2, false},
};

// The parser ties each PDE to its benchmark target.
std::string testFunc(const std::string& pde) {
    if (pde == "poisson") return "test5";
    if (pde == "allencahn") return "test6";
    if (pde == "kdv") return "test7";
    if (pde == "kuramoto_sivashinsky") return "test8";
    if (pde == "greyscott") return "test9";
    return "test1";
}

std::vector<double> randomValues(int n) {
    const auto t = (torch::rand({n}, torch::kFloat64) * 1.8 - 0.9).contiguous();
    return std::vector<double>(t.data_ptr<double>(), t.data_ptr<double>() + n);
}

void writeTotalDegreeInds(const std::filesystem::path& dir, int dim, int ell) {
    std::filesystem::create_directories(dir);
    std::ofstream out(dir / ("totaldegree_inds_D" + std::to_string(dim) + "_M" + std::to_string(ell) + ".txt"));
    for (int a = 0; a <= ell; ++a) {
        for (int b = 0; a + b <= ell; ++b) {
            if (dim == 2) { out << a << " " << b << "\n"; continue; }
            for (int c = 0; a + b + c <= ell; ++c) out << a << " " << b << " " << c << "\n";
        }
    }
}

// Random points and targets on [-1, 1]^dim; periodic pairs lie on the faces of the last dimension.
void writeCaseData(const NaiveCase& c, const std::filesystem::path& data) {
    std::filesystem::create_directories(data);
    const std::string prefix = "fixture_pdeproblem-" + c.pde + "_tstfunc-" + testFunc(c.pde) + "_bndtyp-" + c.bnd +
                               "_smpl-equispaced_domtyp-box";
    const std::string n = prefix + "_N-" + std::to_string(kNcol) + "_";
    const int d = c.dim, m = c.output_dim;
    auto write = [&](const std::string& name, int rows, int cols) {
        writeMatrixFixture(data / (n + name + ".pt"), rows, cols, randomValues(rows * cols));
    };
    write("XcolTrain", kNcol, d);
    if (c.pde == "none") {
        write("uTrain", kNcol, m);
    } else {
        write("fTrain", kNcol, m);
    }
    if (c.bnd == "dirichlet") {
        write("XbndTrain", kNbnd, d);
        write("uTrain", kNbnd, m);
    } else if (c.bnd == "periodic") {
        auto lo = randomValues(kNbnd * d);
        for (int i = 0; i < kNbnd; ++i) lo[i * d + d - 1] = -1.0;
        auto hi = lo;
        for (int i = 0; i < kNbnd; ++i) hi[i * d + d - 1] = 1.0;
        writeMatrixFixture(data / (n + "XbndTrainMin.pt"), kNbnd, d, lo);
        writeMatrixFixture(data / (n + "XbndTrainMax.pt"), kNbnd, d, hi);
    }
    if (c.initial_cond) {
        write("XicTrain", kNbnd, d);
        write("uicTrain", kNbnd, m);
    }
    writeMatrixFixture(data / (prefix + "_XTest.pt"), kNbnd, d, randomValues(kNbnd * d));
    writeMatrixFixture(data / (prefix + "_uTest.pt"), kNbnd, m, randomValues(kNbnd * m));
}

struct Setup {
    Args args;
    std::unique_ptr<LoadedPDEDomain> domain;
    std::shared_ptr<const LegendreBasisBuilder> basis;
};

// `name` is the fixture directory, already written by writeCaseData/writeTotalDegreeInds.
Setup makeSetup(const NaiveCase& c, const std::filesystem::path& root, const std::string& model,
                const std::string& basis_typ, bool manual, bool naive, const std::string& orth_typ) {
    std::vector<std::string> argv{
        "pann_cli", "--datadir=" + root.string() + "/", "--expid=naive", "--model=" + model,
        std::string("--problem=") + (c.pde == "none" ? "regression" : "forwardpde"),
        "--test_func=" + testFunc(c.pde), "--pde_problem=" + c.pde, "--bnd_typ=" + c.bnd,
        "--dim=" + std::to_string(c.dim), "--output_dim=" + std::to_string(c.output_dim),
        "--Ncol_pts=" + std::to_string(kNcol), "--Nbnd_pts=" + std::to_string(kNbnd),
        "--Nic_pts=" + std::to_string(kNbnd), "--Ntest_pts=" + std::to_string(kNbnd),
        std::string("--initial_cond=") + (c.initial_cond ? "true" : "false"),
        "--dtype=float64", "--ell=" + std::to_string(kEll), "--basis_typ=" + basis_typ,
        "--totaldegree_inds_dir=" + (root / "inds").string(), "--poly_precond=true",
        "--pn_l1_reg_coeff=0.01", "--pn_l2_reg_coeff=0.02", "--pn_trunc_thresh=0.05",
        "--lambda_bnd=3.0", "--lambda_ic=2.0", "--training_order=adamonly", "--adam_max_epochs=0",
        std::string("--use_manual_poly_grads=") + (manual ? "true" : "false"),
        std::string("--naive_pann=") + (naive ? "true" : "false")};
    if (model == "polynn") {
        argv.insert(argv.end(), {"--depth=2", "--width=6", "--net_act=tanh", "--nn_l1_reg_coeff=0.01",
                                 "--orth_typ=" + orth_typ, "--orth_strength=0.2"});
    }
    Setup s;
    s.args = parseArgs(argv);
    const auto& d = s.args.domain_args;
    s.domain = std::make_unique<LoadedPDEDomain>(
        d.dim, d.Ncol_pts, d.Nbnd_pts, d.Ntest_pts, d.Nic_pts, d.test_func, d.pde_problem, d.bnd_typ,
        d.point_sampling, d.homogeneous_pde, d.initial_cond, d.domain_bounds, d.input_norm_type,
        torch::kCPU, torch::kFloat64);
    s.domain->loadDomainsFromFile(root.string() + "/");

    const auto* polynet = std::get_if<PolyNetArgs>(&s.args.model_args.arch);
    const PolyLayerArgs& poly = polynet ? polynet->polylayer_args : std::get<PolyLayerArgs>(s.args.model_args.arch);
    const std::vector<std::vector<double>> bounds(c.dim, std::vector<double>{-1.0, 1.0});
    auto build = buildPolyBases(s.domain.get(), poly, bounds, torch::kCPU, torch::kFloat64,
                                /*poly_precond=*/true, /*verbose=*/false, /*derivative_bases=*/!naive);
    for (const auto& [key, tensor] : build.bases) {
        (void)tensor;
        if (naive) {
            INFO(key);
            REQUIRE((key.rfind("P_pde", 0) != 0 && key.rfind("P_col_d", 0) != 0 && key.find("_d") == std::string::npos));
        }
    }
    s.domain->setPolyBasis(std::move(build.bases), /*has_derivative_bases=*/!naive);
    s.basis = build.builder;
    return s;
}

struct StepResult {
    std::map<std::string, double> losses;
    std::map<std::string, torch::Tensor> grads;
};

template <typename NetT>
StepResult oneStep(Setup& s, bool naive, bool truncated, bool batched) {
    using Impl = typename NetT::ContainedType;
    torch::manual_seed(7);
    NetT net(s.args.model_args, s.domain->getNPoly(), s.args.domain_args.pde_problem, torch::kCPU, torch::kFloat64);
    if (naive) {
        const auto basis = s.basis;
        net->setNaiveBasis([basis](const torch::Tensor& X) { return basis->evaluateDifferentiable(X); });
    }
    VanillaPolyLayerImpl* polylayer = nullptr;
    if constexpr (std::is_same_v<NetT, VanillaPolyNeuralNet>) polylayer = net->polylayer.get();
    else polylayer = net.get();
    {
        torch::NoGradGuard no_grad;
        auto& w = polylayer->getRawWeightParameter();
        w.copy_(torch::linspace(-0.3, 0.4, w.numel(), torch::kFloat64).view_as(w));
    }
    if (truncated) {
        polylayer->truncateCoeffs();
        REQUIRE(polylayer->getNRemainingBases() < polylayer->getRawWeightParameter().numel());
    }
    if (batched) s.domain->setBatchIndices(torch::tensor({9, 2, 5, 0}, torch::kLong));

    ModelTrainer<Impl> trainer(s.args.training_args, net.get(), s.domain.get());
    using Probe = ModelTrainerTestProbe<Impl>;
    auto losses = Probe::getLosses(trainer);
    Probe::backwardCurrentStep(trainer, losses, losses.at("total_loss"));

    StepResult r;
    for (const auto& [key, loss] : losses) r.losses[key] = loss.template item<double>();
    for (const auto& p : net->named_parameters()) {
        const auto& g = p.value().grad();
        r.grads[p.key()] = g.defined() ? g.detach().clone() : torch::zeros_like(p.value());
    }
    return r;
}

void requireSame(const StepResult& got, const StepResult& ref) {
    REQUIRE(got.losses.size() == ref.losses.size());
    for (const auto& [key, value] : ref.losses) {
        INFO("loss=" << key << " got=" << got.losses.at(key) << " ref=" << value);
        REQUIRE(std::abs(got.losses.at(key) - value) <= 1e-9 * std::abs(value) + 1e-12);
    }
    double total = 0.0;
    REQUIRE(got.grads.size() == ref.grads.size());
    for (const auto& [key, grad] : ref.grads) {
        const double err = (got.grads.at(key) - grad).norm().item<double>();
        const double scale = grad.norm().item<double>();
        INFO("param=" << key << " |got-ref|=" << err << " |ref|=" << scale);
        REQUIRE(err <= 1e-9 * scale + 1e-11);
        total += scale;
    }
    REQUIRE(total > 0.0);
}

template <typename NetT>
void compareArms(const NaiveCase& c, const std::filesystem::path& root, const std::string& basis_typ,
                 const std::string& orth_typ, bool truncated, bool batched) {
    const std::string model = std::is_same_v<NetT, VanillaPolyNeuralNet> ? "polynn" : "polylayer";
    INFO("model=" << model << " pde=" << c.pde << " bnd=" << c.bnd << " basis=" << basis_typ
         << " orth=" << orth_typ << " truncated=" << truncated << " batched=" << batched);
    auto naive_setup = makeSetup(c, root, model, basis_typ, /*manual=*/false, /*naive=*/true, orth_typ);
    const auto naive = oneStep<NetT>(naive_setup, /*naive=*/true, truncated, batched);

    auto auto_setup = makeSetup(c, root, model, basis_typ, /*manual=*/false, /*naive=*/false, orth_typ);
    requireSame(naive, oneStep<NetT>(auto_setup, /*naive=*/false, truncated, batched));

    if (c.manual_grads) {
        auto manual_setup = makeSetup(c, root, model, basis_typ, /*manual=*/true, /*naive=*/false, orth_typ);
        requireSame(naive, oneStep<NetT>(manual_setup, /*naive=*/false, truncated, batched));
    }
}

std::filesystem::path writeCase(const NaiveCase& c, const std::string& name) {
    const auto root = makeTempRoot("naive_" + name + "_" + c.pde + "_" + c.bnd);
    std::filesystem::remove_all(root);
    torch::manual_seed(11);
    writeCaseData(c, root / "data");
    writeTotalDegreeInds(root / "inds", c.dim, kEll);
    return root;
}

} // namespace

// Test: the differentiable basis gives the precomputed values, and autograd its derivatives
TEST_CASE("Naive basis matches the precomputed basis and its derivatives", "[naive][basis]") {
    const auto inds = makeTempRoot("naive_basis") / "inds";
    writeTotalDegreeInds(inds, 2, 7);
    torch::manual_seed(3);
    for (const bool periodic : {false, true}) {
        INFO("periodic=" << periodic);
        // Non-unit bounds, so the chain rule's domain scaling is exercised.
        LegendreBasisBuilder basis(2, 7, BasisGenType::TotalDegree, inds.string(), {{0.0, 1.0}, {-2.0, 3.0}},
                                   torch::kCPU, torch::kFloat64,
                                   periodic ? PeriodicRecombination{{1}, 4} : PeriodicRecombination{});
        auto X = torch::stack({torch::rand({9}, torch::kFloat64),
                               torch::rand({9}, torch::kFloat64) * 5.0 - 2.0}, 1).requires_grad_(true);
        const auto P = basis.evaluateDifferentiable(X);
        REQUIRE(torch::allclose(P, basis.buildBasis(X), 1e-12, 1e-12));

        // As in a model, differentiate one output u = P w (random w). Differentiating every basis
        // column through nested derivatives would cost nPoly^k.
        const auto w = torch::randn({P.size(1), 1}, torch::kFloat64);
        const auto u = torch::matmul(P, w);
        const auto X0 = X.detach();
        auto d = [&](const torch::Tensor& f, int dim) { return pde_utils::outputDerivativeWrtInputDim(f, X, dim); };
        auto same = [&](const torch::Tensor& f, const torch::Tensor& B) {
            return torch::allclose(f, torch::matmul(B, w), 1e-9, 1e-9);
        };
        REQUIRE(same(d(u, 0), basis.buildBasisDx(X0, 0)));
        const auto u_x = d(u, 1), u_xx = d(u_x, 1), u_xxx = d(u_xx, 1), u_xxxx = d(u_xxx, 1);
        REQUIRE(same(u_x, basis.buildBasisDx(X0, 1)));
        REQUIRE(same(u_xx, basis.buildBasisDxx(X0, 1)));
        REQUIRE(same(u_xxx, basis.buildBasisDxxx(X0, 1)));
        REQUIRE(same(u_xxxx, basis.buildBasisDxxxx(X0, 1)));
        REQUIRE(same(pde_utils::laplacian(u, X, "test"), basis.buildBasisPDE(X0)));
    }
}

// Test: the Laplacian is right for 1-D, 2-D, multi-output and constant inputs
TEST_CASE("laplacian matches closed forms", "[naive][pdes]") {
    auto X = torch::tensor({{0.3, -0.2}, {0.7, 0.5}}, torch::kFloat64).requires_grad_(true);
    const auto x = X.select(1, 0), y = X.select(1, 1);
    const auto u = torch::stack({x.pow(3) * y.pow(2), x.sin() + y.exp()}, 1);
    const auto expected = torch::stack({6.0 * x * y.pow(2) + 2.0 * x.pow(3), -x.sin() + y.exp()}, 1);
    REQUIRE(torch::allclose(pde_utils::laplacian(u, X, "test"), expected, 1e-12, 1e-12));

    auto X1 = torch::tensor({{0.3}, {0.7}}, torch::kFloat64).requires_grad_(true);
    REQUIRE(torch::allclose(pde_utils::laplacian(X1.pow(4), X1, "test"), 12.0 * X1.pow(2), 1e-12, 1e-12));
    // Linear in X, and independent of X.
    REQUIRE(torch::equal(pde_utils::laplacian(2.0 * X1, X1, "test"), torch::zeros_like(X1)));
    REQUIRE(torch::equal(pde_utils::laplacian(torch::ones_like(X1), X1, "test"), torch::zeros_like(X1)));
}

// Test: asking for several derivatives at once gives the same result as one call each
TEST_CASE("outputDerivativesWrtInputDims matches single-dimension calls", "[naive][pdes]") {
    auto X = torch::tensor({{0.3, -0.2}, {0.7, 0.5}}, torch::kFloat64).requires_grad_(true);
    const auto t = X.select(1, 0), x = X.select(1, 1);
    const auto u = torch::stack({t.pow(2) * x.pow(3), t.sin() * x}, 1);
    const auto d = pde_utils::outputDerivativesWrtInputDims(u, X, {1, 0});
    REQUIRE(d.size() == 2);
    REQUIRE(torch::allclose(d[0], torch::stack({3.0 * t.pow(2) * x.pow(2), t.sin()}, 1), 1e-12, 1e-12));
    REQUIRE(torch::allclose(d[1], torch::stack({2.0 * t * x.pow(3), t.cos() * x}, 1), 1e-12, 1e-12));
    REQUIRE(torch::equal(pde_utils::outputDerivativeWrtInputDim(u, X, 0), d[1]));
    // Each stays differentiable: u_xx of column 0 from the shared gradient.
    REQUIRE(torch::allclose(pde_utils::outputDerivativeWrtInputDim(d[0], X, 1).select(1, 0), 6.0 * t.pow(2) * x, 1e-12, 1e-12));
    REQUIRE_THROWS(pde_utils::outputDerivativesWrtInputDims(u, X, {0, 2}));
}

// Test: naive, precomputed-autograd and precomputed-manual steps agree for every problem
TEST_CASE("Naive PANN step matches the optimized step", "[naive][trainer]") {
    for (const auto& c : kCases) {
        const auto root = writeCase(c, "step");
        // The orthogonality losses assume a single output; greyscott has two.
        const std::string orth = c.output_dim == 1 ? "E" : "none";
        for (const bool truncated : {false, true}) {
            compareArms<VanillaPolyNeuralNet>(c, root, "legendre", orth, truncated, /*batched=*/false);
            compareArms<VanillaPolyLayer>(c, root, "legendre", "none", truncated, /*batched=*/false);
        }
        compareArms<VanillaPolyNeuralNet>(c, root, "legendre", orth, false, /*batched=*/true);
    }
}

// Test: the naive baseline also matches with the periodic Legendre basis
TEST_CASE("Naive PANN step matches with the periodic Legendre basis", "[naive][trainer][periodic]") {
    for (const auto& c : kCases) {
        if (c.bnd != "periodic" || c.dim != 2) continue;
        const auto root = writeCase(c, "periodic");
        compareArms<VanillaPolyNeuralNet>(c, root, "periodic_legendre", "E", false, false);
        compareArms<VanillaPolyLayer>(c, root, "periodic_legendre", "none", false, false);
    }
}

// Test: the naive model ignores the precomputed basis, and handles a fully truncated one
TEST_CASE("Naive PANN evaluates its basis from the inputs", "[naive][polynet]") {
    const NaiveCase c = kCases[1];
    const auto root = writeCase(c, "forward");
    auto s = makeSetup(c, root, "polynn", "legendre", false, /*naive=*/true, "E");
    VanillaPolyNeuralNet net(s.args.model_args, s.domain->getNPoly(), "poisson", torch::kCPU, torch::kFloat64);
    int calls = 0;
    const auto basis = s.basis;
    net->setNaiveBasis([&calls, basis](const torch::Tensor& X) { ++calls; return basis->evaluateDifferentiable(X); });

    auto inputs = s.domain->getPDEData().data;
    const auto expected = net->forward(*inputs.X, *inputs.P.basis);
    inputs.P.basis = nullptr;
    REQUIRE(torch::allclose(net->forward(inputs), expected, 1e-12, 1e-12));
    net->forward(inputs);
    REQUIRE(calls == 2);  // rebuilt on every forward: nothing is cached

    {
        torch::NoGradGuard no_grad;
        net->getRawPolyWeightParameter().zero_();
    }
    net->polylayer->truncateCoeffs();
    REQUIRE(torch::allclose(net->forward(inputs), net->neuralnet->forward(*inputs.X)));
    REQUIRE(calls == 2);
}

// Test: --naive_pann is parsed, and rejected where it makes no sense
TEST_CASE("ArgParser validates naive_pann", "[naive][argparser]") {
    using Catch::Matchers::ContainsSubstring;
    auto argv = makeBaseArgv("/tmp/naive/", "polynn", "naive");
    REQUIRE_FALSE(parseArgs(argv).training_args.naive_pann);
    argv.push_back("--naive_pann=true");
    REQUIRE(parseArgs(argv).training_args.naive_pann);

    auto manual = argv;
    manual.push_back("--use_manual_poly_grads=true");
    REQUIRE_THROWS_WITH(parseArgs(manual), ContainsSubstring("requires use_manual_poly_grads=false"));
    for (const std::string model : {"neuralnet", "l2projection"}) {
        const std::vector<std::string> other{
            "pann_cli", "--datadir=/tmp/naive/", "--expid=naive", "--model=" + model, "--problem=regression",
            "--test_func=test1", "--pde_problem=none", "--bnd_typ=none", "--dim=2", "--Ncol_pts=1", "--naive_pann=true"};
        REQUIRE_THROWS_WITH(parseArgs(other), ContainsSubstring("naive_pann=true is only supported"));
    }
}

// Test: pann_cli training with --naive_pann follows the optimized run, Adam and LBFGS
TEST_CASE("pann_cli naive training follows the optimized training", "[naive][cli][train]") {
    const NaiveCase c = kCases[1];
    const auto root = writeCase(c, "cli");
    auto final_loss = [&](bool naive) {
        const std::string expid = naive ? "naive" : "fast";
        std::vector<std::string> args{
            "pann_cli", "train", "--datadir=" + root.string() + "/", "--expid=" + expid, "--model=polynn",
            "--problem=forwardpde", "--test_func=test5", "--pde_problem=poisson", "--bnd_typ=dirichlet",
            "--dim=2", "--Ncol_pts=" + std::to_string(kNcol), "--Nbnd_pts=" + std::to_string(kNbnd),
            "--Ntest_pts=" + std::to_string(kNbnd), "--dtype=float64", "--ell=" + std::to_string(kEll),
            "--totaldegree_inds_dir=" + (root / "inds").string(), "--poly_precond=true", "--depth=2", "--width=6",
            "--orth_typ=E", "--orth_strength=0.01", "--pn_truncate=true", "--pn_trunc_thresh=0.02",
            "--training_order=adamfirst", "--adam_max_epochs=20", "--adam_truncate_interval=10",
            "--adam_print_interval=20", "--lbfgs_outer_steps=2", "--lbfgs_max_iters_per_step=3",
            "--lbfgs_print_interval=1", "--run_solver=true",
            std::string("--use_manual_poly_grads=") + (naive ? "false" : "true"),
            std::string("--naive_pann=") + (naive ? "true" : "false")};
        std::vector<char*> argv;
        for (auto& a : args) argv.push_back(a.data());
        REQUIRE(runPANNCLI(static_cast<int>(argv.size()), argv.data()) == 0);

        std::ifstream in(root / "stats" / ("stats_" + expid + "_polynn_forwardpde.txt"));
        REQUIRE(in.is_open());
        std::map<std::string, std::vector<double>> sections;
        std::string line, section;
        while (std::getline(in, line)) {
            if (line == "TRAIN_LOSSES" || line == "BASIS_SETUP_TIME") section = line;
            else if (line.empty()) section.clear();
            else if (!section.empty()) sections[section].push_back(std::stod(line));
        }
        REQUIRE(sections["BASIS_SETUP_TIME"].size() == 1);
        REQUIRE(sections["BASIS_SETUP_TIME"][0] > 0.0);
        REQUIRE(sections["TRAIN_LOSSES"].size() >= 3);
        return sections["TRAIN_LOSSES"];
    };
    const auto naive = final_loss(true);
    const auto fast = final_loss(false);
    REQUIRE(naive.size() == fast.size());
    for (size_t i = 0; i < naive.size(); ++i) {
        INFO("print " << i << ": naive=" << naive[i] << " fast=" << fast[i]);
        REQUIRE(std::abs(naive[i] - fast[i]) <= 1e-5 * std::abs(fast[i]));
    }
}

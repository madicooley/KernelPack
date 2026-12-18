#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "CLI.h"
#include "TestDataFixtures.h"
#include "models/NeuralNet.h"
#include "config/ArgParser.h"
#include "utils/utils.h"

namespace {

int runCli(std::vector<std::string> args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& arg : args) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    return runPANNCLI(static_cast<int>(argv.size()), argv.data());
}

struct CliRunResult {
    int rc = 1;
    std::string out;
    std::string err;
};

CliRunResult runCliWithCapture(std::vector<std::string> args) {
    std::vector<char*> argv;
    argv.reserve(args.size());
    for (std::string& arg : args) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }

    std::ostringstream out_capture;
    std::ostringstream err_capture;
    std::streambuf* old_out = std::cout.rdbuf(out_capture.rdbuf());
    std::streambuf* old_err = std::cerr.rdbuf(err_capture.rdbuf());

    CliRunResult result;
    result.rc = runPANNCLI(static_cast<int>(argv.size()), argv.data());

    std::cout.rdbuf(old_out);
    std::cerr.rdbuf(old_err);
    result.out = out_capture.str();
    result.err = err_capture.str();
    return result;
}

std::filesystem::path makeCliTempRoot(const std::string& name) {
    const auto root = std::filesystem::temp_directory_path() / "pann_cli_tests" / name;
    std::filesystem::create_directories(root);
    return root;
}

} // namespace

// Test: pann_cli train smoke with run_solver=false writes snapshot and log
TEST_CASE("pann_cli train smoke with run_solver=false writes snapshot and log", "[cli][train]") {
    const auto root = makeCliTempRoot("train_smoke");
    const auto datadir = root / "data";
    const auto loader_dir = datadir / "data";
    std::filesystem::create_directories(datadir / "args");
    std::filesystem::create_directories(datadir / "logs");
    std::filesystem::create_directories(loader_dir);

    writeForwardPDEFixtureDir(loader_dir, 1);

    const std::string datadir_arg = datadir.string() + "/";
    const int code = runCli({
        "pann_cli",
        "train",
        "--datadir=" + datadir_arg,
        "--expid=cli_train_smoke",
        "--model=neuralnet",
        "--problem=forwardpde",
        "--test_func=test5",
        "--dim=2",
        "--Ncol_pts=1",
        "--run_solver=false",
        "--write_logs=true"
    });
    REQUIRE(code == 0);

    const auto snapshot = datadir / "args" / "resolved_config_cli_train_smoke_neuralnet_forwardpde.json";
    const auto logfile = datadir / "logs" / "logs_cli_train_smoke_neuralnet_forwardpde.txt";
    REQUIRE(std::filesystem::exists(snapshot));
    REQUIRE(std::filesystem::exists(logfile));
}

// Test: pann_cli train fails when datadir points to a file
TEST_CASE("pann_cli train fails when datadir points to a file", "[cli][train]") {
    const auto root = makeCliTempRoot("train_bad_datadir_file");
    const auto datadir_file = root / "not_a_directory";
    {
        std::ofstream out(datadir_file);
        REQUIRE(out.is_open());
        out << "file, not directory";
    }

    const int code = runCli({
        "pann_cli",
        "train",
        "--datadir=" + datadir_file.string() + "/",
        "--expid=cli_train_bad_datadir",
        "--model=neuralnet",
        "--problem=forwardpde",
        "--test_func=test5",
        "--dim=2",
        "--Ncol_pts=1"
    });
    REQUIRE(code == 1);
}

// Test: pann_cli train retrain mode writes resolved snapshot with retrn filename root
TEST_CASE("pann_cli train retrain mode writes resolved snapshot with retrn filename root", "[cli][train]") {
    const auto root = makeCliTempRoot("train_snapshot_retrain_name");
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const auto datadir = root / "data";
    const auto loader_dir = datadir / "data";
    std::filesystem::create_directories(datadir / "args");
    std::filesystem::create_directories(datadir / "logs");
    std::filesystem::create_directories(datadir / "models");
    writeForwardPDEFixtureDir(loader_dir, 1);

    const std::string datadir_arg = datadir.string() + "/";
    const std::string expid = "cli_snapshot_retrn";

    std::vector<std::string> parse_argv = {
        "pann_cli",
        "--datadir=" + datadir_arg,
        "--expid=" + expid,
        "--model=neuralnet",
        "--problem=forwardpde",
        "--test_func=test5",
        "--dim=2",
        "--Ncol_pts=1"
    };
    std::vector<char*> cargv;
    cargv.reserve(parse_argv.size());
    for (std::string& s : parse_argv) {
        cargv.push_back(const_cast<char*>(s.c_str()));
    }
    ArgParser parser;
    generateMyExperimentArgs(parser);
    parser.parse(static_cast<int>(cargv.size()), cargv.data());
    const Args& args = parser.getArgs();

    auto net = VanillaNeuralNet(args.model_args, args.domain_args.pde_problem, torch::kCPU, torch::kFloat32);
    const std::string base_root = generateFilename(expid, "neuralnet", "forwardpde");
    torch::save(net, datadir_arg + "models/models_" + base_root + ".pt");

    const int code = runCli({
        "pann_cli",
        "train",
        "--datadir=" + datadir_arg,
        "--expid=" + expid,
        "--model=neuralnet",
        "--problem=forwardpde",
        "--test_func=test5",
        "--dim=2",
        "--Ncol_pts=1",
        "--run_solver=false",
        "--load_pretrn_model=true"
    });
    REQUIRE(code == 0);

    const auto expected = datadir / "args" / "resolved_config_cli_snapshot_retrn_retrn_neuralnet_forwardpde.json";
    const auto unexpected = datadir / "args" / "resolved_config_cli_snapshot_retrn_neuralnet_forwardpde.json";
    REQUIRE(std::filesystem::exists(expected));
    REQUIRE_FALSE(std::filesystem::exists(unexpected));
}

namespace {

// Every file a run wrote under datadir, relative to it, excluding the input data.
std::set<std::string> writtenFiles(const std::filesystem::path& datadir) {
    std::set<std::string> files;
    for (const auto& e : std::filesystem::recursive_directory_iterator(datadir)) {
        if (!e.is_regular_file()) continue;
        const auto rel = std::filesystem::relative(e.path(), datadir).generic_string();
        if (rel.rfind("data/", 0) == 0) continue;
        files.insert(rel);
    }
    return files;
}

} // namespace

// Pins what a full train run writes for every model and problem type, so the solver code
// can be restructured without changing the artifacts.
// Test: pann_cli train writes the expected artifacts for every model
TEST_CASE("pann_cli train writes the expected artifacts for every model", "[cli][train][artifacts]") {
    // Every model writes args, csv, model, predictions and stats; all but neuralnet also
    // write a polynomial coefficient bundle.
    auto expected_for = [](const std::string& root, bool poly_coeffs) {
        std::set<std::string> f = {
            "args/resolved_config_" + root + ".json",
            "csvs/csvs_" + root + ".txt",
            "models/models_" + root + ".pt",
            "predictions/predictions_u_" + root + ".pt",
            "stats/stats_" + root + ".txt",
        };
        if (poly_coeffs) f.insert("coefficients/coefficients_" + root + ".pt");
        return f;
    };

    for (const std::string model : {"neuralnet", "polylayer", "polynn", "l2projection"}) {
        for (const std::string problem : {"forwardpde", "regression"}) {
            if (model == "l2projection" && problem == "forwardpde") continue;  // regression only
            const auto root = std::filesystem::temp_directory_path() / "pann_cli_tests" / ("artifacts_" + model + "_" + problem);
            std::filesystem::remove_all(root);
            const auto datadir = root / "data";
            const auto inds = root / "inds";
            writeTotalDegreeIndicesD2M2(inds);
            std::vector<std::string> argv = {
                "pann_cli", "train", "--datadir=" + datadir.string() + "/", "--expid=art",
                "--model=" + model, "--problem=" + problem, "--dim=2",
                "--totaldegree_inds_dir=" + inds.string(), "--training_order=adamonly",
                "--adam_max_epochs=0", "--run_solver=true"};
            if (problem == "forwardpde") {
                writeForwardPDEFixtureDir(datadir / "data", 1);
                argv.insert(argv.end(), {"--test_func=test5", "--Ncol_pts=1"});
            } else {
                const std::string tf = model == "l2projection" ? "test1" : "test4";
                writeDistinctRegressionFixtureDir(datadir / "data", 4, tf);
                argv.insert(argv.end(), {"--test_func=" + tf, "--Ncol_pts=4", "--pde_problem=none", "--bnd_typ=none"});
            }
            INFO(model << " " << problem);
            const auto res = runCliWithCapture(argv);
            INFO(res.err);
            REQUIRE(res.rc == 0);
            const std::string run_root = "art_" + model + "_" + problem;
            auto expected = expected_for(run_root, model != "neuralnet");
            REQUIRE(writtenFiles(datadir) == expected);
            {   // No mislabeled or always-empty sections in any stats file.
                std::ifstream in(datadir / "stats" / ("stats_" + run_root + ".txt"));
                const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
                REQUIRE(text.find("TEST_LOSSES") == std::string::npos);
                REQUIRE(text.find("STRBND_ALPHAS") == std::string::npos);
                REQUIRE(text.find("TEST_ERRORS") != std::string::npos);
            }

            // Retrain: loads the saved model, then writes a second set under <expid>_retrn.
            argv.push_back("--load_pretrn_model=true");
            const auto retrain = runCliWithCapture(argv);
            if (model == "l2projection") {  // closed-form solve: retraining is rejected
                REQUIRE(retrain.rc == 1);
                REQUIRE(retrain.err.find("not supported for --model=l2projection") != std::string::npos);
                continue;
            }
            INFO(retrain.err);
            REQUIRE(retrain.rc == 0);
            const auto retrain_files = expected_for("art_retrn_" + model + "_" + problem, model != "neuralnet");
            expected.insert(retrain_files.begin(), retrain_files.end());
            REQUIRE(writtenFiles(datadir) == expected);
        }
    }
}

// With no trailing slash, outputs used to land beside the directory ("<dir>models/...")
// while the config snapshot went inside it.
// Test: pann_cli train keeps every output inside a datadir given without a trailing slash
TEST_CASE("pann_cli train keeps every output inside a datadir given without a trailing slash", "[cli][train][artifacts]") {
    const auto root = std::filesystem::temp_directory_path() / "pann_cli_tests" / "artifacts_no_slash";
    std::filesystem::remove_all(root);
    const auto datadir = root / "run";
    const auto inds = root / "inds";
    writeTotalDegreeIndicesD2M2(inds);
    writeForwardPDEFixtureDir(datadir / "data", 1);

    const auto res = runCliWithCapture({
        "pann_cli", "train", "--datadir=" + datadir.string(), "--expid=art", "--model=polynn",
        "--problem=forwardpde", "--dim=2", "--test_func=test5", "--Ncol_pts=1",
        "--totaldegree_inds_dir=" + inds.string(), "--training_order=adamonly",
        "--adam_max_epochs=0", "--run_solver=true"});
    INFO(res.err);
    REQUIRE(res.rc == 0);
    const std::string r = "art_polynn_forwardpde";
    REQUIRE(writtenFiles(datadir) == std::set<std::string>{
        "args/resolved_config_" + r + ".json", "coefficients/coefficients_" + r + ".pt",
        "csvs/csvs_" + r + ".txt", "models/models_" + r + ".pt",
        "predictions/predictions_u_" + r + ".pt", "stats/stats_" + r + ".txt"});
    // Nothing next to the directory.
    for (const auto& e : std::filesystem::directory_iterator(root)) {
        INFO(e.path().string());
        REQUIRE((e.path().filename() == "run" || e.path().filename() == "inds"));
    }
}

// End to end: training KdV with the periodic Legendre basis. The polynomial model is periodic
// by construction, so a PolyLayer's periodic boundary loss is zero up to rounding throughout.
// Test: pann_cli trains KdV with the periodic_legendre basis
TEST_CASE("pann_cli trains KdV with the periodic_legendre basis", "[cli][train][periodic]") {
    for (const std::string model : {"polylayer", "polynn"}) {
        for (const std::string manual : {"false", "true"}) {
            INFO("model=" << model << " use_manual_poly_grads=" << manual);
            const auto root = std::filesystem::temp_directory_path() / "pann_cli_tests" /
                              ("periodic_legendre_kdv_" + model + "_" + manual);
            std::filesystem::remove_all(root);
            const auto datadir = root / "data";
            const auto inds = root / "inds";
            writeTotalDegreeIndicesD2M2(inds);
            writeKdvFixtureDir(datadir / "data", 2);

            const auto res = runCliWithCapture({
                "pann_cli", "train", "--datadir=" + datadir.string() + "/", "--expid=pl", "--model=" + model,
                "--problem=forwardpde", "--dim=2", "--test_func=test7", "--pde_problem=kdv",
                "--bnd_typ=periodic", "--initial_cond=true", "--Ncol_pts=2", "--Nbnd_pts=2", "--Nic_pts=2",
                "--basis_typ=periodic_legendre", "--use_manual_poly_grads=" + manual,
                "--totaldegree_inds_dir=" + inds.string(), "--training_order=adamonly",
                "--adam_max_epochs=5", "--adam_print_interval=1", "--run_solver=true"});
            INFO(res.err);
            REQUIRE(res.rc == 0);
            if (model != "polylayer") continue;

            std::ifstream in(datadir / "stats" / ("stats_pl_" + model + "_forwardpde.txt"));
            REQUIRE(in.is_open());
            std::string line;
            while (std::getline(in, line) && line != "BND_LOSSES") {}
            REQUIRE(line == "BND_LOSSES");
            int n = 0;
            while (std::getline(in, line) && !line.empty()) {
                std::istringstream values(line);
                for (double v; values >> v; ++n) {
                    REQUIRE(std::abs(v) < 1e-8);
                }
            }
            REQUIRE(n > 0);
        }
    }
}

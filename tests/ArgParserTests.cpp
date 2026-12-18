#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "config/ArgParser.h"
#include "TestDataFixtures.h"
#include "TestSupport.h"

namespace {

std::filesystem::path writeJsonConfig(const std::filesystem::path& root,
                                      const std::string& name,
                                      const std::string& json_body) {
    std::filesystem::create_directories(root);
    const auto path = root / name;
    std::ofstream out(path);
    REQUIRE(out.is_open());
    out << json_body;
    return path;
}

} // namespace

// Verifies the happy-path parse for the minimum forward-PDE argument set.
// Test: ArgParser parses minimal forwardpde args
TEST_CASE("ArgParser parses minimal forwardpde args", "[argparser]") {
    const auto root = makeTempRoot("arg_parser");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    const auto args = parseArgs(makeBaseArgv(datadir, "neuralnet", "argparse_smoke"));
    REQUIRE(args.model_args.model_type == "neuralnet");
    REQUIRE(args.training_args.problem == "forwardpde");
    REQUIRE(args.domain_args.test_func == "test5");
}

// Ensures unknown CLI flags are rejected immediately with a clear parser error.
// Test: ArgParser rejects unknown argument names
TEST_CASE("ArgParser rejects unknown argument names", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_unknown_arg");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_unknown_arg");
    argv.push_back("--unknown_option=1");

    REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("Unknown argument"));
}

// Ensures enum validation rejects unsupported model names.
// Test: ArgParser rejects invalid model enum
TEST_CASE("ArgParser rejects invalid model enum", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_bad_model");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_bad_model");
    argv.push_back("--model=not_a_model");

    REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("Invalid value for argument: --model"));
}

// Ensures numeric validators fail for malformed integer values.
// Test: ArgParser rejects invalid integer argument
TEST_CASE("ArgParser rejects invalid integer argument", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_bad_dim");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_bad_dim");
    argv.push_back("--dim=abc");

    REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("Invalid value for argument: --dim"));
}

// Confirms cross-field validation catches an incompatible problem/test_func pair.
// Test: ArgParser validates incompatible test_func/problem combinations
TEST_CASE("ArgParser validates incompatible test_func/problem combinations", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_bad_combo");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_bad_combo");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");

    REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("test5 requires problem=forwardpde"));
}

// Ensures parser rejects CLI tokens that are not key=value pairs.
// Test: ArgParser rejects invalid argument format tokens
TEST_CASE("ArgParser rejects invalid argument format tokens", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_invalid_format");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_invalid_format");
    argv.push_back("--model");

    REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("Invalid argument format"));
}

// Ensures required arguments are enforced when the user provides only a subset.
// Test: ArgParser enforces required arguments
TEST_CASE("ArgParser enforces required arguments", "[argparser]") {
    std::vector<std::string> argv = {
        "pann_cli",
        "--model=neuralnet",
        "--problem=forwardpde",
        "--test_func=test5"
    };

    REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("Missing required arguments"));
}

// Verifies config-file loading works and explicit CLI values override config values.
// Test: ArgParser loads --config and applies CLI precedence
TEST_CASE("ArgParser loads --config and applies CLI precedence", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_config_precedence");
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);

    const auto cfg = writeJsonConfig(
        root,
        "config.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "/tmp/from_config/",
  "expid": "from_config",
  "dtype": "float32",
  "test_func": "test5"
})");

    std::vector<std::string> argv = {
        "pann_cli",
        "--config=" + cfg.string(),
        "--datadir=/tmp/from_cli/",
        "--expid=from_cli"
    };

    std::vector<std::string> storage = argv;
    std::vector<char*> cargv;
    cargv.reserve(storage.size());
    for (std::string& s : storage) cargv.push_back(const_cast<char*>(s.c_str()));

    ArgParser parser;
    generateMyExperimentArgs(parser);
    REQUIRE_NOTHROW(parser.parse(static_cast<int>(cargv.size()), cargv.data()));

    const Args& args = parser.getArgs();
    REQUIRE(args.model_args.model_type == "neuralnet");
    REQUIRE(args.training_args.problem == "forwardpde");
    REQUIRE(args.domain_args.test_func == "test5");
    REQUIRE(parser.getArgument("--datadir") == "/tmp/from_cli/");
    REQUIRE(parser.getArgument("--expid") == "from_cli");
}

// Ensures JSON scientific-notation floats keep full precision instead of truncating to zero.
// Test: ArgParser preserves scientific-notation config floats
TEST_CASE("ArgParser preserves scientific-notation config floats", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_scientific_float");
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);

    const auto cfg = writeJsonConfig(
        root,
        "config_scientific.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "/tmp/from_config/",
  "expid": "scientific_cfg",
  "dtype": "float32",
  "test_func": "test5",
  "causal_epsilon": 1e-08
})");

    std::vector<std::string> argv = {
        "pann_cli",
        "--config=" + cfg.string()
    };

    std::vector<std::string> storage = argv;
    std::vector<char*> cargv;
    cargv.reserve(storage.size());
    for (std::string& s : storage) cargv.push_back(const_cast<char*>(s.c_str()));

    ArgParser parser;
    generateMyExperimentArgs(parser);
    REQUIRE_NOTHROW(parser.parse(static_cast<int>(cargv.size()), cargv.data()));

    const Args& args = parser.getArgs();
    REQUIRE(args.training_args.causal_epsilon == Catch::Approx(1e-8));
    REQUIRE(std::stof(parser.getArgument("--causal_epsilon")) == Catch::Approx(1e-8));
}

// Ensures the manual polynomial-gradient toggle parses from CLI and config.
// Test: ArgParser parses use_manual_poly_grads from CLI and config
TEST_CASE("ArgParser parses use_manual_poly_grads from CLI and config", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_manual_poly_grads");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    SECTION("CLI flag sets manual polynomial gradients") {
        auto argv = makeBaseArgv(datadir, "polylayer", "argparse_manual_poly_cli");
        argv.push_back("--use_manual_poly_grads=true");

        const auto args = parseArgs(argv);
        REQUIRE(args.training_args.use_manual_poly_grads == true);
    }

    SECTION("Config flag sets manual polynomial gradients") {
        std::filesystem::remove_all(root / "cfg");
        std::filesystem::create_directories(root / "cfg");
        const auto cfg = writeJsonConfig(
            root / "cfg",
            "config_manual_poly.json",
            R"({
  "model": "polylayer",
  "problem": "regression",
  "datadir": "/tmp/from_config/",
  "expid": "manual_poly_cfg",
  "dtype": "float32",
  "test_func": "test4",
  "pde_problem": "none",
  "bnd_typ": "none",
  "use_manual_poly_grads": true
})");

        std::vector<std::string> argv = {
            "pann_cli",
            "--config=" + cfg.string()
        };

        std::vector<std::string> storage = argv;
        std::vector<char*> cargv;
        cargv.reserve(storage.size());
        for (std::string& s : storage) cargv.push_back(const_cast<char*>(s.c_str()));

        ArgParser parser;
        generateMyExperimentArgs(parser);
        REQUIRE_NOTHROW(parser.parse(static_cast<int>(cargv.size()), cargv.data()));

        const Args& args = parser.getArgs();
        REQUIRE(args.training_args.use_manual_poly_grads == true);
        REQUIRE((parser.getArgument("--use_manual_poly_grads") == "1" ||
                 parser.getArgument("--use_manual_poly_grads") == "true"));
    }
}

// Covers cross-field runtime safety checks for zero-valued intervals.
// Test: ArgParser rejects zero-valued runtime intervals
TEST_CASE("ArgParser rejects zero-valued runtime intervals", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_zero_intervals");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    SECTION("adam_print_interval must be > 0") {
        auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_zero_print_interval");
        argv.push_back("--adam_print_interval=0");
        REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("adam_print_interval must be > 0"));
    }

    SECTION("adam_truncate_interval must be > 0") {
        auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_zero_adam_truncate_interval");
        argv.push_back("--adam_truncate_interval=0");
        REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("adam_truncate_interval must be > 0"));
    }

    SECTION("lambda_upd_interval must be > 0") {
        auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_zero_lambda_upd_interval");
        argv.push_back("--lambda_upd_interval=0");
        REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("lambda_upd_interval must be > 0"));
    }
}

// Ensures causal training validation rejects regression mode.
// Test: ArgParser rejects causal training when problem is regression
TEST_CASE("ArgParser rejects causal training when problem is regression", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_causal_regression");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_causal_regression");
    argv.push_back("--problem=regression");
    argv.push_back("--pde_problem=none");
    argv.push_back("--bnd_typ=none");
    argv.push_back("--test_func=test4");
    argv.push_back("--causal_training=true");
    argv.push_back("--Nt_steps=4");

    REQUIRE_THROWS_WITH(
        parseArgs(argv),
        Catch::Matchers::ContainsSubstring("causal_training requires problem=forwardpde"));
}

// Ensures poly-only LBFGS warm-start is restricted to polynomial-capable models.
// Test: ArgParser validates polycoeff_lbfgs_init model compatibility
TEST_CASE("ArgParser validates polycoeff_lbfgs_init model compatibility", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_polycoeff_lbfgs_init");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    SECTION("rejects neuralnet model") {
        auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_polycoeff_init_bad_model");
        argv.push_back("--polycoeff_lbfgs_init=true");
        argv.push_back("--polycoeff_lbfgs_init_steps=2");
        REQUIRE_THROWS_WITH(
            parseArgs(argv),
            Catch::Matchers::ContainsSubstring(
                "polycoeff_lbfgs_init=true is only supported for --model=polylayer or --model=polynn"));
    }

    SECTION("accepts polylayer model") {
        auto argv = makeBaseArgv(datadir, "polylayer", "argparse_polycoeff_init_polylayer");
        argv.push_back("--polycoeff_lbfgs_init=true");
        argv.push_back("--polycoeff_lbfgs_init_steps=2");
        const auto args = parseArgs(argv);
        REQUIRE(args.training_args.polycoeff_lbfgs_init == true);
        REQUIRE(args.training_args.polycoeff_lbfgs_init_steps == 2);
    }
}

TEST_CASE("ArgParser validates PolyNet branch-specific Adam learning rates", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_polynet_branch_adam_lrs");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    SECTION("rejects branch-specific Adam LRs on non-PolyNet model") {
        auto argv = makeBaseArgv(datadir, "polylayer", "argparse_branch_adam_bad_model");
        argv.push_back("--adam_nn_max_lr=1e-4");
        argv.push_back("--adam_poly_max_lr=1e-3");
        REQUIRE_THROWS_WITH(
            parseArgs(argv),
            Catch::Matchers::ContainsSubstring(
                "adam_nn_* and adam_poly_* learning-rate overrides are only supported for --model=polynn"));
    }

    SECTION("accepts branch-specific Adam LRs on PolyNet model") {
        auto argv = makeBaseArgv(datadir, "polynn", "argparse_branch_adam_polynn");
        argv.push_back("--nn_init=torch_default");
        argv.push_back("--adam_nn_min_lr=1e-5");
        argv.push_back("--adam_nn_max_lr=1e-4");
        argv.push_back("--adam_poly_min_lr=1e-4");
        argv.push_back("--adam_poly_max_lr=1e-3");
        const auto args = parseArgs(argv);
        REQUIRE(args.training_args.adam_args.nn_min_lr == Catch::Approx(1e-5));
        REQUIRE(args.training_args.adam_args.nn_max_lr == Catch::Approx(1e-4));
        REQUIRE(args.training_args.adam_args.poly_min_lr == Catch::Approx(1e-4));
        REQUIRE(args.training_args.adam_args.poly_max_lr == Catch::Approx(1e-3));
    }
}

TEST_CASE("ArgParser parses lbfgs_disable_l1_reg", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_lbfgs_disable_l1");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "polylayer", "argparse_lbfgs_disable_l1");
    argv.push_back("--training_order=lbfgsonly");
    argv.push_back("--lbfgs_disable_l1_reg=true");
    const auto args = parseArgs(argv);
    REQUIRE(args.training_args.lbfgs_args.disable_l1_reg == true);
}

// Test: ArgParser requires explicit none-valued PDE/boundary args for regression
TEST_CASE("ArgParser requires pde_problem=none and bnd_typ=none for regression", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_regression_none_required");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    SECTION("fails when regression omits explicit none args") {
        auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_regression_missing_none");
        argv.push_back("--problem=regression");
        argv.push_back("--test_func=test4");
        REQUIRE_THROWS_WITH(
            parseArgs(argv),
            Catch::Matchers::ContainsSubstring("regression requires explicit --pde_problem=none"));
    }

    SECTION("parses when regression provides explicit none args") {
        auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_regression_with_none");
        argv.push_back("--problem=regression");
        argv.push_back("--test_func=test4");
        argv.push_back("--pde_problem=none");
        argv.push_back("--bnd_typ=none");
        const auto args = parseArgs(argv);
        REQUIRE(args.training_args.problem == "regression");
        REQUIRE(args.domain_args.pde_problem == "none");
        REQUIRE(args.domain_args.bnd_typ == "none");
    }
}

// Verifies CSV output appends new experiment rows without duplicating the header.
// Test: ArgParser saveArgCSVLine appends rows instead of truncating
TEST_CASE("ArgParser saveArgCSVLine appends rows instead of truncating", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_csv_append");
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_csv_append");
    std::vector<std::string> storage = argv;
    std::vector<char*> cargv;
    cargv.reserve(storage.size());
    for (std::string& s : storage) {
        cargv.push_back(const_cast<char*>(s.c_str()));
    }

    ArgParser parser;
    generateMyExperimentArgs(parser);
    parser.parse(static_cast<int>(cargv.size()), cargv.data());

    REQUIRE_NOTHROW(parser.saveArgCSVLine(1.0, 2.0, 3.0, 4, "append_rows", datadir));
    REQUIRE_NOTHROW(parser.saveArgCSVLine(5.0, 6.0, 7.0, 8, "append_rows", datadir));

    const auto csv_path = std::filesystem::path(datadir) / "csvs" / "csvs_append_rows.txt";
    REQUIRE(std::filesystem::exists(csv_path));

    std::ifstream in(csv_path);
    REQUIRE(in.is_open());
    std::vector<std::string> lines;
    for (std::string line; std::getline(in, line); ) {
        if (!line.empty()) lines.push_back(line);
    }

    REQUIRE(lines.size() == 3); // header + two rows
    REQUIRE(lines[0].find("final_error") != std::string::npos);
    REQUIRE(lines[1].find(", 1, 2, 3, 4, ") != std::string::npos);
    REQUIRE(lines[2].find(", 5, 6, 7, 8, ") != std::string::npos);
}

// Ensures an unset adam_lr_decay_steps decays over the whole Adam stage; an explicit value wins.
// Test: ArgParser defaults adam_lr_decay_steps to adam_max_epochs
TEST_CASE("ArgParser defaults adam_lr_decay_steps to adam_max_epochs", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_adam_decay_steps_default");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    auto argv = makeBaseArgv(datadir, "neuralnet", "argparse_adam_decay_steps");
    argv.push_back("--adam_max_epochs=1234");
    REQUIRE(parseArgs(argv).training_args.adam_args.lr_decay_steps == 1234);

    argv.push_back("--adam_lr_decay_steps=500");
    REQUIRE(parseArgs(argv).training_args.adam_args.lr_decay_steps == 500);
}

namespace {
ArgParser parseWithParser(const std::vector<std::string>& argv_like) {
    std::vector<std::string> storage = argv_like;
    std::vector<char*> argv;
    for (std::string& s : storage) argv.push_back(const_cast<char*>(s.c_str()));
    ArgParser parser;
    generateMyExperimentArgs(parser);
    parser.parse(static_cast<int>(argv.size()), argv.data());
    return parser;
}
} // namespace

// Outputs are built as datadir + "models/...", so a datadir without a trailing '/'
// used to write to "<dir>models/..." next to the intended directory.
// Test: ArgParser adds a trailing slash to datadir
TEST_CASE("ArgParser adds a trailing slash to datadir", "[argparser]") {
    auto parser = parseWithParser(makeBaseArgv("/tmp/some/run", "neuralnet", "datadir_slash"));
    REQUIRE(parser.getArgument("--datadir") == "/tmp/some/run/");
    auto unchanged = parseWithParser(makeBaseArgv("/tmp/some/run/", "neuralnet", "datadir_slash"));
    REQUIRE(unchanged.getArgument("--datadir") == "/tmp/some/run/");
}

// The public getters used to return false/0 for a missing or bad key.
// Test: ArgParser public getters reject missing and malformed keys
TEST_CASE("ArgParser public getters reject missing and malformed keys", "[argparser]") {
    ArgParser unparsed;
    REQUIRE_THROWS_AS(unparsed.getArgs(), std::logic_error);

    auto parser = parseWithParser(makeBaseArgv("/tmp/", "neuralnet", "getter_checks"));
    REQUIRE(parser.getBoolArgument("--run_solver") == false);  // registered with a default
    REQUIRE_THROWS_WITH(parser.getBoolArgument("--run_solvr"), Catch::Matchers::ContainsSubstring("--run_solvr"));
    REQUIRE_THROWS(parser.getIntArgument("--gpu_device"));  // optional and not given
    REQUIRE_FALSE(parser.hasArgument("--gpu_device"));
    REQUIRE_THROWS_WITH(parser.getIntArgument("--expid"), Catch::Matchers::ContainsSubstring("Invalid integer"));
    REQUIRE_THROWS_WITH(parser.getBoolArgument("--expid"), Catch::Matchers::ContainsSubstring("Invalid boolean"));
}

// The polycoeff_lbfgs_init warm start reads the LBFGS settings, so they must be parsed
// under adamonly too (they used to be skipped and silently replaced by defaults).
// Test: ArgParser parses LBFGS settings under adamonly
TEST_CASE("ArgParser parses LBFGS settings under adamonly", "[argparser]") {
    auto argv = makeBaseArgv("/tmp/", "polylayer", "adamonly_lbfgs");
    argv.insert(argv.end(), {"--training_order=adamonly", "--polycoeff_lbfgs_init=true",
                             "--polycoeff_lbfgs_init_steps=3", "--lbfgs_max_lr=0.5",
                             "--lbfgs_memory_history=7", "--lbfgs_tolerance_grad=1e-5"});
    const auto lbfgs = parseArgs(argv).training_args.lbfgs_args;
    REQUIRE(lbfgs.max_lr == 0.5);
    REQUIRE(lbfgs.memory_history == 7);
    REQUIRE(lbfgs.tolerance_grad == Catch::Approx(1e-5));
}

// The canonical Kuramoto-Sivashinsky name is ASCII; the old en-dash name and the
// hyphenated spelling are aliases.
// Test: ArgParser maps Kuramoto-Sivashinsky aliases to the ASCII name
TEST_CASE("ArgParser maps Kuramoto-Sivashinsky aliases to the ASCII name", "[argparser]") {
    for (const std::string name : {"kuramoto_sivashinsky", "kuramoto-sivashinsky", "kuramoto–sivashinsky_chaotic"}) {
        INFO(name);
        auto argv = makeBaseArgv("/tmp/", "neuralnet", "ks_alias");
        argv.insert(argv.end(), {"--test_func=test8", "--pde_problem=" + name, "--bnd_typ=periodic"});
        const auto args = parseArgs(argv);
        REQUIRE(args.domain_args.pde_problem == "kuramoto_sivashinsky");
        REQUIRE(args.domain_args.initial_cond);
    }
}

// Gradient annealing is only meaningful for models with a network branch.
// Test: ArgParser rejects loss_reweight_scheme=grad for polynomial-only models
TEST_CASE("ArgParser rejects grad loss reweighting for polynomial-only models", "[argparser]") {
    const auto root = makeTempRoot("arg_parser_grad_reweight_model");
    const std::string datadir = (root / "data").string() + "/";
    std::filesystem::create_directories(root / "data");

    for (const std::string model : {"polylayer", "l2projection"}) {
        INFO("model=" << model);
        auto argv = makeBaseArgv(datadir, model, "argparse_grad_reweight_" + model);
        argv.push_back("--loss_reweight_scheme=grad");
        REQUIRE_THROWS_WITH(parseArgs(argv),
                            Catch::Matchers::ContainsSubstring("loss_reweight_scheme=grad is only supported"));
    }
    for (const std::string model : {"neuralnet", "polynn"}) {
        INFO("model=" << model);
        auto argv = makeBaseArgv(datadir, model, "argparse_grad_reweight_" + model);
        argv.push_back("--loss_reweight_scheme=grad");
        REQUIRE_NOTHROW(parseArgs(argv));
    }
}

// Test: ArgParser validates the periodic_legendre basis settings
TEST_CASE("ArgParser validates the periodic_legendre basis settings", "[argparser][periodic]") {
    auto kdvArgv = [](const std::string& model, const std::string& bnd_typ) {
        auto argv = makeBaseArgv("/tmp/", model, "periodic_basis_" + model);
        argv.insert(argv.end(), {"--test_func=test7", "--pde_problem=kdv", "--bnd_typ=" + bnd_typ,
                                 "--initial_cond=true"});
        return argv;
    };

    for (const std::string model : {"polylayer", "polynn"}) {
        INFO("model=" << model);
        auto argv = kdvArgv(model, "periodic");
        argv.insert(argv.end(), {"--basis_typ=periodic_legendre", "--periodic_basis_order=2"});
        const auto args = parseArgs(argv);
        const PolyLayerArgs* poly = std::get_if<PolyLayerArgs>(&args.model_args.arch);
        if (const auto* polynet = std::get_if<PolyNetArgs>(&args.model_args.arch)) poly = &polynet->polylayer_args;
        REQUIRE(poly != nullptr);
        REQUIRE(poly->basis_typ == BasisType::PeriodicLegendre);
        REQUIRE(poly->periodic_basis_order == 2);
    }

    {   // A periodic basis needs a periodic boundary.
        auto argv = makeBaseArgv("/tmp/", "polylayer", "periodic_basis_dirichlet");  // test5: Poisson, Dirichlet
        argv.push_back("--basis_typ=periodic_legendre");
        REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("requires problem=forwardpde and bnd_typ=periodic"));
    }
    {   // The order is meaningless for the plain basis.
        auto argv = kdvArgv("polylayer", "periodic");
        argv.push_back("--periodic_basis_order=3");
        REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("only used with basis_typ=periodic_legendre"));
    }
    {
        auto argv = kdvArgv("polylayer", "periodic");
        argv.insert(argv.end(), {"--basis_typ=periodic_legendre", "--periodic_basis_order=-1"});
        REQUIRE_THROWS_WITH(parseArgs(argv), Catch::Matchers::ContainsSubstring("periodic_basis_order must be >= 0"));
    }
}

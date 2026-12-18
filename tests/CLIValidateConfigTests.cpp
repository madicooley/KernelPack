#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "CLI.h"

namespace {

struct CliRunResult {
    int rc = 1;
    std::string out;
    std::string err;
};

CliRunResult runCliWithArgs(const std::vector<std::string>& args) {
    std::vector<std::string> argv_storage = args;
    std::vector<char*> argv;
    argv.reserve(argv_storage.size());
    for (std::string& arg : argv_storage) {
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

// Per-process scratch directory: validate-config writes <datadir>args/..., so a shared
// "/tmp/" datadir let concurrent runs and different users collide.
std::string scratchDir() {
    static const std::string dir = [] {
        const auto d = std::filesystem::temp_directory_path() /
                       ("pann_cli_validate_" + std::to_string(::getpid()));
        std::filesystem::create_directories(d);
        return d.string() + "/";
    }();
    return dir;
}

// Writes a config into the scratch directory; "@SCRATCH@" in the JSON becomes scratchDir().
std::string writeJsonFile(const std::string& filename, std::string json_content) {
    for (std::size_t pos; (pos = json_content.find("@SCRATCH@")) != std::string::npos;) {
        json_content.replace(pos, 9, scratchDir());
    }
    const auto path = std::filesystem::path(scratchDir()) / filename;
    std::ofstream out(path);
    REQUIRE(out.is_open());
    out << json_content;
    out.close();
    return path.string();
}

} // namespace

// Test: validate-config succeeds for valid minimal CLI args
TEST_CASE("validate-config succeeds for valid minimal CLI args", "[CLI][validate-config]") {
    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--model=neuralnet",
        "--problem=forwardpde",
        "--datadir=" + scratchDir(),
        "--expid=validate_ok",
        "--dtype=float32",
        "--test_func=test5"
    });

    REQUIRE(res.rc == 0);
    REQUIRE(res.out.find("Config validation successful.") != std::string::npos);
}

// Test: validate-config succeeds with valid --config json
TEST_CASE("validate-config succeeds with valid --config json", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_ok_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "@SCRATCH@",
  "expid": "from_config",
  "dtype": "float32",
  "test_func": "test5"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 0);
}

// Test: validate-config fails on invalid enum value in config
TEST_CASE("validate-config fails on invalid enum value in config", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_bad_enum_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "@SCRATCH@",
  "expid": "bad_enum",
  "dtype": "float16",
  "test_func": "test5"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("Invalid value for argument: --dtype (got 'float16')") != std::string::npos);
}

// Test: validate-config CLI overrides config values
TEST_CASE("validate-config CLI overrides config values", "[CLI][validate-config][precedence]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_cli_precedence_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "@SCRATCH@from_config/",
  "expid": "config_expid",
  "dtype": "float32",
  "test_func": "test5"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg,
        "--model=polynn",
        "--datadir=" + scratchDir() + "from_cli/",
        "--expid=cli_expid",
        "--dtype=float64"
    });

    REQUIRE(res.rc == 0);
}

// Test: validate-config accepts neuralnet config from file
TEST_CASE("validate-config accepts neuralnet config from file", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_neuralnet_model_only_p2.json",
        R"({"model":"neuralnet","problem":"forwardpde","test_func":"test5"})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg,
        "--datadir=" + scratchDir(),
        "--expid=cli_cfg_neuralnet"
    });

    REQUIRE(res.rc == 0);
}

// Test: validate-config accepts polynn config from file
TEST_CASE("validate-config accepts polynn config from file", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_polynn_model_only_p2.json",
        R"({"model":"polynn","problem":"forwardpde","test_func":"test5"})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg,
        "--datadir=" + scratchDir(),
        "--expid=cli_cfg_polynn"
    });

    REQUIRE(res.rc == 0);
}

// Test: validate-config fails on invalid model enum
TEST_CASE("validate-config fails on invalid model enum", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_invalid_model_only_p2.json",
        R"({"model":"invalid_model","problem":"forwardpde","test_func":"test5"})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg,
        "--datadir=" + scratchDir(),
        "--expid=cli_cfg_invalid"
    });

    REQUIRE(res.rc == 1);
}

// Test: validate-config fails when enum key type is not string
TEST_CASE("validate-config fails when enum key type is not string", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_bad_enum_type_p2.json",
        R"({
  "model": 42,
  "problem": "forwardpde",
  "datadir": "@SCRATCH@",
  "expid": "bad_enum_type",
  "dtype": "float32",
  "test_func": "test5"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("Invalid value for argument: --model (got '42')") != std::string::npos);
}

// Test: validate-config fails when required args are missing and not overridden
TEST_CASE("validate-config fails when required args are missing and not overridden", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_missing_required_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "test_func": "test5"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("Missing required arguments") != std::string::npos);
}

// Test: validate-config fails when numeric option has wrong type
TEST_CASE("validate-config fails when numeric option has wrong type", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_bad_numeric_type_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "@SCRATCH@",
  "expid": "bad_numeric_type",
  "dtype": "float32",
  "test_func": "test5",
  "dim": "abc"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("Invalid value for argument: --dim") != std::string::npos);
}

// Test: validate-config fails on malformed json config
TEST_CASE("validate-config fails on malformed json config", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_malformed_json_p2.json",
        R"({"model": "neuralnet",)");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("parse error") != std::string::npos);
}

// Test: validate-config fails on incompatible problem and test_func
TEST_CASE("validate-config fails on incompatible problem and test_func", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_problem_testfunc_mismatch_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "regression",
  "datadir": "@SCRATCH@",
  "expid": "bad_problem_testfunc",
  "dtype": "float32",
  "test_func": "test5",
  "pde_problem": "none",
  "bnd_typ": "none"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("test5 requires problem=forwardpde") != std::string::npos);
}

// Test: validate-config fails when datadir is a file path
TEST_CASE("validate-config fails when datadir is a file path", "[CLI][validate-config]") {
    const auto root = std::filesystem::temp_directory_path() / "pann_validate_bad_datadir";
    std::filesystem::create_directories(root);
    const auto datadir_file = root / "not_a_directory";
    {
        std::ofstream out(datadir_file);
        REQUIRE(out.is_open());
        out << "file, not directory";
    }

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--model=neuralnet",
        "--problem=forwardpde",
        "--datadir=" + datadir_file.string() + "/",
        "--expid=validate_bad_datadir",
        "--dtype=float32",
        "--test_func=test5"
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("pann_cli error:") != std::string::npos);
}

// Test: validate-config fails when test7 uses wrong pde problem
TEST_CASE("validate-config fails when test7 uses wrong pde problem", "[CLI][validate-config]") {
    const std::string cfg = writeJsonFile(
        "pann_validate_test7_wrong_pde_p2.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "@SCRATCH@",
  "expid": "test7_wrong_pde",
  "dtype": "float32",
  "test_func": "test7",
  "pde_problem": "allencahn",
  "initial_cond": "true"
})");

    const CliRunResult res = runCliWithArgs({
        "pann_cli",
        "validate-config",
        "--config=" + cfg
    });

    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("test7 requires pde_problem=kdv") != std::string::npos);
}

// The parser's registered arguments are the only config schema, so every shipped
// experiment config must validate. This catches drift between configs and the parser.
// Test: validate-config accepts every shipped experiment config
TEST_CASE("validate-config accepts every shipped experiment config", "[CLI][validate-config]") {
    const auto experiments = std::filesystem::path(PANN_SOURCE_DIR) / "experiments";
    REQUIRE(std::filesystem::is_directory(experiments));
    const auto datadir = std::filesystem::path(scratchDir()) / "shipped_configs";
    std::filesystem::create_directories(datadir);

    int n_configs = 0;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(experiments)) {
        if (entry.path().extension() != ".json") continue;
        ++n_configs;
        const CliRunResult res = runCliWithArgs({
            "pann_cli",
            "validate-config",
            "--config=" + entry.path().string(),
            "--datadir=" + datadir.string() + "/",
            "--expid=shipped_config_check"
        });
        INFO(entry.path().string() << "\n" << res.err);
        CHECK(res.rc == 0);
    }
    REQUIRE(n_configs > 0);
}

// Test: validate-config rejects keys that are not registered parser arguments
TEST_CASE("validate-config rejects keys that are not registered parser arguments", "[CLI][validate-config]") {
    // adam_betas and lambda_skip were once listed in a separate schema but never parsed.
    for (const std::string key : {"adam_betas", "lambda_skip", "config"}) {
        const std::string cfg = writeJsonFile(
            "pann_validate_unregistered_" + key + ".json",
            R"({"model":"neuralnet","problem":"forwardpde","test_func":"test5",")" + key + R"(":"x"})");
        const CliRunResult res = runCliWithArgs({
            "pann_cli",
            "validate-config",
            "--config=" + cfg,
            "--datadir=" + scratchDir(),
            "--expid=unregistered_key"
        });
        INFO(key);
        REQUIRE(res.rc == 1);
        REQUIRE(res.err.find("Unknown argument in config: " + key) != std::string::npos);
    }
}

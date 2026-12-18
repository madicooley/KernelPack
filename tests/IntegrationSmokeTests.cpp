#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "CLI.h"

#include "TestDataFixtures.h"

namespace {

struct CliRunResult {
    int rc = 1;
    std::string out;
    std::string err;
};

CliRunResult runCliWithCapture(const std::vector<std::string>& args) {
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

int runCliNoCapture(const std::vector<std::string>& args) {
    std::vector<std::string> argv_storage = args;
    std::vector<char*> argv;
    argv.reserve(argv_storage.size());
    for (std::string& arg : argv_storage) {
        argv.push_back(const_cast<char*>(arg.c_str()));
    }
    return runPANNCLI(static_cast<int>(argv.size()), argv.data());
}

std::string writeJsonFile(const std::filesystem::path& dir,
                          const std::string& filename,
                          const std::string& json_content) {
    std::filesystem::create_directories(dir);
    const auto path = dir / filename;
    std::ofstream out(path);
    REQUIRE(out.is_open());
    out << json_content;
    out.close();
    return path.string();
}

} // namespace

// Test: integration help command prints usage
TEST_CASE("integration help command prints usage", "[integration][cli]") {
    const CliRunResult res = runCliWithCapture({"pann_cli", "help"});
    REQUIRE(res.rc == 0);
    REQUIRE(res.out.find("Usage:") != std::string::npos);
    REQUIRE(res.out.find("[train|validate-config|help]") != std::string::npos);
}

// Test: integration unknown command returns actionable error
TEST_CASE("integration unknown command returns actionable error", "[integration][cli]") {
    const CliRunResult res = runCliWithCapture({"pann_cli", "bogus-cmd"});
    REQUIRE(res.rc == 1);
    REQUIRE(res.err.find("Unknown command: bogus-cmd") != std::string::npos);
    REQUIRE(res.err.find("Run `pann_cli help` for usage.") != std::string::npos);
}

// Test: integration validate-config merges config and cli and writes snapshot
TEST_CASE("integration validate-config merges config and cli and writes snapshot", "[integration][cli]") {
    const auto root = makeTempRoot("integration_validate_config");
    const auto datadir = root / "data";
    const auto cfgdir = root / "cfg";

    const std::string cfg = writeJsonFile(
        cfgdir,
        "integration_validate_config.json",
        R"({
  "model": "neuralnet",
  "problem": "forwardpde",
  "datadir": "/tmp/from_config/",
  "expid": "from_config",
  "dtype": "float32",
  "test_func": "test5"
})");

    const std::string datadir_arg = datadir.string() + "/";
    const std::string expid = "integration_validate_override";
    const CliRunResult res = runCliWithCapture({
        "pann_cli",
        "validate-config",
        "--config=" + cfg,
        "--datadir=" + datadir_arg,
        "--expid=" + expid
    });

    REQUIRE(res.rc == 0);

    const auto snapshot = datadir / "args" / "resolved_config_integration_validate_override_neuralnet_forwardpde.json";
    REQUIRE(std::filesystem::exists(snapshot));

    std::ifstream in(snapshot);
    REQUIRE(in.is_open());
    nlohmann::json j;
    in >> j;

    REQUIRE(j["metadata"]["command"] == "validate-config");
    REQUIRE(j["resolved_args"]["expid"] == expid);
    REQUIRE(j["resolved_args"]["datadir"] == datadir_arg);
}

// Test: integration write-log failure does not corrupt later cli calls
TEST_CASE("integration write-log failure does not corrupt later cli calls", "[integration][cli]") {
    const auto root = makeTempRoot("integration_logs_restore");
    const auto datadir = root / "data";
    const auto loader_dir = datadir / "data";
    writeForwardPDEFixtureDir(loader_dir);
    std::filesystem::remove_all(datadir / "logs");
    {
        std::ofstream log_blocker(datadir / "logs");
        REQUIRE(log_blocker.is_open());
    }

    const std::string datadir_arg = datadir.string() + "/";
    const int rc_fail = runCliNoCapture({
        "pann_cli",
        "train",
        "--datadir=" + datadir_arg,
        "--expid=integration_logs_restore",
        "--model=neuralnet",
        "--problem=forwardpde",
        "--test_func=test5",
        "--dim=2",
        "--Ncol_pts=1",
        "--run_solver=false",
        "--write_logs=true"
    });
    REQUIRE(rc_fail == 1);

    const int rc_help = runCliNoCapture({"pann_cli", "help"});
    REQUIRE(rc_help == 0);
}

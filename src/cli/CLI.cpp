#include "CLI.h"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "utils/utils.h"
#include "config/ArgParser.h"
#include "solvers/SolverRunner.h"

namespace {

class ScopedCoutRedirect {
public:
    bool enable(const std::string& path) {
        out_file_.open(path);
        if (!out_file_.is_open()) return false;
        old_buf_ = std::cout.rdbuf(out_file_.rdbuf());
        active_ = true;
        return true;
    }

    void disable() {
        if (!active_) return;
        std::cout.rdbuf(old_buf_);
        out_file_.close();
        old_buf_ = nullptr;
        active_ = false;
    }

    ~ScopedCoutRedirect() {
        disable();
    }

private:
    std::ofstream out_file_;
    std::streambuf* old_buf_ = nullptr;
    bool active_ = false;
};

std::string toLower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

void printUsage() {
    std::cout
        << "Usage:\n"
        << "  pann_cli [train|validate-config|help] --key=value ...\n\n"
        << "Examples:\n"
        << "  pann_cli train --model=neuralnet --problem=forwardpde --datadir=/tmp/ --expid=run1 --run_solver=true\n"
        << "  pann_cli validate-config --config=/path/to/config.json --datadir=/tmp/ --expid=dryrun\n";
}

std::string parseCommand(int argc, char* argv[], int& first_arg_idx) {
    first_arg_idx = 1;
    if (argc < 2) return "train";

    const std::string first = argv[1];
    if (first.rfind("--", 0) == 0 || first.find('=') != std::string::npos) {
        return "train";
    }

    first_arg_idx = 2;
    return toLower(first);
}

std::string writeResolvedSnapshot(const ArgParser& parser,
                                  const std::string& command,
                                  const std::string& datadir,
                                  const std::string& filename_root) {
    const std::filesystem::path args_dir = std::filesystem::path(datadir) / "args";
    std::filesystem::create_directories(args_dir);

    const std::filesystem::path snapshot_path = args_dir / ("resolved_config_" + filename_root + ".json");

    std::map<std::string, std::string> resolved_sorted;
    for (const auto& pair : parser.getResolvedArguments()) {
        std::string key = pair.first;
        if (key.rfind("--", 0) == 0) key = key.substr(2);
        resolved_sorted[key] = pair.second;
    }

    nlohmann::json snapshot;
    snapshot["metadata"] = {
        {"command", command},
        {"filename_root", filename_root}
    };
    snapshot["resolved_args"] = resolved_sorted;

    std::ofstream out(snapshot_path);
    if (!out.is_open()) {
        throw std::invalid_argument("Failed to write resolved config snapshot: " + snapshot_path.string());
    }
    out << snapshot.dump(2) << "\n";
    return snapshot_path.string();
}

} // namespace

int runPANNCLI(int argc, char* argv[]) {
    try {
        int first_arg_idx = 1;
        const std::string command = parseCommand(argc, argv, first_arg_idx);
        if (command == "help") {
            printUsage();
            return 0;
        }
        if (command != "train" && command != "validate-config") {
            throw std::invalid_argument("Unknown command: " + command);
        }

        std::vector<std::string> forwarded;
        forwarded.reserve(static_cast<size_t>(argc - first_arg_idx + 1));
        forwarded.emplace_back(argv[0]);
        for (int i = first_arg_idx; i < argc; ++i) {
            forwarded.emplace_back(argv[i]);
        }
        std::vector<char*> forwarded_argv;
        forwarded_argv.reserve(forwarded.size());
        for (std::string& s : forwarded) {
            forwarded_argv.push_back(const_cast<char*>(s.c_str()));
        }

        ArgParser parser;
        generateMyExperimentArgs(parser);
        parser.parse(static_cast<int>(forwarded_argv.size()), forwarded_argv.data());
        const Args& args = parser.getArgs();

        const std::string datadir   = parser.getArgument("--datadir");
        std::string expid           = parser.getArgument("--expid");
        const std::string model     = parser.getArgument("--model");
        const std::string problem   = parser.getArgument("--problem");
        const std::string arg_dtype = parser.getArgument("--dtype");
        const bool run_solver       = parser.getBoolArgument("--run_solver");
        const bool load_trained     = parser.getBoolArgument("--load_pretrn_model");
        const bool write_logs       = parser.getBoolArgument("--write_logs");
        const bool print_all_args   = parser.getBoolArgument("--print_all_args");
        const bool print_rel_args   = parser.getBoolArgument("--print_relevant_args");
        const bool save_poly_bases  = parser.getBoolArgument("--save_poly_bases");

        // Throws if unsupported model name.
        const pann::ModelKind model_kind = pann::modelKindFromName(model);  // throws for an unknown --model

        std::string filename_root = generateFilename(expid, model, problem);
        if (command == "validate-config") {
            const std::string resolved_snapshot_path = writeResolvedSnapshot(parser, command, datadir, filename_root);
            std::cout << "Config validation successful.\n";
            std::cout << "Resolved config snapshot: " << resolved_snapshot_path << "\n";
            return 0;
        }

        std::string modelfname;
        if (load_trained) {
            modelfname = datadir + "models/models_" + filename_root + ".pt";
            expid += "_retrn";
            filename_root = generateFilename(expid, model, problem);
        }
        const std::string resolved_snapshot_path = writeResolvedSnapshot(parser, command, datadir, filename_root);

        const std::string log_fname = datadir + "logs/logs_" + filename_root + ".txt";
        ScopedCoutRedirect log_redirect;
        if (write_logs) {
            std::error_code ec;
            const auto log_parent = std::filesystem::path(log_fname).parent_path();
            if (!log_parent.empty()) {
                std::filesystem::create_directories(log_parent, ec);
            }
            if (ec) {
                std::cerr << "Failed to create log directory: " << log_parent
                          << " (" << ec.message() << ")\n";
                return 1;
            }
            if (!log_redirect.enable(log_fname)) {
                std::cerr << "Failed to open file for writing: " << log_fname << "\n";
                return 1;
            }
        }

        torch::Device device = torch::kCPU;
        if (torch::cuda::is_available()) {
            const int gpu_device = parser.hasArgument("--gpu_device") ? parser.getIntArgument("--gpu_device") : 0;
            std::cout << "CUDA is available! Using GPU. " << gpu_device << "\n";
            device = torch::Device(torch::kCUDA, static_cast<c10::DeviceIndex>(gpu_device));
        }

        const torch::Dtype dtype = (arg_dtype == "float64") ? torch::kFloat64 : torch::kFloat32;
        std::cout << "DEVICE: " << device << " DTYPE: " << dtype << "\n";
        std::cout << "LibTorch version: " << TORCH_VERSION_MAJOR << "." << TORCH_VERSION_MINOR << "." << TORCH_VERSION_PATCH << "\n";

        const std::string args_fname = datadir + "args/args_" + filename_root + ".txt";
        if (print_all_args) parser.printAllArgs(/*saveargs=*/true, args_fname);
        if (print_rel_args) parser.printRelArgs();

        pann::SolverRunContext ctx;
        ctx.datadir = datadir;
        ctx.problem = problem;
        ctx.filename_root = filename_root;
        ctx.modelfname = modelfname;
        ctx.load_trained = load_trained;
        ctx.run_solver = run_solver;
        ctx.save_poly_bases = save_poly_bases;

        pann::runSolver(model_kind, args, device, dtype, parser, ctx);

        std::cout << "Done with main.";
        if (write_logs) std::cout << " Logs written to: " << log_fname;
        std::cout << "\n";
        std::cout << "Resolved config snapshot: " << resolved_snapshot_path << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "pann_cli error: " << ex.what() << "\n";
        std::cerr << "Run `pann_cli help` for usage.\n";
        return 1;
    }
}

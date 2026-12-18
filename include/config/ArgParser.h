#pragma once
#include <iostream>
#include <unordered_map>
#include <unordered_set>
#include <string>
#include <functional>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <limits>
#include <iomanip>  // For setprecision, std::setw
#include <map>
#include <ctime>
#include <chrono>

#include <nlohmann/json.hpp>

#include "config/Args.h"
#include "training/LearningRateSchedule.h"

inline std::vector<int> getLayerList(int input_dim, int output_dim, int net_width, int net_depth) {
    std::vector<int> layers = {};
    layers.push_back(input_dim);

    for (int i=0; i<net_depth; i++) {
        layers.push_back(net_width);
    }
    layers.push_back(output_dim);  // output dimension
    return layers;
}


inline bool isValidDouble(const std::string& val) {
    try {
        std::size_t pos;
        (void)std::stod(val, &pos);
        return pos == val.length();
    } catch (const std::invalid_argument&) {
        return false;
    } catch (const std::out_of_range&) {
        return false;
    }
}

inline bool isValidInt(const std::string& val) {
    try {
        std::size_t pos;
        (void)std::stoi(val, &pos);
        return pos == val.length(); // Ensure entire string was processed
    } catch (const std::invalid_argument&) {
        return false; // Not a valid integer
    } catch (const std::out_of_range&) {
        return false; // Value out of int range
    }
}

inline bool isValidFloat(const std::string& val) {
    try {
        std::size_t pos;
        (void)std::stof(val, &pos);
        return pos == val.length(); // Ensure the entire string was processed
    } catch (const std::invalid_argument&) {
        return false; // Not a valid float
    } catch (const std::out_of_range&) {
        return false; // Value out of float range
    }
}

inline bool isValidBool(const std::string& val) {
    // Convert string to lower case for case-insensitive comparison
    std::string lowerVal = val;
    std::transform(lowerVal.begin(), lowerVal.end(), lowerVal.begin(),
                   [](unsigned char c){ return std::tolower(c); });

    return lowerVal == "true" || lowerVal == "false" ||
           lowerVal == "1" || lowerVal == "0";
}

inline std::string doubleToStringExact(double value) {
    std::ostringstream oss;
    oss << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    return oss.str();
}


class ArgParser {
public:
    ArgParser() : args_initialized(false) { }

    // Function type for validation
    using ValidatorFunc = std::function<bool(const std::string&)>;

    // Register an argument with its value validator.
    void addArgument(const std::string& argName,
                     ValidatorFunc validator,
                     bool isRequired = false) {
        validators[argName] = validator;
        if (isRequired) {
            requiredArgs.insert(argName);
        }
    }

    void addInitArgument(const std::string& argName, ValidatorFunc validator, bool value ) {
        validators[argName]=validator;
        arguments[argName]=std::to_string(value);
    }

    // Parse and validate arguments
    void parse(int argc, char* argv[]) {
        supplied_arguments.clear();
        full_input_arg_str.clear();

        // Load config first (if provided) so CLI can override.
        for (int i = 1; i < argc; ++i) {
            std::string argStr(argv[i]);
            auto pos = argStr.find('=');
            if (pos == std::string::npos) continue;
            std::string name = argStr.substr(0, pos);
            std::string value = argStr.substr(pos + 1);
            if (name == "--config") {
                auto cfg = loadConfigFile(value);
                applyConfigMap(cfg, supplied_arguments);
                arguments[name] = value;
                supplied_arguments.insert(name);
            }
        }

        for (int i = 1; i < argc; ++i) {
            std::string argStr(argv[i]);
            full_input_arg_str+=argStr+" ";

            auto pos = argStr.find('=');
            if (pos != std::string::npos) {
                std::string name = argStr.substr(0, pos);
                std::string value = argStr.substr(pos + 1);

                if (validators.find(name) == validators.end()) {
                    throw std::invalid_argument("Unknown argument: " + name);
                }

                if (!validators[name](value)) {
                    throw std::invalid_argument("Invalid value for argument: " + name + " (got '" + value + "')");
                }

                arguments[name] = value;
                supplied_arguments.insert(name);
            } else {
                throw std::invalid_argument("Invalid argument format");
            }
        }

        auto datadir_it = arguments.find("--datadir");
        if (datadir_it != arguments.end() && !datadir_it->second.empty() && datadir_it->second.back() != '/') {
            datadir_it->second += '/';
        }

        std::vector<std::string> missingArgs;
        for (const auto& reqArg : requiredArgs) {
            if (arguments.find(reqArg) == arguments.end()) {
                missingArgs.push_back(reqArg);
            }
        }

        if (!missingArgs.empty()) {
            std::string errorMsg = "Missing required arguments:\n";
            for (const auto& arg : missingArgs) {
                errorMsg += "  " + arg + "\n";
            }
            throw std::invalid_argument(errorMsg);
        }

        setArgumentStruct();
    }

    // Get parsed argument value
    std::string getArgument(const std::string& argName) {
        if (arguments.find(argName) != arguments.end()) {
            return arguments[argName];
        }
        throw std::invalid_argument("Argument not found: " + argName);
    }

    const Args& getArgs() const {
        if (!args_initialized) throw std::logic_error("ArgParser::getArgs() called before parse().");
        return this->args;
    }

    bool hasArgument(const std::string& argName) const {
        return arguments.find(argName) != arguments.end();
    }

    const std::unordered_map<std::string, std::string>& getResolvedArguments() const {
        return arguments;
    }

    void saveArgCSVLine(double final_error, double final_loss, double final_traintime, int final_iter, std::string filename_root, std::string datadir) {
        std::cout<<"Saving Arg CSV line: final_error="<<final_error<<", final_loss="<<final_loss<<", final_traintime="<<final_traintime<<"\n";

        std::string filename = datadir+"csvs/csvs_"+filename_root+".txt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        const bool file_exists = std::filesystem::exists(filename);
        const bool needs_header = !file_exists || std::filesystem::file_size(filename) == 0;
        std::ofstream outFile(filename, std::ios::app);
        if (!outFile.is_open()) {
            throw std::runtime_error("Could not open CSV file for writing: " + filename);
        }
        std::string timestamp = getCurrentDateTime();
        std::map<std::string, std::string> orderedArguments(arguments.begin(), arguments.end());

        if (needs_header) {
            for (const auto& pair : orderedArguments) {
                outFile<<pair.first<<", ";
            }
            outFile<<"final_error, final_loss, final_traintime, final_iter,Timestamp"<<std::endl;
        }
        for (const auto& pair : orderedArguments) {
            outFile<<pair.second<<", ";
        }
        outFile<<final_error<<", "<<final_loss<<", "<<final_traintime<<", "<<final_iter<<", "<<timestamp<<std::endl;

        outFile.close();
        if (!outFile) throw std::runtime_error("Failed writing CSV file: " + filename);
        std::cout << "CSV Args have been written to " << filename << std::endl;
    }

    void printAllArgs(bool saveargs, const std::string& filename) {
        // Transfer elements to a std::map to sort them by key
        std::map<std::string, std::string> orderedArguments(arguments.begin(), arguments.end());

        // Find the length of the longest key to align the output
        size_t maxKeyLength = 0;
        for (const auto& pair : orderedArguments) {
            maxKeyLength = std::max(maxKeyLength, pair.first.length());
        }

        // Now iterate through the std::map to print elements in alphabetical order by key with aligned values
        for (const auto& pair : orderedArguments) {
            std::cout << std::left << std::setw(maxKeyLength + 2) // +2 for some spacing between key and value
                    << pair.first << "Value: " << pair.second << "\n";
        }

        if (saveargs) {
            std::ofstream outFile(filename);
            outFile<<full_input_arg_str;
            outFile.close();
            std::cout << "Args has been written to " << filename << std::endl;
        }
    }

    void printRelArgs() {
        args.print();
    }

    // Throw on a missing or malformed value: a typo'd key must not quietly read as false/0.
    bool getBoolArgument(const std::string& argName) {
        std::string val = getArgument(argName);
        std::transform(val.begin(), val.end(), val.begin(), ::tolower);
        if (val == "true" || val == "1") return true;
        if (val == "false" || val == "0") return false;
        throw std::invalid_argument("Invalid boolean value for " + argName + ": " + val);
    }

    int getIntArgument(const std::string& argName) {
        const std::string val = getArgument(argName);
        if (!isValidInt(val)) throw std::invalid_argument("Invalid integer value for " + argName + ": " + val);
        return std::stoi(val);
    }

private:
    // Current local date and time as "YYYY-MM-DD HH:MM:SS".
    static std::string getCurrentDateTime() {
        auto now = std::chrono::system_clock::now();
        std::time_t now_time = std::chrono::system_clock::to_time_t(now);
        std::tm* now_tm = std::localtime(&now_time);

        std::ostringstream oss;
        oss << std::put_time(now_tm, "%Y-%m-%d %H:%M:%S");
        return oss.str();
    }

    std::unordered_map<std::string, ValidatorFunc> validators;
    std::unordered_map<std::string, std::string> arguments;
    std::unordered_set<std::string> requiredArgs;
    std::unordered_set<std::string> supplied_arguments;

    std::string full_input_arg_str;
    bool args_initialized;
    Args args;

    std::unordered_map<std::string, std::string> loadConfigFile(const std::string& path) {
        std::ifstream in(path);
        if (!in) {
            throw std::invalid_argument("Failed to open config file: " + path);
        }

        nlohmann::json j;
        in >> j;

        if (!j.is_object()) {
            throw std::invalid_argument("Config file must contain a JSON object at root.");
        }

        std::unordered_map<std::string, std::string> config_map;
        for (auto it = j.begin(); it != j.end(); ++it) {
            const std::string key = it.key();
            const auto& val = it.value();
            if (val.is_boolean()) {
                config_map[key] = val.get<bool>() ? "true" : "false";
            } else if (val.is_number_integer()) {
                config_map[key] = std::to_string(val.get<long long>());
            } else if (val.is_number_float()) {
                config_map[key] = doubleToStringExact(val.get<double>());
            } else if (val.is_string()) {
                config_map[key] = val.get<std::string>();
            } else {
                throw std::invalid_argument("Unsupported config value type for key: " + key);
            }
        }

        return config_map;
    }

    void applyConfigMap(const std::unordered_map<std::string, std::string>& config_map,
                        std::unordered_set<std::string>& suppliedArgs) {
        for (const auto& pair : config_map) {
            std::string name  = "--"+pair.first;
            std::string value = pair.second;

            // The registered validators are the only schema: a config key is accepted exactly
            // when the same --key=value would be accepted on the command line.
            if (name == "--config" || validators.find(name) == validators.end()) {
                throw std::invalid_argument("Unknown argument in config: " + pair.first);
            }

            if (!validators[name](value)) {
                throw std::invalid_argument("Invalid value for argument: " + name + " (got '" + value + "')");
            }

            // Config values are loaded first; explicit CLI args are parsed afterward and overwrite them.
            arguments[name] = value;
            suppliedArgs.insert(name);
        }
    }

    void setArgumentStruct() {
        setGeneralArgs();
        setDomainArgs();
        setTrainingArgs();
        setModelArgs();
        validateExperimentArgs();

        args_initialized=true;
    }

    void validateExperimentArgs() const {
        auto tf_it = arguments.find("--test_func");
        if (tf_it == arguments.end()) return;
        const std::string& tf = tf_it->second;

        auto require = [&](bool cond, const std::string& msg) {
            if (!cond) throw std::invalid_argument(msg);
        };

        const int dim = args.domain_args.dim;
        const std::string& problem = args.training_args.problem;
        // tf is already restricted to test1..test9 by the --test_func validator.
        if (tf == "test1" || tf == "test2") {
            require(problem == "regression", tf + " requires problem=regression");
            require(dim == 2, tf + " requires dim=2");
        }
        if (tf == "test3") {
            require(problem == "regression", "test3 requires problem=regression");
            require(dim >= 2, "test3 requires dim >= 2");
        }
        if (tf == "test4") {
            require(problem == "regression", "test4 requires problem=regression");
        }

        if (tf == "test5") {
            require(problem == "forwardpde", "test5 requires problem=forwardpde");
            require(dim == 2, "test5 requires dim=2");
            require(args.domain_args.pde_problem == "poisson", "test5 requires pde_problem=poisson");
        }
        if (tf == "test6") {
            require(problem == "forwardpde", "test6 requires problem=forwardpde");
            require(dim == 2, "test6 requires dim=2");
            require(args.domain_args.pde_problem == "allencahn", "test6 requires pde_problem=allencahn");
        }
        if (tf == "test7") {
            require(problem == "forwardpde", "test7 requires problem=forwardpde");
            require(dim == 2, "test7 requires dim=2");
            require(args.domain_args.pde_problem == "kdv", "test7 requires pde_problem=kdv");
            require(args.domain_args.initial_cond, "test7 requires initial_cond=true");
        }
        if (tf == "test8") {
            require(problem == "forwardpde", "test8 requires problem=forwardpde");
            require(dim == 2, "test8 requires dim=2");
            require(args.domain_args.pde_problem == "kuramoto_sivashinsky",
                    "test8 requires pde_problem=kuramoto_sivashinsky");
            require(args.domain_args.initial_cond, "test8 requires initial_cond=true");
        }
        if (tf == "test9") {
            require(problem == "forwardpde", "test9 requires problem=forwardpde");
            require(dim == 3, "test9 requires dim=3");
            require(args.domain_args.pde_problem == "greyscott", "test9 requires pde_problem=greyscott");
            require(args.domain_args.initial_cond, "test9 requires initial_cond=true");
        }

        if (args.training_args.causal_training) {
            require(problem == "forwardpde", "causal_training requires problem=forwardpde");
            require(args.training_args.Nt_steps > 0, "causal_training requires Nt_steps > 0");
        }
        require(args.training_args.adam_args.lr_warmup_steps >= 0, "adam_lr_warmup_steps must be >= 0");
        require(args.training_args.adam_args.lr_decay_steps >= 0, "adam_lr_decay_steps must be >= 0");
        if (args.training_args.adam_args.lr_decay_type != "none") {
            require(args.training_args.adam_args.lr_decay_interval > 0,
                    "adam_lr_decay_interval must be > 0 when adam_lr_decaytype != none");
        }
        require(args.training_args.lbfgs_args.lr_decay_steps >= 0, "lbfgs_lr_decay_steps must be >= 0");
        if (args.training_args.lbfgs_args.lr_decay_type != "none") {
            require(args.training_args.lbfgs_args.lr_decay_interval > 0,
                    "lbfgs_lr_decay_interval must be > 0 when lbfgs_lr_decaytype != none");
        }
        require(args.training_args.adam_args.print_interval > 0, "adam_print_interval must be > 0");
        require(args.training_args.lbfgs_args.print_interval > 0, "lbfgs_print_interval must be > 0");
        require(args.training_args.adam_args.truncate_interval > 0, "adam_truncate_interval must be > 0");
        require(args.training_args.lbfgs_args.truncate_interval >= 0, "lbfgs_truncate_interval must be >= 0");
        require(args.training_args.reglr_args.lambda_upd_interval > 0, "lambda_upd_interval must be > 0");
        if (args.training_args.reglr_args.loss_reweight_scheme == "grad") {
            // Gradient annealing balances the network's gradients across loss terms.
            const std::string& model_type = args.model_args.model_type;
            require(model_type == "neuralnet" || model_type == "polynn",
                    "loss_reweight_scheme=grad is only supported for --model=neuralnet or --model=polynn");
        }
        require(args.training_args.adam_args.nn_min_lr >= 0.0, "adam_nn_min_lr must be >= 0");
        require(args.training_args.adam_args.nn_max_lr >= 0.0, "adam_nn_max_lr must be >= 0");
        require(args.training_args.adam_args.poly_min_lr >= 0.0, "adam_poly_min_lr must be >= 0");
        require(args.training_args.adam_args.poly_max_lr >= 0.0, "adam_poly_max_lr must be >= 0");
        {
            const bool has_branch_specific_adam_lrs =
                args.training_args.adam_args.nn_min_lr > 0.0 ||
                args.training_args.adam_args.nn_max_lr > 0.0 ||
                args.training_args.adam_args.poly_min_lr > 0.0 ||
                args.training_args.adam_args.poly_max_lr > 0.0;
            if (has_branch_specific_adam_lrs) {
                require(args.model_args.model_type == "polynn",
                        "adam_nn_* and adam_poly_* learning-rate overrides are only supported for --model=polynn");
            }
            const double eff_nn_min = (args.training_args.adam_args.nn_min_lr > 0.0)
                ? args.training_args.adam_args.nn_min_lr
                : args.training_args.adam_args.min_lr;
            const double eff_nn_max = (args.training_args.adam_args.nn_max_lr > 0.0)
                ? args.training_args.adam_args.nn_max_lr
                : args.training_args.adam_args.max_lr;
            const double eff_poly_min = (args.training_args.adam_args.poly_min_lr > 0.0)
                ? args.training_args.adam_args.poly_min_lr
                : args.training_args.adam_args.min_lr;
            const double eff_poly_max = (args.training_args.adam_args.poly_max_lr > 0.0)
                ? args.training_args.adam_args.poly_max_lr
                : args.training_args.adam_args.max_lr;
            require(eff_nn_min <= eff_nn_max, "effective adam_nn min lr must be <= effective adam_nn max lr");
            require(eff_poly_min <= eff_poly_max, "effective adam_poly min lr must be <= effective adam_poly max lr");
        }
        // A decay type with no decay step in [warmup, decay_steps) keeps the rate at max_lr
        // (e.g. an explicit adam_lr_decay_steps=0). Allowed, but made visible.
        if (args.training_args.training_order != "lbfgsonly" &&
            args.training_args.adam_args.epochs > 0 &&
            decayIsDisabled(makeLearningRateSchedule(args.training_args.adam_args))) {
            std::cerr << "Warning: adam_lr_decaytype=" << args.training_args.adam_args.lr_decay_type
                      << " but adam_lr_decay_steps=" << args.training_args.adam_args.lr_decay_steps
                      << " leaves no decay step, so the Adam learning rate stays at adam_max_lr."
                      << " Set adam_lr_decay_steps (e.g. to adam_max_epochs) to decay,"
                      << " or adam_lr_decaytype=none to silence this.\n";
        }
        if (args.training_args.training_order != "adamonly" &&
            decayIsDisabled(makeLearningRateSchedule(args.training_args.lbfgs_args))) {
            std::cerr << "Warning: lbfgs_lr_decaytype=" << args.training_args.lbfgs_args.lr_decay_type
                      << " but lbfgs_lr_decay_steps=" << args.training_args.lbfgs_args.lr_decay_steps
                      << " leaves no decay step, so the LBFGS learning rate stays at lbfgs_max_lr.\n";
        }
        require(args.training_args.polycoeff_lbfgs_init_steps >= 0, "polycoeff_lbfgs_init_steps must be >= 0");
        require(args.training_args.polycoeff_lbfgs_init_max_iters_per_step >= 0,
                "polycoeff_lbfgs_init_max_iters_per_step must be >= 0");
        require(args.training_args.polycoeff_lbfgs_init_lr >= 0.0,
                "polycoeff_lbfgs_init_lr must be >= 0");
        if (args.training_args.polycoeff_lbfgs_init) {
            require(args.training_args.polycoeff_lbfgs_init_steps > 0,
                    "polycoeff_lbfgs_init=true requires polycoeff_lbfgs_init_steps > 0");
            const std::string& model_type = args.model_args.model_type;
            require(model_type == "polylayer" || model_type == "polynn",
                    "polycoeff_lbfgs_init=true is only supported for --model=polylayer or --model=polynn");
        }

        validatePolyBasisArgs();

        if (args.training_args.naive_pann) {
            const std::string& model_type = args.model_args.model_type;
            require(model_type == "polylayer" || model_type == "polynn",
                    "naive_pann=true is only supported for --model=polylayer or --model=polynn");
            require(!args.training_args.use_manual_poly_grads,
                    "naive_pann=true requires use_manual_poly_grads=false: the naive baseline has no closed-form gradients");
        }

        require(args.domain_args.Ncol_pts > 0, "Ncol_pts must be > 0");
        require(args.domain_args.Ntest_pts > 0, "Ntest_pts must be > 0");
        if (problem == "regression") {
            require(supplied_arguments.find("--pde_problem") != supplied_arguments.end(),
                    "regression requires explicit --pde_problem=none");
            require(supplied_arguments.find("--bnd_typ") != supplied_arguments.end(),
                    "regression requires explicit --bnd_typ=none");
            require(args.domain_args.pde_problem == "none",
                    "regression requires pde_problem=none");
            require(args.domain_args.bnd_typ == "none",
                    "regression requires bnd_typ=none");
        }
        if (problem == "forwardpde") {
            require(args.domain_args.pde_problem != "none",
                    "forwardpde requires pde_problem to be a concrete PDE (not none)");
            require(args.domain_args.bnd_typ != "none",
                    "forwardpde requires bnd_typ to be a concrete boundary type (not none)");
            require(args.domain_args.Nbnd_pts > 0, "Nbnd_pts must be > 0");
            if (args.domain_args.initial_cond) {
                require(args.domain_args.Nic_pts > 0, "Nic_pts must be > 0 when initial_cond=true");
            }
        }
    }

    // The polynomial basis settings of a polylayer, l2projection or polynn model.
    void validatePolyBasisArgs() const {
        const PolyLayerArgs* poly = std::get_if<PolyLayerArgs>(&args.model_args.arch);
        if (const auto* polynet = std::get_if<PolyNetArgs>(&args.model_args.arch)) {
            poly = &polynet->polylayer_args;
        }
        if (poly == nullptr) return;
        if (poly->periodic_basis_order < 0) {
            throw std::invalid_argument("periodic_basis_order must be >= 0");
        }
        if (poly->basis_typ == BasisType::PeriodicLegendre) {
            if (args.training_args.problem != "forwardpde" || args.domain_args.bnd_typ != "periodic") {
                throw std::invalid_argument(
                    "basis_typ=periodic_legendre requires problem=forwardpde and bnd_typ=periodic");
            }
            if (args.model_args.model_type == "l2projection") {
                throw std::invalid_argument("basis_typ=periodic_legendre is not supported for --model=l2projection");
            }
        } else if (poly->periodic_basis_order != 0) {
            throw std::invalid_argument("periodic_basis_order is only used with basis_typ=periodic_legendre");
        }
    }

    double getDoubleArgument(const std::string& argName, double defaultValue) {
        double value;
        try {
            value=std::stod(getArgument(argName));
        } catch (const std::invalid_argument&) {
            value=defaultValue;
        }
        std::stringstream ss;
        ss << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
        arguments[argName]=ss.str();
        return value;
    }

    int getIntArgument(const std::string& argName, int defaultValue) {
        int value;
        try {
            value=std::stoi(getArgument(argName));
        } catch (const std::invalid_argument&) {
            value=defaultValue;
        }
        arguments[argName]=std::to_string(value);
        return value;
    }

    std::string getStringArgument(const std::string& argName, const std::string& defaultValue) {
        std::string value;
        try {
            value = getArgument(argName);
        } catch (const std::invalid_argument&) {
            value = defaultValue;
        }
        arguments[argName]=value;
        return value;
    }

    float getFloatArgument(const std::string& argName, float defaultValue) {
        float value;
        try {
            value=std::stof(getArgument(argName));
        } catch (const std::invalid_argument&) {
            value=defaultValue;
        }
        std::stringstream ss;
        ss << std::setprecision(std::numeric_limits<float>::max_digits10) << value;
        arguments[argName]=ss.str();
        return value;
    }

    bool getBoolArgument(const std::string& argName, bool defaultValue) {
        bool value;
        try {
            std::string val = getArgument(argName);
            std::transform(val.begin(), val.end(), val.begin(), ::tolower);
            if (val == "true" || val == "1") {
                value=true;
            } else if (val == "false" || val == "0") {
                value=false;
            } else {
                throw std::invalid_argument("Invalid boolean value");
            }
        } catch (const std::invalid_argument&) {
            value=defaultValue;
        }

        arguments[argName]=std::to_string(value);
        return value;
    }

    void setGeneralArgs() {
        this->args.dim  =  getIntArgument("--dim", this->args.dim);
        this->args.seed =  getIntArgument("--seed", this->args.seed);
    }

    void setDomainArgs() {
        this->args.domain_args.initial_cond    = getBoolArgument("--initial_cond", this->args.domain_args.initial_cond);
        this->args.domain_args.homogeneous_pde = getBoolArgument("--homogeneous_pde", this->args.domain_args.homogeneous_pde);
        this->args.domain_args.pde_problem     = getStringArgument("--pde_problem", this->args.domain_args.pde_problem);
        this->args.domain_args.bnd_typ         = getStringArgument("--bnd_typ", this->args.domain_args.bnd_typ);
        this->args.domain_args.point_sampling  = getStringArgument("--point_sampling", this->args.domain_args.point_sampling);
        this->args.domain_args.Ncol_pts        = getIntArgument("--Ncol_pts", this->args.domain_args.Ncol_pts);
        this->args.domain_args.Nbnd_pts        = getIntArgument("--Nbnd_pts", this->args.domain_args.Nbnd_pts);
        this->args.domain_args.Ntest_pts       = getIntArgument("--Ntest_pts", this->args.domain_args.Ntest_pts);
        this->args.domain_args.Nic_pts         = getIntArgument("--Nic_pts", this->args.domain_args.Nic_pts);
        this->args.domain_args.test_func       = getStringArgument("--test_func", this->args.domain_args.test_func);
        this->args.domain_args.fold_id         = getIntArgument("--fold_id", this->args.domain_args.fold_id);
        this->args.domain_args.dim             = this->args.dim;


        // Canonical name is plain ASCII. The hyphenated spelling and the former en-dash
        // name "kuramoto–sivashinsky_chaotic" are accepted as aliases for older configs.
        if (this->args.domain_args.pde_problem=="kuramoto-sivashinsky" ||
            this->args.domain_args.pde_problem=="kuramoto–sivashinsky_chaotic") {
            this->args.domain_args.pde_problem = "kuramoto_sivashinsky";
        }

        if (this->args.domain_args.pde_problem=="kdv" ||
            this->args.domain_args.pde_problem=="kuramoto_sivashinsky" ||
            this->args.domain_args.pde_problem=="greyscott") {
            std::cout<<"Note: setting args.initial_cond to True (if not already set), for pde_problem: "<<this->args.domain_args.pde_problem<<"\n";
            this->args.domain_args.initial_cond=true;
        }

    }

    void setTrainingArgs() {
        // General training options
        this->args.training_args.problem          = getStringArgument("--problem", this->args.training_args.problem);
        this->args.training_args.training_order   = getStringArgument("--training_order", this->args.training_args.training_order);
        this->args.training_args.dtype            = getStringArgument("--dtype", this->args.training_args.dtype);

        this->args.training_args.causal_training     = getBoolArgument("--causal_training", this->args.training_args.causal_training);
        this->args.training_args.Nt_steps            = getIntArgument("--Nt_steps", this->args.training_args.Nt_steps);
        this->args.training_args.causal_epsilon      = getFloatArgument("--causal_epsilon", this->args.training_args.causal_epsilon);
        this->args.training_args.poly_precond        = getBoolArgument("--poly_precond", this->args.training_args.poly_precond);
        this->args.training_args.use_manual_poly_grads = getBoolArgument("--use_manual_poly_grads", this->args.training_args.use_manual_poly_grads);
        this->args.training_args.naive_pann = getBoolArgument("--naive_pann", this->args.training_args.naive_pann);
        this->args.training_args.polycoeff_lbfgs_init =
            getBoolArgument("--polycoeff_lbfgs_init", this->args.training_args.polycoeff_lbfgs_init);
        this->args.training_args.polycoeff_lbfgs_init_steps =
            getIntArgument("--polycoeff_lbfgs_init_steps", this->args.training_args.polycoeff_lbfgs_init_steps);
        this->args.training_args.polycoeff_lbfgs_init_max_iters_per_step =
            getIntArgument("--polycoeff_lbfgs_init_max_iters_per_step",
                           this->args.training_args.polycoeff_lbfgs_init_max_iters_per_step);
        this->args.training_args.polycoeff_lbfgs_init_lr =
            getDoubleArgument("--polycoeff_lbfgs_init_lr", this->args.training_args.polycoeff_lbfgs_init_lr);
        this->args.training_args.col_batch_size    = getIntArgument("--col_batch_size", this->args.training_args.col_batch_size);
        this->args.training_args.col_batch_shuffle = getBoolArgument("--col_batch_shuffle", this->args.training_args.col_batch_shuffle);

        // Logging and output
        this->args.training_args.print_model_trn_info = getBoolArgument("--print_model_trn_info", this->args.training_args.print_model_trn_info);
        this->args.training_args.print_lr_sched       = getBoolArgument("--print_lr_sched", this->args.training_args.print_lr_sched);
        this->args.training_args.dim = this->args.dim;
        this->args.training_args.seed = this->args.seed;

        // -----------------------
        // LBFGS optimizer config
        // -----------------------
        {
            auto& lbfgs = this->args.training_args.lbfgs_args;
            lbfgs.min_lr         = getDoubleArgument("--lbfgs_min_lr", lbfgs.min_lr);
            lbfgs.max_lr         = getDoubleArgument("--lbfgs_max_lr", lbfgs.max_lr);
            lbfgs.outer_steps    = getIntArgument("--lbfgs_outer_steps", lbfgs.outer_steps);
            lbfgs.memory_history = getIntArgument("--lbfgs_memory_history", lbfgs.memory_history);
            lbfgs.max_iters_per_step = getIntArgument("--lbfgs_max_iters_per_step", lbfgs.max_iters_per_step);
            lbfgs.tolerance_grad = getDoubleArgument("--lbfgs_tolerance_grad", lbfgs.tolerance_grad);
            lbfgs.tolerance_change = getDoubleArgument("--lbfgs_tolerance_change", lbfgs.tolerance_change);
            lbfgs.line_search_fn = getStringArgument("--lbfgs_line_search_fn", lbfgs.line_search_fn);
            lbfgs.lr_decay_type  = getStringArgument("--lbfgs_lr_decaytype", lbfgs.lr_decay_type);
            lbfgs.lr_decay_interval = getIntArgument("--lbfgs_lr_decay_interval", lbfgs.lr_decay_interval);
            lbfgs.lr_warmup_steps = getIntArgument("--lbfgs_lr_warmup_steps", lbfgs.lr_warmup_steps);
            lbfgs.lr_decay_steps = getIntArgument("--lbfgs_lr_decay_steps", lbfgs.lr_decay_steps);
            lbfgs.lr_decay_rate  = getDoubleArgument("--lbfgs_lr_decay_rate", lbfgs.lr_decay_rate);
            lbfgs.print_interval = getIntArgument("--lbfgs_print_interval", lbfgs.print_interval);
            lbfgs.truncate_interval = getIntArgument("--lbfgs_truncate_interval", lbfgs.truncate_interval);
            lbfgs.disable_l1_reg = getBoolArgument("--lbfgs_disable_l1_reg", lbfgs.disable_l1_reg);
        }

        // -----------------------
        // Adam optimizer config
        // -----------------------
        if (this->args.training_args.training_order!="lbfgsonly") {
            auto& adam = this->args.training_args.adam_args;
            adam.min_lr     = getDoubleArgument("--adam_min_lr", adam.min_lr);
            adam.max_lr     = getDoubleArgument("--adam_max_lr", adam.max_lr);
            adam.nn_min_lr  = getDoubleArgument("--adam_nn_min_lr", adam.nn_min_lr);
            adam.nn_max_lr  = getDoubleArgument("--adam_nn_max_lr", adam.nn_max_lr);
            adam.poly_min_lr = getDoubleArgument("--adam_poly_min_lr", adam.poly_min_lr);
            adam.poly_max_lr = getDoubleArgument("--adam_poly_max_lr", adam.poly_max_lr);
            adam.epochs     = getIntArgument("--adam_max_epochs", adam.epochs);
            adam.eps        = getDoubleArgument("--adam_eps", adam.eps);
            adam.lr_decay_type = getStringArgument("--adam_lr_decaytype", adam.lr_decay_type);
            adam.lr_decay_interval = getIntArgument("--adam_lr_decay_interval", adam.lr_decay_interval);
            adam.lr_warmup_steps = getIntArgument("--adam_lr_warmup_steps", adam.lr_warmup_steps);
            // Unset: decay over the whole Adam stage.
            adam.lr_decay_steps = getIntArgument("--adam_lr_decay_steps", adam.epochs);
            adam.lr_decay_rate = getDoubleArgument("--adam_lr_decay_rate", adam.lr_decay_rate);
            adam.print_interval = getIntArgument("--adam_print_interval", adam.print_interval);
            adam.pred_save_interval = getIntArgument("--adam_pred_save_interval", adam.pred_save_interval);
            adam.truncate_interval = getIntArgument("--adam_truncate_interval", adam.truncate_interval);
        }

        // -----------------------
        // Regularization config
        // -----------------------
        auto& reg = this->args.training_args.reglr_args;
        reg.lambda_bnd           = getFloatArgument("--lambda_bnd", reg.lambda_bnd);
        reg.lambda_ic            = getFloatArgument("--lambda_ic", reg.lambda_ic);
        reg.lambda_res           = getFloatArgument("--lambda_res", reg.lambda_res);
        reg.lambda_upd_interval  = getIntArgument("--lambda_upd_interval", reg.lambda_upd_interval);
        reg.loss_reweight_scheme = getStringArgument("--loss_reweight_scheme", reg.loss_reweight_scheme);
    }

    void setModelArgs() {
        // Basic model type and dimensions
        this->args.model_args.model_type          = getStringArgument("--model", this->args.model_args.model_type);
        this->args.model_args.input_dim           = this->args.dim;
        this->args.model_args.output_dim          = getIntArgument("--output_dim", this->args.model_args.output_dim);
        this->args.model_args.input_norm_type     = getStringArgument("--input_norm_type", this->args.model_args.input_norm_type);
        this->args.model_args.verbose             = getBoolArgument("--verbose", this->args.model_args.verbose);

        double dim1_min = getFloatArgument("--dim1_min", -1.0);
        double dim1_max = getFloatArgument("--dim1_max", 1.0);

        double dim2_min = getFloatArgument("--dim2_min", -1.0);
        double dim2_max = getFloatArgument("--dim2_max", 1.0);

        double dim3_min = getFloatArgument("--dim3_min", -1.0);
        double dim3_max = getFloatArgument("--dim3_max", 1.0);

        for (int i=0; i<this->args.dim; i++) {
            std::vector<double> dimi_bnds = {};
            if (i==0) {
                dimi_bnds.push_back(dim1_min);
                dimi_bnds.push_back(dim1_max);
            } else if (i==1) {
                dimi_bnds.push_back(dim2_min);
                dimi_bnds.push_back(dim2_max);
            } else if (i==2) {
                dimi_bnds.push_back(dim3_min);
                dimi_bnds.push_back(dim3_max);
            } else {
                // Higher-dimensional regression benchmarks use the same box
                // bounds in every remaining coordinate.
                dimi_bnds.push_back(-1.0);
                dimi_bnds.push_back(1.0);
            }

            this->args.model_args.domain_bounds.push_back(dimi_bnds);
            this->args.domain_args.domain_bounds.push_back(dimi_bnds);
        }

        this->args.domain_args.input_norm_type = this->args.model_args.input_norm_type;

        // Embedding feature toggles
        this->args.model_args.fourier_feat_embedd  = getBoolArgument("--fourier_feat_embedd", this->args.model_args.fourier_feat_embedd);
        this->args.model_args.periodic_feat_embedd = getBoolArgument("--periodic_feat_embedd", this->args.model_args.periodic_feat_embedd);
        if (this->args.model_args.fourier_feat_embedd || this->args.model_args.periodic_feat_embedd) { // Optional EmbeddingArgs
            this->args.model_args.embedding.fourier_feat_scale = getFloatArgument("--fourier_feat_scale", this->args.model_args.embedding.fourier_feat_scale);
            this->args.model_args.embedding.input_dim          = this->args.model_args.input_dim;
            // The Fourier embedding outputs as many features as the first hidden layer is wide.
            this->args.model_args.embedding.embed_dim          = getIntArgument("--width", NeuralNetArgs{}.width);

            this->args.model_args.embedding.periods = {};
            this->args.model_args.embedding.axes    = {};

            int i=0;
            for (const auto& bnds : this->args.model_args.domain_bounds) {
                if (this->args.domain_args.initial_cond && i==0) { // NOTE This assumes time dimension is in the first column of data and you dont want embeddings in the time dimension
                    this->args.model_args.embedding.periods.push_back(0.0);
                    this->args.model_args.embedding.axes.push_back(false);
                } else {
                    float L = bnds[1] - bnds[0];
                    this->args.model_args.embedding.periods.push_back(L);
                    this->args.model_args.embedding.axes.push_back(true);
                }
                i++;
            }

            int raw_input_dim = this->args.model_args.embedding.input_dim;
            int periodic_output_dim = raw_input_dim;
            if (this->args.model_args.periodic_feat_embedd) {
                periodic_output_dim = 0;
                for (int j = 0; j < raw_input_dim; ++j) {
                    periodic_output_dim += this->args.model_args.embedding.axes[j] ? 2 : 1;
                }
            }

            if (this->args.model_args.fourier_feat_embedd) {
                this->args.model_args.input_dim = this->args.model_args.embedding.embed_dim;
            } else if (this->args.model_args.periodic_feat_embedd) {
                this->args.model_args.input_dim = periodic_output_dim;
            }
        }


        // Now set the appropriate architecture variant based on model_type
        const std::string& model_type = this->args.model_args.model_type;
        if (model_type == "neuralnet") {
            NeuralNetArgs net;
            net.depth     = getIntArgument("--depth", net.depth);
            net.width     = getIntArgument("--width", net.width);
            net.net_act   = getStringArgument("--net_act", net.net_act);
            net.repu_p    = getFloatArgument("--repu_p", net.repu_p);
            net.nn_final_bias     = getBoolArgument("--nn_final_bias", net.nn_final_bias);
            net.nn_init           = getStringArgument("--nn_init", net.nn_init);
            net.nn_truncate       = getBoolArgument("--nn_truncate", net.nn_truncate);
            net.nn_trunc_thresh   = getFloatArgument("--nn_trunc_thresh", net.nn_trunc_thresh);
            net.nn_l1_reg_coeff   = getFloatArgument("--nn_l1_reg_coeff", net.nn_l1_reg_coeff);
            net.nn_l2_reg_coeff   = getFloatArgument("--nn_l2_reg_coeff", net.nn_l2_reg_coeff);
            net.modified_mlp      = getBoolArgument("--modified_mlp", net.modified_mlp);
            this->args.model_args.arch = net;
            this->args.model_args.layers = getLayerList(this->args.model_args.input_dim,
                                                        this->args.model_args.output_dim,
                                                        net.width,
                                                        net.depth);

        } else if (model_type=="polylayer" || model_type=="l2projection") {
            PolyLayerArgs poly;
            poly.ell              = getIntArgument("--ell", poly.ell);
            poly.basis_typ        = parseBasisType(getStringArgument("--basis_typ", toString(poly.basis_typ)));
            poly.basis_gen_typ    = parseBasisGenType(getStringArgument("--basis_gen_typ", toString(poly.basis_gen_typ)));
            poly.totaldegree_inds_dir = getStringArgument("--totaldegree_inds_dir", poly.totaldegree_inds_dir);
            poly.periodic_basis_order = getIntArgument("--periodic_basis_order", poly.periodic_basis_order);

            poly.pn_l1_reg_coeff = getFloatArgument("--pn_l1_reg_coeff", poly.pn_l1_reg_coeff);
            poly.pn_l2_reg_coeff = getFloatArgument("--pn_l2_reg_coeff", poly.pn_l2_reg_coeff);
            poly.pn_trunc_thresh = getFloatArgument("--pn_trunc_thresh", poly.pn_trunc_thresh);
            poly.pn_truncate     = getBoolArgument("--pn_truncate", poly.pn_truncate);

            this->args.model_args.arch = poly;

        } else if (model_type=="polynn") {
            PolyNetArgs polynet;
            polynet.pnn_init = getStringArgument("--pnn_init", polynet.pnn_init);

            // Neural Net Arguments
            polynet.neuralnet_args.depth     = getIntArgument("--depth", polynet.neuralnet_args.depth);
            polynet.neuralnet_args.width     = getIntArgument("--width", polynet.neuralnet_args.width);
            polynet.neuralnet_args.net_act   = getStringArgument("--net_act", polynet.neuralnet_args.net_act);
            polynet.neuralnet_args.repu_p    = getFloatArgument("--repu_p", polynet.neuralnet_args.repu_p);
            polynet.neuralnet_args.nn_final_bias     = getBoolArgument("--nn_final_bias", polynet.neuralnet_args.nn_final_bias);
            const std::string default_nn_init =
                polynet.pnn_init == "none" ? "torch_default" : polynet.neuralnet_args.nn_init;
            polynet.neuralnet_args.nn_init = getStringArgument("--nn_init", default_nn_init);
            polynet.neuralnet_args.nn_truncate       = getBoolArgument("--nn_truncate", polynet.neuralnet_args.nn_truncate);
            polynet.neuralnet_args.nn_trunc_thresh   = getFloatArgument("--nn_trunc_thresh", polynet.neuralnet_args.nn_trunc_thresh);
            polynet.neuralnet_args.nn_l1_reg_coeff   = getFloatArgument("--nn_l1_reg_coeff", polynet.neuralnet_args.nn_l1_reg_coeff);
            polynet.neuralnet_args.nn_l2_reg_coeff   = getFloatArgument("--nn_l2_reg_coeff", polynet.neuralnet_args.nn_l2_reg_coeff);
            polynet.neuralnet_args.modified_mlp      = getBoolArgument("--modified_mlp", polynet.neuralnet_args.modified_mlp);

            polynet.neuralnet_args.layers = getLayerList(this->args.model_args.input_dim,
                                                         this->args.model_args.output_dim,
                                                         polynet.neuralnet_args.width,
                                                         polynet.neuralnet_args.depth);

            // PolyLayer Arguments
            polynet.polylayer_args.ell                = getIntArgument("--ell", polynet.polylayer_args.ell);
            polynet.polylayer_args.basis_typ          = parseBasisType(getStringArgument("--basis_typ", toString(polynet.polylayer_args.basis_typ)));
            polynet.polylayer_args.basis_gen_typ      = parseBasisGenType(getStringArgument("--basis_gen_typ", toString(polynet.polylayer_args.basis_gen_typ)));
            polynet.polylayer_args.totaldegree_inds_dir = getStringArgument("--totaldegree_inds_dir", polynet.polylayer_args.totaldegree_inds_dir);
            polynet.polylayer_args.periodic_basis_order = getIntArgument("--periodic_basis_order", polynet.polylayer_args.periodic_basis_order);

            polynet.polylayer_args.pn_l1_reg_coeff = getFloatArgument("--pn_l1_reg_coeff", polynet.polylayer_args.pn_l1_reg_coeff);
            polynet.polylayer_args.pn_l2_reg_coeff = getFloatArgument("--pn_l2_reg_coeff", polynet.polylayer_args.pn_l2_reg_coeff);
            polynet.polylayer_args.pn_trunc_thresh = getFloatArgument("--pn_trunc_thresh", polynet.polylayer_args.pn_trunc_thresh);
            polynet.polylayer_args.pn_truncate     = getBoolArgument("--pn_truncate", polynet.polylayer_args.pn_truncate);

            const auto& nn_init = polynet.neuralnet_args.nn_init;
            const auto& pnn_init = polynet.pnn_init;

            auto require_nn_init = [&](const std::string& required, const std::string& reason) {
                if (nn_init != required) {
                    throw std::invalid_argument(
                        "For --model=polynn with --pnn_init=" + pnn_init +
                        ", require --nn_init=" + required + " (" + reason + ").");
                }
            };

            if (pnn_init == "none") {
                if (!(nn_init == "none" || nn_init == "torch_default")) {
                    throw std::invalid_argument(
                        "For --model=polynn with --pnn_init=none, require --nn_init in {none, torch_default} "
                        "to keep NN/Poly default final-layer initialization consistent.");
                }
            } else if (pnn_init == "xavier") {
                require_nn_init("xavier", "avoid init mismatch between NN inner/final and Poly final.");
            } else if (pnn_init == "torch_default") {
                require_nn_init("torch_default", "avoid init mismatch between NN inner/final and Poly final.");
            } else if (pnn_init == "constant") {
                require_nn_init("constant", "avoid init mismatch between NN inner/final and Poly final.");
            }

            polynet.orth_typ = getStringArgument("--orth_typ", polynet.orth_typ);
            polynet.orth_strength = getFloatArgument("--orth_strength", polynet.orth_strength);

            this->args.model_args.arch = polynet;

        } else {
            std::cerr << "[ERROR] Unsupported model type: " << model_type << "\n";
            throw std::invalid_argument("Invalid --model argument: " + model_type);
        }
    }
};


inline void generateMyExperimentArgs(ArgParser& parser) {
    parser.addArgument("--config", [](const std::string& val) -> bool { return !val.empty(); } ); // JSON config path.

    parser.addArgument("--problem", [](const std::string& val) -> bool {
                        return val=="forwardpde" || val=="regression"; },
                       /*isRequired=*/false); // Problem type.

    parser.addArgument("--model", [](const std::string& val) -> bool {
                        return val=="neuralnet" || val=="polylayer" || val=="polynn" || val=="l2projection"; },
                       /*isRequired=*/false); // Model type.

    parser.addArgument("--datadir", [](const std::string& val) -> bool { return true; }, /*isRequired=*/true); // Data directory root.
    parser.addArgument("--expid", [](const std::string& val) -> bool { return true; }, /*isRequired=*/true);    // Experiment id (name).
    parser.addArgument("--gpu_device", isValidInt);                                                             // CUDA device index.

    parser.addInitArgument("--run_solver", isValidBool, false);         // Run solver/training stage for selected problem.
    parser.addInitArgument("--write_logs", isValidBool, false);         // Redirect stdout to log file.
    parser.addInitArgument("--load_pretrn_model", isValidBool, false);  // Load pretrained model.

    // Legendre basis options (total-degree only)
    parser.addArgument("--basis_gen_typ", [](const std::string& val) -> bool { return val=="totaldegree"; } );
    parser.addArgument("--totaldegree_inds_dir", [](const std::string& val) -> bool { return !val.empty(); } );
    parser.addArgument("--periodic_basis_order", isValidInt); // periodic_legendre: derivatives 0..order-1 periodic (0 = from the PDE).

    parser.addArgument("--dtype", [](const std::string& val) -> bool { return val=="float32" || val=="float64"; } ); // Dtype.

    // lbfgs argsparse
    parser.addArgument("--lbfgs_min_lr", isValidDouble);                                              // LBFGS min lr.
    parser.addArgument("--lbfgs_max_lr", isValidDouble);                                              // LBFGS max lr.
    parser.addArgument("--lbfgs_outer_steps", isValidInt);                                            // LBFGS outer optimization steps.
    parser.addArgument("--lbfgs_memory_history", isValidInt);                                         // LBFGS history size.
    parser.addArgument("--lbfgs_max_iters_per_step", isValidInt);                                     // LBFGS max closure evaluations per step.
    parser.addArgument("--lbfgs_tolerance_grad", isValidDouble);                                      // LBFGS grad tolerance.
    parser.addArgument("--lbfgs_tolerance_change", isValidDouble);                                    // LBFGS change tolerance.
    parser.addArgument("--lbfgs_line_search_fn", [](const std::string& val) -> bool { return val=="strong_wolfe"; } ); // Line search.
    parser.addArgument("--lbfgs_lr_decaytype", [](const std::string& val) -> bool {
        return val == "cosine" || val == "exp" || val == "none";
    });
    parser.addArgument("--lbfgs_lr_decay_interval", isValidInt);
    parser.addArgument("--lbfgs_lr_warmup_steps", isValidInt);
    parser.addArgument("--lbfgs_lr_decay_steps", isValidInt);
    parser.addArgument("--lbfgs_lr_decay_rate", isValidDouble);
    parser.addArgument("--lbfgs_disable_l1_reg", isValidBool);

    // adam args
    parser.addArgument("--adam_min_lr", isValidDouble);     // Adam min lr.
    parser.addArgument("--adam_max_lr", isValidDouble);     // Adam max lr.
    parser.addArgument("--adam_nn_min_lr", isValidDouble);  // PolyNet neural-branch Adam min lr.
    parser.addArgument("--adam_nn_max_lr", isValidDouble);  // PolyNet neural-branch Adam max lr.
    parser.addArgument("--adam_poly_min_lr", isValidDouble);// PolyNet polynomial-branch Adam min lr.
    parser.addArgument("--adam_poly_max_lr", isValidDouble);// PolyNet polynomial-branch Adam max lr.
    parser.addArgument("--adam_max_epochs", isValidInt);    // Adam epochs.
    parser.addArgument("--adam_eps", isValidDouble);        // Adam epsilon.
    parser.addArgument("--adam_lr_decaytype", [](const std::string& val) -> bool {
                        return val=="cosine" || val=="exp" || val=="none"; } ); // Adam LR schedule type.
    parser.addArgument("--adam_lr_decay_interval", isValidInt);  // Adam LR decay interval.
    parser.addArgument("--adam_lr_warmup_steps", isValidInt);    // Adam LR warmup steps.
    parser.addArgument("--adam_lr_decay_steps", isValidInt);     // Adam LR decay steps.
    parser.addArgument("--adam_lr_decay_rate", isValidDouble);    // Adam LR decay rate.

    // experiment args
    parser.addArgument("--seed", isValidInt);                             // RNG seed.
    parser.addArgument("--dim", isValidInt);                              // Input dimension.
    parser.addArgument("--col_batch_size", isValidInt);                   // Collocation batch size (0 => full).
    parser.addArgument("--col_batch_shuffle", isValidBool);               // Shuffle collocation batch.
    parser.addArgument("--training_order", [](const std::string& val) -> bool {
                        return val=="adamfirst" || val=="lbfgsfirst" || val=="adamonly" || val=="lbfgsonly"; } ); // Training order.

    // loadedDomain args
    parser.addArgument("--pde_problem", [](const std::string& val) -> bool {
                        return val=="none" || val=="poisson" || val=="allencahn" || val=="kdv" || val=="greyscott" ||
                               val=="kuramoto_sivashinsky" || val=="kuramoto-sivashinsky" ||
                               val=="kuramoto–sivashinsky_chaotic"; } ); // PDE type.
    parser.addArgument("--Ncol_pts", isValidInt); // Collocation points.
    parser.addArgument("--Nbnd_pts", isValidInt); // Boundary points.
    parser.addArgument("--Ntest_pts", isValidInt); // Test points.
    parser.addArgument("--Nic_pts", isValidInt); // Initial-condition points.
    parser.addArgument("--fold_id", isValidInt); // Fold id (optional).
    parser.addArgument("--bnd_typ", [](const std::string& val) -> bool { return val=="none" || val=="dirichlet" || val=="periodic"; } ); // Boundary type.
    parser.addArgument("--point_sampling", [](const std::string& val) -> bool { return val=="equispaced" || val=="poisson"; } ); // Sampling type.
    parser.addArgument("--test_func", [](const std::string& val) -> bool {
                        return val=="test1" || val=="test2" || val=="test3" || val=="test4" ||
                               val=="test5" || val=="test6" || val=="test7" || val=="test8" ||
                               val=="test9"; } ); // Benchmark target.

    parser.addArgument("--dim1_min", isValidFloat); // Min bound for dim1.
    parser.addArgument("--dim1_max", isValidFloat); // Max bound for dim1.

    parser.addArgument("--dim2_min", isValidFloat); // Min bound for dim2.
    parser.addArgument("--dim2_max", isValidFloat); // Max bound for dim2.

    parser.addArgument("--dim3_min", isValidFloat); // Min bound for dim3.
    parser.addArgument("--dim3_max", isValidFloat); // Max bound for dim3.

    parser.addArgument("--initial_cond", isValidBool);    // Use initial conditions.
    parser.addArgument("--homogeneous_pde", isValidBool); // PDE forcing f=0.

    // neural net args
    parser.addArgument("--depth", isValidInt); // Network depth.
    parser.addArgument("--width", isValidInt); // Network width.
    parser.addArgument("--net_act", [](const std::string& val) -> bool {
                        return val=="tanh" || val=="relu" || val=="sigmoid" || val=="elu" || val=="repu" || val=="softplus" || val=="gelu" || val=="selu" || val=="swish"; } ); // Activation.
    parser.addArgument("--repu_p", [](const std::string& val) -> bool {
                        if (!isValidFloat(val)) return false;
                        return std::stof(val) > 0.0f;
                    }); // RePU exponent p (>0).
    parser.addArgument("--nn_final_bias", isValidBool);      // Include final NN bias.
    parser.addArgument("--nn_init", [](const std::string& val) -> bool {
                        return val=="xavier" || val=="torch_default" || val=="constant" || val=="none" || val=="he"; }); // NN init policy.
    parser.addArgument("--nn_l1_reg_coeff", isValidFloat);  // NN L1 regularization.
    parser.addArgument("--nn_l2_reg_coeff", isValidFloat);  // NN L2 regularization.
    parser.addArgument("--nn_trunc_thresh", isValidFloat);  // NN truncation threshold.
    parser.addArgument("--nn_truncate", isValidBool);       // Enable NN truncation.
    parser.addArgument("--modified_mlp", isValidBool);      // Enable modified MLP architecture.
    parser.addArgument("--adam_truncate_interval", isValidInt);   // Adam truncation interval.
    parser.addArgument("--lbfgs_truncate_interval", isValidInt);  // LBFGS truncation interval (0 disables).

    // polynomial layer args
    parser.addArgument("--ell", isValidInt);               // Max polynomial degree.
    parser.addArgument("--pn_l1_reg_coeff", isValidFloat); // Polynomial-branch L1 regularization.
    parser.addArgument("--pn_l2_reg_coeff", isValidFloat); // Polynomial-branch L2 regularization.
    parser.addArgument("--pn_trunc_thresh", isValidFloat); // Polynomial-coefficient truncation threshold.
    parser.addArgument("--basis_typ", [](const std::string& val) -> bool {
                        try { parseBasisType(val); return true; } catch (...) { return false; } }); // Basis type.
    parser.addArgument("--pn_truncate", isValidBool); // Enable polynomial-coefficient truncation.
    parser.addArgument("--pnn_init", [](const std::string& val) -> bool {
                        return val=="none" || val=="xavier" || val=="torch_default" || val=="constant"; } ); // PolyNN branch init policy.
    parser.addArgument("--orth_typ", [](const std::string& val) -> bool {
                        return val=="none" || val=="A" || val=="B" || val=="C" || val=="D" ||
                               val=="E" || val=="F" || val=="G" || val=="H"; } );
    parser.addArgument("--orth_strength", isValidFloat); // Orthogonality loss strength.

    // misc args
    parser.addArgument("--periodic_feat_embedd", isValidBool); // Use periodic embedding.
    parser.addArgument("--fourier_feat_embedd", isValidBool);  // Use Fourier feature embedding.
    parser.addArgument("--fourier_feat_scale", isValidFloat);  // Fourier feature scale.
    parser.addArgument("--output_dim", isValidInt);            // Model output dimension.
    parser.addArgument("--verbose", isValidBool);             // Verbose logging.
    parser.addArgument("--causal_training", isValidBool); // Enable causal training for time-dependent PDEs.
    parser.addArgument("--Nt_steps", isValidInt);          // Number of time chunks for causal training.
    parser.addArgument("--causal_epsilon", isValidFloat);  // Causal weighting strength.
    parser.addArgument("--poly_precond", isValidBool);     // Enable polynomial preconditioning.
    parser.addArgument("--use_manual_poly_grads", isValidBool); // Use analytic polynomial gradients.
    parser.addArgument("--naive_pann", isValidBool); // Naive PANN baseline: rebuild the basis every step, autograd only.
    parser.addArgument("--polycoeff_lbfgs_init", isValidBool); // Enable poly-only LBFGS warm-start.
    parser.addArgument("--polycoeff_lbfgs_init_steps", isValidInt); // Poly-only LBFGS warm-start outer steps.
    parser.addArgument("--polycoeff_lbfgs_init_max_iters_per_step", isValidInt); // Poly-only LBFGS warm-start max closure iters.
    parser.addArgument("--polycoeff_lbfgs_init_lr", isValidDouble); // Poly-only LBFGS warm-start LR.
    parser.addArgument("--input_norm_type", [](const std::string& val) -> bool {
        return (val == "none" || val == "standardize" || val == "minmax");
    }); // Input normalization type.

    // lagrange multipliers
    parser.addArgument("--lambda_upd_interval", isValidInt); // Lambda update interval.
    parser.addArgument("--lambda_bnd", isValidFloat);        // Boundary loss weight.
    parser.addArgument("--lambda_ic", isValidFloat);         // Initial condition loss weight.
    parser.addArgument("--lambda_res", isValidFloat);        // Residual loss weight.

    parser.addArgument("--loss_reweight_scheme", [](const std::string& val) -> bool {
                        return val=="none" || val=="grad"; } ); // Loss reweighting scheme.

    parser.addArgument("--adam_pred_save_interval", isValidInt);  // Adam prediction save interval.

    parser.addArgument("--print_model_trn_info", isValidBool); // Print training info.
    parser.addArgument("--print_lr_sched", isValidBool);       // Print LR schedule.
    parser.addArgument("--adam_print_interval", isValidInt);   // Adam print interval.
    parser.addArgument("--lbfgs_print_interval", isValidInt);  // LBFGS print interval.
    parser.addInitArgument("--print_all_args", isValidBool, false);                                            // Print all args.
    parser.addInitArgument("--print_relevant_args", isValidBool, false);                                       // Print relevant args.
    parser.addInitArgument("--save_poly_bases", isValidBool, false);                                           // Save bases to disk.
}

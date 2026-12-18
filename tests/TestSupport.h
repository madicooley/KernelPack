#pragma once

#include <string>
#include <vector>

#include "utils/utils.h"
#include "config/ArgParser.h"
#include "data/LoadedDomain.h"
#include "solvers/Solver.h"

inline std::vector<std::string> makeBaseArgv(const std::string& datadir_with_slash,
                                             const std::string& model,
                                             const std::string& expid) {
    return {
        "pann_cli",
        "--datadir=" + datadir_with_slash,
        "--expid=" + expid,
        "--model=" + model,
        "--problem=forwardpde",
        "--test_func=test5",
        "--dim=2",
        "--Ncol_pts=1"
    };
}

inline Args parseArgs(const std::vector<std::string>& argv_like) {
    std::vector<std::string> storage = argv_like;
    std::vector<char*> argv;
    argv.reserve(storage.size());
    for (std::string& s : storage) {
        argv.push_back(const_cast<char*>(s.c_str()));
    }

    ArgParser parser;
    generateMyExperimentArgs(parser);
    parser.parse(static_cast<int>(argv.size()), argv.data());
    return parser.getArgs();
}

class DomainSolverProbe : public DomainSolver {
public:
    DomainSolverProbe(const DomainConfig& args,
                      int seed,
                      torch::Device device,
                      torch::Dtype dtype)
        : DomainSolver(args, seed, device, dtype) {}

    LoadedPDEDomain* domainPtr() { return domain.get(); }
};

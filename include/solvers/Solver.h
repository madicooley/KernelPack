#pragma once

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#include <torch/torch.h>

#include "config/Args.h"
#include "data/LoadedDomain.h"

template <typename Model>
void saveModel(Model& net, const std::string& filename_root, const std::string& datadir) {
    const std::string filename = datadir + "models/models_" + filename_root + ".pt";
    std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
    torch::save(net, filename);
    std::cout << "Model has been saved to " << filename << "\n";  // torch::save throws on failure
}

// Owns the loaded domain shared by every solver. Seeds torch before anything is built, so
// model initialization is reproducible for a given seed.
class DomainSolver {
protected:
    std::shared_ptr<LoadedPDEDomain> domain;
    torch::Device device_;
    torch::Dtype dtype_;

public:
    DomainSolver(const DomainConfig& args, int seed, torch::Device device, torch::Dtype dtype)
    : device_(device),
      dtype_(dtype) {
        torch::manual_seed(seed);
        domain = std::make_shared<LoadedPDEDomain>(args.dim,
                                                   args.Ncol_pts,
                                                   args.Nbnd_pts,
                                                   args.Ntest_pts,
                                                   args.Nic_pts,
                                                   args.test_func,
                                                   args.pde_problem,
                                                   args.bnd_typ,
                                                   args.point_sampling,
                                                   args.homogeneous_pde,
                                                   args.initial_cond,
                                                   args.domain_bounds,
                                                   args.input_norm_type,
                                                   device_, dtype_);
        domain->setFoldId(args.fold_id);
    }

    void loadDomainsFromFile(const std::string& datadir) {
        domain->loadDomainsFromFile(datadir);
    }
};

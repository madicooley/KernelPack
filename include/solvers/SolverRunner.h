#pragma once

#include <string>

#include <torch/torch.h>

struct Args;
class ArgParser;

namespace pann {

enum class ModelKind {
    NeuralNet,
    PolyLayer,
    PolyNet,
    L2Projection
};

// Maps --model to a ModelKind; throws std::invalid_argument for an unknown name.
ModelKind modelKindFromName(const std::string& model_name);

struct SolverRunContext {
    std::string datadir;
    std::string problem;
    std::string filename_root;
    std::string modelfname;
    bool load_trained = false;
    bool run_solver = false;
    bool save_poly_bases = false;
};

// Runs one model end to end: load the data, build the polynomial basis (polynomial models),
// optionally load a saved model, then (if ctx.run_solver) solve and save the artifacts.
void runSolver(ModelKind kind,
               const Args& args,
               torch::Device device,
               torch::Dtype dtype,
               ArgParser& parser,
               const SolverRunContext& ctx);

} // namespace pann

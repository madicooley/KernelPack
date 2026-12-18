#include "solvers/SolverRunner.h"

#include <stdexcept>

#include "config/ArgParser.h"
#include "config/Args.h"
#include "solvers/L2ProjectionSolver.h"
#include "solvers/TrainedSolver.h"

namespace pann {

ModelKind modelKindFromName(const std::string& model_name) {
    if (model_name == "neuralnet") return ModelKind::NeuralNet;
    if (model_name == "polylayer") return ModelKind::PolyLayer;
    if (model_name == "polynn") return ModelKind::PolyNet;
    if (model_name == "l2projection") return ModelKind::L2Projection;
    throw std::invalid_argument("Unsupported --model: " + model_name);
}

namespace {

template <typename SolverT>
void runWith(const Args& args, torch::Device device, torch::Dtype dtype, ArgParser& parser,
             const SolverRunContext& ctx) {
    SolverT solver(args, device, dtype);
    solver.loadDomainsFromFile(ctx.datadir);
    if constexpr (SolverT::needs_poly_basis) {
        solver.setPolyBasis(args, ctx.datadir, ctx.save_poly_bases);
    }
    if (ctx.load_trained) solver.loadModel(ctx.modelfname);
    if (!ctx.run_solver) return;
    if (ctx.problem == "forwardpde") {
        solver.solvePDE(args.training_args, parser, /*saveStats=*/true, ctx.filename_root, ctx.datadir);
    } else {
        solver.solveRegression(args.training_args, parser, /*saveStats=*/true, ctx.filename_root, ctx.datadir);
    }
}

} // namespace

void runSolver(ModelKind kind, const Args& args, torch::Device device, torch::Dtype dtype,
               ArgParser& parser, const SolverRunContext& ctx) {
    switch (kind) {
        case ModelKind::NeuralNet:    return runWith<StandardNetSolver>(args, device, dtype, parser, ctx);
        case ModelKind::PolyLayer:    return runWith<PolyLayerSolver>(args, device, dtype, parser, ctx);
        case ModelKind::PolyNet:      return runWith<PolyNetSolver>(args, device, dtype, parser, ctx);
        case ModelKind::L2Projection: return runWith<L2ProjectionSolver>(args, device, dtype, parser, ctx);
    }
    throw std::invalid_argument("Unsupported model kind.");
}

} // namespace pann

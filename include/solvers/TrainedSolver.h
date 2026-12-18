#pragma once

#include <cctype>
#include <chrono>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>

#include <torch/torch.h>

#include "basis/PolyBasisUtils.h"
#include "config/Args.h"
#include "models/NeuralNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "solvers/Solver.h"
#include "training/Trainer.h"

// What differs between the three trained models. Everything else (loading, training,
// saving) is shared by TrainedSolver.
template <typename Net> struct TrainedModelTraits;

template <> struct TrainedModelTraits<VanillaNeuralNet> {
    static constexpr bool polynomial = false;
};

template <> struct TrainedModelTraits<VanillaPolyLayer> {
    static constexpr bool polynomial = true;
    static constexpr const char* basis_file_label = "polylayer";
    static constexpr const char* arch_name = "PolyLayerArgs";
    using ArchArgs = PolyLayerArgs;
    static const PolyLayerArgs& polyArgs(const ArchArgs& arch) { return arch; }
};

template <> struct TrainedModelTraits<VanillaPolyNeuralNet> {
    static constexpr bool polynomial = true;
    static constexpr const char* basis_file_label = "polynn";
    static constexpr const char* arch_name = "PolyNetArgs";
    using ArchArgs = PolyNetArgs;
    static const PolyLayerArgs& polyArgs(const ArchArgs& arch) { return arch.polylayer_args; }
};

// Builds the polynomial bases on the loaded domain and installs them; optionally also saves
// them to <datadir>poly_bases/ (timestamped, so repeated runs don't overwrite each other).
// Returns the basis evaluator, and the milliseconds spent building the bases in *build_ms.
inline std::shared_ptr<const LegendreBasisBuilder> setupPolyBasis(LoadedPDEDomain& domain,
                           const PolyLayerArgs& poly_args,
                           const Args& args,
                           const std::string& model_label,
                           torch::Device device,
                           torch::Dtype dtype,
                           const std::string& datadir,
                           bool save_bases,
                           double* build_ms) {
    const bool derivative_bases = !args.training_args.naive_pann;
    syncForTiming(device);
    const auto build_start = std::chrono::steady_clock::now();
    auto poly_build = buildPolyBases(&domain,
                                     poly_args,
                                     args.model_args.domain_bounds,
                                     device,
                                     dtype,
                                     args.training_args.poly_precond,
                                     args.model_args.verbose,
                                     derivative_bases);
    syncForTiming(device);
    *build_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - build_start).count();
    domain.setPolyBasis(std::move(poly_build.bases), derivative_bases);
    domain.setBasisIndices(std::move(poly_build.basis_indices));
    if (!save_bases) return poly_build.builder;

    auto sanitize = [](std::string value) {
        for (char& c : value) {
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_') c = '_';
        }
        return value;
    };
    const auto ts = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    const std::string filename =
        datadir + "poly_bases/poly_bases_" + model_label + "_pde-" +
        sanitize(args.domain_args.pde_problem) +
        "_test-" + sanitize(args.domain_args.test_func) +
        "_ell-" + std::to_string(poly_args.ell) +
        "_precond-" + std::to_string(args.training_args.poly_precond ? 1 : 0) +
        "_seed-" + std::to_string(args.seed) +
        "_ts-" + std::to_string(ts) + ".pt";
    domain.savePolyBasisBundle(filename,
                               args.training_args.poly_precond,
                               poly_args.ell,
                               args.seed);
    return poly_build.builder;
}

/**
 * Trains one of the gradient-trained models (neural net, polynomial layer, PANN) on the
 * loaded domain and saves its artifacts.
 *
 * The neural net is built in the constructor. The polynomial models need the number of
 * basis functions, so they are built in setPolyBasis() after the domain is loaded.
 */
template <typename Net>
class TrainedSolver : public DomainSolver {
    using Traits = TrainedModelTraits<Net>;
    Net net = nullptr;
    double basis_setup_ms_ = -1.0;  // time spent in setPolyBasis building bases; -1 if none

public:
    static constexpr bool needs_poly_basis = Traits::polynomial;

    TrainedSolver(const Args& args, torch::Device device, torch::Dtype dtype)
    : DomainSolver(args.domain_args, args.seed, device, dtype) {
        if constexpr (!Traits::polynomial) {
            net = Net(args.model_args, args.domain_args.pde_problem, device_, dtype_);
        }
    }

    void setPolyBasis(const Args& args, const std::string& datadir, bool save_bases) {
        static_assert(Traits::polynomial, "setPolyBasis is only for polynomial models.");
        using ArchArgs = typename Traits::ArchArgs;
        const ArchArgs* arch = std::get_if<ArchArgs>(&args.model_args.arch);
        if (!arch) {
            throw std::runtime_error(std::string("Expected ") + Traits::arch_name +
                                     " in ModelConfig.arch, but found another type.");
        }
        const auto basis = setupPolyBasis(*domain, Traits::polyArgs(*arch), args, Traits::basis_file_label,
                       device_, dtype_, datadir, save_bases, &basis_setup_ms_);

        net = Net(args.model_args, domain->getNPoly(), domain->pde_problem, device_, dtype_);
        if (args.training_args.naive_pann) {
            net->setNaiveBasis([basis](const torch::Tensor& X) { return basis->evaluateDifferentiable(X); });
        }
        if constexpr (std::is_same_v<Net, VanillaPolyNeuralNet>) {
            if (arch->pnn_init != "none") {
                net->applyPnnInitPolicy(arch->pnn_init);
            }
        }
    }

    void loadModel(const std::string& modelfname) {
        TORCH_CHECK(net, "loadModel: the model is not built yet (call setPolyBasis first).");
        std::cout << "\nloading model: " << modelfname << "\n";
        torch::load(net, modelfname);
        std::cout << "done loading\n";
    }

    template <typename TrainingConfig, typename Parser>
    void solvePDE(const TrainingConfig& args, Parser& parser, bool save_stats,
                  const std::string& filename_root, const std::string& datadir) {
        trainAndSave(args, parser, save_stats, filename_root, datadir, /*regression=*/false);
    }

    template <typename TrainingConfig, typename Parser>
    void solveRegression(const TrainingConfig& args, Parser& parser, bool save_stats,
                         const std::string& filename_root, const std::string& datadir) {
        trainAndSave(args, parser, save_stats, filename_root, datadir, /*regression=*/true);
    }

private:
    template <typename TrainingConfig, typename Parser>
    void trainAndSave(const TrainingConfig& args, Parser& parser, bool save_stats,
                      const std::string& filename_root, const std::string& datadir, bool regression) {
        TORCH_CHECK(net, "solve: the model is not built yet (call setPolyBasis first).");
        ModelTrainer trainer(args, net.get(), domain.get());
        trainer.stats_logger.setBasisSetupTime(basis_setup_ms_);
        trainer.trainModel();
        if (!save_stats) return;

        // Each save throws on an I/O failure.
        auto& log = trainer.stats_logger;
        log.saveStats(filename_root, datadir, /*regressionStats=*/regression);
        if (regression) {
            log.saveRgrPredictions(filename_root, datadir);
        } else {
            log.savePDEPredictions(domain->pde_problem, filename_root, datadir);
        }
        parser.saveArgCSVLine(log.getFinalError(), log.getFinalLoss(), log.getFinalTrainTime(),
                              log.getFinalIter(), filename_root, datadir);
        saveModel(net, filename_root, datadir);
        if constexpr (Traits::polynomial) {
            log.saveCoefficientBundle(filename_root, datadir);
        }
    }
};

using StandardNetSolver = TrainedSolver<VanillaNeuralNet>;
using PolyLayerSolver = TrainedSolver<VanillaPolyLayer>;
using PolyNetSolver = TrainedSolver<VanillaPolyNeuralNet>;

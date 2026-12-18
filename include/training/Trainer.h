#pragma once 
#include "models/CustomNet.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"
#include "training/utils_trainer.h"
#include "training/LearningRateSchedule.h"
#include "training/LossLambdaUpdater.h"
#include "training/StatsLogger.h"
#include "training/LossAssembly.h"
#include "training/ManualPolyGradients.h"
#include "pdes/BoundaryOperators.h"
#include "pdes/PDEOperators.h"
#include "training/TrainingStepContext.h"
#include <algorithm>
#include <functional>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

template <typename ModelType>
class ModelTrainerTestProbe;


/**
 * @class ModelTrainer
 * @brief Manages the training process of models, providing flexibility in the training strategy.
 *
 * The ModelTrainer class is designed to abstract the training process, enabling the use of different training strategies.
 * It supports general training strategies as well as strategies specifically tailored for solving PDEs using neural networks.
 * The class allows for easy switching of strategies and is adaptable to various training paradigms by leveraging polymorphism.
 */

template <typename ModelType>
class ModelTrainer {
public:
    ModelTrainer(const TrainingConfig& args,
                 ModelType* model,
                 LoadedPDEDomain* pde_domain);

    void printModelInfo();
    void trainModel();

    StatsLogger<ModelType> stats_logger;

protected:
    TrainingConfig args;
    LoadedPDEDomain* pde_domain;
    ModelType* model_;

    float lambda_bnd; ///< Coefficient for boundary/data loss.
    float lambda_res; ///< Coefficient for residual loss.
    float lambda_ic;  ///< Coefficient for initial condition/data loss.

private:
    friend class ModelTrainerTestProbe<ModelType>;

    // Polynomial weights (and bias, if any) of a PolyLayer/PolyNet model.
    std::vector<torch::Tensor> polyCoeffParameters() {
        std::vector<torch::Tensor> params;
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            params.push_back(model_->getRawWeightParameter());
            if (model_->getRawBiasParameter().defined()) params.push_back(model_->getRawBiasParameter());
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            params.push_back(model_->getRawPolyWeightParameter());
            if (model_->getRawPolyBiasParameter().defined()) params.push_back(model_->getRawPolyBiasParameter());
        }
        return params;
    }

    // Turns requires_grad off for the given parameters while it lives, then restores
    // each one's previous setting (also on exceptions).
    class ScopedNoGradParams {
    public:
        explicit ScopedNoGradParams(std::vector<torch::Tensor> params) {
            for (auto& p : params) {
                saved_.emplace_back(p, p.requires_grad());
                p.requires_grad_(false);
            }
        }
        ~ScopedNoGradParams() {
            for (auto& [p, requires_grad] : saved_) p.requires_grad_(requires_grad);
        }
        ScopedNoGradParams(const ScopedNoGradParams&) = delete;
        ScopedNoGradParams& operator=(const ScopedNoGradParams&) = delete;
    private:
        std::vector<std::pair<torch::Tensor, bool>> saved_;
    };

    TrainingStepContext buildCurrentTrainingStepContext() {
        // When the closed-form polynomial gradients are cached, keep the
        // polynomial coefficients out of the autograd graph of this loss evaluation.
        // loss.backward() then reaches only the network parameters, and the
        // coefficients' gradient comes from the cache. The coefficients are constants
        // in the graph, so every network gradient (including through the
        // orthogonality term) is unchanged.
        std::optional<ScopedNoGradParams> freeze_poly;
        if (cachesManualPolyGrads()) freeze_poly.emplace(polyCoeffParameters());

        TrainingStepContext ctx;
        const TrainingStepAssemblyConfig assembly_cfg{
            solvingpde,
            pde_domain->homogeneous_pde,
            pde_domain->initial_cond,
            args.causal_training,
            pde_domain->pde_problem,
            pde_domain->bnd_typ,
            lambda_res,
            lambda_bnd,
            lambda_ic,
            cachesManualPolyGrads()
        };
        const auto reg_loss = loss_assembly::computeRegularizationLoss(*model_, *pde_domain, assembly_cfg, &ctx);

        loss_assembly::loadTrainingStepInputs(*pde_domain, assembly_cfg, ctx);
        if (!solvingpde) {
            loss_assembly::assembleRegressionLosses(*model_, ctx, reg_loss, assembly_cfg.cache_manual_poly_grads);
            return ctx;
        }

        loss_assembly::assemblePDELosses(*model_, ctx, args, assembly_cfg,
                                         /*cached_causal_weights=*/nullptr, reg_loss);
        return ctx;
    }

    const TrainingStepContext& cacheCurrentTrainingStepContext() {
        current_step_context_ = buildCurrentTrainingStepContext();
        return *current_step_context_;
    }

    const TrainingStepContext& requireCurrentTrainingStepContext() const {
        TORCH_CHECK(current_step_context_.has_value(),
                    "TrainingStepContext has not been built for the current optimization step.");
        return *current_step_context_;
    }

    LossLambdaUpdater<ModelType> lambda_updater;
    bool solvingpde;   ///< is this solving a pde or regression
    int curr_epoch;
    int total_epochs;
    double current_lr;
    std::optional<TrainingStepContext> current_step_context_;
    manual_poly_gradients::ActiveManualGradKind active_manual_grad_kind_ =
        manual_poly_gradients::ActiveManualGradKind::None;
    bool polynet_autograd_fallback_ = false;
    // One shared schedule, or one per Adam parameter group (PolyNet branch-specific rates).
    std::vector<LearningRateSchedule> adam_schedules_;

    manual_poly_gradients::RoutingContext getManualPolyGradRoutingContext() const {
        return manual_poly_gradients::RoutingContext{
            args.use_manual_poly_grads,
            solvingpde,
            args.causal_training,
            pde_domain->initial_cond,
            pde_domain->pde_problem,
            pde_domain->bnd_typ,
        };
    }

    void refreshPolyPreconditionerAfterTruncation() {
        if (!args.poly_precond) {
            return;
        }
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            auto* polylayer = static_cast<VanillaPolyLayerImpl*>(model_);
            pde_domain->recomputePolyPreconditionersFromActiveMask(
                polylayer->getBasisSelection());
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            auto* polynet = static_cast<VanillaPolyNeuralNetImpl*>(model_);
            pde_domain->recomputePolyPreconditionersFromActiveMask(
                polynet->getPolyBasisSelection());
        }
    }

    bool hasActiveManualPolyGrad() const {
        return active_manual_grad_kind_ != manual_poly_gradients::ActiveManualGradKind::None;
    }

    // True when the loss evaluation caches the closed-form polynomial gradients, so the
    // backward can use them without re-running the forward.
    bool cachesManualPolyGrads() const {
        return manual_poly_gradients::kIsPolyModel<ModelType> &&
               hasActiveManualPolyGrad() &&
               !polynet_autograd_fallback_;
    }

    bool supportsPolyCoeffInit() const {
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) return true;
        if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) return true;
        return false;
    }

    manual_poly_gradients::FinalLayerGrad computeManualPolyLayerGrad(const TrainingStepContext& step) {
        if constexpr (!std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            TORCH_CHECK(false, "Manual PolyLayer gradient is only available for VanillaPolyLayer.");
            return {};
        } else {
            auto* polylayer = static_cast<VanillaPolyLayerImpl*>(model_);
            TORCH_CHECK(cachesManualPolyGrads(), "No active manual PolyLayer gradient path.");
            // Formed from the gradients cached during the loss evaluation; no forward pass.
            return manual_poly_gradients::computeCachedPolyGrad(
                *polylayer, step.manual_poly, lambda_res, lambda_bnd, lambda_ic);
        }
    }

    manual_poly_gradients::FinalLayerGrad computeManualPolyNetGrad(const TrainingStepContext& step) {
        if constexpr (!std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            TORCH_CHECK(false, "Manual PolyNet gradient is only available for VanillaPolyNeuralNet.");
            return {};
        } else {
            auto* polynet = static_cast<VanillaPolyNeuralNetImpl*>(model_);
            TORCH_CHECK(cachesManualPolyGrads(), "No active manual PolyNet gradient path.");
            // Formed from the gradients cached during the loss evaluation; no forward pass.
            return manual_poly_gradients::computeCachedPolyGrad(
                *polynet, step.manual_poly, lambda_res, lambda_bnd, lambda_ic);
        }
    }

    void updateTrainingLambdas(int epoch, std::map<std::string, torch::Tensor>& losses,
                               torch::optim::Optimizer& optimizer) {
        const int interval = args.reglr_args.lambda_upd_interval;
        if (!solvingpde || interval <= 0 || epoch % interval != 0) return;

        const auto& step = requireCurrentTrainingStepContext();
        const auto& unweighted = step.unweighted_pde_losses;
        // On the manual path the polynomial coefficients are not in the autograd
        // graph, so the updater takes their per-term gradients from the step's cache.
        std::optional<ExternalTermGrads> poly_term_grads;
        if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            if (step.manual_poly.active) {
                poly_term_grads = ExternalTermGrads{model_->getRawPolyWeightParameter(),
                                                    &step.manual_poly.term_weight_grads};
            }
        }
        lambda_updater.updateLossLambdas(unweighted, optimizer, lambda_bnd, lambda_ic,
                                         poly_term_grads ? &*poly_term_grads : nullptr);
        if (args.reglr_args.loss_reweight_scheme == "grad") {
            loss_assembly::applyPDELossWeights(unweighted, losses, lambda_res, lambda_bnd, lambda_ic);
        }
    }

    void backwardLoss(int epoch,
                      std::map<std::string, torch::Tensor>& losses,
                      const torch::Tensor& loss) {
        (void)epoch;
        (void)losses;
        const auto& step = requireCurrentTrainingStepContext();
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            if (hasActiveManualPolyGrad()) {
                auto* polylayer = static_cast<VanillaPolyLayerImpl*>(model_);
                auto grad = computeManualPolyLayerGrad(step);
                polylayer->setRawWeightGrad(grad.weight_grad);
                polylayer->setRawBiasGrad(grad.bias_grad);
                return;
            }
        }
        if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            if (hasActiveManualPolyGrad()) {
                auto* polynet = static_cast<VanillaPolyNeuralNetImpl*>(model_);
                if (polynet_autograd_fallback_) {
                    // Orthogonality regularization couples the NN and polynomial branches.
                    // For that coupled case, keep the full PolyNet backward on autograd.
                    loss.backward();
                    return;
                }

                // Network parameters by autograd. On the cached path the polynomial
                // coefficients are not in the graph, so this never touches them, and the
                // loss has no autograd path at all when every network parameter is frozen
                if (loss.requires_grad()) loss.backward();

                // Polynomial coefficients in closed form, from the step's cache.
                auto grad = computeManualPolyNetGrad(step);

                polynet->setRawPolyWeightGrad(grad.weight_grad);
                polynet->setRawPolyBiasGrad(grad.bias_grad);
                return;
            }
        }
        loss.backward();
    }


    void trainAdam(torch::optim::Adam& adamoptimizer, float& total_compute_time, float& total_wall_time) {
        std::cout << "\n========================================================================\n"
                  << "Starting Adam training\n"
                  << "========================================================================\n";
        this->current_lr = 0.0;
        for (const auto& schedule : adam_schedules_) this->current_lr = std::max(this->current_lr, schedule.max_lr);
        runAdamTrainingStage(
            args,
            adamoptimizer,
            curr_epoch,
            total_compute_time,
            total_wall_time,
            [&](int epoch, int max_epochs) {
                applyLearningRateSchedules(adamoptimizer, adam_schedules_, epoch, max_epochs);
            },
            [&](int /*epoch*/) {},
            [&](int epoch) {
                if (model_->getTruncateModel()) {
                    if (args.adam_args.truncate_interval > 0 &&
                        epoch % args.adam_args.truncate_interval == 0 &&
                        epoch > 0) {
                        model_->truncateCoeffs();
                        refreshPolyPreconditionerAfterTruncation();
                    }
                }
            },
            [&]() {
                if (args.col_batch_size > 0) {
                    pde_domain->setRandomCollocationBatch(args.col_batch_size, args.col_batch_shuffle);
                } else {
                    pde_domain->clearBatch();
                }
            },
            [&]() { pde_domain->clearBatch(); },
            [&](torch::optim::Optimizer&) { return getLosses(); },
            [&](int epoch, std::map<std::string, torch::Tensor>& losses, torch::optim::Optimizer& optimizer) {
                updateTrainingLambdas(epoch, losses, optimizer);
            },
            [&](int epoch, std::map<std::string, torch::Tensor>& losses, const torch::Tensor& loss) {
                backwardLoss(epoch, losses, loss);
            },
            [&](int epoch, std::map<std::string, torch::Tensor>& losses, float running_compute_time, float running_wall_time) {
                if (args.adam_args.pred_save_interval!=0 && epoch%args.adam_args.pred_save_interval==0) {
                    stats_logger.addTestPrediction("adam-epoch-"+std::to_string(epoch));
                }
                if ((args.adam_args.print_interval > 0 && epoch % args.adam_args.print_interval == 0) ||
                    epoch==args.adam_args.epochs) {
                    stats_logger.printStats(losses, epoch, running_compute_time, running_wall_time,
                                            lambda_res, lambda_bnd, lambda_ic, current_lr,
                                            solvingpde, /*verbose=*/true, args.print_model_trn_info);
                }
            },
            [](const torch::Tensor& loss) { return !torch::isfinite(loss).all().item<bool>(); });
    }

    void trainLBFGS(torch::optim::LBFGS& lbfgsoptimizer, float& total_compute_time, float& total_wall_time) {
        std::cout << "\n========================================================================\n"
                  << "Starting LBFGS training\n"
                  << "========================================================================\n";
        this->current_lr = args.lbfgs_args.max_lr;
        withLBFGSL1DisabledIfRequested([&]() {
            if (model_->getTruncateModel()) {
                model_->truncateCoeffs();
                refreshPolyPreconditionerAfterTruncation();
            }
            (void)getLosses();
            runLBFGSTrainingStage(
                args,
                lbfgsoptimizer,
                curr_epoch,
                total_compute_time,
                total_wall_time,
                [&](torch::optim::Optimizer&) { return getLosses(); },
                [&](int step, int total_steps, torch::optim::Optimizer& optimizer) {
                    applyLearningRateSchedules(optimizer, {makeLearningRateSchedule(args.lbfgs_args)}, step, total_steps);
                },
                [&](int epoch, std::map<std::string, torch::Tensor>& losses, torch::optim::Optimizer& optimizer) {
                    updateTrainingLambdas(epoch, losses, optimizer);
                },
                [&](int epoch, std::map<std::string, torch::Tensor>& losses, const torch::Tensor& loss) {
                    backwardLoss(epoch, losses, loss);
                },
                [&](int step) {
                    if (model_->getTruncateModel()) {
                        if (args.lbfgs_args.truncate_interval > 0 &&
                            step % args.lbfgs_args.truncate_interval == 0 &&
                            step > 0) {
                            model_->truncateCoeffs();
                            refreshPolyPreconditionerAfterTruncation();
                        }
                    }
                },
                [&](int epoch, int total_lbfgs_epochs, auto&& losses_after_step,
                    float running_compute_time, float running_wall_time) {
                    if ((args.lbfgs_args.print_interval > 0 && total_lbfgs_epochs % args.lbfgs_args.print_interval == 0) ||
                        epoch + 1 >= args.lbfgs_args.outer_steps) {
                        auto losses = losses_after_step();
                        stats_logger.printStats(losses, epoch, running_compute_time, running_wall_time,
                                                lambda_res, lambda_bnd, lambda_ic, current_lr,
                                                solvingpde, /*verbose=*/true, args.print_model_trn_info);
                    }
                },
                []() {},
                [](const torch::Tensor& loss) { return !torch::isfinite(loss).all().item<bool>(); });
        });
    }

    std::map<std::string, torch::Tensor> getLosses() {
        return cacheCurrentTrainingStepContext().losses;
    }

    void printLearningRateSchedule(const LearningRateSchedule& schedule,
                                   int max_epochs,
                                   const std::string& label) const {
        std::cout << "\n[" << label << " LR Schedule]\n";
        std::cout << "  warmup_steps     : " << std::max(schedule.warmup_steps, 0) << "\n";
        std::cout << "  decay_type       : " << schedule.decay_type << "\n";
        std::cout << "  decay_interval   : " << schedule.decay_interval << "\n";
        std::cout << "  decay_until      : " << schedule.decay_steps << "\n";
        std::cout << "  decay_rate       : " << schedule.decay_rate << "\n";
        std::cout << "  decay_updates    : " << countDecayTicks(schedule) << "\n";
        std::cout << "  start_lr         : " << schedule.max_lr << "\n";
        std::cout << "  min_lr           : " << schedule.min_lr << "\n";
        std::cout << "  total_steps      : " << max_epochs << "\n";
        if (decayIsDisabled(schedule)) {
            std::cout << "  NOTE: decay_type=" << schedule.decay_type
                      << " but no decay step falls in [warmup_steps, decay_steps);"
                      << " the learning rate stays at max_lr after warmup.\n";
        }
    }

    void applyLearningRateSchedules(torch::optim::Optimizer& optimizer,
                                    const std::vector<LearningRateSchedule>& schedules,
                                    int epoch,
                                    int max_epochs) {
        this->current_lr = applyLearningRateSchedule(optimizer, schedules, epoch, max_epochs);
    }

    torch::optim::Adam buildAdamOptimizer() {
        adam_schedules_ = {makeLearningRateSchedule(args.adam_args)};

        if constexpr (!std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            return torch::optim::Adam(
                model_->parameters(),
                torch::optim::AdamOptions(args.adam_args.max_lr)
                    .betas(args.adam_args.betas)
                    .eps(args.adam_args.eps));
        } else {
            const bool custom_nn = args.adam_args.nn_min_lr > 0.0 || args.adam_args.nn_max_lr > 0.0;
            const bool custom_poly = args.adam_args.poly_min_lr > 0.0 || args.adam_args.poly_max_lr > 0.0;
            if (!custom_nn && !custom_poly) {
                return torch::optim::Adam(
                    model_->parameters(),
                    torch::optim::AdamOptions(args.adam_args.max_lr)
                        .betas(args.adam_args.betas)
                        .eps(args.adam_args.eps));
            }

            std::vector<torch::Tensor> nn_params;
            std::vector<torch::Tensor> poly_params;
            const std::string nn_prefix = "neuralnetModule.";
            const std::string poly_prefix = "polylayerModule.";
            for (const auto& pair : model_->named_parameters()) {
                const std::string& name = pair.key();
                const auto& param = pair.value();
                if (name.rfind(nn_prefix, 0) == 0) {
                    nn_params.push_back(param);
                } else if (name.rfind(poly_prefix, 0) == 0) {
                    poly_params.push_back(param);
                }
            }

            TORCH_CHECK(!nn_params.empty(), "PolyNet Adam parameter grouping could not find neural branch parameters.");
            TORCH_CHECK(!poly_params.empty(), "PolyNet Adam parameter grouping could not find polynomial branch parameters.");

            const double nn_max_lr = (args.adam_args.nn_max_lr > 0.0) ? args.adam_args.nn_max_lr : args.adam_args.max_lr;
            const double nn_min_lr = (args.adam_args.nn_min_lr > 0.0) ? args.adam_args.nn_min_lr : args.adam_args.min_lr;
            const double poly_max_lr = (args.adam_args.poly_max_lr > 0.0) ? args.adam_args.poly_max_lr : args.adam_args.max_lr;
            const double poly_min_lr = (args.adam_args.poly_min_lr > 0.0) ? args.adam_args.poly_min_lr : args.adam_args.min_lr;

            std::vector<torch::optim::OptimizerParamGroup> groups;
            groups.emplace_back(
                nn_params,
                std::make_unique<torch::optim::AdamOptions>(
                    torch::optim::AdamOptions(nn_max_lr).betas(args.adam_args.betas).eps(args.adam_args.eps)));
            groups.emplace_back(
                poly_params,
                std::make_unique<torch::optim::AdamOptions>(
                    torch::optim::AdamOptions(poly_max_lr).betas(args.adam_args.betas).eps(args.adam_args.eps)));

            adam_schedules_ = {makeLearningRateSchedule(args.adam_args, nn_min_lr, nn_max_lr),
                               makeLearningRateSchedule(args.adam_args, poly_min_lr, poly_max_lr)};
            current_lr = std::max(nn_max_lr, poly_max_lr);
            return torch::optim::Adam(std::move(groups), torch::optim::AdamOptions(args.adam_args.max_lr));
        }
    }

    template <typename Fn>
    void withLBFGSL1DisabledIfRequested(Fn&& fn) {
        if (!args.lbfgs_args.disable_l1_reg) {
            fn();
            return;
        }

        if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            auto* polynet = static_cast<VanillaPolyNeuralNetImpl*>(model_);
            const float saved_poly_l1 = polynet->getPolyL1RegCoeff();
            const float saved_nn_l1 = polynet->getNeuralL1RegCoeff();
            polynet->setPolyL1RegCoeff(0.0f);
            polynet->setNeuralL1RegCoeff(0.0f);
            try {
                fn();
            } catch (...) {
                polynet->setPolyL1RegCoeff(saved_poly_l1);
                polynet->setNeuralL1RegCoeff(saved_nn_l1);
                throw;
            }
            polynet->setPolyL1RegCoeff(saved_poly_l1);
            polynet->setNeuralL1RegCoeff(saved_nn_l1);
        } else {
            const float saved_l1 = model_->getL1RegCoeff();
            model_->setL1RegCoeff(0.0f);
            try {
                fn();
            } catch (...) {
                model_->setL1RegCoeff(saved_l1);
                throw;
            }
            model_->setL1RegCoeff(saved_l1);
        }
    }

    std::vector<std::pair<torch::Tensor, bool>> freezeToPolyCoeffParams() {
        std::vector<std::pair<torch::Tensor, bool>> restore;
        restore.reserve(model_->named_parameters().size());
        for (auto& pair : model_->named_parameters()) {
            auto& param = pair.value();
            restore.emplace_back(param, param.requires_grad());
            param.requires_grad_(false);
        }

        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            auto& poly_w = model_->getRawWeightParameter();
            poly_w.requires_grad_(true);
            auto& poly_b = model_->getRawBiasParameter();
            if (poly_b.defined()) {
                poly_b.requires_grad_(true);
            }
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            auto& poly_w = model_->getRawPolyWeightParameter();
            poly_w.requires_grad_(true);
            auto& poly_b = model_->getRawPolyBiasParameter();
            if (poly_b.defined()) {
                poly_b.requires_grad_(true);
            }
        }
        return restore;
    }

    void restoreRequiresGrad(std::vector<std::pair<torch::Tensor, bool>>& restore) {
        for (auto& entry : restore) {
            entry.first.requires_grad_(entry.second);
        }
    }

    void runPolyCoeffLBFGSInit(float& total_compute_time, float& total_wall_time) {
        if (!args.polycoeff_lbfgs_init || !supportsPolyCoeffInit()) {
            return;
        }

        std::cout << "\n========================================================================\n"
                  << "Starting Poly-Coefficient LBFGS Init\n"
                  << "========================================================================\n";

        const int init_steps = args.polycoeff_lbfgs_init_steps;
        if (init_steps <= 0) {
            return;
        }

        auto restore = freezeToPolyCoeffParams();
        try {
            withLBFGSL1DisabledIfRequested([&]() {
            std::vector<torch::Tensor> init_params;
            init_params.reserve(model_->named_parameters().size());
            for (auto& pair : model_->named_parameters()) {
                auto& param = pair.value();
                if (param.requires_grad()) {
                    init_params.push_back(param);
                }
            }

            if (init_params.empty()) {
                return;
            }

            const int init_max_iter = (args.polycoeff_lbfgs_init_max_iters_per_step > 0)
                ? args.polycoeff_lbfgs_init_max_iters_per_step
                : args.lbfgs_args.max_iters_per_step;
            const double init_lr = (args.polycoeff_lbfgs_init_lr > 0.0)
                ? args.polycoeff_lbfgs_init_lr
                : args.lbfgs_args.max_lr;

            auto lbfgs_options = torch::optim::LBFGSOptions(init_lr)
                .max_iter(init_max_iter)
                .tolerance_grad(args.lbfgs_args.tolerance_grad)
                .tolerance_change(args.lbfgs_args.tolerance_change)
                .history_size(args.lbfgs_args.memory_history)
                .line_search_fn(args.lbfgs_args.line_search_fn);
            torch::optim::LBFGS poly_init_lbfgs(init_params, lbfgs_options);

            TrainingConfig init_args = args;
            init_args.lbfgs_args.outer_steps = init_steps;
            init_args.lbfgs_args.max_iters_per_step = init_max_iter;
            init_args.lbfgs_args.max_lr = init_lr;
            init_args.lbfgs_args.min_lr = std::min(args.lbfgs_args.min_lr, init_lr);
            this->current_lr = init_lr;

            (void)getLosses();
            runLBFGSTrainingStage(
                init_args,
                poly_init_lbfgs,
                curr_epoch,
                total_compute_time,
                total_wall_time,
                [&](torch::optim::Optimizer&) { return getLosses(); },
                [&](int step, int total_steps, torch::optim::Optimizer& optimizer) {
                    applyLearningRateSchedules(optimizer, {makeLearningRateSchedule(init_args.lbfgs_args)}, step, total_steps);
                },
                [&](int, std::map<std::string, torch::Tensor>&, torch::optim::Optimizer&) {},
                [&](int epoch, std::map<std::string, torch::Tensor>& losses, const torch::Tensor& loss) {
                    backwardLoss(epoch, losses, loss);
                },
                [&](int) {},
                [&](int epoch, int total_lbfgs_epochs, auto&& losses_after_step,
                    float running_compute_time, float running_wall_time) {
                    if ((init_args.lbfgs_args.print_interval > 0 &&
                         total_lbfgs_epochs % init_args.lbfgs_args.print_interval == 0) ||
                        epoch + 1 >= init_steps) {
                        auto losses = losses_after_step();
                        stats_logger.printStats(losses, epoch, running_compute_time, running_wall_time,
                                                lambda_res, lambda_bnd, lambda_ic, current_lr,
                                                solvingpde, /*verbose=*/true, args.print_model_trn_info);
                    }
                },
                []() {},
                [](const torch::Tensor& loss) { return !torch::isfinite(loss).all().item<bool>(); });
            });
        } catch (...) {
            restoreRequiresGrad(restore);
            throw;
        }

        restoreRequiresGrad(restore);
    }

};


#include "Trainer.tpp"

#ifndef PANN_TRAINER_TPP
#define PANN_TRAINER_TPP

#include "training/StatsLogger.h"
#include <algorithm>
#include <iomanip>

template <typename ModelType>
ModelTrainer<ModelType>::ModelTrainer(const TrainingConfig& args,
                                      ModelType* model,
                                      LoadedPDEDomain* pde_domain)
    : model_(model),
      pde_domain(pde_domain),
      args(args),
      curr_epoch(0),
      total_epochs(0),
      solvingpde(args.problem == "forwardpde"),
      lambda_updater(args, model),
      stats_logger(args, pde_domain, model) {
    const auto adam_outer_steps = std::max(args.adam_args.epochs + 1, 0);
    const auto lbfgs_outer_steps = std::max(args.lbfgs_args.outer_steps, 0);
    const auto poly_init_lbfgs_steps = (args.polycoeff_lbfgs_init && supportsPolyCoeffInit())
        ? std::max(args.polycoeff_lbfgs_init_steps, 0)
        : 0;
    if (args.reglr_args.loss_reweight_scheme!="none") {
        lambda_bnd=1.0;
        lambda_ic=1.0;
    } else {
        lambda_bnd=args.reglr_args.lambda_bnd;
        lambda_ic=args.reglr_args.lambda_ic;
    }
    lambda_res=args.reglr_args.lambda_res;

    auto testdata_mu    = pde_domain->getInputNormMean();
    auto testdata_sigma = pde_domain->getInputNormStd();

    model->setInputNormMean(testdata_mu);
    model->setInputNormStd(testdata_sigma);
    active_manual_grad_kind_ =
        manual_poly_gradients::resolveActiveManualGradKind(getManualPolyGradRoutingContext());
    if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
        auto* polynet = static_cast<VanillaPolyNeuralNetImpl*>(model_);
        polynet_autograd_fallback_ = manual_poly_gradients::shouldUsePolyNetAutogradFallback(
            getManualPolyGradRoutingContext(),
            polynet->hasOrthRegularization(),
            polynet->getOrthType());
    } else {
        polynet_autograd_fallback_ = false;
    }

    if (args.training_order == "adamfirst") {
        this->total_epochs = adam_outer_steps + lbfgs_outer_steps;
    } else if (args.training_order == "lbfgsfirst") {
        this->total_epochs = adam_outer_steps + lbfgs_outer_steps;
    } else if (args.training_order == "adamonly") {
        this->total_epochs = adam_outer_steps;
    } else if (args.training_order == "lbfgsonly") {
        this->total_epochs = lbfgs_outer_steps;
    }
    this->total_epochs += poly_init_lbfgs_steps;
}

template <typename ModelType>
void ModelTrainer<ModelType>::printModelInfo() {
    auto manual_kind_to_string = [](manual_poly_gradients::ActiveManualGradKind kind) {
        switch (kind) {
            case manual_poly_gradients::ActiveManualGradKind::None: return "none";
            case manual_poly_gradients::ActiveManualGradKind::Regression: return "regression";
            case manual_poly_gradients::ActiveManualGradKind::PoissonDirichlet: return "poisson_dirichlet";
            case manual_poly_gradients::ActiveManualGradKind::AllenCahnDirichlet: return "allencahn_dirichlet";
            case manual_poly_gradients::ActiveManualGradKind::KdvPeriodicIc: return "kdv_periodic_ic";
            case manual_poly_gradients::ActiveManualGradKind::KuramotoPeriodicIc: return "kuramoto_periodic_ic";
        }
        return "unknown";
    };

    const auto active_manual_kind = active_manual_grad_kind_;
    std::size_t trainable_param_count = 0;
    std::size_t frozen_param_count = 0;
    int64_t total_scalar_params = 0;

    for (const auto& pair : model_->named_parameters()) {
        const auto& param = pair.value();
        total_scalar_params += param.numel();
        if (param.requires_grad()) {
            ++trainable_param_count;
        } else {
            ++frozen_param_count;
        }
    }

    std::cout << "\n==================== ModelTrainer Summary ====================\n";
    std::cout << "problem            : " << (solvingpde ? "forwardpde" : "regression") << "\n";
    std::cout << "pde_problem        : " << pde_domain->pde_problem << "\n";
    std::cout << "boundary_type      : " << pde_domain->bnd_typ << "\n";
    std::cout << "training_order     : " << args.training_order << "\n";
    std::cout << "total_steps        : " << total_epochs << "\n";
    std::cout << "device             : " << pde_domain->getDevice() << "\n";
    std::cout << "dtype              : " << pde_domain->getDtype() << "\n";

    std::cout << "\n[Optimization]\n";
    std::cout << "  adam             : lr_max=" << args.adam_args.max_lr
              << " | lr_min=" << args.adam_args.min_lr
              << " | epochs=" << args.adam_args.epochs
              << " | executed_steps=" << std::max(args.adam_args.epochs + 1, 0)
              << " | eps=" << args.adam_args.eps << "\n";
    if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
        const bool custom_nn = args.adam_args.nn_min_lr > 0.0 || args.adam_args.nn_max_lr > 0.0;
        const bool custom_poly = args.adam_args.poly_min_lr > 0.0 || args.adam_args.poly_max_lr > 0.0;
        if (custom_nn || custom_poly) {
            const double nn_min_lr = (args.adam_args.nn_min_lr > 0.0) ? args.adam_args.nn_min_lr : args.adam_args.min_lr;
            const double nn_max_lr = (args.adam_args.nn_max_lr > 0.0) ? args.adam_args.nn_max_lr : args.adam_args.max_lr;
            const double poly_min_lr = (args.adam_args.poly_min_lr > 0.0) ? args.adam_args.poly_min_lr : args.adam_args.min_lr;
            const double poly_max_lr = (args.adam_args.poly_max_lr > 0.0) ? args.adam_args.poly_max_lr : args.adam_args.max_lr;
            std::cout << "    adam_nn        : lr_max=" << nn_max_lr
                      << " | lr_min=" << nn_min_lr << "\n";
            std::cout << "    adam_poly      : lr_max=" << poly_max_lr
                      << " | lr_min=" << poly_min_lr << "\n";
        }
    }
    std::cout << "  lbfgs            : lr_max=" << args.lbfgs_args.max_lr
              << " | lr_min=" << args.lbfgs_args.min_lr
              << " | steps=" << std::max(args.lbfgs_args.outer_steps, 0)
              << " | max_iter_per_step=" << args.lbfgs_args.max_iters_per_step
              << " | lr_policy=" << args.lbfgs_args.lr_decay_type << "_per_outer_step"
              << " | disable_l1_reg=" << args.lbfgs_args.disable_l1_reg
              << " | nominal_max_closure_iters="
              << std::max(args.lbfgs_args.outer_steps, 0) * std::max(args.lbfgs_args.max_iters_per_step, 1)
              << "\n";
    std::cout << "  poly_lbfgs_init  : enabled=" << (args.polycoeff_lbfgs_init && supportsPolyCoeffInit());
    if (args.polycoeff_lbfgs_init) {
        const int init_max_iter = (args.polycoeff_lbfgs_init_max_iters_per_step > 0)
            ? args.polycoeff_lbfgs_init_max_iters_per_step
            : args.lbfgs_args.max_iters_per_step;
        const double init_lr = (args.polycoeff_lbfgs_init_lr > 0.0)
            ? args.polycoeff_lbfgs_init_lr
            : args.lbfgs_args.max_lr;
        std::cout << " | steps=" << std::max(args.polycoeff_lbfgs_init_steps, 0)
                  << " | max_iter_per_step=" << init_max_iter
                  << " | lr=" << init_lr;
    }
    std::cout << "\n";
    std::cout << "  causal_training  : " << args.causal_training;
    if (args.causal_training) {
        std::cout << " | Nt_steps=" << args.Nt_steps
                  << " | epsilon=" << args.causal_epsilon;
    }
    std::cout << "\n";

    std::cout << "\n[Runtime Hooks]\n";
    std::cout << "  truncate_model   : " << model_->getTruncateModel();
    if (model_->getTruncateModel()) {
        std::cout << " | adam_interval=" << args.adam_args.truncate_interval
                  << " | lbfgs_interval=" << args.lbfgs_args.truncate_interval
                  << " | pre_lbfgs_truncate=1";
    }
    std::cout << "\n";
    std::cout << "  save_predictions : " << (args.adam_args.pred_save_interval != 0);
    if (args.adam_args.pred_save_interval != 0) {
        std::cout << " | interval=" << args.adam_args.pred_save_interval;
    }
    std::cout << "\n";
    std::cout << "  adam_print_interval : " << args.adam_args.print_interval << "\n";
    std::cout << "  lbfgs_print_interval : " << args.lbfgs_args.print_interval << "\n";

    std::cout << "\n[Gradient Path]\n";
    std::cout << "  use_manual_poly_grads : " << args.use_manual_poly_grads << "\n";
    std::cout << "  naive_pann            : " << args.naive_pann << "\n";
    std::cout << "  active_manual_path    : " << manual_kind_to_string(active_manual_kind) << "\n";
    if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
        std::cout << "  polynet_orth_fallback : " << polynet_autograd_fallback_ << "\n";
    }

    if (solvingpde) {
        std::cout << "\n[Loss Weights]\n";
        std::cout << "  lambda_res       : " << lambda_res << "\n";
        std::cout << "  lambda_bnd       : " << lambda_bnd << "\n";
        if (pde_domain->initial_cond) {
            std::cout << "  lambda_ic        : " << lambda_ic << "\n";
        }
        std::cout << "  loss_reweight    : " << args.reglr_args.loss_reweight_scheme << "\n";
    }

    std::cout << "\n[Parameters]\n";
    std::cout << "  tensors          : " << model_->named_parameters().size() << "\n";
    std::cout << "  trainable        : " << trainable_param_count << "\n";
    std::cout << "  frozen           : " << frozen_param_count << "\n";
    std::cout << "  scalar_params    : " << total_scalar_params << "\n";
    int i = 0;
    for (const auto& pair : model_->named_parameters()) {
        const std::string& name = pair.key();
        const torch::Tensor& param = pair.value();
        std::cout << "  [" << i << "] " << name
                  << " | shape=" << param.sizes()
                  << " | requires_grad=" << param.requires_grad()
                  << " | device=" << param.device() << "\n";
        ++i;
    }

    if (args.print_lr_sched && args.training_order != "lbfgsonly") {
        printLearningRateSchedule(makeLearningRateSchedule(args.adam_args), args.adam_args.epochs, "Adam");
    }
    if (args.print_lr_sched && args.training_order != "adamonly") {
        printLearningRateSchedule(makeLearningRateSchedule(args.lbfgs_args),
                                  std::max(args.lbfgs_args.outer_steps, 0), "LBFGS");
    }
    std::cout << "================================================================\n";
}

template <typename ModelType>
void ModelTrainer<ModelType>::trainModel() {
    torch::manual_seed(args.seed);
    float total_compute_time = 0.0f;
    float total_wall_time = 0.0f;
    auto adamoptimizer = buildAdamOptimizer();

    torch::optim::LBFGS lbfgsoptimizer(model_->parameters(),
                                       torch::optim::LBFGSOptions(args.lbfgs_args.max_lr)
                                        .max_iter(args.lbfgs_args.max_iters_per_step)
                                        .tolerance_grad(args.lbfgs_args.tolerance_grad)
                                        .tolerance_change(args.lbfgs_args.tolerance_change)
                                        .history_size(args.lbfgs_args.memory_history)
                                        .line_search_fn(args.lbfgs_args.line_search_fn));

    printModelInfo();

    // Decide the training order
    model_->train();
    runPolyCoeffLBFGSInit(total_compute_time, total_wall_time);
    if (args.training_order == "adamfirst") {
        trainAdam(adamoptimizer, total_compute_time, total_wall_time);
        trainLBFGS(lbfgsoptimizer, total_compute_time, total_wall_time);
    } else if (args.training_order == "lbfgsfirst") {
        trainLBFGS(lbfgsoptimizer, total_compute_time, total_wall_time);
        trainAdam(adamoptimizer, total_compute_time, total_wall_time);
    } else if (args.training_order == "adamonly") {
        trainAdam(adamoptimizer, total_compute_time, total_wall_time);
    } else if (args.training_order == "lbfgsonly") {
        trainLBFGS(lbfgsoptimizer, total_compute_time, total_wall_time);
    } else {
        throw std::invalid_argument("Invalid training order option.");
    }
}

#endif // PANN_TRAINER_TPP

#pragma once
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "config/Args.h"

// A parameter that is not in the autograd graph, with its gradient for each
// unweighted loss term given directly: the PolyNet polynomial weights on the
// manual-gradient path. Gradient annealing then counts these in place of autograd's.
struct ExternalTermGrads {
    torch::Tensor param;
    const std::map<std::string, torch::Tensor>* term_grads = nullptr;  // loss key -> dL_k/dparam
};

/**
 * @brief Helper class for updating loss weighting lambda values.
 *
 * Gradient annealing reweights the boundary and initial-condition terms;
 * the PDE residual weight (lambda_res) is never changed.
 */
template <typename ModelType>
class LossLambdaUpdater {
public:
    LossLambdaUpdater(const TrainingConfig& args, ModelType* model)
        : args(args), model_(model) {}

    void updateLossLambdas(const std::map<std::string, torch::Tensor>& unweighted_losses,
                           torch::optim::Optimizer& optimizer,
                           float& lambda_bnd,
                           float& lambda_ic,
                           const ExternalTermGrads* external = nullptr) {
        if (args.reglr_args.loss_reweight_scheme == "grad") {
            gradientAnnealingWeighting(unweighted_losses, optimizer, lambda_bnd, lambda_ic, external);
        }
    }

private:
    const TrainingConfig& args;
    ModelType* model_;

    void gradientAnnealingWeighting(const std::map<std::string, torch::Tensor>& unweighted_losses,
                                    torch::optim::Optimizer& optimizer,
                                    float& lambda_bnd,
                                    float& lambda_ic,
                                    const ExternalTermGrads* external) {
        std::vector<torch::Tensor> parameters;
        std::vector<bool> counted;
        for (const auto& group : optimizer.param_groups()) {
            for (const auto& parameter : group.params()) {
                if (external != nullptr && parameter.is_same(external->param)) continue;
                if (parameter.requires_grad()) {
                    parameters.push_back(parameter);
                    counted.push_back(parameter.grad().defined());
                }
            }
        }

        auto flatGradients = [&](const std::string& key, const torch::Tensor& loss) -> torch::Tensor {
            std::vector<torch::Tensor> flat;
            if (!parameters.empty() && loss.requires_grad()) {
                const auto gradients = torch::autograd::grad(
                    {loss}, parameters, {}, /*retain_graph=*/true,
                    /*create_graph=*/false, /*allow_unused=*/true);
                for (size_t i = 0; i < gradients.size(); ++i) {
                    if (gradients[i].defined()) {
                        counted[i] = true;
                        flat.push_back(gradients[i].reshape({-1}));
                    } else if (counted[i]) {
                        flat.push_back(torch::zeros_like(parameters[i]).reshape({-1}));
                    }
                }
            }
            if (external != nullptr) {
                TORCH_CHECK(external->term_grads != nullptr, "ExternalTermGrads requires term_grads.");
                const auto it = external->term_grads->find(key);
                TORCH_CHECK(it != external->term_grads->end(),
                            "No external gradient for loss term ", key, ".");
                flat.push_back(it->second.reshape({-1}));
            }
            return flat.empty() ? torch::Tensor{} : torch::cat(flat).abs();
        };

        const torch::Tensor pde_gradients = flatGradients("pde_loss", unweighted_losses.at("pde_loss"));
        if (!pde_gradients.defined()) return;
        const float max_abs_grad = pde_gradients.max().item<float>();
        if (!std::isfinite(max_abs_grad) || max_abs_grad <= 0) return;
        auto update = [&](const char* key, float& lambda) {
            const auto loss = unweighted_losses.find(key);
            if (loss == unweighted_losses.end()) return;
            const torch::Tensor gradients = flatGradients(key, loss->second);
            if (!gradients.defined()) return;
            const float mean_abs_grad = gradients.mean().item<float>();
            if (!std::isfinite(mean_abs_grad) || mean_abs_grad <= 0) return;
            const float target = max_abs_grad / mean_abs_grad;
            if (!std::isfinite(target)) return;
            constexpr float momentum = 0.9f;
            lambda = lambda * momentum + (1.0f - momentum) * target;
        };
        update("bnd_loss", lambda_bnd);
        update("ic_loss", lambda_ic);
    }
};

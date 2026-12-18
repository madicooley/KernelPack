#ifndef PANN_TRAININGSTEPCONTEXT_H
#define PANN_TRAININGSTEPCONTEXT_H

#include <map>
#include <string>

#include <torch/torch.h>

#include "data/DataBundle.h"

// Closed-form gradients of the polynomial weights, cached during the loss evaluation
// so the backward does not re-run the forward pass. Filled only when the manual
// polynomial-gradient path is active for the current case. All tensors are detached
// and already masked by the polynomial truncation mask.
struct ManualPolyGradCache {
    bool active = false;
    // dL_k/dW_poly for each loss term k before its lambda weight. Keys match
    // TrainingStepContext::unweighted_pde_losses ("pde_loss", "bnd_loss", "ic_loss")
    // or "data_loss" for regression.
    std::map<std::string, torch::Tensor> term_weight_grads{};
    // d(orthogonality E loss)/dW_poly, including orth_strength. Undefined when the
    // model has no orthogonality E term.
    torch::Tensor orth_weight_grad{};
};

// Inputs and losses of one optimization step. It is built once per loss evaluation
// (loss_assembly::loadTrainingStepInputs, then assembleRegressionLosses or
// assemblePDELosses) and read back by the lambda updater and the manual polynomial
// gradients, so all three see the same batch and the same loss values.
struct TrainingStepContext {
    TrainInputs train{};
    PDEInputs pde{};
    BndInputs bnd{};
    BndInputs bnd_a{};
    BndInputs bnd_b{};
    ICInputs ic{};

    // PDE/boundary/IC losses before their lambda weights (used by gradient reweighting).
    std::map<std::string, torch::Tensor> unweighted_pde_losses{};
    // Weighted losses, plus "reg" and "total_loss".
    std::map<std::string, torch::Tensor> losses{};

    ManualPolyGradCache manual_poly{};

    bool has_loss(const std::string& name) const {
        return losses.find(name) != losses.end();
    }
};

#endif

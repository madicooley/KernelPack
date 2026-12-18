#pragma once

#include <map>

#include <torch/torch.h>

#include "training/Trainer.h"

template <typename ModelType>
class ModelTrainerTestProbe {
public:
    static std::map<std::string, torch::Tensor> getLosses(ModelTrainer<ModelType>& trainer) {
        const auto& ctx = trainer.cacheCurrentTrainingStepContext();
        return ctx.losses;
    }

    static void backwardLoss(ModelTrainer<ModelType>& trainer,
                             std::map<std::string, torch::Tensor>& losses,
                             const torch::Tensor& loss) {
        trainer.current_step_context_ = trainer.buildCurrentTrainingStepContext();
        trainer.backwardLoss(0, losses, loss);
    }

    // Runs backwardLoss on the step context the last getLosses() built, without
    // rebuilding it, so the test sees exactly one loss evaluation per step.
    static void backwardCurrentStep(ModelTrainer<ModelType>& trainer,
                                    std::map<std::string, torch::Tensor>& losses,
                                    const torch::Tensor& loss) {
        trainer.backwardLoss(0, losses, loss);
    }

    static const TrainingStepContext& getStepContext(const ModelTrainer<ModelType>& trainer) {
        return trainer.requireCurrentTrainingStepContext();
    }

    static void updateTrainingLambdas(ModelTrainer<ModelType>& trainer,
                                      int epoch,
                                      std::map<std::string, torch::Tensor>& losses,
                                      torch::optim::Optimizer& optimizer) {
        trainer.updateTrainingLambdas(epoch, losses, optimizer);
    }

    static float getLambdaBnd(const ModelTrainer<ModelType>& trainer) {
        return trainer.lambda_bnd;
    }

    static float getLambdaIc(const ModelTrainer<ModelType>& trainer) {
        return trainer.lambda_ic;
    }

    static int getTotalEpochs(const ModelTrainer<ModelType>& trainer) {
        return trainer.total_epochs;
    }

    static int getCurrentEpoch(const ModelTrainer<ModelType>& trainer) {
        return trainer.curr_epoch;
    }
};

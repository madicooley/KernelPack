#pragma once

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <torch/torch.h>

#include "training/LearningRateSchedule.h"

// Writes the tensors as a pickled string->tensor dict. Throws if the file can't be written.
inline void saveTensorMap(const std::map<std::string, torch::Tensor>& tensor_map, const std::string& filename) {
    c10::impl::GenericDict bundle(c10::StringType::get(), c10::TensorType::get());
    for (const auto& pair : tensor_map) {
        bundle.insert(pair.first, pair.second);
    }

    auto bytes = torch::pickle_save(bundle);
    std::ofstream out(filename, std::ios::binary);
    if (!out.is_open()) throw std::runtime_error("Could not open for writing: " + filename);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("Failed writing: " + filename);
}

// Waits for queued GPU work, so a clock read afterwards measures finished work rather than
// how long it took to queue it. Does nothing on the CPU.
inline void syncForTiming(const torch::Device& device) {
    if (device.is_cuda()) torch::cuda::synchronize(device.index());
}

// Device of the parameters an optimizer updates (CPU if it has none).
template <typename OptimizerT>
inline torch::Device timingDevice(OptimizerT& optimizer) {
    if constexpr (std::is_base_of_v<torch::optim::Optimizer, OptimizerT>) {
        for (auto& group : optimizer.param_groups()) {
            for (const auto& p : group.params()) return p.device();
        }
    }
    return torch::kCPU;
}

// Sets each optimizer parameter group's rate for this epoch, from one shared schedule or
// one schedule per group. Returns the largest rate (for logging).
inline double applyLearningRateSchedule(torch::optim::Optimizer& optimizer,
                                        const std::vector<LearningRateSchedule>& schedules,
                                        int epoch,
                                        int max_epochs) {
    auto& groups = optimizer.param_groups();
    TORCH_CHECK(schedules.size() == 1 || schedules.size() == groups.size(),
                "Learning-rate schedules must be one shared schedule or one per parameter group (got ",
                schedules.size(), " schedules for ", groups.size(), " groups).");
    double largest = 0.0;
    for (std::size_t i = 0; i < groups.size(); ++i) {
        const auto& schedule = schedules.size() == 1 ? schedules.front() : schedules[i];
        const double lr = scheduledLearningRate(schedule, epoch, max_epochs);
        groups[i].options().set_lr(lr);
        largest = std::max(largest, lr);
    }
    return largest;
}

template <typename TrainingConfig,
          typename AdamOptimizer,
          typename UpdateLrFn,
          typename MaybeLstsqFn,
          typename MaybeTruncateFn,
          typename PrepareBatchFn,
          typename ClearBatchFn,
          typename ComputeLossesFn,
          typename UpdateLambdasFn,
          typename BackwardFn,
          typename PostEpochFn,
          typename IsNanFn>
inline void runAdamTrainingStage(const TrainingConfig& args,
                                 AdamOptimizer& adamoptimizer,
                                 int& curr_epoch,
                                 float& total_compute_time,
                                 float& total_wall_time,
                                 UpdateLrFn&& update_lr,
                                 MaybeLstsqFn&& maybe_lstsq,
                                 MaybeTruncateFn&& maybe_truncate,
                                 PrepareBatchFn&& prepare_batch,
                                 ClearBatchFn&& clear_batch,
                                 ComputeLossesFn&& compute_losses,
                                 UpdateLambdasFn&& update_lambdas,
                                 BackwardFn&& backward_loss,
                                 PostEpochFn&& post_epoch,
                                 IsNanFn&& is_nan) {
    const torch::Device device = timingDevice(adamoptimizer);
    for (int epoch = 0; epoch <= args.adam_args.epochs; ++epoch) {
        syncForTiming(device);
        const auto epoch_start_time = std::chrono::high_resolution_clock::now();
        float non_compute_overhead_ms = 0.0f;
        update_lr(epoch, args.adam_args.epochs);
        maybe_lstsq(epoch);
        {
            const auto overhead_start = std::chrono::high_resolution_clock::now();
            maybe_truncate(epoch);
            prepare_batch();
            syncForTiming(device);
            const auto overhead_end = std::chrono::high_resolution_clock::now();
            non_compute_overhead_ms += static_cast<float>(
                std::chrono::duration<double, std::milli>(overhead_end - overhead_start).count());
        }

        adamoptimizer.zero_grad();
        auto losses = compute_losses(adamoptimizer);
        update_lambdas(epoch, losses, adamoptimizer);
        torch::Tensor loss = losses.at("total_loss");
        backward_loss(epoch, losses, loss);
        adamoptimizer.step();
        curr_epoch++;
        {
            const auto overhead_start = std::chrono::high_resolution_clock::now();
            clear_batch();
            syncForTiming(device);
            const auto overhead_end = std::chrono::high_resolution_clock::now();
            non_compute_overhead_ms += static_cast<float>(
                std::chrono::duration<double, std::milli>(overhead_end - overhead_start).count());
        }

        syncForTiming(device);
        const auto epoch_end_time = std::chrono::high_resolution_clock::now();
        const float elapsed_ms = static_cast<float>(
            std::chrono::duration<double, std::milli>(epoch_end_time - epoch_start_time).count());
        total_wall_time += elapsed_ms;
        total_compute_time += std::max(0.0f, elapsed_ms - non_compute_overhead_ms);

        post_epoch(epoch, losses, total_compute_time, total_wall_time);
        if (is_nan(loss)) {
            std::cout << "Loss is NaN/Inf. Stopping training." << std::endl;
            break;
        }
    }
}

template <typename TrainingConfig,
          typename LBFGSOptimizer,
          typename ComputeLossesFn,
          typename UpdateLrFn,
          typename UpdateLambdasFn,
          typename BackwardFn,
          typename MaybeTruncateFn,
          typename PrintEpochStatsFn,
          typename OnEpochAdvanceFn,
          typename IsNanFn>
inline void runLBFGSTrainingStage(const TrainingConfig& args,
                                  LBFGSOptimizer& lbfgsoptimizer,
                                  int& curr_epoch,
                                  float& total_compute_time,
                                  float& total_wall_time,
                                  ComputeLossesFn&& compute_losses,
                                  UpdateLrFn&& update_lr,
                                  UpdateLambdasFn&& update_lambdas,
                                  BackwardFn&& backward_loss,
                                  MaybeTruncateFn&& maybe_truncate,
                                  PrintEpochStatsFn&& print_epoch_stats,
                                  OnEpochAdvanceFn&& on_epoch_advance,
                                  IsNanFn&& is_nan) {
    int total_lbfgs_iters = 0;
    const int total_lbfgs_steps = std::max(args.lbfgs_args.outer_steps, 0);

    const torch::Device device = timingDevice(lbfgsoptimizer);
    for (int step = 0; step < total_lbfgs_steps; ++step) {
        syncForTiming(device);
        const auto epoch_start_time = std::chrono::high_resolution_clock::now();
        float non_compute_overhead_ms = 0.0f;

        update_lr(step, total_lbfgs_steps, lbfgsoptimizer);
        {
            const auto overhead_start = std::chrono::high_resolution_clock::now();
            maybe_truncate(step);
            syncForTiming(device);
            const auto overhead_end = std::chrono::high_resolution_clock::now();
            non_compute_overhead_ms += static_cast<float>(
                std::chrono::duration<double, std::milli>(overhead_end - overhead_start).count());
        }

        bool nonfinite_loss = false;
        auto closure = [&]() {
            lbfgsoptimizer.zero_grad();
            auto losses = compute_losses(lbfgsoptimizer);
            update_lambdas(total_lbfgs_iters, losses, lbfgsoptimizer);
            torch::Tensor loss = losses.at("total_loss");

            if (is_nan(loss)) {
                nonfinite_loss = true;
                return loss;
            }
            total_lbfgs_iters++;
            backward_loss(total_lbfgs_iters - 1, losses, loss);
            return loss;
        };

        lbfgsoptimizer.step(closure);

        syncForTiming(device);
        const auto epoch_end_time = std::chrono::high_resolution_clock::now();
        const float elapsed_ms = static_cast<float>(
            std::chrono::duration<double, std::milli>(epoch_end_time - epoch_start_time).count());
        total_wall_time += elapsed_ms;
        total_compute_time += std::max(0.0f, elapsed_ms - non_compute_overhead_ms);

        // The losses at the new iterate are only needed when this step is printed/recorded, so
        // they are evaluated lazily instead of after every step. A NaN/Inf loss is caught
        // by the closure evaluations of this step.
        auto losses_after_step = [&]() { return compute_losses(lbfgsoptimizer); };
        print_epoch_stats(step, total_lbfgs_iters, losses_after_step, total_compute_time, total_wall_time);
        if (nonfinite_loss) {
            std::cout << "Loss is NaN/Inf. Stopping training." << std::endl;
            return;
        }
        on_epoch_advance();
        curr_epoch++;
    }
}

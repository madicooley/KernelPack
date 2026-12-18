#pragma once

#include <algorithm>
#include <cmath>
#include <string>

#include "utils/NumericalConstants.h"

// One learning-rate schedule, shared by Adam (one or several parameter groups) and LBFGS.
//
// Rules, with W = warmup_steps, I = decay_interval and D = decay_steps:
//   * epoch < W: linear warmup, min_lr + (max_lr - min_lr) * epoch / W.
//   * Otherwise the rate changes only at decay ticks: epochs t with t % I == 0, W <= t < D.
//     Between ticks it holds the value of the latest tick, and before the first tick it is max_lr.
//       cosine: min_lr + 0.5 (max_lr - min_lr) (1 + cos(pi t / max_epochs))
//       exp:    max_lr * decay_rate^floor((t - W) / I)
//   * decay_type "none", I <= 0 or D <= W means no ticks, so the rate stays at max_lr after warmup.
//     In particular D = 0 (the default) disables decay; see decayIsDisabled().
//
// The function is stateless: the rate at an epoch depends only on the epoch, never on the
// rate the optimizer happens to hold.
struct LearningRateSchedule {
    double min_lr = 0.0;
    double max_lr = 0.0;
    int warmup_steps = 0;
    int decay_interval = 1;
    int decay_steps = 0;
    std::string decay_type = "none";
    double decay_rate = 0.9;
};

// Latest decay tick t <= epoch, or -1 if there is none yet.
inline int latestDecayTick(const LearningRateSchedule& s, int epoch) {
    const int warmup = std::max(s.warmup_steps, 0);
    if (s.decay_type == "none" || s.decay_interval <= 0) return -1;
    const int last = std::min(epoch, s.decay_steps - 1);
    if (last < warmup) return -1;
    const int tick = (last / s.decay_interval) * s.decay_interval;
    return tick >= warmup ? tick : -1;
}

inline double scheduledLearningRate(const LearningRateSchedule& s, int epoch, int max_epochs) {
    const int warmup = std::max(s.warmup_steps, 0);
    if (warmup > 0 && epoch < warmup) {
        return s.min_lr + (s.max_lr - s.min_lr) * epoch / warmup;
    }
    const int tick = latestDecayTick(s, epoch);
    if (tick < 0) return s.max_lr;
    if (s.decay_type == "cosine") {
        const int safe_max_epochs = std::max(max_epochs, 1);
        return s.min_lr + 0.5 * (s.max_lr - s.min_lr) * (1.0 + std::cos(kPi * tick / safe_max_epochs));
    }
    if (s.decay_type == "exp") {
        return s.max_lr * std::pow(s.decay_rate, (tick - warmup) / s.decay_interval);
    }
    return s.max_lr;
}

// Number of decay ticks in [W, D).
inline int countDecayTicks(const LearningRateSchedule& s) {
    const int last = latestDecayTick(s, s.decay_steps - 1);
    if (last < 0) return 0;
    const int warmup = std::max(s.warmup_steps, 0);
    const int first = ((warmup + s.decay_interval - 1) / s.decay_interval) * s.decay_interval;
    return (last - first) / s.decay_interval + 1;
}

// True when a decay type is requested but lr_decay_steps leaves no room for any decay tick,
// so the rate silently stays at max_lr.
inline bool decayIsDisabled(const LearningRateSchedule& s) {
    return s.decay_type != "none" && countDecayTicks(s) == 0;
}

template <typename OptimizerConfig>
inline LearningRateSchedule makeLearningRateSchedule(const OptimizerConfig& cfg, double min_lr, double max_lr) {
    LearningRateSchedule s;
    s.min_lr = min_lr;
    s.max_lr = max_lr;
    s.warmup_steps = cfg.lr_warmup_steps;
    s.decay_interval = cfg.lr_decay_interval;
    s.decay_steps = cfg.lr_decay_steps;
    s.decay_type = cfg.lr_decay_type;
    s.decay_rate = cfg.lr_decay_rate;
    return s;
}

template <typename OptimizerConfig>
inline LearningRateSchedule makeLearningRateSchedule(const OptimizerConfig& cfg) {
    return makeLearningRateSchedule(cfg, cfg.min_lr, cfg.max_lr);
}

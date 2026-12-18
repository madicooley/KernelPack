#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <cmath>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "training/LearningRateSchedule.h"
#include "training/utils_trainer.h"

namespace {

LearningRateSchedule makeSchedule(double min_lr, double max_lr, int warmup, int interval, int decay_steps,
                                  const std::string& type, double rate = 0.9) {
    LearningRateSchedule s;
    s.min_lr = min_lr;
    s.max_lr = max_lr;
    s.warmup_steps = warmup;
    s.decay_interval = interval;
    s.decay_steps = decay_steps;
    s.decay_type = type;
    s.decay_rate = rate;
    return s;
}

} // namespace

// Test: LearningRateSchedule warmup ramps from min_lr and reaches max_lr at the end of warmup
TEST_CASE("LearningRateSchedule warmup ramps from min_lr and reaches max_lr at the end of warmup", "[lr-schedule]") {
    // Warmup of 5 epochs with decay ticks at multiples of 10: epochs 5..9 fall between
    // warmup and the first tick, where the rate holds at max_lr.
    const auto s = makeSchedule(0.1, 1.1, 5, 10, 100, "cosine");
    REQUIRE(scheduledLearningRate(s, 0, 100) == Catch::Approx(0.1));
    REQUIRE(scheduledLearningRate(s, 4, 100) == Catch::Approx(0.9));
    for (int epoch = 5; epoch < 10; ++epoch) {
        REQUIRE(scheduledLearningRate(s, epoch, 100) == Catch::Approx(1.1));
    }
    const double at_tick = 0.1 + 0.5 * 1.0 * (1.0 + std::cos(M_PI * 10 / 100));
    REQUIRE(scheduledLearningRate(s, 10, 100) == Catch::Approx(at_tick));
    REQUIRE(scheduledLearningRate(s, 19, 100) == Catch::Approx(at_tick));
}

// Test: LearningRateSchedule holds the last value after decay_steps and steps exp decay per interval
TEST_CASE("LearningRateSchedule holds the last value after decay_steps and steps exp decay per interval", "[lr-schedule]") {
    const auto s = makeSchedule(0.0, 1.0, 0, 10, 35, "exp", 0.5);
    REQUIRE(scheduledLearningRate(s, 0, 100) == Catch::Approx(1.0));
    REQUIRE(scheduledLearningRate(s, 9, 100) == Catch::Approx(1.0));
    REQUIRE(scheduledLearningRate(s, 10, 100) == Catch::Approx(0.5));
    REQUIRE(scheduledLearningRate(s, 30, 100) == Catch::Approx(0.125));
    REQUIRE(scheduledLearningRate(s, 99, 100) == Catch::Approx(0.125));  // last tick is 30 < 35
    REQUIRE(countDecayTicks(s) == 4);                                     // 0, 10, 20, 30
    REQUIRE_FALSE(decayIsDisabled(s));
}

// An explicit lr_decay_steps=0 leaves no decay tick. The rate stays at max_lr and
// decayIsDisabled() reports it so the parser can warn.
// Test: LearningRateSchedule reports a decay type with no decay steps as disabled
TEST_CASE("LearningRateSchedule reports a decay type with no decay steps as disabled", "[lr-schedule]") {
    const auto cosine_no_steps = makeSchedule(1e-5, 1e-3, 0, 1000, 0, "cosine");
    REQUIRE(decayIsDisabled(cosine_no_steps));
    REQUIRE(countDecayTicks(cosine_no_steps) == 0);
    for (int epoch : {0, 1000, 20000}) {
        REQUIRE(scheduledLearningRate(cosine_no_steps, epoch, 20000) == 1e-3);
    }
    REQUIRE_FALSE(decayIsDisabled(makeSchedule(1e-5, 1e-3, 0, 1000, 0, "none")));
    // Warmup longer than decay_steps also leaves no tick.
    REQUIRE(decayIsDisabled(makeSchedule(1e-5, 1e-3, 50, 10, 40, "cosine")));
}

// Branch-specific Adam rates use the same schedule shape per parameter group, including
// warmup, rather than a second scheduler with different rules.
// Test: applyLearningRateSchedule drives each parameter group with its own schedule
TEST_CASE("applyLearningRateSchedule drives each parameter group with its own schedule", "[lr-schedule]") {
    auto a = torch::zeros({2}, torch::requires_grad());
    auto b = torch::zeros({3}, torch::requires_grad());
    std::vector<torch::optim::OptimizerParamGroup> groups;
    groups.emplace_back(std::vector<torch::Tensor>{a}, std::make_unique<torch::optim::AdamOptions>(1.0));
    groups.emplace_back(std::vector<torch::Tensor>{b}, std::make_unique<torch::optim::AdamOptions>(1.0));
    torch::optim::Adam optimizer(std::move(groups), torch::optim::AdamOptions(1.0));

    const std::vector<LearningRateSchedule> per_group = {
        makeSchedule(1e-5, 1e-4, 4, 10, 100, "cosine"),
        makeSchedule(1e-4, 1e-2, 4, 10, 100, "cosine"),
    };
    const int max_epochs = 100;
    for (int epoch = 0; epoch <= max_epochs; ++epoch) {
        const double largest = applyLearningRateSchedule(optimizer, per_group, epoch, max_epochs);
        for (std::size_t g = 0; g < 2; ++g) {
            const double expected = scheduledLearningRate(per_group[g], epoch, max_epochs);
            REQUIRE(optimizer.param_groups()[g].options().get_lr() == expected);
            // Same shape: the position between min_lr and max_lr is identical for both groups.
            const auto& s = per_group[g];
            const double fraction = (expected - s.min_lr) / (s.max_lr - s.min_lr);
            const auto& s0 = per_group[0];
            const double fraction0 = (optimizer.param_groups()[0].options().get_lr() - s0.min_lr) / (s0.max_lr - s0.min_lr);
            REQUIRE(fraction == Catch::Approx(fraction0));
        }
        REQUIRE(largest == optimizer.param_groups()[1].options().get_lr());
    }

    // One shared schedule applies to every group; a mismatched count is rejected.
    applyLearningRateSchedule(optimizer, {per_group[0]}, 50, max_epochs);
    REQUIRE(optimizer.param_groups()[0].options().get_lr() == optimizer.param_groups()[1].options().get_lr());
    const std::vector<LearningRateSchedule> three(3, per_group[0]);
    REQUIRE_THROWS(applyLearningRateSchedule(optimizer, three, 0, max_epochs));
}

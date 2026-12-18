#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <cmath>
#include <limits>

#include <torch/torch.h>

#include "utils/Metrics.h"

// One relative-L2 implementation for the trainer and the L2 projection. A non-finite
// entry gives +inf instead of being dropped from the error.
// Test: relativeL2Error matches the definition and rejects non-finite entries
TEST_CASE("relativeL2Error matches the definition and rejects non-finite entries", "[metrics]") {
    const auto truth = torch::tensor({3.0, 4.0}, torch::kDouble);
    const auto pred = torch::tensor({3.0, 5.0}, torch::kDouble);
    REQUIRE(relativeL2Error(pred, truth) == Catch::Approx(1.0 / 5.0));
    REQUIRE(relativeL2Error(truth, truth) == 0.0);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    REQUIRE(std::isinf(relativeL2Error(torch::tensor({3.0, nan}, torch::kDouble), truth)));
    REQUIRE(std::isinf(relativeL2Error(pred, torch::tensor({3.0, nan}, torch::kDouble))));
    REQUIRE_THROWS(relativeL2Error(torch::zeros({3}), torch::zeros({2})));
}

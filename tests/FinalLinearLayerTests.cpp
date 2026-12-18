#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <torch/torch.h>
#include <filesystem>
#include <limits>
#include <vector>

#include "models/FinalLinearLayer.h"

namespace {
constexpr double kTol = 1e-10;

void setLayerParams(const FinalLinearLayer& layer,
                    const torch::Tensor& weight,
                    const torch::Tensor& bias) {
    torch::NoGradGuard no_grad;
    auto params = layer->named_parameters(/*recurse=*/false);
    params["weight"].copy_(weight);
    if (bias.defined()) {
        params["bias"].copy_(bias);
    }
}
}

// Verifies forward output equals manual linear transform with bias and mask.
// Test: FinalLinearLayer forward matches manual computation
TEST_CASE("FinalLinearLayer forward matches manual computation", "[FinalLinearLayer]") {
    auto layer = FinalLinearLayer(/*in_features=*/2, /*out_features=*/1, /*threshold=*/0.0,
                                  /*include_bias=*/true, /*init_typ=*/"constant", torch::kCPU);
    layer->to(torch::kCPU, torch::kDouble);

    auto weight = torch::tensor({{3.0, -1.0}}, torch::TensorOptions().dtype(torch::kDouble));
    auto bias = torch::tensor({2.0}, torch::TensorOptions().dtype(torch::kDouble));
    setLayerParams(layer, weight, bias);

    auto X = torch::tensor({{4.0, 5.0}}, torch::TensorOptions().dtype(torch::kDouble));
    auto y = layer->forward(X).item<double>();
    double expected = 2.0 + 3.0 * 4.0 + (-1.0) * 5.0;
    REQUIRE(y == Catch::Approx(expected).margin(kTol));
}

// Checks truncation masks weights/bias below threshold and zeroes them out.
// Test: FinalLinearLayer truncation zeros small weights and bias
TEST_CASE("FinalLinearLayer truncation zeros small weights and bias", "[FinalLinearLayer]") {
    auto layer = FinalLinearLayer(/*in_features=*/2, /*out_features=*/1, /*threshold=*/0.1,
                                  /*include_bias=*/true, /*init_typ=*/"constant", torch::kCPU);
    layer->to(torch::kCPU, torch::kDouble);

    auto weight = torch::tensor({{0.05, -0.02}}, torch::TensorOptions().dtype(torch::kDouble));
    auto bias = torch::tensor({0.01}, torch::TensorOptions().dtype(torch::kDouble));
    setLayerParams(layer, weight, bias);
    layer->truncateCoeffs();

    REQUIRE(layer->getNRemainingBases() == 0);
    auto X = torch::tensor({{1.0, 2.0}}, torch::TensorOptions().dtype(torch::kDouble));
    auto y = layer->forward(X).item<double>();
    REQUIRE(y == Catch::Approx(0.0).margin(kTol));
}

// Confirms gradients for truncated coefficients are zeroed.
// Test: FinalLinearLayer gradients are masked after truncation
TEST_CASE("FinalLinearLayer gradients are masked after truncation", "[FinalLinearLayer]") {
    auto layer = FinalLinearLayer(/*in_features=*/2, /*out_features=*/1, /*threshold=*/0.1,
                                  /*include_bias=*/true, /*init_typ=*/"constant", torch::kCPU);
    layer->to(torch::kCPU, torch::kDouble);

    auto weight = torch::tensor({{0.01, 0.01}}, torch::TensorOptions().dtype(torch::kDouble));
    auto bias = torch::tensor({0.01}, torch::TensorOptions().dtype(torch::kDouble));
    setLayerParams(layer, weight, bias);
    layer->truncateCoeffs();

    auto X = torch::tensor({{1.0, 2.0}}, torch::TensorOptions().dtype(torch::kDouble));
    auto y = layer->forward(X);
    y.sum().backward();

    auto grads = layer->getGrads();
    auto bias_grads = layer->getBiasGrad();
    REQUIRE(torch::all(grads == 0).item<bool>());
    REQUIRE(torch::all(bias_grads == 0).item<bool>());
}

// Truncated raw coefficients may be touched later by optimizer state. Masking must
// select zeros instead of multiplying by zero, because 0 * NaN is still NaN.
// Test: FinalLinearLayer masked coefficients do not leak NaN
TEST_CASE("FinalLinearLayer masked coefficients do not leak NaN", "[FinalLinearLayer]") {
    auto layer = FinalLinearLayer(/*in_features=*/2, /*out_features=*/1, /*threshold=*/0.1,
                                  /*include_bias=*/true, /*init_typ=*/"constant", torch::kCPU);
    layer->to(torch::kCPU, torch::kDouble);

    auto weight = torch::tensor({{0.01, 0.01}}, torch::TensorOptions().dtype(torch::kDouble));
    auto bias = torch::tensor({0.01}, torch::TensorOptions().dtype(torch::kDouble));
    setLayerParams(layer, weight, bias);
    layer->truncateCoeffs();
    REQUIRE(layer->getNRemainingBases() == 0);

    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto raw_weight = torch::tensor({{nan, nan}}, torch::TensorOptions().dtype(torch::kDouble));
    auto raw_bias = torch::tensor({nan}, torch::TensorOptions().dtype(torch::kDouble));
    setLayerParams(layer, raw_weight, raw_bias);

    auto X = torch::tensor({{1.0, 2.0}}, torch::TensorOptions().dtype(torch::kDouble));
    auto y = layer->forward(X);
    REQUIRE(torch::isfinite(y).all().item<bool>());
    REQUIRE(y.item<double>() == Catch::Approx(0.0).margin(kTol));
    REQUIRE(torch::isfinite(layer->getBasisCoeffs()).all().item<bool>());
    REQUIRE(torch::isfinite(layer->getBasisBias()).all().item<bool>());
}

// Truncation must update the registered mask buffers in place, so the masks are
// what torch::save writes and what a reloaded model restores.
// Test: FinalLinearLayer truncation masks survive save and load
TEST_CASE("FinalLinearLayer truncation masks survive save and load", "[FinalLinearLayer]") {
    auto make_layer = [] {
        auto layer = FinalLinearLayer(/*in_features=*/3, /*out_features=*/1, /*threshold=*/0.1,
                                      /*include_bias=*/true, /*init_typ=*/"constant", torch::kCPU);
        layer->to(torch::kCPU, torch::kDouble);
        return layer;
    };
    auto layer = make_layer();
    auto weight = torch::tensor({{0.5, 0.01, -0.7}}, torch::TensorOptions().dtype(torch::kDouble));
    auto bias = torch::tensor({0.02}, torch::TensorOptions().dtype(torch::kDouble));
    setLayerParams(layer, weight, bias);
    layer->truncateCoeffs();
    REQUIRE(layer->getNRemainingBases() == 2);

    // The registered buffers, not just the member handles, carry the truncation.
    auto buffers = layer->named_buffers(/*recurse=*/false);
    auto expected_weight_mask = torch::tensor({{1, 0, 1}});
    auto expected_bias_mask = torch::tensor({0});
    REQUIRE(torch::equal(buffers["weight_mask"].to(torch::kLong), expected_weight_mask));
    REQUIRE(torch::equal(buffers["bias_mask"].to(torch::kLong), expected_bias_mask));

    const auto path = std::filesystem::temp_directory_path() / "pann_final_linear_layer_masks.pt";
    torch::save(layer, path.string());
    auto reloaded = make_layer();
    torch::load(reloaded, path.string());
    std::filesystem::remove(path);

    REQUIRE(reloaded->getNRemainingBases() == 2);
    REQUIRE(torch::equal(reloaded->getBasisSelection().to(torch::kLong), expected_weight_mask));
    REQUIRE(torch::equal(reloaded->getBiasSelection().to(torch::kLong), expected_bias_mask));

    // Truncated coefficients stay masked even if their raw values regrow.
    setLayerParams(reloaded,
                   torch::tensor({{0.5, 9.0, -0.7}}, torch::TensorOptions().dtype(torch::kDouble)),
                   torch::tensor({9.0}, torch::TensorOptions().dtype(torch::kDouble)));
    auto X = torch::tensor({{1.0, 1.0, 1.0}}, torch::TensorOptions().dtype(torch::kDouble));
    REQUIRE(reloaded->forward(X).item<double>() == Catch::Approx(0.5 - 0.7).margin(kTol));
}

// Active counts are cached instead of read back from the device on every call. The cache
// must follow every way the masks change: truncation, in-place edits, and loading a saved layer.
// Test: FinalLinearLayer active counts follow truncation, in-place edits and loading
TEST_CASE("FinalLinearLayer active counts follow truncation, in-place edits and loading", "[FinalLinearLayer]") {
    auto layer = FinalLinearLayer(4, 1, /*threshold=*/0.5, /*include_bias=*/true, "torch_default", torch::kCPU);
    {
        torch::NoGradGuard no_grad;
        layer->weightRef().copy_(torch::tensor({{1.0f, 0.1f, -2.0f, 0.2f}}));
        layer->biasRef().copy_(torch::tensor({0.05f}));
    }
    REQUIRE(layer->getActiveWeightCount() == 4);
    REQUIRE(layer->getNRemainingBases() == 5);

    layer->truncateCoeffs();  // drops 0.1, 0.2 and the bias 0.05
    REQUIRE(layer->getActiveWeightCount() == 2);
    REQUIRE(layer->getActiveBiasCount() == 0);
    REQUIRE(layer->getNRemainingBases() == 2);

    layer->getBasisSelection().index_put_({0, 0}, 0);  // in-place edit through the accessor
    REQUIRE(layer->getActiveWeightCount() == 1);

    const auto path = std::filesystem::temp_directory_path() / "pann_final_layer_count_cache.pt";
    torch::save(layer, path.string());
    auto fresh = FinalLinearLayer(4, 1, 0.5, true, "torch_default", torch::kCPU);
    REQUIRE(fresh->getNRemainingBases() == 5);  // cached before the load
    torch::load(fresh, path.string());
    std::filesystem::remove(path);
    REQUIRE(fresh->getActiveWeightCount() == 1);
    REQUIRE(fresh->getNRemainingBases() == 1);
}

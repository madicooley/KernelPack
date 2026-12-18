#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <limits>
#include <map>

#include <torch/torch.h>

#include "config/Args.h"
#include "training/LossLambdaUpdater.h"

namespace {

std::map<std::string, torch::Tensor> makeLosses(torch::nn::Linear& model) {
    auto X = torch::randn({8, 2}, torch::TensorOptions().dtype(torch::kFloat32));
    auto pred = model->forward(X);
    std::map<std::string, torch::Tensor> losses;
    losses["pde_loss"] = pred.pow(2).mean();
    losses["bnd_loss"] = (pred - 1.0).pow(2).mean();
    losses["ic_loss"] = (pred + 0.5).pow(2).mean();
    losses["reg"] = pred.abs().mean() * 0.01;
    return losses;
}

} // namespace

// Test: LossLambdaUpdater leaves lambdas unchanged for scheme=none
TEST_CASE("LossLambdaUpdater leaves lambdas unchanged for scheme=none", "[loss-lambda]") {
    TrainingConfig cfg;
    cfg.reglr_args.loss_reweight_scheme = "none";

    auto model = torch::nn::Linear(2, 1);
    torch::optim::SGD opt(model->parameters(), torch::optim::SGDOptions(0.01));
    auto losses = makeLosses(model);

    float lambda_bnd = 5.0f;
    float lambda_ic = 7.0f;

    LossLambdaUpdater<torch::nn::LinearImpl> updater(cfg, model.get());
    updater.updateLossLambdas(losses, opt, lambda_bnd, lambda_ic);

    REQUIRE(lambda_bnd == 5.0f);
    REQUIRE(lambda_ic == 7.0f);
}

TEST_CASE("LossLambdaUpdater gradient probes preserve optimizer gradients", "[loss-lambda]") {
    TrainingConfig cfg;
    cfg.reglr_args.loss_reweight_scheme = "grad";
    auto model = torch::nn::Linear(2, 1);
    auto params = model->parameters();
    torch::optim::Adam optimizer(params, torch::optim::AdamOptions(0.01));
    auto losses = makeLosses(model);
    auto total = losses.at("pde_loss") + losses.at("bnd_loss") + losses.at("ic_loss") + losses.at("reg");
    losses["total_loss"] = total;
    const auto expected = torch::autograd::grad({total}, params, {}, /*retain_graph=*/true);
    float lambda_bnd = 5.0f;
    float lambda_ic = 7.0f;
    LossLambdaUpdater<torch::nn::LinearImpl> updater(cfg, model.get());

    SECTION("training backward accumulates the loss gradient once") {
        updater.updateLossLambdas(losses, optimizer, lambda_bnd, lambda_ic);
        for (const auto& param : params) {
            REQUIRE_FALSE(param.grad().defined());
        }

        total.backward();
        for (size_t i = 0; i < params.size(); ++i) {
            REQUIRE(torch::allclose(params[i].grad(), expected[i]));
        }
    }

    SECTION("probes leave existing gradients intact") {
        for (auto& param : params) {
            param.mutable_grad() = torch::full_like(param, 3.0);
        }
        updater.updateLossLambdas(losses, optimizer, lambda_bnd, lambda_ic);
        for (const auto& param : params) {
            REQUIRE(torch::equal(param.grad(), torch::full_like(param, 3.0)));
        }
    }
}

TEST_CASE("LossLambdaUpdater balances raw gradients and skips invalid probes", "[loss-lambda]") {
    TrainingConfig cfg;
    cfg.reglr_args.loss_reweight_scheme = "grad";
    auto model = torch::nn::Linear(torch::nn::LinearOptions(2, 1).bias(false));
    torch::optim::SGD optimizer(model->parameters(), torch::optim::SGDOptions(0.01));
    const auto weight_sum = model->weight.sum();
    std::map<std::string, torch::Tensor> raw_losses{
        {"pde_loss", 8 * weight_sum}, {"bnd_loss", 2 * weight_sum}, {"ic_loss", 4 * weight_sum}};
    float lambda_bnd = 10.0f;
    float lambda_ic = 20.0f;
    double expected_bnd = 9.4;
    double expected_ic = 18.2;
    LossLambdaUpdater<torch::nn::LinearImpl> updater(cfg, model.get());

    SECTION("target weights are computed from raw component gradients") {}
    SECTION("zero boundary gradient keeps its current weight") {
        raw_losses["bnd_loss"] = 0 * weight_sum;
        expected_bnd = 10.0;
    }
    SECTION("non-finite boundary gradient keeps its current weight") {
        raw_losses["bnd_loss"] = std::numeric_limits<float>::infinity() * weight_sum;
        expected_bnd = 10.0;
    }
    SECTION("non-finite PDE gradient keeps both current weights") {
        raw_losses["pde_loss"] = std::numeric_limits<float>::infinity() * weight_sum;
        expected_bnd = 10.0;
        expected_ic = 20.0;
    }
    SECTION("zero PDE gradient keeps both current weights") {
        raw_losses["pde_loss"] = 0 * weight_sum;
        expected_bnd = 10.0;
        expected_ic = 20.0;
    }
    updater.updateLossLambdas(raw_losses, optimizer, lambda_bnd, lambda_ic);
    REQUIRE(lambda_ic == Catch::Approx(expected_ic));
    REQUIRE(lambda_bnd == Catch::Approx(expected_bnd));
}

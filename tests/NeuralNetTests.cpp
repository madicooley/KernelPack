#include <catch2/catch_test_macros.hpp>
#include <catch2/catch_approx.hpp>

#include <torch/torch.h>
#include <cstdint>
#include <filesystem>
#include <map>
#include <cmath>

#include "models/NeuralNet.h"
#include "models/PolyNet.h"
#include "config/Args.h"
#include "pdes/BoundaryOperators.h"

namespace {
constexpr double kTol = 1e-9;

ModelConfig make_model_config(int input_dim, int output_dim, int width, int depth) {
    ModelConfig cfg;
    cfg.input_dim = input_dim;
    cfg.output_dim = output_dim;
    cfg.input_norm_type = "none";
    cfg.fourier_feat_embedd = false;
    cfg.periodic_feat_embedd = false;

    NeuralNetArgs nn;
    nn.width = width;
    nn.depth = depth;
    nn.net_act = "tanh";
    nn.nn_truncate = false;
    nn.nn_trunc_thresh = 1e-5f;
    nn.nn_l1_reg_coeff = 0.0f;
    nn.nn_l2_reg_coeff = 0.0f;

    cfg.layers.clear();
    cfg.layers.push_back(input_dim);
    for (int i = 0; i < depth; ++i) cfg.layers.push_back(width);
    cfg.layers.push_back(output_dim);
    cfg.arch = nn;
    return cfg;
}

} // namespace

// Verifies basis and output shapes for a basic forward pass.
// Test: NeuralNet forward and basis shapes
TEST_CASE("NeuralNet forward and basis shapes", "[NeuralNet]") {
    auto cfg = make_model_config(/*input_dim=*/3, /*output_dim=*/1, /*width=*/5, /*depth=*/2);
    auto net = VanillaNeuralNet(cfg, "poisson", torch::kCPU, torch::kDouble);

    auto X = torch::randn({7, 3}, torch::TensorOptions().dtype(torch::kDouble));
    auto basis = net->forwardBasis(X);
    auto out = net->forward(X);

    REQUIRE(basis.sizes()[0] == 7);
    REQUIRE(basis.sizes()[1] == 5);
    REQUIRE(out.sizes()[0] == 7);
    REQUIRE(out.sizes()[1] == 1);
}

// Ensures forward(DataInputs) reads X and produces correct output shape.
// Test: NeuralNet forward(DataInputs) uses X
TEST_CASE("NeuralNet forward(DataInputs) uses X", "[NeuralNet]") {
    auto cfg = make_model_config(/*input_dim=*/2, /*output_dim=*/1, /*width=*/4, /*depth=*/1);
    auto net = VanillaNeuralNet(cfg, "poisson", torch::kCPU, torch::kDouble);

    auto X = torch::zeros({3, 2}, torch::TensorOptions().dtype(torch::kDouble));
    DataInputs inputs;
    inputs.X = &X;

    auto out = net->forward(inputs);
    REQUIRE(out.sizes()[0] == 3);
    REQUIRE(out.sizes()[1] == 1);
}

// Ensures periodic boundary operators produce zero loss when both boundary sets are identical.
// Test: NeuralNet periodic boundary operator is zero for identical inputs
TEST_CASE("NeuralNet periodic boundary operator is zero for identical inputs", "[NeuralNet]") {
    auto cfg = make_model_config(/*input_dim=*/2, /*output_dim=*/1, /*width=*/3, /*depth=*/1);
    auto net = VanillaNeuralNet(cfg, "poisson", torch::kCPU, torch::kDouble);

    auto X = torch::tensor({{0.0, -1.0}, {1.0, 1.0}}, torch::TensorOptions().dtype(torch::kDouble).requires_grad(true));
    BndInputs A;
    BndInputs B;
    A.data.X = &X;
    B.data.X = &X;

    auto residuals = boundary_operators::computePeriodicResiduals(*net, A, B);
    auto loss = boundary_operators::computePeriodicBoundaryLoss(residuals);
    REQUIRE(loss.item<double>() == Catch::Approx(0.0).margin(1e-7));
}

// Test: NeuralNet periodic boundary operator supports multiple periodic derivative dimensions
TEST_CASE("NeuralNet periodic boundary operator supports multiple periodic derivative dimensions", "[NeuralNet]") {
    auto cfg = make_model_config(/*input_dim=*/3, /*output_dim=*/1, /*width=*/4, /*depth=*/1);
    auto net = VanillaNeuralNet(cfg, "poisson", torch::kCPU, torch::kDouble);

    auto X = torch::tensor({{0.0, -1.0, -1.0},
                            {0.5,  0.0,  0.2},
                            {1.0,  1.0,  1.0}},
                           torch::TensorOptions().dtype(torch::kDouble).requires_grad(true));
    BndInputs A;
    BndInputs B;
    A.data.X = &X;
    B.data.X = &X;
    A.periodic_deriv_dims = {1, 2};
    B.periodic_deriv_dims = {1, 2};

    auto residuals = boundary_operators::computePeriodicResiduals(*net, A, B);
    auto loss = boundary_operators::computePeriodicBoundaryLoss(residuals);
    REQUIRE(loss.item<double>() == Catch::Approx(0.0).margin(1e-7));
}

// Checks PolyNet config builders preserve relevant base settings.
// Test: PolyNet config builders preserve base config settings
TEST_CASE("PolyNet config builders preserve base config settings", "[PolyNet]") {
    ModelConfig base = make_model_config(/*input_dim=*/2, /*output_dim=*/1, /*width=*/4, /*depth=*/2);
    base.periodic_feat_embedd = false;
    base.fourier_feat_embedd = false;
    base.input_norm_type = "standardize";
    base.domain_bounds = {{-1.0, 1.0}, {0.0, 2.0}};

    PolyNetArgs fargs;
    fargs.neuralnet_args = std::get<NeuralNetArgs>(base.arch);
    fargs.polylayer_args = PolyLayerArgs{};

    ModelConfig nn_cfg = VanillaPolyNeuralNetImpl::makeNeuralNetConfig(base, fargs.neuralnet_args);
    ModelConfig fl_cfg = VanillaPolyNeuralNetImpl::makePolyLayerConfig(base, fargs.polylayer_args);

    REQUIRE(nn_cfg.periodic_feat_embedd == false);
    REQUIRE(nn_cfg.fourier_feat_embedd == false);
    REQUIRE(nn_cfg.input_norm_type == "standardize");  // NN branch keeps input normalization
    REQUIRE(nn_cfg.domain_bounds.size() == 2);

    REQUIRE(fl_cfg.domain_bounds.size() == 2);
    REQUIRE(fl_cfg.layers.empty());
    REQUIRE(fl_cfg.model_type == "polylayer");
}

// Fourier features must work in float64 and the random kernel must be saved with
// the model, so a reloaded network reproduces the original outputs.
// Test: NeuralNet Fourier embedding supports float64 and survives save and load
TEST_CASE("NeuralNet Fourier embedding supports float64 and survives save and load", "[NeuralNet]") {
    auto make_net = [](std::uint64_t seed) {
        torch::manual_seed(seed);
        // The network input is the 4-dim embedding of 2-dim raw coordinates.
        auto cfg = make_model_config(/*input_dim=*/4, /*output_dim=*/1, /*width=*/6, /*depth=*/2);
        cfg.fourier_feat_embedd = true;
        cfg.embedding.input_dim = 2;
        cfg.embedding.embed_dim = 4;
        cfg.embedding.fourier_feat_scale = 1.0f;
        cfg.embedding.periods = {2.0f, 2.0f};
        cfg.embedding.axes = {true, true};
        return VanillaNeuralNet(cfg, "poisson", torch::kCPU, torch::kDouble);
    };

    auto net = make_net(/*seed=*/1);
    auto buffers = net->named_buffers();
    REQUIRE(buffers.contains("embedding.fourier_embedding.kernel"));
    REQUIRE(buffers["embedding.fourier_embedding.kernel"].dtype() == torch::kDouble);

    auto X = torch::randn({5, 2}, torch::TensorOptions().dtype(torch::kDouble));
    torch::Tensor out;
    REQUIRE_NOTHROW(out = net->forward(X));
    REQUIRE(out.dtype() == torch::kDouble);

    const auto path = std::filesystem::temp_directory_path() / "pann_neuralnet_fourier_kernel.pt";
    torch::save(net, path.string());
    auto reloaded = make_net(/*seed=*/2);  // different seed => different initial kernel
    torch::load(reloaded, path.string());
    std::filesystem::remove(path);
    REQUIRE(torch::allclose(reloaded->forward(X), out));
}

// Final-layer L1/L2 penalties: no crash without a final bias, support for
// output_dim > 1, and unchanged values for the single-output case.
// Test: NeuralNet regularization handles missing bias and multiple outputs
TEST_CASE("NeuralNet regularization handles missing bias and multiple outputs", "[NeuralNet]") {
    auto make_cfg = [](int output_dim, bool final_bias) {
        auto cfg = make_model_config(/*input_dim=*/2, output_dim, /*width=*/4, /*depth=*/1);
        auto& nn = std::get<NeuralNetArgs>(cfg.arch);
        nn.nn_final_bias = final_bias;
        nn.nn_init = "torch_default";  // non-zero initial bias, so bias terms are exercised
        nn.nn_l1_reg_coeff = 0.5f;
        nn.nn_l2_reg_coeff = 0.25f;
        return cfg;
    };
    DataInputs inputs;

    SECTION("single output with bias keeps the original broadcast value") {
        auto net = VanillaNeuralNet(make_cfg(1, true), "poisson", torch::kCPU, torch::kDouble);
        const auto W = net->getBasisCoeffs();
        const auto b = net->getBasisBias();
        const double expected = 0.5 * torch::mean(W.abs() + b.abs()).item<double>() +
                                0.25 * torch::mean(W.pow(2) + b.pow(2)).item<double>();
        REQUIRE(net->getRegularizationLoss(inputs).item<double>() == Catch::Approx(expected).margin(kTol));
    }

    SECTION("no final bias penalizes the weights only") {
        auto net = VanillaNeuralNet(make_cfg(1, false), "poisson", torch::kCPU, torch::kDouble);
        REQUIRE_FALSE(net->getBasisBias().defined());
        const auto W = net->getBasisCoeffs();
        const double expected = 0.5 * W.abs().mean().item<double>() + 0.25 * W.pow(2).mean().item<double>();
        REQUIRE(net->getRegularizationLoss(inputs).item<double>() == Catch::Approx(expected).margin(kTol));
    }

    SECTION("multiple outputs average weights and biases separately") {
        auto net = VanillaNeuralNet(make_cfg(2, true), "poisson", torch::kCPU, torch::kDouble);
        const auto W = net->getBasisCoeffs();  // [2, 4]
        const auto b = net->getBasisBias();    // [2]
        const double expected = 0.5 * (W.abs().mean() + b.abs().mean()).item<double>() +
                                0.25 * (W.pow(2).mean() + b.pow(2).mean()).item<double>();
        REQUIRE(net->getRegularizationLoss(inputs).item<double>() == Catch::Approx(expected).margin(kTol));
    }
}

// The activation is resolved once at construction. Every activation, with and without
// the modified-MLP gating, must equal a hand-written forward pass through the same weights.
// Test: NeuralNet activations and modified MLP match a reference forward pass
TEST_CASE("NeuralNet activations and modified MLP match a reference forward pass", "[NeuralNet]") {
    auto reference_act = [](const std::string& name, const torch::Tensor& x) -> torch::Tensor {
        if (name == "tanh") return torch::tanh(x);
        if (name == "relu") return torch::relu(x);
        if (name == "repu") return torch::pow(torch::relu(x), 3.0);
        if (name == "softplus") return torch::softplus(x);
        if (name == "gelu") return torch::nn::functional::gelu(x);
        if (name == "elu") return torch::nn::ELU()->forward(x);    // the modules used before C11
        if (name == "selu") return torch::nn::SELU()->forward(x);
        if (name == "swish") return x * torch::sigmoid(x);
        return torch::sigmoid(x);  // sigmoid
    };
    const auto X = torch::randn({6, 2}, torch::TensorOptions().dtype(torch::kDouble));

    for (const bool modified : {false, true}) {
        for (const std::string act : {"tanh", "relu", "repu", "softplus", "gelu", "elu", "selu", "swish", "sigmoid"}) {
            INFO(act << " modified_mlp=" << modified);
            auto cfg = make_model_config(/*input_dim=*/2, /*output_dim=*/1, /*width=*/5, /*depth=*/2);
            auto& nn = std::get<NeuralNetArgs>(cfg.arch);
            nn.net_act = act;
            nn.repu_p = 3.0f;
            nn.modified_mlp = modified;
            torch::manual_seed(3);
            auto net = VanillaNeuralNet(cfg, "poisson", torch::kCPU, torch::kDouble);
            auto params = net->named_parameters();
            auto linear = [&](const std::string& name, const torch::Tensor& x) {
                return torch::nn::functional::linear(x, params["linear_" + name + ".weight"],
                                                     params["linear_" + name + ".bias"]);
            };

            torch::Tensor expected = X;
            torch::Tensor act_u, act_v;
            if (modified) {
                act_u = reference_act(act, linear("U", X));
                act_v = reference_act(act, linear("V", X));
            }
            for (const std::string layer : {"0", "1"}) {
                expected = reference_act(act, linear(layer, expected));
                if (modified) expected = expected * act_u + (1.0 - expected) * act_v;
            }
            REQUIRE(torch::allclose(net->forwardBasis(X), expected));
        }
    }

    auto bad = make_model_config(2, 1, 5, 2);
    std::get<NeuralNetArgs>(bad.arch).net_act = "not_an_activation";
    REQUIRE_THROWS_AS(VanillaNeuralNet(bad, "poisson", torch::kCPU, torch::kDouble), std::invalid_argument);
}

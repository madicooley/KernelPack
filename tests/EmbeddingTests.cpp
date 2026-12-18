#include <catch2/catch_test_macros.hpp>

#include <torch/torch.h>

#include "models/Embedding.h"
#include "config/Args.h"

namespace {
constexpr double kTol = 1e-8;
}

// Verifies periodic embedding output dimension and gradient flow.
// Test: PeriodEmbedding outputs expected dim and is differentiable
TEST_CASE("PeriodEmbedding outputs expected dim and is differentiable", "[Embedding]") {
    EmbeddingArgs args;
    args.input_dim = 2;
    args.periods = {1.0f, 2.0f};
    args.axes = {false, true};

    auto emb = PeriodEmbedding(args.periods, args.axes);
    auto X = torch::tensor({{0.1f, 0.2f}, {0.3f, 0.4f}}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto Y = emb->forward(X);

    REQUIRE(Y.sizes()[0] == 2);
    REQUIRE(Y.sizes()[1] == 3); // axis0 passthrough + axis1 (sin,cos)

    Y.sum().backward();
    REQUIRE(X.grad().defined());
    REQUIRE(torch::isfinite(X.grad()).all().item<bool>());
}

// Verifies Fourier embedding output dimension and differentiability.
// Test: FourierEmbedding outputs expected dim and is differentiable
TEST_CASE("FourierEmbedding outputs expected dim and is differentiable", "[Embedding]") {
    EmbeddingArgs args;
    args.input_dim = 2;
    args.embed_dim = 6;
    args.fourier_feat_scale = 1.0f;
    args.periods = {1.0f, 1.0f};
    args.axes = {true, true};

    auto emb = FourierEmbedding(args.input_dim, args.embed_dim, args.fourier_feat_scale, torch::kCPU);
    auto X = torch::tensor({{0.1f, 0.2f}, {0.3f, 0.4f}}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto Y = emb->forward(X);

    REQUIRE(Y.sizes()[0] == 2);
    REQUIRE(Y.sizes()[1] == args.embed_dim);

    Y.sum().backward();
    REQUIRE(X.grad().defined());
    REQUIRE(torch::isfinite(X.grad()).all().item<bool>());
}

// Verifies combined Embedding (periodic then Fourier) output dimension.
// Test: Embedding combines periodic then Fourier
TEST_CASE("Embedding combines periodic then Fourier", "[Embedding]") {
    EmbeddingArgs args;
    args.input_dim = 2;
    args.embed_dim = 8;
    args.fourier_feat_scale = 1.0f;
    args.periods = {1.0f, 2.0f};
    args.axes = {false, true};

    auto emb = Embedding(args, /*periodic=*/true, /*fourier=*/true, torch::kCPU);
    auto X = torch::tensor({{0.1f, 0.2f}, {0.3f, 0.4f}}, torch::TensorOptions().dtype(torch::kFloat32).requires_grad(true));
    auto Y = emb->forward(X);

    REQUIRE(Y.sizes()[0] == 2);
    REQUIRE(Y.sizes()[1] == args.embed_dim);

    Y.sum().backward();
    REQUIRE(X.grad().defined());
    REQUIRE(torch::isfinite(X.grad()).all().item<bool>());
}

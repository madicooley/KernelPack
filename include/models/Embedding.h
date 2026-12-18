#pragma once

#include <torch/torch.h>
#include <vector>
#include <iostream>
#include "config/Args.h"
#include "utils/NumericalConstants.h"

// A class that represents the Ranodm Fourier Feature Mapping
class FourierEmbeddingImpl : public torch::nn::Module {
public:
    torch::Tensor kernel;

    float embed_scale;
    int embed_dim;
    int input_dim;

    FourierEmbeddingImpl() {}

    FourierEmbeddingImpl(int input_dim,
                         int embed_dim,
                         float embed_scale,
                         torch::Device device)
    : input_dim(input_dim),
      embed_scale(embed_scale),
      embed_dim(embed_dim) {
        std::cout<<"Constructed FourierEmbedding. embed_dim: "<<embed_dim<<" | embed_scale: "<<embed_scale<<" | input_dim: "<<input_dim<<"\n";

        // Fixed (non-trainable) random kernel, [d x M] with M = embed_dim / 2.
        // Registered as a buffer so it is saved with the model and follows
        // .to(device, dtype). 
        kernel = register_buffer(
            "kernel", torch::randn({input_dim, embed_dim / 2}).to(device) * embed_scale);
        std::cout<<"kernel: "<<kernel.sizes()<<"\n";
    }

    virtual ~FourierEmbeddingImpl() {}

    torch::Tensor forward(const torch::Tensor& X) {
        TORCH_CHECK(X.sizes().size() == 2, "FourierEmbedding expects X shape [N, dim].");
        TORCH_CHECK(X.size(1) == kernel.size(0), "FourierEmbedding input dim mismatch.");
        // Perform the matrix multiplication (dot product)
        torch::Tensor dot_product = torch::matmul(X, kernel);

        // Compute the cosine and sine of the dot product
        torch::Tensor cos_part = torch::cos(dot_product);
        torch::Tensor sin_part = torch::sin(dot_product);

        // Concatenate along the last axis (dim=-1)
        torch::Tensor y = torch::cat({cos_part, sin_part}, -1);

        return y;
    }

};

// This macro creates a module holder type called FourierEmbedding that behaves similarly
// to the built-in modules (like torch::nn::Linear).
TORCH_MODULE(FourierEmbedding);


class PeriodEmbeddingImpl : public torch::nn::Module {
public:
    // each value in the following vectors apply to the corresponding dimension in the data
    std::vector<float> periods_; // Period values
    std::vector<bool> axes_;     // Axes where period embeddings are applied

    PeriodEmbeddingImpl() {}

    PeriodEmbeddingImpl(const std::vector<float>& periods,
                        const std::vector<bool>& axes) {
        std::cout<<"Constructed PeriodEmbedding.\n";
        periods_ = periods;
        axes_    = axes;
    }

    virtual ~PeriodEmbeddingImpl() {}

    torch::Tensor forward(const torch::Tensor& X) {
        TORCH_CHECK(X.sizes().size() == 2, "PeriodEmbedding expects X shape [N, dim].");
        TORCH_CHECK(static_cast<int>(axes_.size()) == X.size(1),
                    "PeriodEmbedding axes size must match X dim.");
        TORCH_CHECK(static_cast<int>(periods_.size()) == X.size(1),
                    "PeriodEmbedding periods size must match X dim.");
        std::vector<torch::Tensor> encoded_features = {};  // Start with time column

        for (int i = 0; i < axes_.size(); ++i) {
            bool embedd_curr_axis = axes_[i];
            float domain_length   = periods_[i];

            torch::Tensor x = X.index({torch::indexing::Slice(), i}).unsqueeze(1);

            if (embedd_curr_axis) {
                TORCH_CHECK(domain_length > 0.0f, "PeriodEmbedding requires positive period for embedded axes.");
                torch::Tensor cos = torch::cos(2 * kPi * x / domain_length);
                torch::Tensor sin = torch::sin(2 * kPi * x / domain_length);

                encoded_features.push_back(sin);
                encoded_features.push_back(cos);

            } else {
                encoded_features.push_back(x);
            }
        }

        torch::Tensor out = torch::cat(encoded_features, -1);

        return out;
    }
};

// This macro creates a module holder type called PeriodEmbedding that behaves similarly
// to the built-in modules (like torch::nn::Linear).
TORCH_MODULE(PeriodEmbedding);


// Embedding class that applies Periodic and Fourier Embeddings
class EmbeddingImpl : public torch::nn::Module {
public:
    EmbeddingImpl(const EmbeddingArgs& args,
                  bool periodic_feat_embedd,
                  bool fourier_feat_embedd,
                  torch::Device device)
    : periodic_feat_embedd(periodic_feat_embedd),
      fourier_feat_embedd(fourier_feat_embedd),
      embed_dim(0) {
        int raw_input_dim = args.input_dim;

        std::cout<< "Embedding. Args: \n"
                 << "input_dim: " << raw_input_dim << "\n"
                 << "embed_dim: " << args.embed_dim << "\n"
                 << "periodic_feat_embedd: " << (periodic_feat_embedd ? "enabled" : "disabled") << "\n"
                 << "fourier_feat_embedd: " << (fourier_feat_embedd ? "enabled" : "disabled") << "\n"
                 << "fourier_feat_scale: "  << args.fourier_feat_scale << "\n";

        std::cout<<"periods: ";
        for (const auto& p : args.periods) {
            std::cout<<p<<", ";
        }
        std::cout<<"\naxes: ";
        for (const auto& p : args.axes) {
            std::cout<<p<<", ";
        }
        std::cout<<"\n";

        int periodic_output_dim = raw_input_dim;
        if (periodic_feat_embedd) {
            TORCH_CHECK(static_cast<int>(args.axes.size()) == raw_input_dim,
                        "Embedding axes size must match input_dim.");
            TORCH_CHECK(static_cast<int>(args.periods.size()) == raw_input_dim,
                        "Embedding periods size must match input_dim.");
            periodic_output_dim = 0;
            for (int i = 0; i < raw_input_dim; ++i) {
                periodic_output_dim += args.axes[i] ? 2 : 1;
            }
        }

        // Conditionally initialize PeriodEmbedding if periodicity is provided
        if (periodic_feat_embedd) {
            period_embs = register_module("period_embedding",
                                          PeriodEmbedding(args.periods, args.axes));
            embed_dim = periodic_output_dim;
        }

        // Conditionally initialize FourierEmbedding if fourier_emb is provided
        if (fourier_feat_embedd) {
            TORCH_CHECK(args.embed_dim > 0 && args.embed_dim % 2 == 0,
                        "FourierEmbedding embed_dim must be positive and even.");
            int fourier_input_dim = periodic_feat_embedd ? periodic_output_dim : raw_input_dim;
            // Registered so the kernel buffer is saved and converted with the parent network.
            fourier_embs = register_module(
                "fourier_embedding",
                FourierEmbedding(fourier_input_dim, args.embed_dim, args.fourier_feat_scale, device));
            embed_dim = args.embed_dim;
        }
        if (!periodic_feat_embedd && !fourier_feat_embedd) {
            embed_dim = raw_input_dim;
        }
        std::cout<<"final embed_dim: "<<embed_dim<<"\n";
    }

    virtual ~EmbeddingImpl() {}

    // Forward pass
    torch::Tensor forward(torch::Tensor x) {
        // Apply PeriodEmbedding if it is initialized
        if (periodic_feat_embedd) {
            x = period_embs->as<PeriodEmbedding>()->forward(x);
        }

        // Apply FourierEmbedding if it is initialized
        if (fourier_feat_embedd) {
            x = fourier_embs->as<FourierEmbedding>()->forward(x);
        }

        return x;
    }

    int getEmbeddDim() {
        return embed_dim;
    }

private:
    // Optional submodules
    PeriodEmbedding period_embs   = nullptr;
    FourierEmbedding fourier_embs = nullptr;

    bool periodic_feat_embedd, fourier_feat_embedd;
    int embed_dim;
};

// This macro creates a module holder type called Embedding that behaves similarly
// to the built-in modules (like torch::nn::Linear).
TORCH_MODULE(Embedding);

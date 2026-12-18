#ifndef FINAL_LINEAR_LAYER_H
#define FINAL_LINEAR_LAYER_H

#include <torch/torch.h>
#include <cmath>
#include <iostream>


// Custom Linear Layer that truncates weights based on a threshold
class FinalLinearLayerImpl : public torch::nn::Module {
public:
    // Constructor
    FinalLinearLayerImpl(int64_t in_features,
                         int64_t out_features,
                         double threshold,
                         bool include_bias,
                         std::string init_typ,
                         torch::Device device)
        : in_features(in_features), out_features(out_features), threshold(threshold), includeBias_(include_bias), initTyp_(init_typ), device_(device) {

        // Initialize weights and bias on the provided device
        weight = register_parameter(
            "weight",
            torch::empty({out_features, in_features},
                         torch::TensorOptions().device(device_)));

        if (includeBias_) {
            bias = register_parameter(
                "bias",
                torch::empty(out_features, torch::TensorOptions().device(device_)));
        }

        if (initTyp_=="xavier") {
            torch::nn::init::xavier_normal_(weight); // Xavier initialization for weights
            if (includeBias_) {
                torch::nn::init::zeros_(bias);
            }
        } else if (initTyp_=="torch_default" || initTyp_=="none") {
            // Match torch::nn::Linear defaults. "none" means no custom override.
            torch::nn::init::kaiming_uniform_(weight, std::sqrt(5.0));
            if (includeBias_) {
                const double fan_in = static_cast<double>(in_features);
                const double bound = 1.0 / std::sqrt(fan_in);
                torch::nn::init::uniform_(bias, -bound, bound);
            }
        } else if (initTyp_=="he") {
            torch::nn::init::kaiming_normal_(weight, /*a=*/0.0, torch::kFanIn, torch::kReLU);
            if (includeBias_) {
                torch::nn::init::zeros_(bias);
            }
        } else if (initTyp_=="constant") {
            torch::nn::init::constant_(weight, 0.1); 
            if (includeBias_) {
                torch::nn::init::zeros_(bias);
            }
        } else {
            TORCH_CHECK(false, "Unsupported FinalLinearLayer init_typ: ", initTyp_);
        }
        
        // Initialize mask (all weights active at the start) and register as buffers
        weight_mask = register_buffer(
            "weight_mask",
            torch::ones_like(weight, torch::dtype(torch::kInt).device(device_)));

        if (includeBias_) {
            bias_mask   = register_buffer(
                "bias_mask",
                torch::ones_like(bias, torch::dtype(torch::kInt).device(device_)));
        }
    }

    void setVerbose(bool verbose) { verbose_ = verbose; }

    void truncateCoeffs() {
        const int prev_active_weights = weight_mask.sum().item<int>();
        const int prev_active_bias = includeBias_ ? bias_mask.sum().item<int>() : 0;
        // Zero the masks where coefficients fall below the threshold. The masks are
        // updated in place so the registered buffers (saved by torch::save, moved by
        // .to()) stay the same tensors as these members.
        torch::NoGradGuard no_grad;
        weight_mask.masked_fill_(weight.abs() < threshold, 0);
        weight.data().copy_(maskedWeight());

        if (includeBias_) {
            bias_mask.masked_fill_(bias.abs() < threshold, 0);
            bias.data().copy_(maskedBias());
        }
        last_active_weights_ = weight_mask.sum().item<int>();
        last_active_bias_ = includeBias_ ? bias_mask.sum().item<int>() : 0;
        last_truncated_weights_ = std::max(prev_active_weights - last_active_weights_, 0);
        last_truncated_bias_ = std::max(prev_active_bias - last_active_bias_, 0);
        has_truncated_ = true;
        zero_truncated_gradients();
    }

    void zero_truncated_gradients() {
        // Zero gradients of truncated weights
        if (weight.grad().defined()) {
            weight.grad().copy_(maskTensor(weight.grad(), weight_mask));
        }

        if (includeBias_) {
            if (bias.grad().defined()) {
                bias.grad().copy_(maskTensor(bias.grad(), bias_mask));
            }
        }
    }

    torch::Tensor forward(const torch::Tensor& input) {
        // Perform linear transformation: y = xW^T + b
        if (includeBias_) {
            torch::Tensor output = torch::matmul(input, maskedWeight().t()) + maskedBias();
            return output;
        } else {
            torch::Tensor output = torch::matmul(input, maskedWeight().t());
            return output;
        }
    }

    int getNRemainingBases() {
        return getActiveWeightCount() + getActiveBiasCount();
    }
    int getLastTruncatedWeightCount() const { return last_truncated_weights_; }
    int getLastTruncatedBiasCount() const { return last_truncated_bias_; }
    // Active counts are cached: counting reads the mask back to the host, which forces a
    // device sync, and these are queried on every PolyNet forward pass. The masks only change
    // in place (truncation's masked_fill_, torch::load's copy_), which bumps the tensor version,
    // or by swapping storage (e.g. .to(device)), so a (storage, version) key keeps the cache exact.
    int getActiveWeightCount() const { return cachedCount(weight_mask, weight_count_); }
    int getActiveBiasCount() const { return includeBias_ ? cachedCount(bias_mask, bias_count_) : 0; }
    bool hasTruncated() const { return has_truncated_; }

    torch::Tensor& getBasisSelection() { return weight_mask; }
    torch::Tensor& getBiasSelection()  { return bias_mask; }
    torch::Tensor getBasisCoeffs()     { return maskedWeight(); }
    torch::Tensor getBasisBias()       { return includeBias_ ? maskedBias() : torch::Tensor(); }
    torch::Tensor getGrads()           { return maskTensor(weight.grad(), weight_mask); }
    torch::Tensor getBiasGrad()        {
        if (!includeBias_ || !bias.grad().defined()) {
            return torch::Tensor();
        }
        return maskTensor(bias.grad(), bias_mask);
    }
    torch::Tensor& weightRef()         { return weight; }
    torch::Tensor& biasRef()           { return bias; }
    void setWeightGrad(const torch::Tensor& grad) {
        torch::Tensor masked_grad = grad;
        if (weight_mask.defined()) {
            masked_grad = maskTensor(grad, weight_mask);
        }
        weight.mutable_grad() = masked_grad.clone();
    }
    void setBiasGrad(const torch::Tensor& grad) {
        if (includeBias_) {
            torch::Tensor masked_grad = grad;
            if (bias_mask.defined()) {
                masked_grad = maskTensor(grad, bias_mask);
            }
            bias.mutable_grad() = masked_grad.clone();
        }
    }
    void clearBiasGrad() {
        if (includeBias_) {
            bias.mutable_grad() = torch::Tensor();
        }
    }

private:
    torch::Tensor weight;        // Weight parameter
    torch::Tensor bias;          // Bias parameter
    torch::Tensor weight_mask;   // Binary mask to track active weights
    torch::Tensor bias_mask;     // Binary mask to track active bias
    int64_t in_features;         // Input size
    int64_t out_features;        // Output size
    double threshold;            // Truncation threshold
    torch::Device device_;

    bool includeBias_;
    std::string initTyp_;
    bool verbose_ = false;
    int last_truncated_weights_ = 0;
    int last_truncated_bias_ = 0;
    int last_active_weights_ = 0;
    int last_active_bias_ = 0;
    bool has_truncated_ = false;

    struct CachedMaskCount {
        const void* storage = nullptr;
        int64_t version = -1;
        int count = 0;
    };
    mutable CachedMaskCount weight_count_;
    mutable CachedMaskCount bias_count_;

    static int cachedCount(const torch::Tensor& mask, CachedMaskCount& cache) {
        const void* storage = mask.data_ptr();
        const int64_t version = static_cast<int64_t>(mask._version());
        if (storage != cache.storage || version != cache.version) {
            cache.count = mask.sum().item<int>();
            cache.storage = storage;
            cache.version = version;
        }
        return cache.count;
    }

    torch::Tensor maskTensor(const torch::Tensor& tensor, const torch::Tensor& mask) const {
        if (!tensor.defined()) {
            return torch::Tensor();
        }
        return torch::where(mask.to(torch::kBool),
                            tensor,
                            torch::zeros_like(tensor));
    }

    torch::Tensor maskedWeight() const {
        return maskTensor(weight, weight_mask);
    }

    torch::Tensor maskedBias() const {
        if (!includeBias_) {
            return torch::Tensor();
        }
        return maskTensor(bias, bias_mask);
    }
};

// This macro creates a module holder type called FactorizedLinear that behaves similarly
// to the built-in modules (like torch::nn::Linear).
TORCH_MODULE(FinalLinearLayer);

#endif // FINAL_LINEAR_LAYER_H

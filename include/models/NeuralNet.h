#ifndef VANILLANEURALNET_H
#define VANILLANEURALNET_H

#include <torch/torch.h>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>
#include "CustomNet.h"
#include "config/Args.h"

class VanillaNeuralNetImpl : public CustomNetwork {
public:
    /**
     * @brief Constructs a VanillaNeuralNet.
     *
     * @param args         Network arguments.
     * @param layers       Vector containing the size of each layer.
     * @param device       The target torch::Device.
     * @param dtype        The target torch::Dtype.
     */
    VanillaNeuralNetImpl(const ModelConfig& args,
                         std::string pde_problem,
                         torch::Device device,
                         torch::Dtype dtype)
        : device_(device), dtype_(dtype), layers_(args.layers), pdeProblem_(pde_problem) {
        modelType_ = "neuralnet";
        // Initialize model parameters from the args
        initModelArgs(args);

        // Initialize various network modules in separate functions.
        initializeEmbedding(args.embedding);
        initializeLayers();
        initializeFinalLayer();
        activation_ = parseActivation(netAct_);

        if (verbose_) {
            printModelInfo();
        }
    }

    virtual ~VanillaNeuralNetImpl() {}

    // -------------------------------------------------------------------------
    // Forward pass routines
    // -------------------------------------------------------------------------

    /**
     * @brief Computes the network basis features.
     *
     * @param X         Input tensor.
     * @param startInd  Starting index in the module list (for modified MLP).
     * @return torch::Tensor  Output after applying layers and activations.
     */
    torch::Tensor forwardBasis(const torch::Tensor& X, int startInd = 0) {
        torch::Tensor res = X;
        torch::Tensor act_u;  // modified MLP gates, activated once per forward pass
        torch::Tensor act_v;

        if (inputNormalization_) {
            res = normalizeTensor(res);
        }

        if (fourierFeatEmbed_ || periodicFeatEmbed_) {
            res = embedding_->forward(res);
        }

        if (modifiedMLP_) {
            TORCH_CHECK(networkBasis_->size() >= 2, "Modified MLP requires U and V layers.");
            act_u = activate(networkBasis_[0]->as<torch::nn::Linear>()->forward(res));
            act_v = activate(networkBasis_[1]->as<torch::nn::Linear>()->forward(res));
            startInd = 2;
        }

        for (size_t i = startInd; i < networkBasis_->size(); ++i) {
            res = activate(networkBasis_[i]->as<torch::nn::Linear>()->forward(res));
            if (modifiedMLP_) {
                res = res * act_u + (1.0 - res) * act_v;
            }
        }
        return res;
    }

    /**
     * @brief Applies the final linear transformation.
     *
     * @param basis  The output from the basis network.
     * @return torch::Tensor  Final network output.
     */
    torch::Tensor forwardLastLayer(const torch::Tensor& basis) {
        torch::Tensor out = finalLayer_->forward(basis);
        return out;
    }

    /**
     * @brief Complete forward pass.
     *
     * @param X  Input tensor.
     * @return torch::Tensor  Network output.
     */
    torch::Tensor forward(const torch::Tensor& X) {
        auto basis = forwardBasis(X);
        auto out = forwardLastLayer(basis);

        return out;
    }

    /**
     * @brief Overloaded forward function accepting structured inputs.
     */
    torch::Tensor forward(const DataInputs& inputs) override {
        TORCH_CHECK(inputs.X != nullptr, "DataInputs requires X.");
        torch::Tensor X = *inputs.X;
        return forward(X);
    }

    // -------------------------------------------------------------------------
    // Regularization and other utility methods
    // -------------------------------------------------------------------------

    torch::Tensor getRegularizationLoss(const DataInputs& inputs) override {
        torch::Tensor totalLoss = torch::zeros({}, torch::TensorOptions().dtype(dtype_).device(device_));
        if (l1RegCoeff_ > 0) { totalLoss += getL1RegLoss(); }
        if (l2RegCoeff_ > 0) { totalLoss += getL2RegLoss(); }
        return totalLoss;
    }

    // Final-layer penalties are mean(|W|) + mean(|b|) (L1) and mean(W^2) + mean(b^2)
    // (L2). For output_dim=1 this equals the earlier broadcast form mean(|W| + |b|);
    // writing the terms separately also supports output_dim > 1 and layers without a
    // final bias.
    torch::Tensor getL1RegLoss() {
        auto l1Loss = torch::mean(torch::abs(getBasisCoeffs()));
        auto biasVal = getBasisBias();
        if (biasVal.defined()) {
            l1Loss = l1Loss + torch::mean(torch::abs(biasVal));
        }
        return l1RegCoeff_ * l1Loss;
    }

    torch::Tensor getL2RegLoss() {
        auto l2Loss = torch::mean(getBasisCoeffs().pow(2));
        auto biasVal = getBasisBias();
        if (biasVal.defined()) {
            l2Loss = l2Loss + torch::mean(biasVal.pow(2));
        }
        return l2RegCoeff_ * l2Loss;
    }
    float getL1RegCoeff() const override { return l1RegCoeff_; }
    void setL1RegCoeff(float coeff) override { l1RegCoeff_ = coeff; }

    void truncateCoeffs() { finalLayer_->truncateCoeffs(); }
    torch::Tensor getBasisCoeffs()     { return finalLayer_->getBasisCoeffs(); }
    torch::Tensor getBasisBias()       { return finalLayer_->getBasisBias(); }
    torch::Tensor& getBasisSelection() { return finalLayer_->getBasisSelection(); }
    torch::Tensor& getBiasSelection()  { return finalLayer_->getBiasSelection(); }
    torch::Tensor getNNGrad()          { return finalLayer_->getGrads(); }
    torch::Tensor getNNBiasGrad()      { return finalLayer_->getBiasGrad(); }
    int getNRemainingBases()           { return finalLayer_->getNRemainingBases(); }
    int getActiveWeightCount() const   { return finalLayer_->getActiveWeightCount(); }
    int getActiveBiasCount() const     { return finalLayer_->getActiveBiasCount(); }
    torch::Tensor& getRawWeightParameter() { return finalLayer_->weightRef(); }
    torch::Tensor& getRawBiasParameter() { return finalLayer_->biasRef(); }
    bool hasFinalBias() const { return nnFinalBias_; }
    std::string getFinalLayerInitStats() { return summarizeInitializedCoeffs(); }

    void printTrainingInfo() {
        if (!verbose_) {
            return;
        }
        std::cout << "NeuralNet Final Layer\n";
        if (finalLayer_->hasTruncated()) {
            std::cout << "  last truncation: weights="
                      << finalLayer_->getLastTruncatedWeightCount() << "/"
                      << finalLayer_->getActiveWeightCount() + finalLayer_->getLastTruncatedWeightCount();
            if (getBasisBias().defined()) {
                std::cout << " | bias="
                          << finalLayer_->getLastTruncatedBiasCount() << "/"
                          << finalLayer_->getActiveBiasCount() + finalLayer_->getLastTruncatedBiasCount();
            }
            std::cout << "\n";
        }
        printTensorBlock("weights", getBasisCoeffs());
        printTensorBlock("bias", getBasisBias(), 4);
    }


private:
    // ======================================================================
    // Initialization helper functions
    // ======================================================================

    /**
     * @brief Initializes model parameters from the Args structure.
     */
    void initModelArgs(const ModelConfig& args) {
        if (const NeuralNetArgs* net = std::get_if<NeuralNetArgs>(&args.arch)) {
            l1RegCoeff_  = net->nn_l1_reg_coeff;
            l2RegCoeff_  = net->nn_l2_reg_coeff;
            truncThresh_ = net->nn_trunc_thresh;
            nn_truncate_ = net->nn_truncate;
            nnFinalBias_ = net->nn_final_bias;
            nnInit_      = net->nn_init;
            repuP_       = static_cast<double>(net->repu_p);

            width_       = net->width;
            netAct_      = net->net_act;
            modifiedMLP_ = net->modified_mlp;
        } else {
            throw std::runtime_error("ModelConfig.arch is not NeuralNetArgs");
        }

        inputDim_              = args.input_dim;
        outputDim_             = args.output_dim;
        inputNormalization_    = (args.input_norm_type != "none");
        setInputNormType(args.input_norm_type);

        truncate_ = nn_truncate_;
        verbose_ = args.verbose;
        periodicFeatEmbed_ = args.periodic_feat_embedd;
        fourierFeatEmbed_  = args.fourier_feat_embedd;
    }

    /**
     * @brief Prints network configuration information.
     */
    void printModelInfo() {
        std::cout << "\n---------------------------- Neural Net Information: \n"
                    << "PDE: " << pdeProblem_ << "\n"
                  << "Input Dimension: " << inputDim_ << "\n"
                  << "Output Dimension: " << outputDim_ << "\n"
                  << "Network Activation: " << netAct_ << "\n"
                  << "RePU p: " << repuP_ << "\n"
                  << "Layer Width: " << width_ << "\n"
                  << "Final Output Bias: " << (nnFinalBias_ ? "enabled" : "disabled") << "\n"
                  << "NN Init Policy: " << nnInit_ << "\n"
                  << "L1 Reg Coeff: " << l1RegCoeff_ << "\n"
                  << "L2 Reg Coeff: " << l2RegCoeff_ << "\n"
                  << "Truncation Threshold: " << truncThresh_ << "\n"
                  << "Fourier Feature Embedding: " << (fourierFeatEmbed_ ? "enabled" : "disabled") << "\n"
                  << "Periodic Feature Embedding: " << (periodicFeatEmbed_ ? "enabled" : "disabled") << "\n"
                  << "Truncate (nn): " << (nn_truncate_ ? "enabled" : "disabled") << "\n"
                  << "Input Normalization: " << (inputNormalization_ ? "enabled" : "disabled") << "\n"
                  << "Input Norm Type: " << (inputNormalization_ ? getInputNormType() : "none") << "\n"
                  << "Modified MLP: " << (modifiedMLP_ ? "enabled" : "disabled") << "\n"
                  << "modelType_: " << modelType_ << "\n"
                  << "Truncate (parent): " << (truncate_ ? "enabled" : "disabled") << "\n"
                  << summarizeInitializedCoeffs() << "\n";

        std::cout << "Layers: ";
        for (const auto& l : layers_) {
            std::cout << l << " ";
        }
        std::cout << "\n----------------------------\n";
    }

    std::string summarizeInitializedCoeffs() {
        std::vector<torch::Tensor> flat_params;
        int64_t nparams = 0;

        auto w = getBasisCoeffs().detach().reshape({-1});
        if (w.numel() > 0) {
            nparams += w.numel();
            flat_params.push_back(w);
        }

        auto b = getBasisBias();
        if (b.defined()) {
            auto bf = b.detach().reshape({-1});
            if (bf.numel() > 0) {
                nparams += bf.numel();
                flat_params.push_back(bf);
            }
        }

        if (flat_params.empty()) {
            return "Init Final-Layer Coeff Stats: n=0";
        }

        auto all = torch::cat(flat_params);
        std::ostringstream os;
        os << std::scientific << std::setprecision(4);
        os << "Init Final-Layer Coeff Stats: n=" << nparams
           << " mean=" << all.mean().item<double>()
           << " std=" << all.std(/*unbiased=*/false).item<double>()
           << " min=" << all.min().item<double>()
           << " max=" << all.max().item<double>()
           << " l2=" << all.norm().item<double>();
        return os.str();
    }

    /**
     * @brief Initializes the embedding module if Fourier or periodic features are enabled.
     */
    void initializeEmbedding(const EmbeddingArgs& args) {
        if (fourierFeatEmbed_ || periodicFeatEmbed_) {
            embedding_ = Embedding(args, periodicFeatEmbed_, fourierFeatEmbed_, device_);
            embedding_->to(device_, dtype_);
            register_module("embedding", embedding_);
        }
    }

    /**
     * @brief Initializes all the hidden layers.
     *
     * If modifiedMLP_ is true, the first two layers are special (U and V).
     */
    void initializeLayers() {
        // Create an empty ModuleList for the network basis.
        networkBasis_ = torch::nn::ModuleList();

        if (modifiedMLP_) {
            int64_t inputFeatures  = layers_[0];
            int64_t outputFeatures = layers_[1];
            addLayer(inputFeatures, outputFeatures, "U");
            addLayer(inputFeatures, outputFeatures, "V");
        }

        // Add the remaining (hidden) layers.
        for (size_t i = 0; i < layers_.size() - 2; ++i) {
            int64_t inputFeatures  = layers_[i];
            int64_t outputFeatures = layers_[i + 1];
            addLayer(inputFeatures, outputFeatures, std::to_string(i));
        }
    }

    /**
     * @brief Helper function to add a single layer.
     *
     * @param inFeatures   Number of input features.
     * @param outFeatures  Number of output features.
     * @param layerName    Name suffix for the layer.
     */
    void addLayer(int64_t inFeatures, int64_t outFeatures, const std::string& layerName) {
        auto layer = torch::nn::Linear(inFeatures, outFeatures);
        if (nnInit_ == "xavier") {
            torch::nn::init::xavier_normal_(layer->weight);
            torch::nn::init::zeros_(layer->bias);
        } else if (nnInit_ == "he") {
            torch::nn::init::kaiming_normal_(layer->weight, /*a=*/0.0, torch::kFanIn, torch::kReLU);
            torch::nn::init::zeros_(layer->bias);
        } else if (nnInit_ == "constant") {
            torch::nn::init::constant_(layer->weight, 0.1);
            torch::nn::init::zeros_(layer->bias);
        } // nnInit_ == "torch_default"/"none" uses torch::nn::Linear defaults.
        layer->to(device_, dtype_);
        networkBasis_->push_back(layer);
        register_module("linear_" + layerName, layer);
    }

    /**
     * @brief Initializes the final linear layer.
     */
    void initializeFinalLayer() {
        finalLayer_ = FinalLinearLayer(width_, outputDim_, truncThresh_, /*include_bias=*/nnFinalBias_, /*init_typ=*/nnInit_, device_);
        finalLayer_->to(device_, dtype_);
        finalLayer_->setVerbose(verbose_);
        register_module("trunc_neuralnet", finalLayer_);
    }

    enum class Activation { Tanh, Relu, Repu, Softplus, Gelu, Elu, Selu, Swish, Sigmoid };

    // Resolved once at construction; the parser restricts --net_act to these names.
    static Activation parseActivation(const std::string& name) {
        if (name == "tanh") return Activation::Tanh;
        if (name == "relu") return Activation::Relu;
        if (name == "repu") return Activation::Repu;
        if (name == "softplus") return Activation::Softplus;
        if (name == "gelu") return Activation::Gelu;
        if (name == "elu") return Activation::Elu;
        if (name == "selu") return Activation::Selu;
        if (name == "swish") return Activation::Swish;
        if (name == "sigmoid") return Activation::Sigmoid;
        throw std::invalid_argument("Unsupported net_act: " + name);
    }

    torch::Tensor activate(const torch::Tensor& x) const {
        switch (activation_) {
            case Activation::Tanh:     return torch::tanh(x);
            case Activation::Relu:     return torch::relu(x);
            case Activation::Repu:     return torch::pow(torch::relu(x), repuP_);
            case Activation::Softplus: return torch::softplus(x);
            case Activation::Gelu:     return torch::nn::functional::gelu(x);
            case Activation::Elu:      return torch::elu(x);   // alpha = 1, as torch::nn::ELU
            case Activation::Selu:     return torch::selu(x);
            case Activation::Swish:    return x * torch::sigmoid(x);
            case Activation::Sigmoid:  return torch::sigmoid(x);
        }
        return x;
    }

    // ======================================================================
    // Member variables
    // ======================================================================

    // Network configuration parameters.
    int inputDim_;
    int outputDim_;
    int width_;
    float l1RegCoeff_;
    float l2RegCoeff_;
    float truncThresh_;
    bool nn_truncate_;
    bool nnFinalBias_ = true;
    bool modifiedMLP_ = false;
    bool periodicFeatEmbed_;
    bool fourierFeatEmbed_;
    bool inputNormalization_;
    bool verbose_ = false;
    std::string netAct_;
    std::string nnInit_ = "xavier";
    double repuP_ = 3.0;
    std::string pdeProblem_;
    std::vector<int> layers_;
    Activation activation_ = Activation::Tanh;

    // Device and data type.
    torch::Device device_;
    torch::Dtype dtype_;

    // Modules
    torch::nn::ModuleList networkBasis_ = torch::nn::ModuleList();
    FinalLinearLayer finalLayer_        = nullptr;
    Embedding embedding_                = nullptr;
};

// This macro creates a module holder type called VanillaNeuralNet that behaves similarly
// to the built-in modules (like torch::nn::Linear).
TORCH_MODULE(VanillaNeuralNet);

#endif // VANILLANEURALNET_H

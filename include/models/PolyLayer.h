#ifndef VANILLAPOLYLAYER_H
#define VANILLAPOLYLAYER_H

#include <torch/torch.h>
#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>
#include "CustomNet.h"
#include "config/Args.h"

class VanillaPolyLayerImpl : public CustomNetwork {
public:
    /**
     * @brief Construct a Legendre Polynomial layer from a ModelConfig.
     *
     * Initializes the final linear layer.
     */
    VanillaPolyLayerImpl(const ModelConfig& args,
                         int nPoly,
                         std::string pde_problem,
                         torch::Device device,
                         torch::Dtype dtype)
    : nPoly_(nPoly), pde_problem_(pde_problem), device_(device), dtype_(dtype) {
        inputDim_  = args.input_dim;
        outputDim_ = args.output_dim;
        modelType_ = args.model_type;
        verbose_   = args.verbose;

        PolyLayerArgs fl_args = getPolyLayerArgs(args);
        l1RegCoeff_   = fl_args.pn_l1_reg_coeff;
        l2RegCoeff_   = fl_args.pn_l2_reg_coeff;
        truncThresh_  = fl_args.pn_trunc_thresh;
        pn_truncate_  = fl_args.pn_truncate;
        truncate_     = pn_truncate_;
        initializeFinalLayer(nPoly_);

        if (verbose_) {
            printModelInfo();
        }
    }

    virtual ~VanillaPolyLayerImpl() {}

    /// Evaluates the polynomial basis P(X) as a differentiable function of X.
    using BasisFn = std::function<torch::Tensor(const torch::Tensor&)>;

    /**
     * @brief Switch to the naive PANN baseline (--naive_pann).
     *
     * The layer then rebuilds P(X) with `basis_fn` in every forward pass and ignores the
     * precomputed basis, so PDE derivatives of the polynomial come from autograd.
     */
    void setNaiveBasis(BasisFn basis_fn) { naive_basis_ = std::move(basis_fn); }
    bool usesNaiveBasis() const { return static_cast<bool>(naive_basis_); }

    /**
     * @brief The value basis for `inputs`: P(X) rebuilt from X in naive mode, else the precomputed one.
     */
    torch::Tensor basisFor(const DataInputs& inputs) const {
        if (usesNaiveBasis()) {
            TORCH_CHECK(inputs.X != nullptr, "The naive polynomial basis requires inputs.X.");
            return naive_basis_(*inputs.X);
        }
        TORCH_CHECK(inputs.P.basis != nullptr, "DataInputs requires precomputed basis (inputs.P.basis).");
        return *inputs.P.basis;
    }

    /**
     * @brief Forward pass using input coordinates.
     *
     * Only for the naive baseline. Otherwise the Legendre basis is precomputed, so use
     * forward(DataInputs) or forwardBasis(P).
     */
    torch::Tensor forward(const torch::Tensor& X) override {
        if (usesNaiveBasis()) return forwardBasis(naive_basis_(X));
        TORCH_CHECK(false, "VanillaPolyLayer requires precomputed basis; use forward(DataInputs) with basis.");
        return X;
    }

    /**
     * @brief Forward pass using a precomputed basis.
     *
     * This is used when basis features are supplied externally.
     */
    torch::Tensor forwardBasis(const torch::Tensor& P) {
        torch::Tensor out = finalLayer_->forward(P);
        return out;
    }

    /**
     * @brief Forward pass using structured inputs.
     *
     * Requires the precomputed basis (inputs.P.basis), or inputs.X in naive mode.
     */
    torch::Tensor forward(const DataInputs& inputs) override {
        return forwardBasis(basisFor(inputs));
    }

    /**
     * @brief Regularization loss (L1 + L2) for the polynomial coefficients.
     */
    torch::Tensor getRegularizationLoss(const DataInputs& inputs) override {
        torch::Tensor totalLoss = torch::zeros({}, torch::TensorOptions().dtype(dtype_)).to(device_);
        if (l1RegCoeff_ > 0) { totalLoss += getL1RegLoss(); }
        if (l2RegCoeff_ > 0) { totalLoss += getL2RegLoss(); }
        return totalLoss;
    }

    // L1/L2 penalties on the active coefficients. The polynomial layer is always built
    // without a bias (see initializeFinalLayer), so there is no bias term.
    torch::Tensor getL1RegLoss() {
        return l1RegCoeff_ * torch::mean(torch::abs(getBasisCoeffs()));
    }

    torch::Tensor getL2RegLoss() {
        return l2RegCoeff_ * torch::mean(getBasisCoeffs().pow(2));
    }

    /**
     * @brief Apply coefficient truncation mask.
     */
    void truncateCoeffs() override     { finalLayer_->truncateCoeffs(); }
    /**
     * @brief Number of remaining (untruncated) bases.
     */
    int getNRemainingBases()           { return finalLayer_->getNRemainingBases(); }
    /**
     * @brief Mask for basis coefficients (weights).
     */
    torch::Tensor& getBasisSelection() { return finalLayer_->getBasisSelection(); }
    /**
     * @brief Mask for bias coefficients.
     */
    torch::Tensor& getBiasSelection()  { return finalLayer_->getBiasSelection(); }
    /**
     * @brief Active basis coefficients (weights).
     */
    torch::Tensor getBasisCoeffs()     { return finalLayer_->getBasisCoeffs(); }
    /**
     * @brief Active bias coefficients.
     */
    torch::Tensor getBasisBias()       { return finalLayer_->getBasisBias(); }
    torch::Tensor& getRawWeightParameter() { return finalLayer_->weightRef(); }
    torch::Tensor& getRawBiasParameter() { return finalLayer_->biasRef(); }
    void setRawWeightGrad(const torch::Tensor& grad) { finalLayer_->setWeightGrad(grad); }
    void setRawBiasGrad(const torch::Tensor& grad) { finalLayer_->setBiasGrad(grad); }
    void clearRawBiasGrad() { finalLayer_->clearBiasGrad(); }
    std::string getFinalLayerInitStats() { return summarizeInitializedCoeffs(); }
    float getL1RegCoeff() const override { return l1RegCoeff_; }
    float getL2RegCoeff() const { return l2RegCoeff_; }
    void setL1RegCoeff(float coeff) override { l1RegCoeff_ = coeff; }
    /**
     * @brief Weight gradients from the final layer.
     */
    torch::Tensor getPolyNetGrad()     { return finalLayer_->getGrads(); }
    /**
     * @brief Bias gradients from the final layer.
     */
    torch::Tensor getPolyNetBiasGrad() { return finalLayer_->getBiasGrad(); }


    /**
     * @brief Print current coefficients to stdout.
     */
    void printTrainingInfo() override {
        if (!verbose_) {
            return;
        }
        std::cout << "PolyLayer Final Layer\n";
        if (finalLayer_->hasTruncated()) {
            std::cout << "  last truncation: weights="
                      << finalLayer_->getLastTruncatedWeightCount() << "/"
                      << finalLayer_->getActiveWeightCount() + finalLayer_->getLastTruncatedWeightCount()
                      << "\n";
        }
        printTensorBlock("weights", getBasisCoeffs());
    }


private:
    /**
     * @brief Print model configuration details.
     */
    void printModelInfo() {
        // Function to print the details of VanillaPolyLayer
        std::cout << "\n\n----------------------- VanillaPolyLayer Information: \n"
                  << "modelType_: " << modelType_ << "\n"
                  << "pde_problem: " << pde_problem_ << "\n"
                  << "Input Dimension:  " << inputDim_ << "\n"
                  << "Output Dimension: " << outputDim_ << "\n"
                  << "l1_reg_coeff: " << l1RegCoeff_ << "\n"
                  << "l2_reg_coeff: " << l2RegCoeff_ << "\n"
                  << "truncThresh_: " << truncThresh_ << "\n"
                  << "truncate: " << (truncate_ ? "enabled" : "disabled") << "\n"
                  << summarizeInitializedCoeffs() << "\n"
                  << "-----------------------\n";
    }

    std::string summarizeInitializedCoeffs() {
        std::vector<torch::Tensor> flat_params;
        int64_t nparams = 0;

        auto w = getBasisCoeffs().detach().reshape({-1});
        if (w.numel() > 0) {
            nparams += w.numel();
            flat_params.push_back(w);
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
     * @brief Initialize the final linear layer for the polynomial coefficients.
     */
    void initializeFinalLayer(int layer_size) {
        finalLayer_ = FinalLinearLayer(layer_size, outputDim_, truncThresh_, /*include_bias=*/false, /*init_typ=*/"none", device_);
        finalLayer_->to(device_, dtype_);
        finalLayer_->setVerbose(verbose_);
        register_module("trunc_neuralnet", finalLayer_);
    }

    PolyLayerArgs getPolyLayerArgs(const ModelConfig& args) const {
        if (const PolyLayerArgs* net = std::get_if<PolyLayerArgs>(&args.arch)) {
            return *net;
        }
        throw std::runtime_error("ModelConfig.arch is not PolyLayerArgs");
    }

    FinalLinearLayer finalLayer_ = nullptr;

    torch::Device device_;
    torch::Dtype dtype_;
    bool pn_truncate_;
    float truncThresh_;
    float l1RegCoeff_;
    float l2RegCoeff_;
    bool verbose_ = false;
    int inputDim_;
    int outputDim_;
    std::string pde_problem_;
    int nPoly_ = 0;
    BasisFn naive_basis_;  // set only for the naive PANN baseline

};

TORCH_MODULE(VanillaPolyLayer);

#endif

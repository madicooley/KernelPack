#ifndef VANILLAPOLYNEURALNET_H
#define VANILLAPOLYNEURALNET_H

#include <torch/torch.h>
#include <cmath>
#include "CustomNet.h"
#include "NeuralNet.h"
#include "PolyLayer.h"
#include "config/Args.h"

class VanillaPolyNeuralNetImpl : public CustomNetwork {
public:
    VanillaPolyNeuralNetImpl(const ModelConfig& args,
                             int nPoly,
                             std::string pde_problem,
                             torch::Device device,
                             torch::Dtype dtype)
    : device_(device), dtype_(dtype), pde_problem(pde_problem) {
        modelType_ = "polynn";  // the CLI name
        setInputNormType(args.input_norm_type);
        NeuralNetArgs neuralnet_args;
        PolyLayerArgs poly_args;

        if (const PolyNetArgs* net = std::get_if<PolyNetArgs>(&args.arch)) {
            neuralnet_args      = net->neuralnet_args;
            poly_args   = net->polylayer_args;
            pnn_init_           = net->pnn_init;
            orth_typ            = net->orth_typ;
            orth_strength       = net->orth_strength;
            this->input_dim     = args.input_dim;

            if (neuralnet_args.nn_truncate || poly_args.pn_truncate) {
                setTruncateModel();
            }
            verbose_ = args.verbose;

            neuralnet = VanillaNeuralNet(
                makeNeuralNetConfig(args, neuralnet_args),
                pde_problem,
                device,
                dtype);

            polylayer = VanillaPolyLayer(
                makePolyLayerConfig(args, poly_args),
                nPoly,
                pde_problem,
                device,
                dtype);

            npoly = polylayer->getNRemainingBases();

            if (verbose_) {
                printModelInfo();
            }
            register_module("neuralnetModule", neuralnet);
            register_module("polylayerModule", polylayer);
        } else {
            throw std::runtime_error("ModelConfig.arch is not PolyNetArgs");
        }
    }

    virtual ~VanillaPolyNeuralNetImpl() {}

    // Input-normalization statistics belong to the NN branch, which normalizes its own
    // inputs. PDE and boundary operators call neuralnet->forward directly, so the
    // statistics must live there rather than on this wrapper.
    void setInputNormMean(const torch::Tensor& mu) override {
        CustomNetwork::setInputNormMean(mu);
        neuralnet->setInputNormMean(mu);
    }

    void setInputNormStd(const torch::Tensor& sigma) override {
        CustomNetwork::setInputNormStd(sigma);
        neuralnet->setInputNormStd(sigma);
    }

    // Naive PANN baseline (--naive_pann): see VanillaPolyLayerImpl::setNaiveBasis.
    void setNaiveBasis(VanillaPolyLayerImpl::BasisFn basis_fn) { polylayer->setNaiveBasis(std::move(basis_fn)); }
    bool usesNaiveBasis() const { return polylayer->usesNaiveBasis(); }

    static ModelConfig makeNeuralNetConfig(const ModelConfig& base, const NeuralNetArgs& nn_args) {
        ModelConfig cfg;
        cfg.applyCommon(base);
        cfg.model_type = "neuralnet";
        cfg.arch = nn_args;
        cfg.layers = nn_args.layers;
        // The NN branch keeps the configured input normalization; the polynomial
        // branch works on bases that are already scaled to [-1, 1].
        return cfg;
    }

    static ModelConfig makePolyLayerConfig(const ModelConfig& base, const PolyLayerArgs& fl_args) {
        ModelConfig cfg;
        cfg.applyCommon(base);
        cfg.model_type = "polylayer";
        cfg.arch = fl_args;
        cfg.layers.clear();
        return cfg;
    }

    torch::Tensor forward(const DataInputs& inputs) override {
        TORCH_CHECK(inputs.X != nullptr, "DataInputs requires X.");
        TORCH_CHECK(usesNaiveBasis() || inputs.P.basis != nullptr,
                    "PolyNet forward requires precomputed basis (inputs.P.basis).");
        torch::Tensor X = *inputs.X;
        torch::Tensor P = basisFor(inputs);
        return forward(X, P);
    }

    torch::Tensor forwardNeuralOnly(const DataInputs& inputs) {
        TORCH_CHECK(inputs.X != nullptr, "DataInputs requires X.");
        const auto X = *inputs.X;
        if (!hasActiveNeuralBranch()) {
            return makeZeroOutputLike(X);
        }
        if (neuralnet->getActiveWeightCount() == 0 && neuralnet->getActiveBiasCount() > 0) {
            auto bias = neuralnet->getBasisBias();
            return bias.view({1, -1}).expand({X.size(0), bias.numel()});
        }
        return neuralnet->forward(X);
    }

    torch::Tensor forwardPolyOnly(const DataInputs& inputs) {
        torch::Tensor P = basisFor(inputs);
        if (!hasActivePolyBranch()) {
            TORCH_CHECK(inputs.X != nullptr, "DataInputs requires X.");
            return makeZeroOutputLike(*inputs.X);
        }
        return polylayer->forwardBasis(P);
    }

    torch::Tensor forward(const torch::Tensor& X, const torch::Tensor& P) {
        TORCH_CHECK(X.size(0) == P.size(0),
                    "PolyNet forward: X and P batch sizes must match.");

        torch::Tensor out = makeZeroOutputLike(X);

        if (hasActiveNeuralBranch()) {
            torch::Tensor nn_out;
            if (neuralnet->getActiveWeightCount() == 0 && neuralnet->getActiveBiasCount() > 0) {
                auto bias = neuralnet->getBasisBias();
                nn_out = bias.view({1, -1}).expand({X.size(0), bias.numel()});
            } else {
                nn_out = neuralnet->forward(X);
            }
            out = out + nn_out;
        }

        if (hasActivePolyBranch()) {
            out = out + polylayer->forwardBasis(P);
        }
        return out;
    }

    torch::Tensor forward(const torch::Tensor& X) {
        TORCH_CHECK(false, "This forward(X) overload is disabled. Use forward(DataInputs) with the precomputed basis.");
        return X;
    }

    torch::Tensor getRegularizationLoss(const DataInputs& inputs) override {
        return getRegularizationLoss(inputs, /*orth_e_poly_weight_grad=*/nullptr);
    }

    // Same loss. When orth_e_poly_weight_grad is non-null and the orthogonality type
    // is E, it also receives d(orth loss)/dW_poly in closed form (detached, unmasked),
    // computed from the tensors of this evaluation so the backward needs no extra
    // network forward. It is left undefined when there is no orth-E term.
    torch::Tensor getRegularizationLoss(const DataInputs& inputs, torch::Tensor* orth_e_poly_weight_grad) {
        torch::Tensor totalLoss = torch::zeros({}, torch::TensorOptions().dtype(dtype_)).to(device_);
        totalLoss+=polylayer->getRegularizationLoss(inputs);
        totalLoss+=neuralnet->getRegularizationLoss(inputs);

        if (orth_strength > 0.0f && orth_typ != "none") {
            TORCH_CHECK(inputs.X != nullptr, "Orthogonality loss requires inputs.X.");
            TORCH_CHECK(usesNaiveBasis() || inputs.P.basis != nullptr, "Orthogonality loss requires precomputed basis.");
            torch::Tensor P = basisFor(inputs);
            torch::Tensor X = *inputs.X;
            totalLoss += getOrthLoss(X, P, orth_e_poly_weight_grad);
        }
        return totalLoss;
    }

    void truncateCoeffs() override {
        neuralnet->truncateCoeffs();
        polylayer->truncateCoeffs();
    }

    torch::Tensor getNNetBasis(const torch::Tensor& X) { return neuralnet->forwardBasis(X); }
    torch::Tensor getPolyBasisCoeffs() { return polylayer->getBasisCoeffs();   }
    torch::Tensor getNNetBasisCoeffs() { return neuralnet->getBasisCoeffs(); }
    torch::Tensor getNNetBias()        { return neuralnet->getBasisBias();   }
    torch::Tensor getPolyNetGrad()     { return polylayer->getPolyNetGrad(); }
    torch::Tensor getNeuralNetGrad()   { return neuralnet->getNNGrad();      }
    torch::Tensor getNNBiasGrad()      { return neuralnet->getNNBiasGrad();  }
    torch::Tensor& getRawPolyWeightParameter() { return polylayer->getRawWeightParameter(); }
    torch::Tensor& getRawPolyBiasParameter() { return polylayer->getRawBiasParameter(); }
    void setRawPolyWeightGrad(const torch::Tensor& grad) { polylayer->setRawWeightGrad(grad); }
    void setRawPolyBiasGrad(const torch::Tensor& grad) { polylayer->setRawBiasGrad(grad); }
    void clearRawPolyBiasGrad() { polylayer->clearRawBiasGrad(); }
    bool hasOrthRegularization() const { return orth_strength > 0.0f && orth_typ != "none"; }
    const std::string& getOrthType() const { return orth_typ; }
    float getOrthStrength() const { return orth_strength; }
    torch::Tensor getOrthLossForInputs(const DataInputs& inputs) {
        TORCH_CHECK(hasOrthRegularization(), "Orthogonality loss is not enabled.");
        TORCH_CHECK(inputs.X != nullptr, "Orthogonality loss requires inputs.X.");
        TORCH_CHECK(usesNaiveBasis() || inputs.P.basis != nullptr, "Orthogonality loss requires precomputed basis.");
        torch::Tensor P = basisFor(inputs);
        torch::Tensor X = *inputs.X;
        return getOrthLoss(X, P);
    }
    float getL1RegCoeff() const override {
        return polylayer->getL1RegCoeff() + neuralnet->getL1RegCoeff();
    }
    void setL1RegCoeff(float coeff) override {
        (void)coeff;
        TORCH_CHECK(false, "PolyNet does not support aggregate setL1RegCoeff; set branch coefficients explicitly.");
    }
    float getPolyL1RegCoeff() const { return polylayer->getL1RegCoeff(); }
    float getNeuralL1RegCoeff() const { return neuralnet->getL1RegCoeff(); }
    void setPolyL1RegCoeff(float coeff) { polylayer->setL1RegCoeff(coeff); }
    void setNeuralL1RegCoeff(float coeff) { neuralnet->setL1RegCoeff(coeff); }
    torch::Tensor& getPolyBasisSelection() { return polylayer->getBasisSelection(); }
    torch::Tensor& getPolyBiasSelection()  { return polylayer->getBiasSelection(); }
    torch::Tensor& getNNBasisSelection()   { return neuralnet->getBasisSelection(); }
    torch::Tensor& getNNBiasSelection()    { return neuralnet->getBiasSelection(); }
    const std::string& getPnnInitPolicy() const { return pnn_init_; }

    void applyPnnInitPolicy(const std::string& init_key) {
        /*
            - none
                - no PolyNN-level override; normal branch init behavior stays as-is.
            - xavier
                - re-inits both branch final layers (NN final + Poly final) with Xavier.
            - torch_default
                - re-inits both branch final layers with torch default style.
            - constant
                - sets both branch final layers to constant-init path.
         */

        if (init_key.empty() || init_key == "none") {
            return;
        }

        torch::NoGradGuard no_grad;

        auto& nn_w = neuralnet->getRawWeightParameter();
        torch::Tensor* nn_b = neuralnet->hasFinalBias() ? &neuralnet->getRawBiasParameter() : nullptr;
        auto& pn_w = polylayer->getRawWeightParameter();

        if (init_key == "xavier" || init_key == "torch_default" || init_key == "constant") {
            initializeLinearParams(nn_w, nn_b, init_key);
            initializeLinearParams(pn_w, nullptr, init_key);
            printPostPnnInitStats(init_key);
            return;
        }

        TORCH_CHECK(false, "Unsupported --pnn_init value: ", init_key);
    }


    void printTrainingInfo() override {
        if (!verbose_) {
            return;
        }
        std::cout << "PolyNet Components\n";
        polylayer->printTrainingInfo();
        neuralnet->printTrainingInfo();
    }

    VanillaPolyLayer polylayer = nullptr;
    torch::nn::ModuleHolder<VanillaNeuralNetImpl> neuralnet = nullptr;
    bool verbose_ = false;

private:
    std::string pde_problem;
    std::string orth_typ = "none";
    std::string pnn_init_ = "none";
    int npoly = 0;
    float orth_strength = 0.0f;
    int input_dim;
    torch::Device device_; torch::Dtype dtype_;

    // The value basis for `inputs`. In naive mode it is rebuilt from X on every call, except
    // once every polynomial coefficient is truncated: then no caller reads the basis.
    torch::Tensor basisFor(const DataInputs& inputs) {
        if (usesNaiveBasis() && !hasActivePolyBranch()) {
            TORCH_CHECK(inputs.X != nullptr, "The naive polynomial basis requires inputs.X.");
            return inputs.X->new_zeros({inputs.X->size(0), 0});
        }
        return polylayer->basisFor(inputs);
    }

    torch::Tensor makeZeroOutputLike(const torch::Tensor& X) {
        const auto output_dim = neuralnet->getBasisCoeffs().size(0);
        return torch::zeros({X.size(0), output_dim},
                            torch::TensorOptions().dtype(X.dtype()).device(X.device()));
    }


    void printModelInfo() const {
        // Function to print the details of VanillaPolyNeuralNet
        std::cout << "\n\n----------------------- VanillaPolyNeuralNet Information: \n"
                  << "Input Dimension: " << input_dim << "\n"
                  << "pde_problem: " << pde_problem << "\n"
                  << "npoly: " << npoly << "\n"
                  << "pnn_init: " << pnn_init_ << "\n"
                  << "orth_typ: " << orth_typ << "\n"
                  << "orth_strength: " << orth_strength << "\n"
                  << "modelType_: " << modelType_ << "\n"
                  << "truncate_: " << (truncate_ ? "enabled" : "disabled") << "\n"
                  << "-----------------------\n";
    }

    void printPostPnnInitStats(const std::string& init_key) {
        if (!verbose_) {
            return;
        }
        std::cout << "\n[PolyNN Post-Init] policy=" << init_key << "\n"
                  << "  neural final: " << neuralnet->getFinalLayerInitStats() << "\n"
                  << "  poly final:   " << polylayer->getFinalLayerInitStats() << "\n";
    }

    static void initializeLinearParams(torch::Tensor& weight, torch::Tensor* bias, const std::string& init_key) {
        if (init_key == "xavier") {
            torch::nn::init::xavier_normal_(weight);
            if (bias != nullptr && bias->defined()) {
                torch::nn::init::zeros_(*bias);
            }
            return;
        }
        if (init_key == "torch_default") {
            torch::nn::init::kaiming_uniform_(weight, std::sqrt(5.0));
            if (bias != nullptr && bias->defined()) {
                const double fan_in = static_cast<double>(weight.size(1));
                const double bound = 1.0 / std::sqrt(fan_in);
                torch::nn::init::uniform_(*bias, -bound, bound);
            }
            return;
        }
        if (init_key == "constant") {
            torch::nn::init::constant_(weight, 0.1);
            if (bias != nullptr && bias->defined()) {
                torch::nn::init::zeros_(*bias);
            }
            return;
        }
        TORCH_CHECK(false, "Unsupported final-layer init key: ", init_key);
    }

    torch::Tensor getOrthLoss(torch::Tensor& X, torch::Tensor& P,
                              torch::Tensor* orth_e_poly_weight_grad = nullptr) {
        if (!hasActiveNeuralBranch() || !hasActivePolyBranch()) {
            return torch::zeros({}, torch::TensorOptions().dtype(dtype_).device(device_));
        }
        torch::Tensor orth_loss;
        if      (orth_typ=="E") { orth_loss = orthLossE(X, P, orth_e_poly_weight_grad); }
        else if (orth_typ=="B") { orth_loss = orthLossB(X, P); }
        else if (orth_typ=="A") { orth_loss = orthLossA(X, P); }
        else if (orth_typ=="C") { orth_loss = orthLossC(X, P); }
        else if (orth_typ=="D") { orth_loss = orthLossD(X, P); }
        else if (orth_typ=="F") { orth_loss = orthLossF(X, P); }
        else if (orth_typ=="G") { orth_loss = orthLossG(X, P); }
        else if (orth_typ=="H") { orth_loss = orthLossH(X, P); }
        return orth_strength*orth_loss;
    }

    torch::Tensor stableOrthNorm(const torch::Tensor& orth_constraints) const {
        constexpr double eps = 1e-24;
        return torch::sqrt(orth_constraints.square().sum() + eps);
    }

    torch::Tensor orthLossA( torch::Tensor& X, torch::Tensor& P) {
        torch::Tensor u_nn    = neuralnet->forward(X); // [ n x 1 ]
        torch::Tensor u_pn    = polylayer->forwardBasis(P);   // [ n x 1 ]
        auto orth_constraints = u_nn*u_pn;          // [nx1][nx1] --> [nx1]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    torch::Tensor orthLossB( torch::Tensor& X, torch::Tensor& P) {
        torch::Tensor u_nn    = neuralnet->forward(X);       // [ n x 1 ]
        torch::Tensor b_hats  = polylayer->getBasisCoeffs();   // [ 1 x m ]^T (row vector)
        auto orth_constraints = u_nn*P*b_hats;               // [nx1][nxm][1xm] --> [nxm]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    torch::Tensor orthLossC( torch::Tensor& X, torch::Tensor& P) {
        torch::Tensor u_nn   = neuralnet->forward(X);  // [ n x 1 ]
        auto orth_constraints = u_nn*P;                // [nx1][nxm] --> [nxm]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    torch::Tensor orthLossD( torch::Tensor& X,  torch::Tensor& P) {
        torch::Tensor u_nn    = neuralnet->forward(X);       // [ n x 1 ]
        torch::Tensor b_hats  = polylayer->getBasisCoeffs();   // [ 1 x m ]^T (row vector)
        auto orth_constraints = u_nn*b_hats;                 // [nx1][1xm] --> [nxm]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    torch::Tensor orthLossE( torch::Tensor& X,  torch::Tensor& P,
                             torch::Tensor* poly_weight_grad = nullptr) {
        torch::Tensor u_pn    = polylayer->forwardBasis(P);         // [ n x 1 ]
        torch::Tensor a_hats  = neuralnet->getBasisCoeffs(); // [ 1 x w ] (row vector)
        torch::Tensor Psi_nn  = neuralnet->forwardBasis(X);   // [ n x w ]
        auto orth_constraints = u_pn*Psi_nn*a_hats;          // [nx1][nxw][1xw] --> [nxw]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        if (poly_weight_grad != nullptr) {
            // L = s * sqrt(sum((u_pn .* Psi .* a)^2) + eps), u_pn = P W^T, so
            //   dL/du_pn = s * u_pn .* rowsum((Psi .* a)^2) / L_unscaled
            //   dL/dW    = (dL/du_pn)^T P.
            torch::NoGradGuard no_grad;
            const auto row_sq = (Psi_nn.detach() * a_hats.detach()).square().sum(/*dim=*/1, /*keepdim=*/true);
            const auto dL_du = orth_strength * (u_pn.detach() * row_sq) / orth_loss.detach();
            *poly_weight_grad = torch::matmul(dL_du.transpose(0, 1), P.detach());
        }
        return orth_loss;
    }

    torch::Tensor orthLossF( torch::Tensor& X,  torch::Tensor& P) {
        torch::Tensor u_pn   = polylayer->forwardBasis(P);         // [ n x 1 ]
        torch::Tensor Psi_nn = neuralnet->forwardBasis(X); // [ n x w ]
        auto orth_constraints = u_pn*Psi_nn;                // [nx1][nxw] --> [nxw]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    torch::Tensor orthLossG( torch::Tensor& X,  torch::Tensor& P) {
        torch::Tensor u_pn   = polylayer->forwardBasis(P);         // [ n x 1 ]
        torch::Tensor a_hats = neuralnet->getBasisCoeffs(); // [ 1 x w ] (row vector)  //  NOTE for numerical stability
        auto orth_constraints = u_pn*a_hats;                // [nx1][1xw] --> [nxw]
        auto orth_loss        = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    torch::Tensor orthLossH( torch::Tensor& X,  torch::Tensor& P) {
        torch::Tensor a_hats = neuralnet->getBasisCoeffs();  // [ 1 x w ] (row vector)
        torch::Tensor b_hats = polylayer->getBasisCoeffs();    // [ 1 x m ] (row vector)
        torch::Tensor Psi_nn = neuralnet->forwardBasis(X);  // [ n x w ]

        // Compute the outer product of 'a' and 'b', and then expand it to match 'Phi' and 'Psi'
        torch::Tensor a_b_outer = torch::ger(a_hats.squeeze(), b_hats.squeeze()).unsqueeze(0); // [1 x w x m]

        // Expand 'Phi' and 'Psi' to three dimensions, broadcasting across the new dimension
        torch::Tensor Phi_expanded = Psi_nn.unsqueeze(2); // [n x w x 1]
        torch::Tensor Psi_expanded = P.unsqueeze(1);      // [n x 1 x m]

        // Broadcast 'a_b_outer' across the 'n' dimension
        torch::Tensor a_b_outer_broadcasted = a_b_outer.expand_as(Phi_expanded * Psi_expanded); // [n x w x m]

        // Element-wise multiplication of 'Phi' and 'Psi'
        torch::Tensor Phi_Psi_product = Phi_expanded * Psi_expanded; // [n x w x m]

        // Element-wise multiplication with the broadcasted outer product of 'a' and 'b'
        torch::Tensor orth_constraints = a_b_outer_broadcasted * Phi_Psi_product; // [n x w x m]

        auto orth_loss = stableOrthNorm(orth_constraints);
        return orth_loss;
    }

    bool hasActiveNeuralBranch() {
        return neuralnet->getNRemainingBases() > 0;
    }

    bool hasActivePolyBranch() {
        return polylayer->getNRemainingBases() > 0;
    }

};


TORCH_MODULE(VanillaPolyNeuralNet);

#endif

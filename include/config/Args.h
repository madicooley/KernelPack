#pragma once

#include <tuple>
#include <variant>
#include <string>
#include <vector>
#include <iostream>
#include <iomanip>
#include <stdexcept>

struct RegularizationArgs {
    float lambda_bnd = 100.0;       // Boundary condition loss weight.
    float lambda_ic = 100.0;        // Initial condition loss weight.
    float lambda_res = 1.0;         // PDE residual loss weight.

    int lambda_upd_interval = 1000; // Interval (epochs) for lambda updates.
    std::string loss_reweight_scheme = "none"; // Loss reweighting scheme: none | grad.

     void print(std::ostream& os = std::cout) const {
        os << "[RegularizationArgs]\n";
        os << "  lambda_bnd             = " << lambda_bnd << "\n";
        os << "  lambda_ic              = " << lambda_ic << "\n";
        os << "  lambda_res             = " << lambda_res << "\n";
        os << "  lambda_upd_interval    = " << lambda_upd_interval << "\n";
        os << "  loss_reweight_scheme   = " << loss_reweight_scheme << "\n";
    }
};

struct LBFGSConfig {
    double min_lr = 1e-5;                   // Minimum LBFGS learning rate.
    double max_lr = 1.0;                    // Maximum LBFGS learning rate.
    int outer_steps = 50;                   // Number of outer LBFGS optimizer steps.
    int memory_history = 50;                // LBFGS memory history size.
    int max_iters_per_step = 1000;          // LBFGS max closure evaluations per outer step.
    double tolerance_grad = 1e-9;           // LBFGS gradient tolerance.
    double tolerance_change = 1e-9;         // LBFGS change tolerance.
    std::string line_search_fn = "strong_wolfe"; // Line search function.
    std::string lr_decay_type = "none";     // LBFGS LR schedule: cosine | exp | none.
    int lr_decay_interval = 1;              // LBFGS LR decay interval in outer steps.
    int lr_warmup_steps = 0;                // LBFGS warmup steps in outer steps.
    int lr_decay_steps = 0;                 // LBFGS total decay steps in outer steps.
    double lr_decay_rate = 0.9;             // LBFGS exponential decay rate.
    int print_interval = 1000;              // Logging interval for LBFGS outer steps.
    int truncate_interval = 0;              // LBFGS truncation interval in outer steps (0 => disabled).
    bool disable_l1_reg = false;            // Disable model L1 regularization during LBFGS-family stages.

    void print(std::ostream& os = std::cout) const {
        os << "[LBFGSConfig]\n";
        os << "  min_lr                 = " << min_lr << "\n";
        os << "  max_lr                 = " << max_lr << "\n";
        os << "  outer_steps            = " << outer_steps << "  # outer LBFGS steps\n";
        os << "  memory_history         = " << memory_history << "\n";
        os << "  max_iters_per_step     = " << max_iters_per_step << "  # max closure iterations per step\n";
        os << "  tolerance_grad         = " << tolerance_grad << "\n";
        os << "  tolerance_change       = " << tolerance_change << "\n";
        os << "  line_search_fn         = " << line_search_fn << "\n";
        os << "  lr_decay_type          = " << lr_decay_type << "\n";
        os << "  lr_decay_interval      = " << lr_decay_interval << "\n";
        os << "  lr_warmup_steps        = " << lr_warmup_steps << "\n";
        os << "  lr_decay_steps         = " << lr_decay_steps << "\n";
        os << "  lr_decay_rate          = " << lr_decay_rate << "\n";
        os << "  print_interval         = " << print_interval << "\n";
        os << "  truncate_interval      = " << truncate_interval << "\n";
        os << "  disable_l1_reg         = " << std::boolalpha << disable_l1_reg << "\n";
    }
};

struct AdamConfig {
    double min_lr = 1e-5;                   // Minimum Adam learning rate.
    double max_lr = 0.001;                  // Maximum Adam learning rate.
    double nn_min_lr = 0.0;                 // Optional PolyNet neural-branch min Adam LR (<=0 => use min_lr).
    double nn_max_lr = 0.0;                 // Optional PolyNet neural-branch max Adam LR (<=0 => use max_lr).
    double poly_min_lr = 0.0;               // Optional PolyNet polynomial-branch min Adam LR (<=0 => use min_lr).
    double poly_max_lr = 0.0;               // Optional PolyNet polynomial-branch max Adam LR (<=0 => use max_lr).
    int epochs = 20000;                     // Number of Adam epochs.
    std::tuple<double, double> betas = {0.9, 0.999}; // Adam betas.
    double eps = 1e-8;                      // Adam epsilon.
    std::string lr_decay_type = "cosine";   // Adam LR schedule: cosine | exp | none.
    int lr_decay_interval = 1000;           // Adam LR decay interval in epochs.
    int lr_warmup_steps = 0;                // Adam warmup steps in epochs.
    int lr_decay_steps = 0;                 // Adam total decay steps in epochs (parser default: epochs).
    double lr_decay_rate = 0.9;             // Adam exponential decay rate.
    int print_interval = 1000;              // Logging interval for Adam epochs.
    int pred_save_interval = 0;             // Epoch interval for saving predictions.
    int truncate_interval = 1000;           // Adam truncation interval in epochs.

    void print(std::ostream& os = std::cout) const {
        os << "[AdamConfig]\n";
        os << "  min_lr           = " << min_lr << "\n";
        os << "  max_lr           = " << max_lr << "\n";
        os << "  nn_min_lr        = " << nn_min_lr << "\n";
        os << "  nn_max_lr        = " << nn_max_lr << "\n";
        os << "  poly_min_lr      = " << poly_min_lr << "\n";
        os << "  poly_max_lr      = " << poly_max_lr << "\n";
        os << "  epochs           = " << epochs << "\n";
        os << "  betas            = (" << std::get<0>(betas) << ", " << std::get<1>(betas) << ")\n";
        os << "  eps              = " << eps << "\n";
        os << "  lr_decay_type    = " << lr_decay_type << "\n";
        os << "  lr_decay_interval = " << lr_decay_interval << "\n";
        os << "  lr_warmup_steps  = " << lr_warmup_steps << "\n";
        os << "  lr_decay_steps   = " << lr_decay_steps << "\n";
        os << "  lr_decay_rate    = " << lr_decay_rate << "\n";
        os << "  print_interval   = " << print_interval << "\n";
        os << "  pred_save_interval = " << pred_save_interval << "\n";
        os << "  truncate_interval = " << truncate_interval << "\n";
    }
};

struct TrainingConfig {
    std::string problem = "forwardpde";     // forwardpde | regression.
    std::string training_order = "adamonly"; // adamonly | lbfgsonly | adamfirst | lbfgsfirst.
    std::string dtype = "float32";           // Training dtype: float32 | float64.
    // Mini-batching (col_batch_size > 0) applies to the Adam stage only.

    bool causal_training = false;           // Enable causal training for time-dependent PDEs.
    int Nt_steps = 0;                       // Number of time chunks for causal training.
    float causal_epsilon = 1.0f;            // Causal weighting strength.

    bool poly_precond = false;              // Enable polynomial preconditioning.
    bool use_manual_poly_grads = false;     // Use analytic polynomial weight gradients when available.
    // Naive PANN baseline for timing comparisons: no precomputed bases and no closed-form
    // gradients; P(X) is rebuilt in every forward pass and autograd does the rest.
    bool naive_pann = false;
    bool polycoeff_lbfgs_init = false;      // Run a pre-training LBFGS warm-start on polynomial coefficients only.
    int polycoeff_lbfgs_init_steps = 0;     // Number of LBFGS outer steps for poly-only warm-start (0 => disabled).
    int polycoeff_lbfgs_init_max_iters_per_step = 0; // Override max closure iters per step (<=0 => use lbfgs_max_iters_per_step).
    double polycoeff_lbfgs_init_lr = 0.0;   // Override LR for poly-only warm-start (<=0 => use lbfgs_max_lr).

    bool print_model_trn_info = false;      // Print model parameters during training.
    bool print_lr_sched = false;            // Print learning-rate schedule.

    int col_batch_size=0;                    // Collocation batch size (0 => full batch).
    bool col_batch_shuffle=true;             // Shuffle collocation indices each step.

    LBFGSConfig lbfgs_args;
    AdamConfig  adam_args;
    RegularizationArgs reglr_args;

    int dim = 2;     // Dimension of input domain (set from Args).
    int seed = 1234; // RNG seed (set from Args).

    void print(std::ostream& os = std::cout) const {
        os << "[TrainingConfig]\n";
        os << "  problem               = " << problem << "\n";
        os << "  training_order         = " << training_order << "\n";
        os << "  dtype                  = " << dtype << "\n";
        os << "  causal_training        = " << std::boolalpha << causal_training << "\n";
        os << "  Nt_steps               = " << Nt_steps << "\n";
        os << "  causal_epsilon         = " << causal_epsilon << "\n";

        os << "  poly_precond           = " << std::boolalpha << poly_precond << "\n";
        os << "  use_manual_poly_grads  = " << std::boolalpha << use_manual_poly_grads << "\n";
        os << "  naive_pann             = " << std::boolalpha << naive_pann << "\n";
        os << "  polycoeff_lbfgs_init   = " << std::boolalpha << polycoeff_lbfgs_init << "\n";
        os << "  polycoeff_lbfgs_init_steps = " << polycoeff_lbfgs_init_steps << "\n";
        os << "  polycoeff_lbfgs_init_max_iters_per_step = " << polycoeff_lbfgs_init_max_iters_per_step << "\n";
        os << "  polycoeff_lbfgs_init_lr = " << polycoeff_lbfgs_init_lr << "\n";

        os << "  print_model_trn_info   = " << std::boolalpha << print_model_trn_info << "\n";
        os << "  print_lr_sched         = " << std::boolalpha << print_lr_sched << "\n";

        os << "  col_batch_size         = " << col_batch_size << "\n";
        os << "  col_batch_shuffle      = " << std::boolalpha << col_batch_shuffle << "\n";

        os << "  dim                    = " << dim << "\n";
        os << "  seed                   = " << seed << "\n";

        os << "\n";
        adam_args.print(os);
        os << "\n";
        lbfgs_args.print(os);
        os << "\n";
        reglr_args.print(os);
    }
};


struct DomainConfig { // Loaded Domain Args
    bool initial_cond=false;          // Whether initial-condition data is used.
    bool homogeneous_pde=false;       // Whether PDE forcing f is zero.
    std::string pde_problem="poisson";// PDE type: poisson | allencahn | kdv | kuramoto_sivashinsky | greyscott.
    std::string bnd_typ="dirichlet";  // Boundary type: dirichlet | periodic.
    std::string point_sampling="equispaced"; // Sampling: equispaced | poisson.
    int Ncol_pts=1024;                // Number of collocation points.
    int Nbnd_pts=256;                 // Number of boundary points.
    int Ntest_pts=256;                // Number of test points.
    int Nic_pts=256;                  // Number of initial-condition points.
    std::string test_func="test1";     // Experiment selector: builtin tests or named custom regression targets.
    int fold_id=-1;                   // Optional fold id for datasets with fold-<id>.

    int dim = 2; // Dimension of input domain (set from Args).
    std::vector<std::vector<double>> domain_bounds; // Per-dim [min,max] bounds.
    std::string input_norm_type="none"; // none | standardize | minmax.

    void print(std::ostream& os = std::cout) const {
        os << "[DomainConfig]\n";
        os << "  initial_cond       = " << std::boolalpha << initial_cond << "\n";
        os << "  homogeneous_pde    = " << std::boolalpha << homogeneous_pde << "\n";
        os << "  pde_problem        = " << pde_problem << "\n";
        os << "  bnd_typ            = " << bnd_typ << "\n";
        os << "  point_sampling     = " << point_sampling << "\n";
        os << "  Ncol_pts           = " << Ncol_pts << "\n";
        os << "  Nbnd_pts           = " << Nbnd_pts << "\n";
        os << "  Ntest_pts          = " << Ntest_pts << "\n";
        os << "  Nic_pts            = " << Nic_pts << "\n";
        os << "  test_func          = " << test_func << "\n";
        os << "  fold_id           = " << fold_id << "\n";
        os << "  dim                = " << dim << "\n";
        os << "  input_norm_type    = " << input_norm_type << "\n";
        os << "  domain_bounds      = [\n";
        for (const auto& bnds : domain_bounds) {
            os << "    [ ";
            for (double val : bnds) os << val << " ";
            os << "]\n";
        }
        os << "  ]\n";
    }
};


struct EmbeddingArgs {
    std::vector<float> periods; // Per-dimension period lengths (0 disables axis).
    std::vector<bool> axes;     // Which axes to embed.

    int input_dim=0;            // Input dimension before embedding.
    int embed_dim=0;            // Embedding dimension.
    float fourier_feat_scale=1.0; // Fourier feature scale.

    void print(std::ostream& os = std::cout) const {
        os << "[EmbeddingArgs]\n";
        os << "  input_dim          = " << input_dim << "\n";
        os << "  embed_dim          = " << embed_dim << "\n";
        os << "  fourier_feat_scale = " << fourier_feat_scale << "\n";

        os << "  axes               = [ ";
        for (bool b : axes) os << std::boolalpha << b << " ";
        os << "]\n";

        os << "  periods            = [ ";
        for (float p : periods) os << p << " ";
        os << "]\n";
    }
};

struct NeuralNetArgs {
    int depth = 3;                  // Number of hidden layers.
    int width = 32;                 // Width of each hidden layer.
    std::string net_act = "tanh";   // Activation function.
    float repu_p = 3.0f;            // RePU exponent p (used when net_act="repu").
    std::vector<int> layers;        // Explicit layer sizes (computed).
    bool nn_final_bias = true;      // Include bias in final output layer.
    std::string nn_init = "xavier"; // Init policy: xavier|torch_default|constant|he|none.

    bool nn_truncate = false;       // Enable coefficient truncation.
    float nn_trunc_thresh = 0.00001;// Truncation threshold.
    float nn_l1_reg_coeff = 0.0;    // L1 regularization coefficient.
    float nn_l2_reg_coeff = 0.0;    // L2 regularization coefficient.
    bool modified_mlp = false;      // Enable modified MLP architecture.

    void print(std::ostream& os = std::cout) const {
        const std::ios::fmtflags saved_flags = os.flags();  // restore the caller's formatting
        const std::streamsize saved_precision = os.precision();
        os << std::fixed << std::setprecision(6);
        os << "[NeuralNetArgs]\n";
        os << "  depth              = " << depth << "\n";
        os << "  width              = " << width << "\n";
        os << "  net_act            = " << net_act << "\n";
        os << "  repu_p             = " << repu_p << "\n";
        os << "  nn_final_bias      = " << std::boolalpha << nn_final_bias << "\n";
        os << "  nn_init            = " << nn_init << "\n";
        os << "  nn_truncate        = " << std::boolalpha << nn_truncate << "\n";
        os << "  nn_trunc_thresh    = " << nn_trunc_thresh << "\n";
        os << "  nn_l1_reg_coeff    = " << nn_l1_reg_coeff << "\n";
        os << "  nn_l2_reg_coeff    = " << nn_l2_reg_coeff << "\n";
        os << "  modified_mlp       = " << std::boolalpha << modified_mlp << "\n";

        os << "  layers             = [ ";
        for (int l : layers) os << l << " ";
        os << "]\n";
        os.flags(saved_flags);
        os.precision(saved_precision);
    }
};

enum class BasisType {
    // Fourier,
    Legendre,
    PeriodicLegendre  // Legendre recombined to be periodic in the periodic dims (LegendreBasisBuilder.h)
};

enum class BasisGenType {
    TotalDegree
};

inline BasisType parseBasisType(const std::string& s) {
    if (s == "legendre") return BasisType::Legendre;
    if (s == "periodic_legendre") return BasisType::PeriodicLegendre;
    throw std::invalid_argument("Invalid basis_typ: " + s);
}

inline BasisGenType parseBasisGenType(const std::string& s) {
    if (s == "totaldegree") return BasisGenType::TotalDegree;
    throw std::invalid_argument("Invalid basis_gen_typ: " + s);
}

inline std::string toString(BasisType t) {
    switch (t) {
        case BasisType::Legendre: return "legendre";
        case BasisType::PeriodicLegendre: return "periodic_legendre";
    }
    return "unknown";
}

inline std::string toString(BasisGenType t) {
    switch (t) {
        case BasisGenType::TotalDegree: return "totaldegree";
    }
    return "unknown";
}

struct PolyLayerArgs {
    int ell = 2;                             // Max polynomial degree.
    BasisType basis_typ = BasisType::Legendre;// Basis type (default: Legendre).
    BasisGenType basis_gen_typ = BasisGenType::TotalDegree; // Basis generation type.
    std::string totaldegree_inds_dir = "../totaldegree_inds/"; // Directory with total-degree index files.
    // periodic_legendre only: derivatives 0..order-1 match across the periodic boundary.
    // 0 = the PDE's highest spatial derivative order (kdv 3, kuramoto_sivashinsky 4, else 2).
    int periodic_basis_order = 0;
    bool pn_truncate = false;                // Enable truncation of Poly Layer coeffs.
    float pn_trunc_thresh = 0.00001;         // Truncation threshold.
    float pn_l1_reg_coeff = 0.0;             // L1 regularization coefficient.
    float pn_l2_reg_coeff = 0.0;             // L2 regularization coefficient.

    void print(std::ostream& os = std::cout) const {
        os << "[PolyLayerArgs]\n";
        os << "  ell               = " << ell << "\n";
        os << "  basis_typ         = " << toString(basis_typ) << "\n";
        os << "  basis_gen_typ     = " << toString(basis_gen_typ) << "\n";
        os << "  totaldegree_inds_dir = " << totaldegree_inds_dir << "\n";
        os << "  periodic_basis_order = " << periodic_basis_order << "\n";
        os << "  pn_truncate       = " << std::boolalpha << pn_truncate << "\n";
        os << "  pn_trunc_thresh   = " << pn_trunc_thresh << "\n";
        os << "  pn_l1_reg_coeff   = " << pn_l1_reg_coeff << "\n";
        os << "  pn_l2_reg_coeff   = " << pn_l2_reg_coeff << "\n";
    }
};

struct PolyNetArgs {
    NeuralNetArgs neuralnet_args;
    PolyLayerArgs polylayer_args;
    std::string pnn_init = "none"; // none | xavier | torch_default | constant
    std::string orth_typ = "none"; // none | A..H
    float orth_strength = 0.0f;

    void print(std::ostream& os = std::cout) const {
        os << "[PolyNetArgs]\n";
        neuralnet_args.print(os);
        os << "\n";
        polylayer_args.print(os);
        os << "\n";
        os << "  pnn_init        = " << pnn_init << "\n";
        os << "  orth_typ        = " << orth_typ << "\n";
        os << "  orth_strength   = " << orth_strength << "\n";
    }
};


struct ModelConfig {
    std::string model_type = "neuralnet"; // neuralnet | polylayer | polynn.
    std::vector<int> layers;              // Computed layer sizes.

    int input_dim = 2;                    // Input dimension.
    int output_dim = 1;                   // Output dimension.

    bool verbose = false;                 // Enable verbose logging.
    std::string input_norm_type = "none"; // none | standardize | minmax.

    bool fourier_feat_embedd = false;     // Enable Fourier feature embedding.
    bool periodic_feat_embedd = false;    // Enable periodic embedding.
    EmbeddingArgs embedding;              // Embedding configuration.

    std::variant<NeuralNetArgs, PolyLayerArgs, PolyNetArgs> arch;

    std::vector<std::vector<double>> domain_bounds;

    void print(std::ostream& os = std::cout) const {
        os << "[ModelConfig]\n";
        os << "  model_type             = " << model_type << "\n";
        os << "  input_dim              = " << input_dim << "\n";
        os << "  output_dim             = " << output_dim << "\n";
        os << "  verbose                = " << std::boolalpha << verbose << "\n";
        os << "  input_norm_type        = " << input_norm_type << "\n";
        os << "  fourier_feat_embedd    = " << std::boolalpha << fourier_feat_embedd << "\n";
        os << "  periodic_feat_embedd   = " << std::boolalpha << periodic_feat_embedd << "\n";

        os << "  domain_bounds        = [\n";
        for (const auto& bnds : domain_bounds) {
            os << "    [ ";
            for (double val : bnds) os << val << " ";
            os << "]\n";
        }
        os << "  ]\n";

        // Print layers
        os << "  layers                 = [ ";
        for (int l : layers) os << l << " ";
        os << "]\n";

        // Print embedding if applicable
        if (fourier_feat_embedd || periodic_feat_embedd) {
            os << "\n";
            embedding.print(os);
        }

        // Print architecture variant
        os << "\n";
        std::visit([&os](const auto& arch) {
            arch.print(os);
        }, arch);
    }

    void applyCommon(const ModelConfig& base) {
        input_dim = base.input_dim;
        output_dim = base.output_dim;
        verbose = base.verbose;
        input_norm_type = base.input_norm_type;
        fourier_feat_embedd = base.fourier_feat_embedd;
        periodic_feat_embedd = base.periodic_feat_embedd;
        embedding = base.embedding;
        domain_bounds = base.domain_bounds;
    }
};


struct Args {
    int dim=2;                 // Input dimension.
    int seed=1234;             // RNG seed.
    DomainConfig domain_args;  // Domain configuration.
    ModelConfig model_args;    // Model configuration.
    TrainingConfig training_args; // Training configuration.

    void print(std::ostream& os = std::cout) const {
        os << "[Args]\n";
        os << "  dim  = " << dim << "\n";
        os << "  seed = " << seed << "\n";

        os << "\n";
        domain_args.print(os);
        os << "\n";
        model_args.print(os);
        os << "\n";
        training_args.print(os);
    }
};

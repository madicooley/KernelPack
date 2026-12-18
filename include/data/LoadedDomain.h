#pragma once
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <sstream>
#include <string>
#include <torch/script.h>
#include <torch/torch.h>
#include <vector>
#include "data/DataBundle.h"
#include "pdes/PDEUtils.h"
#include "utils/utils.h"
#include "utils/NumericalConstants.h"
#include "basis/BasisStats.h"

/**
 * Spatial dimensions on which periodic boundary conditions constrain derivatives.
 * By convention coordinate 0 is time for time-dependent PDEs, so in dim >= 2 every
 * remaining coordinate is periodic; a 1-D problem uses coordinate 0.
 */
inline std::vector<int> periodicDerivativeDims(int dim) {
    std::vector<int> dims;
    if (dim <= 1) {
        dims.push_back(0);
    } else {
        for (int d = 1; d < dim; ++d) {
            dims.push_back(d);
        }
    }
    return dims;
}

/**
 * A data filename split into its `key-value` tags and its data type, e.g.
 *   data_pdeproblem-poisson_tstfunc-test5_..._N-1024_XcolTrain.pt
 *   -> tags {pdeproblem: poisson, tstfunc: test5, ..., N: 1024}, data_typ "XcolTrain".
 * Tags are separated by '_' and split at their first '-', so "minval--1.0" has value "-1.0".
 * A '_'-separated piece that does not start with a known tag continues the previous value,
 * which keeps names such as "kuramoto_sivashinsky" intact. Pieces before the first
 * tag (the "data"/"fixture" prefix) are ignored. The last piece is the data type.
 */
struct DataFilenameTags {
    std::map<std::string, std::string> tags;
    std::string data_typ;

    const std::string* find(const std::string& key) const {
        auto it = tags.find(key);
        return it == tags.end() ? nullptr : &it->second;
    }
};

inline DataFilenameTags parseDataFilename(const std::string& stem) {
    static const std::vector<std::string> known_tags = {
        "realworldds", "pdeproblem", "tstfunc", "bndtyp", "smpl", "domtyp",
        "minval", "maxval", "N", "dim", "fold"};

    std::vector<std::string> pieces;
    std::stringstream ss(stem);
    for (std::string piece; std::getline(ss, piece, '_');) pieces.push_back(piece);

    DataFilenameTags out;
    if (pieces.empty()) return out;
    out.data_typ = pieces.back();
    pieces.pop_back();

    std::string* current = nullptr;
    for (const auto& piece : pieces) {
        const auto dash = piece.find('-');
        const std::string key = dash == std::string::npos ? "" : piece.substr(0, dash);
        if (!key.empty() && std::find(known_tags.begin(), known_tags.end(), key) != known_tags.end()) {
            current = &out.tags[key];
            *current = piece.substr(dash + 1);
        } else if (current != nullptr) {
            *current += "_" + piece;
        }
    }
    return out;
}

/**
 * @class LoadedPDEDomain
 * @brief Utility for loading PDE datasets and managing tensor batches.
 *
 * This class reads domain tensors from disk and stores them in keyed maps.
 * It exposes helpers for generating batches of collocation, boundary and
 * initial condition points, computing input-normalization factors and retrieving
 * test data. All tensors are kept on the configured device and dtype.
 */

class LoadedPDEDomain {
private:
    torch::Tensor mu, sigma;
    torch::Tensor batch_indices, XcolTrain_batch, f_train_batch, u_train_batch;

    std::map<std::string, torch::Tensor> data;
    std::map<std::string, torch::Tensor> basis;
    std::map<std::string, torch::Tensor> basis_batch;
    torch::Tensor basis_indices_;
    int nPoly_ = -1;

    torch::Device device_;
    torch::Dtype dtype_;

    std::string datadir, test_func, point_sampling, input_norm_type;
    int Ncol;
    int Nbnd;
    int Ntest;
    int Nic;
    int fold_id;
    bool abatchhasbeenset, polybasishasbeenset;
    bool has_derivative_bases_ = true;  // false for the naive PANN baseline (--naive_pann)

    torch::Tensor* lookupBasis(const std::string& key) {
        if (abatchhasbeenset && basis_batch.count(key)) {
            return &basis_batch[key];
        }
        if (basis.count(key)) {
            return &basis[key];
        }
        return nullptr;
    }

    torch::Tensor* requireBasis(const std::string& key) {
        torch::Tensor* ptr = lookupBasis(key);
        TORCH_CHECK(ptr != nullptr, "Missing periodic basis: ", key);
        return ptr;
    }

    std::vector<int> getPeriodicDerivativeDims() const {
        return periodicDerivativeDims(dim);
    }

    std::pair<torch::Tensor, torch::Tensor> computeNormalizationFactors(const torch::Tensor& input_tensor) {
        // Function to normalize a tensor
        auto mean = input_tensor.mean(0); // Calculate mean across samples (0th dimension)
        auto std = input_tensor.std(0);   // Calculate standard deviation across samples
        return {mean, std};
    }

    // Loads one data tensor. Two formats are accepted, and nothing is guessed:
    //   * a tensor written with C++ torch::save (the test fixtures), or
    //   * a TorchScript "TensorContainer" archive: a module with exactly one buffer, `value`,
    //     and no parameters. All bundled experiment data uses this format (written with
    //     torch.jit.save from Python).
    // The former fallback returned the largest tensor found in any module, which could pick
    // the wrong one silently.
    torch::Tensor loadPtTensor(const std::string& path) {
        torch::Tensor out;
        try {
            torch::load(out, path, device_);
            return out;
        } catch (const c10::Error&) {
            // Not a plain tensor archive; try the TensorContainer format below.
        }

        torch::jit::Module module;
        try {
            module = torch::jit::load(path, device_);
        } catch (const c10::Error& e) {
            throw std::runtime_error("Could not load data file '" + path + "' as a torch::save tensor or a "
                                     "TorchScript TensorContainer: " + e.what_without_backtrace());
        }
        const auto buffers = module.named_buffers(/*recurse=*/true);
        const auto params = module.named_parameters(/*recurse=*/true);
        const bool is_container = module.hasattr("value") && module.attr("value").isTensor() &&
                                  buffers.size() == 1 && params.size() == 0;
        if (!is_container) {
            throw std::runtime_error("Data file '" + path + "' is a TorchScript module but not a TensorContainer "
                                     "with exactly one tensor named 'value' (found " +
                                     std::to_string(buffers.size()) + " buffers, " +
                                     std::to_string(params.size()) + " parameters).");
        }
        return module.attr("value").toTensor().contiguous();
    }

    void fillDataInputs(DataInputs& out,
                        torch::Tensor* X,
                        const std::string* basis_key,
                        const std::string* k_key = nullptr) {
        out.X = X;
        if (polybasishasbeenset && basis_key != nullptr) {
            torch::Tensor* basis_ptr = lookupBasis(*basis_key);
            TORCH_CHECK(basis_ptr != nullptr, "Missing basis: ", *basis_key);
            out.P.basis = basis_ptr;
        }
        if (polybasishasbeenset && k_key != nullptr) {
            torch::Tensor* k_ptr = lookupBasis(*k_key);
            TORCH_CHECK(k_ptr != nullptr, "Missing preconditioner: ", *k_key);
            out.K = k_ptr;
        }
    }

    void fillPDEBasisInputs(PDEInputs& out) {
        if (!polybasishasbeenset || !has_derivative_bases_) {
            return;
        }
        if (pde_problem=="poisson" || pde_problem=="allencahn") {
            TORCH_CHECK(lookupBasis("P_pde") != nullptr, "Missing basis P_pde for PDE problem.");
            out.P_pde = lookupBasis("P_pde");
        } else if (pde_problem=="kdv") {
            TORCH_CHECK(lookupBasis("P_col_dx") != nullptr, "Missing basis P_col_dx for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dy") != nullptr, "Missing basis P_col_dy for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dxxx") != nullptr, "Missing basis P_col_dxxx for PDE problem.");
            out.P_t   = lookupBasis("P_col_dx");
            out.P_x   = lookupBasis("P_col_dy");
            out.P_xxx = lookupBasis("P_col_dxxx");
        } else if (pde_utils::isKuramotoProblemName(pde_problem)) {
            TORCH_CHECK(lookupBasis("P_col_dx") != nullptr, "Missing basis P_col_dx for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dy") != nullptr, "Missing basis P_col_dy for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dyy") != nullptr, "Missing basis P_col_dyy for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dxxxx") != nullptr, "Missing basis P_col_dxxxx for PDE problem.");
            out.P_t    = lookupBasis("P_col_dx");
            out.P_x    = lookupBasis("P_col_dy");
            out.P_xx   = lookupBasis("P_col_dyy");
            out.P_xxxx = lookupBasis("P_col_dxxxx");
        } else if (pde_problem=="greyscott") {
            TORCH_CHECK(lookupBasis("P_col_dx") != nullptr, "Missing basis P_col_dx for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dxx") != nullptr, "Missing basis P_col_dxx for PDE problem.");
            TORCH_CHECK(lookupBasis("P_col_dyy") != nullptr, "Missing basis P_col_dyy for PDE problem.");
            out.P_t  = lookupBasis("P_col_dx");
            out.P_xx = lookupBasis("P_col_dxx");
            out.P_yy = lookupBasis("P_col_dyy");
        }
    }

    void printPolynomialBasisInfo() {
        std::cout << "\n==================== Polynomial Basis Summary ====================\n";
        std::cout << "polybasishasbeenset : " << polybasishasbeenset << "\n";
        std::cout << "basis count         : " << basis.size() << "\n";

        for (const auto& entry : basis) {
            const std::string& name = entry.first;
            const torch::Tensor& T = entry.second;
            std::cout << "  - " << name
                      << " | sizes=" << T.sizes()
                      << " | dtype=" << T.dtype()
                      << " | device=" << T.device();
            if (T.defined() && T.numel() > 0) {
                std::cout << " | min=" << torch::min(T).item<double>()
                          << " | max=" << torch::max(T).item<double>();
            }
            std::cout << "\n";
        }

        std::cout << "===============================================================\n";
    }

    torch::Tensor computePreconditionerFromActiveBasis(const torch::Tensor& P_raw,
                                                       const torch::Tensor& active_basis_mask) const {
        TORCH_CHECK(P_raw.defined(), "P_raw must be defined when recomputing preconditioner.");
        TORCH_CHECK(P_raw.dim() == 2, "P_raw must be 2D [N, nPoly].");

        torch::Tensor mask = active_basis_mask;
        TORCH_CHECK(mask.defined(), "Active basis mask must be defined.");
        mask = mask.reshape({-1}).to(P_raw.device());
        TORCH_CHECK(mask.numel() == P_raw.size(1),
                    "Active basis mask size mismatch. Expected ", P_raw.size(1),
                    " entries, got ", mask.numel(), ".");

        torch::Tensor active = mask > 0.5;
        const auto n_active = active.sum().item<int64_t>();
        auto out_opts = torch::TensorOptions().dtype(P_raw.dtype()).device(P_raw.device());

        if (n_active <= 0) {
            return torch::ones({P_raw.size(0), 1}, out_opts);
        }

        auto active_idx = torch::nonzero(active).reshape({-1});
        auto P_eff = P_raw.index_select(1, active_idx);
        return polyPreconditioner(P_eff);  // m = number of active columns
    }

public:
    LoadedPDEDomain(int dim,
                    int Ncol,
                    int Nbnd,
                    int Ntest,
                    int Nic,
                    std::string test_func,
                    std::string pde_problem,
                    std::string bnd_typ,
                    std::string point_sampling,
                    bool homogeneous_pde,
                    bool initial_cond,
                    const std::vector<std::vector<double>>& domain_bounds,
                    std::string input_norm_type,
                    torch::Device device,
                    torch::Dtype dtype)
        : dim(dim),
          Ncol(Ncol),
          Nbnd(Nbnd),
          Ntest(Ntest),
          Nic(Nic),
          fold_id(-1),
          test_func(test_func),
          pde_problem(pde_problem),
          bnd_typ(bnd_typ),
          point_sampling(point_sampling),
          homogeneous_pde(homogeneous_pde),
          initial_cond(initial_cond),
          domain_bounds_(domain_bounds),
          input_norm_type(input_norm_type),
          abatchhasbeenset(false),
          polybasishasbeenset(false),
          device_(device),
          dtype_(dtype) { }

    void setFoldId(int fold) { fold_id = fold; }

    void loadDomainsFromFile(const std::string& dir) {
        std::cout << "\n\n_____________________________________________________________________________________________\n";
        // datadir stores the path where the loaded tensors are located
        // Join with filesystem::path so a dir without a trailing '/' still works.
        std::string datadir = (std::filesystem::path(dir) / "data").string() + "/";
        this->datadir = datadir;
        std::cout<<"Loading domains from file.\nData directory: "<<dir<<"\n";

        // Regression data may carry no PDE/boundary tags (test3), or the tags
        // pdeproblem-none|regression and bndtyp-none (test1/2, and test4 respectively).
        const bool regression = this->pde_problem == "none" && this->bnd_typ == "none";
        std::vector<std::string> filenames;
        try {
            for (const auto& entry : std::filesystem::directory_iterator(datadir)) {
                filenames.push_back(entry.path().filename().string());  // Extract filename only
            }
        } catch (const std::filesystem::filesystem_error& e) {
            throw std::runtime_error(std::string("Failed to list data directory '") + datadir + "': " + e.what());
        }

        std::cout << "Found " << filenames.size() << " files in `" << datadir << "`.\n";
        std::cout << "Loading data based on the following args: \n";
        std::cout << "    test_func      : "<< this->test_func << "\n";
        std::cout << "    pde_problem    : "<< this->pde_problem << "\n";
        std::cout << "    bnd_typ        : "<< this->bnd_typ << "\n";
        std::cout << "    point_sampling : "<< this->point_sampling << "\n";
        std::cout << "    N (col) pts    : "<< this->Ncol << "\n";

        std::sort(filenames.begin(), filenames.end());
        std::map<std::string, std::string> loaded_from;  // data_typ -> filename
        for (const auto& file : filenames) {
            if (std::filesystem::path(file).extension().string() != ".pt") continue;
            const DataFilenameTags parsed = parseDataFilename(std::filesystem::path(file).stem().string());
            if (!dataFilenameMatches(parsed, regression)) continue;
            const std::string& data_typ = parsed.data_typ;

            auto [prev, inserted] = loaded_from.emplace(data_typ, file);
            if (!inserted) {
                throw std::runtime_error(
                    "Several data files match the run settings for '" + data_typ + "' in " + datadir + ":\n  " +
                    prev->second + "\n  " + file +
                    "\nNarrow the selection (for example with --fold_id) or remove the extra file.");
            }

            // At this point, “file” has passed every filter, so we load it:
            std::cout << "✓ Loading “" << file << "”\n";

            torch::Tensor X = loadPtTensor(datadir + file);
            X = X.toType(dtype_).to(device_);
            std::cout << "    Loaded tensor with sizes: " << X.sizes() << "\n";

            TORCH_CHECK(X.dim() == 2 && X.size(1) >= 1,
                        "Data file '", file, "' must hold a [rows, cols] tensor, got sizes ", X.sizes());
            // Checked once here rather than on every forward pass.
            TORCH_CHECK(torch::isfinite(X).all().item<bool>(), "Data file '", file, "' contains NaN/Inf.");
            // Only training coordinates need gradients: PDE residuals and boundary
            // derivatives differentiate the network output with respect to them. Targets
            // (uTrain, fTrain, uicTrain) and the test set never do.
            X.set_requires_grad(isTrainingCoordinate(data_typ));
            data[data_typ] = X;
        }

        validateLoadedData();
        setNormalizationStats();
        std::cout << "Done loading datasets from: " << datadir << "\n";
        std::cout << "_____________________________________________________________________________________________\n";

        printConfiguredSummary();
    }

    // Loaded tensor by data type. Throws instead of inserting an empty tensor, so a missing
    // data file is reported by name rather than as an "undefined tensor" error later on.
    torch::Tensor& requireData(const std::string& key) {
        auto it = data.find(key);
        if (it == data.end()) {
            throw std::runtime_error("LoadedPDEDomain: no '" + key + "' tensor is loaded (expected a data file ending in _" +
                                     key + ".pt in '" + datadir + "' that matches the run settings).");
        }
        return it->second;
    }

    // Exact tag matching for data files (no substring matches, so N-1024 never matches N-10240).
    bool dataFilenameMatches(const DataFilenameTags& f, bool regression) const {
        auto equals = [&](const std::string& key, const std::string& want) {
            const std::string* v = f.find(key);
            return v != nullptr && *v == want;
        };
        if (!equals("tstfunc", test_func)) return false;
        if (!equals("smpl", point_sampling)) return false;

        if (regression) {
            const std::string* pde = f.find("pdeproblem");
            const std::string* bnd = f.find("bndtyp");
            if (pde != nullptr && *pde != "none" && *pde != "regression") return false;
            if (bnd != nullptr && *bnd != "none") return false;
        } else {
            if (!equals("pdeproblem", pde_problem)) return false;
            if (!equals("bndtyp", bnd_typ)) return false;
        }

        if (f.find("dim") != nullptr && !equals("dim", std::to_string(dim))) return false;
        if (fold_id >= 0 && !equals("fold", std::to_string(fold_id))) return false;

        // Test files are tagged with the test-set size, not the collocation count.
        const bool is_test_file = f.data_typ == "XTest" || f.data_typ == "uTest";
        if (!is_test_file && !equals("N", std::to_string(Ncol))) return false;
        return true;
    }

    // Coordinates the losses differentiate with respect to. Everything else is a target.
    static bool isTrainingCoordinate(const std::string& data_typ) {
        return data_typ == "XcolTrain" || data_typ == "XbndTrain" || data_typ == "XbndTrainMin" ||
               data_typ == "XbndTrainMax" || data_typ == "XicTrain";
    }

    void validateLoadedData() const {
        std::vector<std::string> missing;
        auto need = [&](const std::string& key) {
            if (data.find(key) == data.end()) missing.push_back(key);
        };

        need("XcolTrain");

        need("XTest");
        need("uTest");

        if (!homogeneous_pde && pde_problem!="none") need("fTrain");
        if (pde_problem == "none") need("uTrain");  // regression targets

        if (initial_cond) {
            need("XicTrain");
            need("uicTrain");
        }

        if (bnd_typ == "periodic") {
            need("XbndTrainMin");
            need("XbndTrainMax");
        }

        if (bnd_typ == "dirichlet") {
            need("XbndTrain");
            need("uTrain");
        }

        if (!missing.empty()) {
            std::ostringstream oss;
            oss << "Missing required domain tensors:";
            for (const auto& k : missing) oss << " " << k;
            throw std::runtime_error(oss.str());
        }

        // Targets must line up row by row with their coordinates. "uTrain" has two meanings
        // the Dirichlet boundary values, aligned with XbndTrain, for a PDE; and the
        // regression targets, aligned with XcolTrain, for regression (pde_problem=none). The
        // name comes from the bundled data files, so it is kept.
        auto require_rows = [&](const std::string& target, const std::string& coords) {
            const auto t = data.find(target);
            const auto c = data.find(coords);
            if (t == data.end() || c == data.end()) return;
            if (t->second.size(0) != c->second.size(0)) {
                throw std::runtime_error("Domain tensor '" + target + "' has " + std::to_string(t->second.size(0)) +
                                         " rows but '" + coords + "' has " + std::to_string(c->second.size(0)) +
                                         "; they must match row by row.");
            }
        };
        if (pde_problem == "none") {
            require_rows("uTrain", "XcolTrain");
        } else {
            if (bnd_typ == "dirichlet") require_rows("uTrain", "XbndTrain");
            if (!homogeneous_pde) require_rows("fTrain", "XcolTrain");
            if (bnd_typ == "periodic") require_rows("XbndTrainMax", "XbndTrainMin");
        }
        if (initial_cond) require_rows("uicTrain", "XicTrain");
        require_rows("uTest", "XTest");
    }

    void setNormalizationStats() {
        auto opts = torch::TensorOptions().device(device_).dtype(dtype_);
        if (input_norm_type == "none") {
            mu = torch::zeros({dim}, opts);
            sigma = torch::ones({dim}, opts);
            return;
        }

        if (input_norm_type == "minmax") {
            std::vector<double> mu_vals;
            std::vector<double> sig_vals;
            mu_vals.reserve(dim);
            sig_vals.reserve(dim);
            for (int d = 0; d < dim; ++d) {
                double a = domain_bounds_[d][0];
                double b = domain_bounds_[d][1];
                mu_vals.push_back(0.5 * (a + b));
                double s = 0.5 * (b - a);
                if (s <= 0.0) s = 1.0;
                sig_vals.push_back(s);
            }
            mu = torch::tensor(mu_vals, opts);
            sigma = torch::tensor(sig_vals, opts);
            return;
        }

        if (input_norm_type == "standardize") {
            torch::Tensor ref;
            if (data.count("XcolTrain")) ref = requireData("XcolTrain");
            else if (data.count("XTest")) ref = requireData("XTest");
            else if (data.count("XbndTrain")) ref = requireData("XbndTrain");
            else if (data.count("XicTrain")) ref = requireData("XicTrain");

            if (!ref.defined()) {
                std::cerr<<"WARNING: No data found to compute normalization stats. Using zeros/ones.\n";
                mu = torch::zeros({dim}, opts);
                sigma = torch::ones({dim}, opts);
                return;
            }

            auto stats = computeNormalizationFactors(ref.detach());
            mu = stats.first.to(opts);
            sigma = stats.second.to(opts);
            auto eps = torch::full_like(sigma, 1e-12);
            sigma = torch::where(sigma.abs() < eps, torch::ones_like(sigma), sigma);
            return;
        }

        std::cerr<<"WARNING: Unknown input_norm_type: "<<input_norm_type<<". Using zeros/ones.\n";
        mu = torch::zeros({dim}, opts);
        sigma = torch::ones({dim}, opts);
    }

    /**
     * @brief Print one consolidated summary of domain configuration and state.
     *
     * This includes:
     * - high-level config (problem/domain/bounds/counts/device/dtype)
     * - loaded tensor inventory (data map)
     * - input normalization stats (mu/sigma)
     * - polynomial basis inventory
     * - active batch state
     */
    void printConfiguredSummary() {
        std::cout << "\n==================== LoadedPDEDomain Configured Summary ====================\n";
        std::cout << "Data dir          : " << datadir << "\n";
        std::cout << "test_func         : " << test_func << "\n";
        std::cout << "pde_problem       : " << pde_problem << "\n";
        std::cout << "bnd_typ           : " << bnd_typ << "\n";
        std::cout << "point_sampling    : " << point_sampling << "\n";
        std::cout << "input_norm_type   : " << input_norm_type << "\n";
        std::cout << "dim               : " << dim << "\n";
        std::cout << "Ncol/Nbnd/Ntest/Nic: " << Ncol << "/" << Nbnd << "/" << Ntest << "/" << Nic << "\n";
        std::cout << "fold_id           : " << fold_id << "\n";
        std::cout << "homogeneous_pde   : " << homogeneous_pde << "\n";
        std::cout << "initial_cond      : " << initial_cond << "\n";
        std::cout << "device            : " << device_ << "\n";
        std::cout << "dtype             : " << dtype_ << "\n";

        std::cout << "domain_bounds     : ";
        if (domain_bounds_.empty()) {
            std::cout << "(empty)\n";
        } else {
            for (size_t i = 0; i < domain_bounds_.size(); ++i) {
                if (domain_bounds_[i].size() >= 2) {
                    std::cout << "d" << i << "=[" << domain_bounds_[i][0] << "," << domain_bounds_[i][1] << "]";
                } else {
                    std::cout << "d" << i << "=[?]";
                }
                if (i + 1 < domain_bounds_.size()) std::cout << ", ";
            }
            std::cout << "\n";
        }

        std::cout << "\n[Loaded Data Tensors] count=" << data.size() << "\n";
        for (const auto& entry : data) {
            const std::string& name = entry.first;
            const torch::Tensor& T = entry.second;
            std::cout << "  - " << name
                      << " | sizes=" << T.sizes()
                      << " | dtype=" << T.dtype()
                      << " | device=" << T.device()
                      << " | requires_grad=" << T.requires_grad();
            if (T.defined() && T.numel() > 0) {
                std::cout << " | min=" << torch::min(T).item<double>()
                          << " | max=" << torch::max(T).item<double>();
            }
            std::cout << "\n";
        }

        std::cout << "\n[Input Normalization Stats]\n";
        std::cout << "  mu    : " << formatTensorValues(mu) << "\n";
        std::cout << "  sigma : " << formatTensorValues(sigma) << "\n";


        std::cout << "\n[Batch State]\n";
        std::cout << "  abatchhasbeenset : " << abatchhasbeenset << "\n";
        if (abatchhasbeenset && batch_indices.defined()) {
            std::cout << "  batch_indices sizes: " << batch_indices.sizes() << "\n";
            if (XcolTrain_batch.defined()) {
                std::cout << "  XcolTrain_batch sizes: " << XcolTrain_batch.sizes() << "\n";
            }
            if (f_train_batch.defined()) {
                std::cout << "  f_train_batch sizes  : " << f_train_batch.sizes() << "\n";
            }
            std::cout << "  basis_batch count    : " << basis_batch.size() << "\n";
            for (const auto& entry : basis_batch) {
                std::cout << "    * " << entry.first << " -> " << entry.second.sizes() << "\n";
            }
        }
        std::cout << "=========================================================================\n";
    }

    int getNcol()            { return requireData("XcolTrain").sizes()[0]; }

    torch::Tensor& getInputNormMean()    { return mu; }
    torch::Tensor& getInputNormStd() { return sigma; }

    torch::Device getDevice() { return device_; }
    torch::Dtype getDtype()   { return dtype_;  } 


    void clearBatch() {
        abatchhasbeenset = false;
        batch_indices = torch::Tensor();
        XcolTrain_batch = torch::Tensor();
        f_train_batch = torch::Tensor();
        u_train_batch = torch::Tensor();
        basis_batch.clear();
    }

    void setBatchIndices(const torch::Tensor& idx) {
        TORCH_CHECK(idx.defined(), "Batch indices must be defined.");
        batch_indices = idx;
        abatchhasbeenset = true;

        XcolTrain_batch = data.at("XcolTrain").index({idx}).contiguous();
        if (pde_problem == "none") {
            // Regression: uTrain holds the targets aligned with XcolTrain.
            u_train_batch = data.at("uTrain").index({idx}).contiguous();
        } else if (!homogeneous_pde) {
            // Forward PDE: fTrain holds the forcing aligned with XcolTrain.
            // (uTrain holds boundary values there and is not batched.)
            f_train_batch = data.at("fTrain").index({idx}).contiguous();
        }

        if (polybasishasbeenset) {
            auto slice = [&](const std::string& key) {
                if (basis.count(key)) {
                    basis_batch[key] = basis[key].index({idx}).contiguous();
                }
            };
            slice("P_col");
            slice("K_col");
            slice("P_col_dx");
            slice("P_col_dy");
            slice("P_col_dxx");
            slice("P_col_dyy");
            slice("P_col_dxxx");
            slice("P_col_dxxxx");
            slice("P_pde");
        }
    }

    void setRandomCollocationBatch(int batch_size, bool shuffle=true) {
        auto N = requireData("XcolTrain").size(0);
        if (batch_size <= 0 || batch_size >= N) {
            clearBatch();
            return;
        }
        auto opts = torch::TensorOptions().dtype(torch::kLong).device(requireData("XcolTrain").device());
        auto idx = torch::arange(N, opts);
        if (shuffle) {
            idx = idx.index({torch::randperm(N, opts)});
        }
        idx = idx.index({torch::indexing::Slice(0, batch_size)});
        setBatchIndices(idx);
    }

    // Pass has_derivative_bases=false when `basis` holds value bases only (naive PANN).
    void setPolyBasis(std::map<std::string, torch::Tensor> basis, bool has_derivative_bases = true) {
        has_derivative_bases_ = has_derivative_bases;
        this->basis=std::move(basis);
        TORCH_CHECK(this->basis.count("P_col"), "P_col basis is required.");
        TORCH_CHECK(this->basis["P_col"].sizes().size() == 2,
                    "P_col basis must be 2D [N, nPoly].");
        nPoly_ = static_cast<int>(this->basis["P_col"].size(1));

        for (auto& entry : this->basis) {
            auto& P = entry.second;
            P.set_requires_grad(false);
        }

        polybasishasbeenset=true;
        printPolynomialBasisInfo();
    }

    void setBasisIndices(torch::Tensor basis_indices) {
        basis_indices_ = std::move(basis_indices).to(torch::kLong).contiguous();
    }

    int savePolyBasisBundle(const std::string& filename,
                            bool poly_precond = false,
                            int ell = -1,
                            int seed = -1) const {
        TORCH_CHECK(polybasishasbeenset, "savePolyBasisBundle() requires polynomial bases to be configured.");

        auto to_cpu_tensor = [](const torch::Tensor& t) {
            return t.detach().cpu().contiguous();
        };

        c10::Dict<std::string, torch::Tensor> bundle;
        auto put = [&](const std::string& key, torch::Tensor value) {
            bundle.insert(key, std::move(value));
        };
        for (const auto& entry : data) {
            put("data/" + entry.first, to_cpu_tensor(entry.second));
        }
        for (const auto& entry : basis) {
            put("basis/" + entry.first, to_cpu_tensor(entry.second));
        }

        if (basis_indices_.defined()) {
            put("meta/basis_indices", to_cpu_tensor(basis_indices_));
        }

        put("meta/dim", torch::tensor({dim}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/Ncol", torch::tensor({Ncol}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/Nbnd", torch::tensor({Nbnd}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/Ntest", torch::tensor({Ntest}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/Nic", torch::tensor({Nic}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/fold_id", torch::tensor({fold_id}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/nPoly", torch::tensor({nPoly_}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/homogeneous_pde", torch::tensor({homogeneous_pde ? 1 : 0}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/initial_cond", torch::tensor({initial_cond ? 1 : 0}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/poly_precond", torch::tensor({poly_precond ? 1 : 0}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/ell", torch::tensor({ell}, torch::TensorOptions().dtype(torch::kInt64)));
        put("meta/seed", torch::tensor({seed}, torch::TensorOptions().dtype(torch::kInt64)));

        if (!domain_bounds_.empty()) {
            std::vector<float> flat_bounds;
            flat_bounds.reserve(domain_bounds_.size() * 2);
            for (const auto& bounds : domain_bounds_) {
                TORCH_CHECK(bounds.size() == 2, "Each domain bound entry must have size 2.");
                flat_bounds.push_back(static_cast<float>(bounds[0]));
                flat_bounds.push_back(static_cast<float>(bounds[1]));
            }
            put("meta/domain_bounds",
                torch::tensor(flat_bounds, torch::TensorOptions().dtype(torch::kFloat32))
                    .view({static_cast<long>(domain_bounds_.size()), 2}));
        }

        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        auto bytes = torch::pickle_save(bundle);
        std::ofstream out(filename, std::ios::binary);
        TORCH_CHECK(out.is_open(), "Failed to open polynomial basis bundle file for writing: ", filename);
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        out.close();
        std::cout << "Polynomial basis bundle has been saved to " << filename << "\n";
        return 0;
    }

    void recomputePolyPreconditionersFromActiveMask(const torch::Tensor& active_basis_mask) {
        TORCH_CHECK(polybasishasbeenset,
                    "recomputePolyPreconditionersFromActiveMask() requires polynomial bases to be configured.");

        auto recompute_pair = [&](const std::string& p_key, const std::string& k_key) {
            auto p_it = basis.find(p_key);
            auto k_it = basis.find(k_key);
            if (p_it == basis.end() || k_it == basis.end()) {
                return;
            }
            auto K = computePreconditionerFromActiveBasis(p_it->second, active_basis_mask)
                        .detach()
                        .contiguous();
            K.set_requires_grad(false);
            k_it->second = std::move(K);
            if (abatchhasbeenset && batch_indices.defined()) {
                basis_batch[k_key] = k_it->second.index({batch_indices}).contiguous();
            }
        };

        recompute_pair("P_col", "K_col");
        recompute_pair("P_ic", "K_ic");
        recompute_pair("P_bnd", "K_bnd");
        recompute_pair("P_bnd_min", "K_bnd_min");
        recompute_pair("P_bnd_max", "K_bnd_max");
    }

    BndInputs getBndData() {
        BndInputs inputs;
        const std::string key = "P_bnd";
        const std::string k_key = "K_bnd";
        const std::string* k_ptr = nullptr;
        if (polybasishasbeenset && lookupBasis(k_key) != nullptr) {
            k_ptr = &k_key;
        }
        fillDataInputs(inputs.data, &requireData("XbndTrain"), &key, k_ptr);
        inputs.u = &requireData("uTrain");  // for a PDE, uTrain is the Dirichlet boundary values
        return inputs;
    }

    BndInputs getBndData_A() {
        BndInputs inputs;
        const std::string key = "P_bnd_min";
        const std::string k_key = "K_bnd_min";
        const std::string* k_ptr = nullptr;
        if (polybasishasbeenset && lookupBasis(k_key) != nullptr) {
            k_ptr = &k_key;
        }
        fillDataInputs(inputs.data, &requireData("XbndTrainMin"), &key, k_ptr);

        if (bnd_typ=="periodic") {
            inputs.periodic_deriv_dims = getPeriodicDerivativeDims();
        }
        if (polybasishasbeenset && has_derivative_bases_ && bnd_typ=="periodic") {
            // One derivative basis per periodic dimension; all are required.
            for (int deriv_dim : inputs.periodic_deriv_dims) {
                inputs.periodic_P_dx.push_back(requireBasis("P_bnd_min_d" + std::to_string(deriv_dim)));
            }
        }
        return inputs;
    }

    BndInputs getBndData_B() {
        BndInputs inputs;
        const std::string key = "P_bnd_max";
        const std::string k_key = "K_bnd_max";
        const std::string* k_ptr = nullptr;
        if (polybasishasbeenset && lookupBasis(k_key) != nullptr) {
            k_ptr = &k_key;
        }
        fillDataInputs(inputs.data, &requireData("XbndTrainMax"), &key, k_ptr);

        if (bnd_typ=="periodic") {
            inputs.periodic_deriv_dims = getPeriodicDerivativeDims();
        }
        if (polybasishasbeenset && has_derivative_bases_ && bnd_typ=="periodic") {
            // One derivative basis per periodic dimension; all are required.
            for (int deriv_dim : inputs.periodic_deriv_dims) {
                inputs.periodic_P_dx.push_back(requireBasis("P_bnd_max_d" + std::to_string(deriv_dim)));
            }
        }
        return inputs;
    }

    ICInputs getICData() {
        ICInputs inputs;
        const std::string key = "P_ic";
        const std::string k_key = "K_ic";
        const std::string* k_ptr = nullptr;
        if (polybasishasbeenset && lookupBasis(k_key) != nullptr) {
            k_ptr = &k_key;
        }
        fillDataInputs(inputs.data, &requireData("XicTrain"), &key, k_ptr);
        inputs.u = &requireData("uicTrain");
        return inputs;
    }

    PDEInputs getPDEData() {
        PDEInputs inputs;
        const std::string key = "P_col";
        const std::string k_key = "K_col";
        const std::string* k_ptr = nullptr;
        if (polybasishasbeenset && lookupBasis(k_key) != nullptr) {
            k_ptr = &k_key;
        }
        fillDataInputs(inputs.data, &getColNodes(), &key, k_ptr);

        if (!homogeneous_pde) inputs.f = &getPDESolution();

        fillPDEBasisInputs(inputs);

        return inputs;
    }

    TestInputs getTestData() {
        TestInputs inputs;
        const std::string key = "P_test";
        fillDataInputs(inputs.data, &requireData("XTest"), &key);
        inputs.u = &requireData("uTest");
        return inputs;
    }

    TrainInputs getTrainData() {
        TrainInputs inputs;
        const std::string key = "P_col";
        const std::string k_key = "K_col";
        const std::string* k_ptr = nullptr;
        if (polybasishasbeenset && lookupBasis(k_key) != nullptr) {
            k_ptr = &k_key;
        }
        // Collocation inputs, basis, K and targets all come from the current batch
        // when one is set, so they stay row-aligned.
        fillDataInputs(inputs.data, &getColNodes(), &key, k_ptr);
        // For regression, uTrain is the targets at XcolTrain (for a PDE it is the boundary values).
        inputs.u = abatchhasbeenset ? &u_train_batch : &requireData("uTrain");
        return inputs;
    }

    torch::Tensor& getColNodes() {
        if (abatchhasbeenset) return XcolTrain_batch;
        return requireData("XcolTrain");
    }

    torch::Tensor& getPDESolution() {
        if (abatchhasbeenset) return f_train_batch;
        return requireData("fTrain");
    }

    torch::Tensor& getBndNodes()             { return requireData("XbndTrain"); }
    torch::Tensor& getBndNodesA()            { return requireData("XbndTrainMin"); }
    torch::Tensor& getBndNodesB()            { return requireData("XbndTrainMax"); }
    torch::Tensor& getICNodes()              { return requireData("XicTrain");  }
    torch::Tensor& getTestingNodes()         { return requireData("XTest");     }

    torch::Tensor& getBndSolution()          { return requireData("uTrain"); }  // Dirichlet values (PDE only)
    torch::Tensor& getTestingSolution()      { return requireData("uTest"); }

    int getNPoly() const {
        TORCH_CHECK(polybasishasbeenset,
                    "getNPoly() requires polynomial basis to be set first.");
        TORCH_CHECK(nPoly_ > 0,
                    "getNPoly() expected nPoly_ > 0 after setPolyBasis().");
        return nPoly_;
    }

    const torch::Tensor& getBasisIndices() const { return basis_indices_; }


    // Inserts or replaces a domain tensor without loading files (used in tests).
    void setDataForTesting(const std::string& key, torch::Tensor tensor) { data[key] = std::move(tensor); }

    void updateICDataForTesting(torch::Tensor XicTrain) {  // used in tests
        XicTrain.set_requires_grad(true);
        data["XicTrain"]=XicTrain;
    }

    void updateICSolnForTesting(torch::Tensor uic_pred) { // used in tests
        uic_pred.set_requires_grad(false);  // a target, like the loaded uicTrain
        data["uicTrain"]=uic_pred;
    }

    int dim;
    std::string pde_problem, bnd_typ;
    bool homogeneous_pde, initial_cond;
    std::vector<std::vector<double>> domain_bounds_;

};

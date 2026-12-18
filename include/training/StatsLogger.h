#pragma once
#include <stdexcept>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <limits>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#include <functional>
#include "models/CustomNet.h"
#include "utils/Metrics.h"
#include "models/PolyLayer.h"
#include "models/PolyNet.h"

template<typename ModelType>
class StatsLogger {
public:
    StatsLogger(const TrainingConfig& args,
                LoadedPDEDomain* domain,
                ModelType* model)
        : args_(args), domain_(domain), model_(model) {}

    using TensorFn = std::function<torch::Tensor()>;

    void printStats(std::map<std::string, torch::Tensor>& losses_dict,
                    int epoch,
                    float& total_compute_time,
                    float& total_wall_time,
                    float lambda_res,
                    float lambda_bnd,
                    float lambda_ic,
                    double current_lr,
                    bool solvingpde,
                    bool verbose,
                    bool print_model_trn_info) {
        if (solvingpde) {
            printPDEStats(losses_dict, epoch, total_compute_time, total_wall_time, lambda_res, lambda_bnd, lambda_ic,
                          current_lr, verbose, print_model_trn_info);
        } else {
            printRegressionStats(losses_dict, epoch, total_compute_time, total_wall_time, current_lr, verbose, print_model_trn_info);
        }
    }


    void saveStats(std::string filename_root, std::string datadir, bool regressionStats=false) {
        std::string filename = datadir+"stats/stats_"+filename_root+".txt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());

        // Open the file for writing
        std::ofstream outFile(filename);

        // Check if the file was successfully opened
        if (!outFile.is_open()) {
            throw std::runtime_error("Could not open stats file for writing: " + filename);
        }

        outFile << "TEST_ERRORS" << std::endl;
        writeVector(outFile, test_errors);

        outFile << "\nTRAIN_LOSSES" << std::endl;
        writeVector(outFile, train_losses);

        outFile << "\nTRAIN_TIMES" << std::endl;
        writeVector(outFile, train_times);

        outFile << "\nTRAIN_WALL_TIMES" << std::endl;
        writeVector(outFile, train_wall_times);

        if (basis_setup_ms_ >= 0.0) {  // polynomial models only
            outFile << "\nBASIS_SETUP_TIME" << std::endl << basis_setup_ms_ << std::endl;
        }

        outFile << "\nTRAIN_ITERS" << std::endl;
        writeVector(outFile, iters);

        writePolynomialCoefficientSection(outFile);
        writeNeuralCoefficientSection(outFile);

        if (regressionStats==false) {
            outFile << "\nPDE_LOSSES" << std::endl;
            writeVector(outFile, train_pde_losses);

            outFile << "\nBND_LOSSES" << std::endl;
            writeVector(outFile, train_bnd_losses);

            outFile << "\nIC_LOSSES" << std::endl;
            writeVector(outFile, train_ic_losses);

            outFile << "\nLAMBDA_RES" << std::endl;
            writeVector(outFile, train_lambda_res);

            outFile << "\nLAMBDA_BND" << std::endl;
            writeVector(outFile, train_lambda_bnds);

            outFile << "\nLAMBDA_IC" << std::endl;
            writeVector(outFile, train_lambda_ics);
        }

        outFile.close();
        if (!outFile) throw std::runtime_error("Failed writing stats file: " + filename);
        std::cout << "Data has been written to " << filename << std::endl;
    }

    void addTestPrediction(std::string epochname) {
        std::cout<<"Adding to test_predictions. epochname="<<epochname<<"\n";
        auto preds = getTestPredictionMap(epochname);
        test_predictions.insert(preds.begin(), preds.end());
    }

    void savePDEPredictions(std::string pde_problem, std::string filename_root, std::string datadir) {
        (void)pde_problem;
        std::string filename = datadir+"predictions/predictions_u_"+filename_root+".pt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        addTestPrediction("finalprediction"); // final prediction
        saveTensorMap(test_predictions, filename);
        std::cout<<"PDE Solutions have been written to "<<filename<<"\n";
    }

    void saveRgrPredictions(std::string filename_root, std::string datadir) {
        std::string filename = datadir+"predictions/predictions_u_"+filename_root+".pt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        auto preds = getTestPredictionMap("finalprediction");
        saveTensorMap(preds, filename);
        std::cout<<"Regression Solutions have been written to "<<filename<<"\n";
    }

    void saveCoefficientBundle(std::string filename_root, std::string datadir) {
        std::map<std::string, torch::Tensor> bundle;

        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            bundle["poly_coeffs"] = const_cast<ModelType*>(model_)->getBasisCoeffs().detach().cpu();
            if (domain_->getBasisIndices().defined() && domain_->getBasisIndices().numel() > 0) {
                bundle["basis_indices"] = domain_->getBasisIndices().detach().cpu();
            }
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            bundle["poly_coeffs"] = const_cast<ModelType*>(model_)->getPolyBasisCoeffs().detach().cpu();
            bundle["neural_coeffs"] = const_cast<ModelType*>(model_)->getNNetBasisCoeffs().detach().cpu();
            if (domain_->getBasisIndices().defined() && domain_->getBasisIndices().numel() > 0) {
                bundle["basis_indices"] = domain_->getBasisIndices().detach().cpu();
            }
        } else {
            return;  // the neural net has no polynomial coefficients
        }

        std::string filename = datadir + "coefficients/coefficients_" + filename_root + ".pt";
        std::filesystem::create_directories(std::filesystem::path(filename).parent_path());
        saveTensorMap(bundle, filename);
        std::cout << "Coefficient bundle has been written to " << filename << "\n";
    }

    // Milliseconds spent building the polynomial bases, before training (not in TRAIN_TIMES).
    void setBasisSetupTime(double ms) { basis_setup_ms_ = ms; }

    // The vectors are filled only at print intervals and at the last epoch, so a run that stops
    // early (non-finite loss) can have none: report NaN and iteration -1 rather than reading
    // past an empty vector.
    double getFinalError()     { return lastOrNaN(test_errors); }
    double getFinalLoss()      { return lastOrNaN(train_losses); }
    double getFinalTrainTime() { return lastOrNaN(train_times); }
    double getFinalWallTime()  { return lastOrNaN(train_wall_times); }
    int getFinalIter()         { return iters.empty() ? -1 : static_cast<int>(iters.back()); }

private:
    const TrainingConfig& args_;
    LoadedPDEDomain* domain_;
    ModelType* model_;
    double basis_setup_ms_ = -1.0;

    std::vector<double> test_errors, train_losses;
    std::vector<double> iters, train_times, train_wall_times;
    std::vector<float> train_pde_losses, train_bnd_losses, train_ic_losses;
    std::vector<float> train_lambda_bnds, train_lambda_res, train_lambda_ics;

    template <typename T>
    static double lastOrNaN(const std::vector<T>& v) {
        return v.empty() ? std::numeric_limits<double>::quiet_NaN() : static_cast<double>(v.back());
    }
    std::map<std::string, torch::Tensor> test_predictions;

    // Stored as float, as before; relativeL2Error rounds the same way for float tensors.
    float computeRelativeL2Error(const torch::Tensor& pred, const torch::Tensor& truth) const {
        return static_cast<float>(relativeL2Error(pred, truth));
    }

    void printPDEStats(std::map<std::string, torch::Tensor>& losses_dict,
                       int epoch,
                       float& total_compute_time,
                       float& total_wall_time,
                       float lambda_res,
                       float lambda_bnd,
                       float lambda_ic,
                       double current_lr,
                       bool verbose,
                       bool print_model_trn_info) {
        torch::Tensor u_test      = domain_->getTestingSolution();
        torch::Tensor u_pred_test = getTestPred();
        float tst_l2err = computeRelativeL2Error(u_pred_test, u_test);

        torch::Tensor train_loss = losses_dict["total_loss"];

        if (verbose) {
            const std::string GREEN = "\033[32m";
            const std::string RESET = "\033[0m";

            std::cout << GREEN;
            printHeader(epoch, tst_l2err, current_lr, total_compute_time, total_wall_time);
            printLossSummary(losses_dict, lambda_res, lambda_bnd, lambda_ic, true);
            printActiveBasisSummary();
            std::cout << "\n";
            if (print_model_trn_info) {
                std::cout << "[Model Training Info]\n";
                model_->printTrainingInfo();
                printTopPolynomialCoefficients();
                printTopNeuralCoefficients();
            }
            std::cout << RESET;
            std::cout << std::flush;
        }

        for (const auto& entry : losses_dict) {
            if (entry.first == "pde_loss") {
                train_pde_losses.push_back(entry.second.item<float>());
                if (args_.reglr_args.loss_reweight_scheme != "none")
                    train_lambda_res.push_back(lambda_res);
            } else if (entry.first == "bnd_loss") {
                train_bnd_losses.push_back(entry.second.item<float>());
                if (args_.reglr_args.loss_reweight_scheme != "none")
                    train_lambda_bnds.push_back(lambda_bnd);
            } else if (entry.first == "ic_loss") {
                train_ic_losses.push_back(entry.second.item<float>());
                if (args_.reglr_args.loss_reweight_scheme != "none")
                    train_lambda_ics.push_back(lambda_ic);
            }
        }

        train_losses.push_back(train_loss.item<float>());
        test_errors.push_back(tst_l2err);
        train_times.push_back(total_compute_time);
        train_wall_times.push_back(total_wall_time);
        iters.push_back(epoch);
    }

    void printRegressionStats(std::map<std::string, torch::Tensor>& losses_dict,
                              int epoch,
                              float& total_compute_time,
                              float& total_wall_time,
                              double current_lr,
                              bool verbose,
                              bool print_model_trn_info) {

        torch::Tensor u_test = domain_->getTestingSolution();
        torch::Tensor u_pred_test = getTestPred();
        float tst_l2err = computeRelativeL2Error(u_pred_test, u_test);

        torch::Tensor train_loss = losses_dict["total_loss"];

        if (verbose) {
            const std::string GREEN = "\033[32m";
            const std::string RESET = "\033[0m";

            std::cout << GREEN;
            printHeader(epoch, tst_l2err, current_lr, total_compute_time, total_wall_time);
            printLossSummary(losses_dict, 0.0f, 0.0f, 0.0f, false);
            printActiveBasisSummary();
            std::cout << "\n";
            if (print_model_trn_info) {
                std::cout << "[Model Training Info]\n";
                model_->printTrainingInfo();
                printTopPolynomialCoefficients();
                printTopNeuralCoefficients();
            }
            std::cout << RESET;
            std::cout << std::flush;
        }

        train_losses.push_back(train_loss.item<float>());
        test_errors.push_back(tst_l2err);
        train_times.push_back(total_compute_time);
        train_wall_times.push_back(total_wall_time);
        iters.push_back(epoch);
    }

    std::string formatValue(double value, int precision = 4) const {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(precision) << value;
        return oss.str();
    }

    std::string formatValueFullPrecision(double value) const {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
        return oss.str();
    }

    struct PolynomialCoefficientEntry {
        int64_t basis_index = -1;
        double coeff = 0.0;
        double abs_coeff = 0.0;
        std::vector<int64_t> degrees;
    };

    struct CoefficientEntry {
        int64_t basis_index = -1;
        double coeff = 0.0;
        double abs_coeff = 0.0;
    };

    std::vector<PolynomialCoefficientEntry> collectTopPolynomialCoefficients(int max_entries = 8,
                                                                             double min_abs_value = 1e-12) const {
        const auto& basis_indices = domain_->getBasisIndices();
        if (!basis_indices.defined() || basis_indices.numel() == 0) {
            return {};
        }
        TORCH_CHECK(basis_indices.dim() == 2,
                    "Expected basis_indices to have shape [nPoly, dim], got dim=",
                    basis_indices.dim());

        torch::Tensor coeffs;
        std::string label;
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            coeffs = const_cast<ModelType*>(model_)->getBasisCoeffs().reshape({-1}).detach().cpu();
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            coeffs = const_cast<ModelType*>(model_)->getPolyBasisCoeffs().reshape({-1}).detach().cpu();
        } else {
            return {};
        }

        TORCH_CHECK(coeffs.numel() == basis_indices.size(0),
                    "Coefficient count (", coeffs.numel(),
                    ") does not match basis index count (", basis_indices.size(0), ").");

        auto abs_coeffs = coeffs.abs();
        auto sorted = torch::argsort(abs_coeffs, /*dim=*/0, /*descending=*/true).to(torch::kCPU);
        std::vector<PolynomialCoefficientEntry> entries;
        for (int64_t rank = 0; rank < sorted.numel() && static_cast<int>(entries.size()) < max_entries; ++rank) {
            const int64_t idx = sorted[rank].item<int64_t>();
            const double coeff = coeffs[idx].item<double>();
            if (std::abs(coeff) < min_abs_value) {
                break;
            }
            PolynomialCoefficientEntry entry;
            entry.basis_index = idx;
            entry.coeff = coeff;
            entry.abs_coeff = std::abs(coeff);
            for (int64_t d = 0; d < basis_indices.size(1); ++d) {
                entry.degrees.push_back(basis_indices.index({idx, d}).item<int64_t>());
            }
            entries.push_back(std::move(entry));
        }
        return entries;
    }

    std::string getPolynomialCoefficientLabel() const {
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            return "PolyLayer Active Polynomial Coefficients";
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            return "PolyNet Active Polynomial Coefficients";
        }
        return "";
    }

    std::string formatDegreeTuple(const std::vector<int64_t>& degrees) const {
        std::ostringstream oss;
        oss << "(";
        for (size_t i = 0; i < degrees.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << degrees[i];
        }
        oss << ")";
        return oss.str();
    }

    void printTopPolynomialCoefficients(int max_entries = 8, double min_abs_value = 1e-12) const {
        const auto label = getPolynomialCoefficientLabel();
        if (label.empty()) {
            return;
        }
        const auto entries = collectTopPolynomialCoefficients(max_entries, min_abs_value);
        if (!domain_->getBasisIndices().defined() || domain_->getBasisIndices().numel() == 0) {
            return;
        }

        std::cout << "\n[" << label << "]\n";
        if (entries.empty()) {
            std::cout << "  (no active polynomial coefficients above "
                      << formatValue(min_abs_value) << ")\n";
            return;
        }

        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& entry = entries[i];
            std::cout << "  [" << i << "] idx=" << entry.basis_index
                      << " | coeff=" << formatValue(entry.coeff)
                      << " | abs=" << formatValue(entry.abs_coeff)
                      << " | degrees=" << formatDegreeTuple(entry.degrees) << "\n";
        }
    }

    void writePolynomialCoefficientSection(std::ostream& out,
                                           int max_entries = std::numeric_limits<int>::max(),
                                           double min_abs_value = 1e-12) const {
        const auto label = getPolynomialCoefficientLabel();
        if (label.empty()) {
            return;
        }
        out << "\nPOLYNOMIAL_COEFFICIENTS" << std::endl;
        out << label << std::endl;
        const auto entries = collectTopPolynomialCoefficients(max_entries, min_abs_value);
        if (entries.empty()) {
            out << "(no active polynomial coefficients above "
                << formatValue(min_abs_value) << ")" << std::endl;
            return;
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& entry = entries[i];
            out << "[" << i << "] idx=" << entry.basis_index
                << " | coeff=" << formatValueFullPrecision(entry.coeff)
                << " | abs=" << formatValueFullPrecision(entry.abs_coeff)
                << " | degrees=" << formatDegreeTuple(entry.degrees) << std::endl;
        }
    }

    std::vector<CoefficientEntry> collectTopNeuralCoefficients(int max_entries = 8,
                                                               double min_abs_value = 1e-12) const {
        torch::Tensor coeffs;
        if constexpr (std::is_same_v<ModelType, VanillaNeuralNetImpl>) {
            coeffs = const_cast<ModelType*>(model_)->getBasisCoeffs().reshape({-1}).detach().cpu();
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            coeffs = const_cast<ModelType*>(model_)->getNNetBasisCoeffs().reshape({-1}).detach().cpu();
        } else {
            return {};
        }

        auto abs_coeffs = coeffs.abs();
        auto sorted = torch::argsort(abs_coeffs, /*dim=*/0, /*descending=*/true).to(torch::kCPU);
        std::vector<CoefficientEntry> entries;
        for (int64_t rank = 0; rank < sorted.numel() && static_cast<int>(entries.size()) < max_entries; ++rank) {
            const int64_t idx = sorted[rank].item<int64_t>();
            const double coeff = coeffs[idx].item<double>();
            if (std::abs(coeff) < min_abs_value) {
                break;
            }
            entries.push_back(CoefficientEntry{idx, coeff, std::abs(coeff)});
        }
        return entries;
    }

    std::string getNeuralCoefficientLabel() const {
        if constexpr (std::is_same_v<ModelType, VanillaNeuralNetImpl>) {
            return "NeuralNet Active Final-Layer Coefficients";
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            return "PolyNet Active Neural Final-Layer Coefficients";
        }
        return "";
    }

    void printTopNeuralCoefficients(int max_entries = 8, double min_abs_value = 1e-12) const {
        const auto label = getNeuralCoefficientLabel();
        if (label.empty()) {
            return;
        }
        const auto entries = collectTopNeuralCoefficients(max_entries, min_abs_value);
        std::cout << "\n[" << label << "]\n";
        if (entries.empty()) {
            std::cout << "  (no active neural coefficients above "
                      << formatValue(min_abs_value) << ")\n";
            return;
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& entry = entries[i];
            std::cout << "  [" << i << "] idx=" << entry.basis_index
                      << " | coeff=" << formatValue(entry.coeff)
                      << " | abs=" << formatValue(entry.abs_coeff) << "\n";
        }
    }

    void printActiveBasisSummary() const {
        if constexpr (std::is_same_v<ModelType, VanillaPolyLayerImpl>) {
            auto& poly_mask = const_cast<ModelType*>(model_)->getBasisSelection();
            const int64_t active = poly_mask.sum().template item<int64_t>();
            const int64_t total = poly_mask.numel();
            std::cout << " | [pl: " << active << "/" << total << "] ";
        } else if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            auto& poly_mask = const_cast<ModelType*>(model_)->getPolyBasisSelection();
            auto& nn_mask = const_cast<ModelType*>(model_)->getNNBasisSelection();
            const int64_t poly_active = poly_mask.sum().template item<int64_t>();
            const int64_t poly_total = poly_mask.numel();
            const int64_t nn_active = nn_mask.sum().template item<int64_t>();
            const int64_t nn_total = nn_mask.numel();
            std::cout << " | [pl: " << poly_active << "/" << poly_total
                      << "  nn: " << nn_active << "/" << nn_total << "] ";
        }
    }

    void writeNeuralCoefficientSection(std::ostream& out,
                                       int max_entries = std::numeric_limits<int>::max(),
                                       double min_abs_value = 1e-12) const {
        const auto label = getNeuralCoefficientLabel();
        if (label.empty()) {
            return;
        }
        out << "\nNEURAL_COEFFICIENTS" << std::endl;
        out << label << std::endl;
        const auto entries = collectTopNeuralCoefficients(max_entries, min_abs_value);
        if (entries.empty()) {
            out << "(no active neural coefficients above "
                << formatValue(min_abs_value) << ")" << std::endl;
            return;
        }
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& entry = entries[i];
            out << "[" << i << "] idx=" << entry.basis_index
                << " | coeff=" << formatValueFullPrecision(entry.coeff)
                << " | abs=" << formatValueFullPrecision(entry.abs_coeff) << std::endl;
        }
    }

    void printHeader(int epoch,
                     float tst_l2err,
                     double current_lr,
                     float total_compute_time,
                     float total_wall_time) const {
        std::cout << "Epoch " << epoch
                  << "  |  test_l2error: " << formatValue(tst_l2err)
                  << "  |  lr: " << formatValue(current_lr)
                  << "  |  compute: "
                  << formatValue(total_compute_time / 60000.0f) << " min"
                  << "  |  wall: "
                  << formatValue(total_wall_time / 60000.0f) << " min";
    }

    void printLossSummary(const std::map<std::string, torch::Tensor>& losses_dict,
                          float lambda_res,
                          float lambda_bnd,
                          float lambda_ic,
                          bool include_lambdas) const {
        for (const auto& entry : losses_dict) {
            std::cout << "  | " << entry.first << ": " << formatValue(entry.second.item<double>());

            if (include_lambdas) {
                if (entry.first == "pde_loss") {
                    std::cout << "  (lambda_res: " << formatValue(lambda_res) << ") ";
                } else if (entry.first == "bnd_loss") {
                    std::cout << "  (lambda_bnd: " << formatValue(lambda_bnd) << ") ";
                } else if (entry.first == "ic_loss") {
                    std::cout << "  (lambda_ic: " << formatValue(lambda_ic) << ") ";
                }
            }
        }
    }

    torch::Tensor getTestPred() {
        torch::NoGradGuard no_grad;
        const bool was_training = model_->is_training();
        model_->eval();
        TestInputs TEST_DATA = domain_->getTestData();
        if (TEST_DATA.data.P.basis != nullptr) {
            TORCH_CHECK(torch::isfinite(*TEST_DATA.data.P.basis).all().item<bool>(),
                        "getTestPred(): test basis contains NaN/Inf.");
        }
        torch::Tensor upred  = model_->forward(TEST_DATA.data).detach();
        if (!torch::isfinite(upred).all().item<bool>()) {
            bool has_nonfinite_param = false;
            for (const auto& kv : model_->named_parameters()) {
                const auto& t = kv.value();
                if (t.defined() && !torch::isfinite(t).all().item().toBool()) {
                    has_nonfinite_param = true;
                    break;
                }
            }

            if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
                auto poly_pred = model_->forwardPolyOnly(TEST_DATA.data).detach();
                auto nn_pred = model_->forwardNeuralOnly(TEST_DATA.data).detach();
                const bool poly_finite = torch::isfinite(poly_pred).all().item().toBool();
                const bool nn_finite = torch::isfinite(nn_pred).all().item().toBool();
                TORCH_CHECK(false,
                            "getTestPred(): model prediction contains NaN/Inf (branch diagnostics: ",
                            "poly_nonfinite=", (!poly_finite),
                            ", nn_nonfinite=", (!nn_finite),
                            ", nonfinite_params=", has_nonfinite_param, ").");
            } else {
                TORCH_CHECK(false,
                            "getTestPred(): model prediction contains NaN/Inf (nonfinite_params=",
                            has_nonfinite_param, ").");
            }
        }
        if (was_training) model_->train();
        return upred;
    }

    std::map<std::string, torch::Tensor> getTestPredictionMap(const std::string& prefix) {
        torch::NoGradGuard no_grad;
        const bool was_training = model_->is_training();
        model_->eval();

        TestInputs TEST_DATA = domain_->getTestData();
        if (TEST_DATA.data.P.basis != nullptr) {
            TORCH_CHECK(torch::isfinite(*TEST_DATA.data.P.basis).all().item<bool>(),
                        "getTestPredictionMap(): test basis contains NaN/Inf.");
        }

        std::map<std::string, torch::Tensor> preds;
        auto full_pred = model_->forward(TEST_DATA.data).detach();
        const bool full_pred_finite = torch::isfinite(full_pred).all().item().toBool();
        TORCH_CHECK(full_pred_finite,
                    "getTestPredictionMap(): full model prediction contains NaN/Inf.");
        preds[prefix] = full_pred;

        if constexpr (std::is_same_v<ModelType, VanillaPolyNeuralNetImpl>) {
            auto poly_pred = model_->forwardPolyOnly(TEST_DATA.data).detach();
            auto nn_pred = model_->forwardNeuralOnly(TEST_DATA.data).detach();
            const bool poly_pred_finite = torch::isfinite(poly_pred).all().item().toBool();
            const bool nn_pred_finite = torch::isfinite(nn_pred).all().item().toBool();
            TORCH_CHECK(poly_pred_finite,
                        "getTestPredictionMap(): polynomial branch prediction contains NaN/Inf.");
            TORCH_CHECK(nn_pred_finite,
                        "getTestPredictionMap(): neural branch prediction contains NaN/Inf.");
            preds[prefix + "_poly"] = poly_pred;
            preds[prefix + "_nn"] = nn_pred;
        }

        if (was_training) model_->train();
        return preds;
    }

    template<typename T>
    static void writeVector(std::ostream& out, const std::vector<T>& data) {
        for (const auto& v : data) out << v << std::endl;
    }
};

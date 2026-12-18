#ifndef CUSTOMNETWORK_H
#define CUSTOMNETWORK_H

#include <torch/torch.h>
#include <iostream>
#include <iomanip>
#include <cassert>
#include <memory>
#include <sstream>
#include <vector>
#include <string>

#include "Embedding.h"
#include "FinalLinearLayer.h"
#include "data/DataBundle.h"


/**
 * @brief Abstract base class for custom neural network models.
 *
 * This class extends torch::nn::Module and provides an interface for neural networks
 * with additional functionalities such as normalization,
 * and regularization losses.
 */

class CustomNetwork : public torch::nn::Module {
public:
    /**
     * @brief Construct a new CustomNetwork object.
     */
    CustomNetwork()
        : dataNormStatsSet_(false),
          muSet_(false),
          sigmaSet_(false),
          truncate_(false),
          modelType_("none") {}

    /**
     * @brief Virtual destructor.
     */
    virtual ~CustomNetwork() override = default;

    /**
     * @brief Forward pass using tensor of inputs.
     *
     * The map should include a key (e.g., "Data") that points to the input tensor.
     *
     * @param inputs Tensor pointer.
     * @return torch::Tensor The network's output.
     */
    virtual torch::Tensor forward(const torch::Tensor& inputs) = 0;


    /**
     * @brief Forward pass using structured inputs.
     *
     * Uses optional basis features when provided.
     */
    virtual torch::Tensor forward(const DataInputs& inputs) = 0;

    /**
     * @brief Print training information (e.g., weights and biases).
     */
    virtual void printTrainingInfo() = 0;

    /**
     * @brief Truncate network coefficients.
     */
    virtual void truncateCoeffs() = 0;

    /**
     * @brief Compute the regularization loss for the network.
     *
     * @return torch::Tensor The regularization loss.
     */
    virtual torch::Tensor getRegularizationLoss(const DataInputs& inputs) = 0;
    virtual float getL1RegCoeff() const = 0;
    virtual void setL1RegCoeff(float coeff) = 0;

    /**
     * @brief Normalize an input tensor using stored mean and standard deviation.
     *
     * If normalization statistics have been set, this function returns the normalized
     * tensor. Otherwise, it prints a warning and returns the original tensor.
     *
     * @param X The input tensor.
     * @return torch::Tensor The normalized tensor.
     */
    torch::Tensor normalizeTensor(const torch::Tensor& X) {
        if (input_norm_type_ == "none") {
            return X;
        }
        if (dataNormStatsSet_) {
            return (X - mu_) / sigma_;
        }
        std::cerr << "WARNING: CustomNetwork mu/sigma not initialized.\n";
        return X;
    }

    /**
     * @brief Set the input-normalization mean (computed from the training inputs).
     *
     * @param mu The tensor representing the mean.
     */
    virtual void setInputNormMean(const torch::Tensor& mu) {
        mu_ = mu;
        muSet_ = true;
        dataNormStatsSet_ = (muSet_ && sigmaSet_);
    }

    /**
     * @brief Set the input-normalization standard deviation (computed from the training inputs).
     *
     * @param sigma The tensor representing the standard deviation.
     */
    virtual void setInputNormStd(const torch::Tensor& sigma) {
        sigma_ = sigma;
        sigmaSet_ = true;
        dataNormStatsSet_ = (muSet_ && sigmaSet_);
    }

    /**
     * @brief Get the input-normalization mean.
     *
     * @return const torch::Tensor& The mean tensor.
     */
    const torch::Tensor& getInputNormMean() const {
        if (dataNormStatsSet_) {
            return mu_;
        } else {
            std::cerr << "WARNING: CustomNetwork mu not initialized.\n";
            return mu_; // Note: Returning an uninitialized tensor; consider exception handling.
        }
    }

    /**
     * @brief Get the input-normalization standard deviation.
     *
     * @return const torch::Tensor& The standard deviation tensor.
     */
    const torch::Tensor& getInputNormStd() const {
        if (dataNormStatsSet_) {
            return sigma_;
        } else {
            std::cerr << "WARNING: CustomNetwork sigma not initialized.\n";
            return sigma_; // Note: Returning an uninitialized tensor; consider exception handling.
        }
    }

    void setTruncateModel() {
        this->truncate_=true;
    }

    bool getTruncateModel() const {
        return truncate_;
    }

    void setInputNormType(const std::string& type_) {
        input_norm_type_ = type_;
    }

    const std::string& getInputNormType() const {
        return input_norm_type_;
    }

    std::string modelType_;

protected:
    std::string formatTrainingValue(double value, int precision = 1) const {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(precision) << value;
        return oss.str();
    }

    void printTensorBlock(const std::string& label,
                          const torch::Tensor& tensor,
                          int valuesPerLine = 25,
                          int precision = 6) const {
        torch::Tensor flat = tensor.reshape({-1});
        const int64_t count = flat.numel();

        std::cout << "  " << label;
        if (count > 1) {
            std::cout << " (" << count << ")";
        }
        std::cout << ":\n";

        if (count == 0) {
            std::cout << "    <empty>\n";
            return;
        }

        for (int64_t i = 0; i < count; ++i) {
            if (i % valuesPerLine == 0) {
                std::cout << "    ";
            }

            std::cout << std::setw(9)
                      << formatTrainingValue(flat[i].item<double>(), precision);

            if ((i + 1) % valuesPerLine == 0 || i + 1 == count) {
                std::cout << "\n";
            } else {
                std::cout << " ";
            }
        }
    }

    bool truncate_;

private:
    torch::Tensor mu_;              ///< Mean tensor for normalization.
    torch::Tensor sigma_;           ///< Standard deviation tensor for normalization.
    bool dataNormStatsSet_;         ///< Flag indicating whether normalization statistics have been set.
    bool muSet_;
    bool sigmaSet_;
    std::string input_norm_type_ = "none";
};

#endif // CUSTOMNETWORK_H

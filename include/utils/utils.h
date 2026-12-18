#pragma once

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <string>

#include <torch/torch.h>

inline std::string formatTensorValues(const torch::Tensor& tensor,
                                      int max_elems = 8,
                                      int precision = 6) {
    if (!tensor.defined()) {
        return "(undefined)";
    }

    auto flat = tensor.detach().to(torch::kCPU).reshape({-1});
    std::ostringstream out;
    out << "[";
    const auto count = std::min<int64_t>(flat.numel(), max_elems);
    for (int64_t i = 0; i < count; ++i) {
        if (i > 0) out << ", ";
        out << std::setprecision(precision) << flat.index({i}).item<double>();
    }
    if (flat.numel() > count) {
        out << ", ...";
    }
    out << "]";
    return out.str();
}

inline std::string generateFilename(std::string random_id, std::string model, std::string problem) {
    return random_id + "_" + model + "_" + problem;
}

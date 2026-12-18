#ifndef PANN_DATABUNDLE_H
#define PANN_DATABUNDLE_H

#include <torch/torch.h>
#include <vector>

// Precomputed polynomial basis features.
struct BasisData {
    torch::Tensor* basis = nullptr;
};

// Generic input data with optional basis.
struct DataInputs {
    torch::Tensor* X = nullptr;
    torch::Tensor* K = nullptr;
    BasisData P{};
};

// Boundary condition inputs.
struct BndInputs {
    DataInputs data{};
    torch::Tensor* u = nullptr;                      // Dirichlet boundary values
    std::vector<torch::Tensor*> periodic_P_dx{};     // periodic: d/dx_k basis, one per entry below
    std::vector<int> periodic_deriv_dims{};          // periodic: the dimensions k
};

// Initial condition inputs.
struct ICInputs {
    DataInputs data{};
    torch::Tensor* u = nullptr;
};

// PDE residual inputs (collocation + operator bases).
struct PDEInputs {
    DataInputs data{};
    torch::Tensor* f = nullptr;     // optional; nullptr for homogeneous
    torch::Tensor* P_pde = nullptr; // laplacian basis for poisson/allencahn
    torch::Tensor* P_t = nullptr;
    torch::Tensor* P_x = nullptr;
    torch::Tensor* P_xx = nullptr;
    torch::Tensor* P_yy = nullptr;
    torch::Tensor* P_xxx = nullptr;
    torch::Tensor* P_xxxx = nullptr;
};

// Test/validation inputs.
struct TestInputs {
    DataInputs data{};
    torch::Tensor* u = nullptr;
};

// Regression training inputs.
struct TrainInputs {
    DataInputs data{};
    torch::Tensor* u = nullptr;
};

#endif

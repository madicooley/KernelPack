# Polynomial-Augmented Neural Networks (PANNs)

This repository contains the code accompanying the paper **“Polynomial-Augmented Neural Networks (PANNs) with Weak Orthogonality Constraints for Enhanced Function and PDE Approximation”** by Madison Cooley, Shandian Zhe, Robert M. Kirby, and Varun Shankar.

## Abstract 
We present polynomial-augmented neural networks (PANNs), a novel machine learning architecture that combines deep neural networks (DNNs) with polynomial expansions. PANNs combine the strengths of DNNs (flexibility and efficiency in higher-dimensional approximation) with those of polynomial approximation (rapid convergence rates for smooth functions). To aid in both stable training and enhanced accuracy over a variety of problems, we present (1) a family of orthogonality constraints that impose mutual orthogonality between the polynomial and the DNN within a PANN; (2) a simple basis pruning approach to combat the curse of dimensionality introduced by the polynomial component; and (3) an adaptation of a polynomial preconditioning strategy to both DNNs and polynomials. We test the resulting architecture for its polynomial reproduction properties, ability to approximate both smooth functions and functions of limited smoothness, and as a method for the solution of partial differential equations (PDEs). Through these experiments, we demonstrate that PANNs offer superior approximation properties to DNNs for both regression and the numerical solution of PDEs, while also offering enhanced accuracy over both polynomial and DNN-based regression (each) when regressing functions with limited smoothness.

## Build and test on Linux

The code builds against either the CPU or the GPU (CUDA) version of LibTorch.
The main experiments in the paper were run on a GPU.

The CPU build was verified on Ubuntu 22.04 with GCC 11.4.0 (C++17), CMake
3.22.1, and LibTorch `2.2.0.dev20230911+cpu`. CMake fetches nlohmann/json
3.11.3 and Catch2 3.5.2 over the network during configuration.

Install the compiler and build tools on Ubuntu 22.04.

```sh
sudo apt update
sudo apt install build-essential cmake git
```

Download and extract one of the following Linux LibTorch archives. See the
[LibTorch installation guide](https://docs.pytorch.org/cppdocs/installing.html)
for archive selection and Linux ABI details.

- **CPU:** needs no additional software.
- **GPU (CUDA):** needs an NVIDIA GPU and driver, plus a CUDA toolkit whose
  version matches the archive.

From the repository root, configure and build the CLI and tests. `Torch_DIR`
points to the directory containing `TorchConfig.cmake`. The commands are the same
for both versions, but use a fresh build directory when switching between them.

```sh
libtorch_dir=/path/to/libtorch

cmake -S . -B build -DTorch_DIR="$libtorch_dir/share/cmake/Torch"
cmake --build build --target PANNCLI pann_tests --parallel 2
./build/tests/pann_tests
```

With the GPU version, the CLI automatically runs on the first CUDA device when one
is available. Pass `--gpu_device=<index>` to select another device.

See the [experiment guide](experiments/EXPERIMENTS.md) for run commands.

For an offline build, append
`-DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON=/path/to/nlohmann-json-source` and
`-DFETCHCONTENT_SOURCE_DIR_CATCH2=/path/to/Catch2-source` to the PANN configure
command. Use source directories for the versions listed above.

## Training speed

The polynomial basis never changes during training, so the code computes it and
its derivatives once and reuses them at every step. This makes PANN training
**1.6 to 3.4 times faster on a CPU** than a naive LibTorch implementation, which
rebuilds the basis at every step and gets all derivatives from automatic
differentiation. GPU speedups have not been measured and may differ.

| Problem | Highest derivative | Naive (ms/step) | This code (ms/step) | Speedup | Peak memory, naive → this code (MB) |
| --- | :---: | ---: | ---: | ---: | ---: |
| Poisson | 2nd | 198.3 | 58.5 | **3.4×** | 569 → 425 |
| Allen–Cahn | 2nd | 202.4 | 59.5 | **3.4×** | 571 → 423 |
| Korteweg–de Vries | 3rd | 192.9 | 101.6 | **1.9×** | 543 → 535 |
| Kuramoto–Sivashinsky | 4th | 460.5 | 282.9 | **1.6×** | 986 → 1013 |

Precomputing removes nearly all of the polynomial cost, and the remaining time is
spent on the neural network. The speedup is smaller for Korteweg–de Vries and
Kuramoto–Sivashinsky because their higher-order network derivatives take longer
in both versions. Memory use drops most for Poisson and Allen–Cahn, changes
little for Korteweg–de Vries, and does not drop for Kuramoto–Sivashinsky.

The code also computes the polynomial coefficient gradients in
closed form. That speeds up a polynomial-only model by 1.5 to 1.8 times, but has
no measurable effect on a full PANN.

Times are medians of five runs of 300 Adam steps on a laptop CPU (Intel
i7-8650U) with turbo boost off, excluding basis setup, which takes under 0.3
seconds. Each PANN has three hidden layers of width 100 and 4,096 collocation
points. Poisson and Allen–Cahn use 253 polynomial terms, and the other two
use 39. Orthogonality constraints, L1 regularization, and truncation are off.
Both versions start from the same seed, and their final losses agree within 1%.

To reproduce these results on Linux, use a release build:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTorch_DIR="$libtorch_dir/share/cmake/Torch"
cmake --build build --target PANNCLI --parallel 2
bash experiments/run_efficiency.sh
```

Results are written to `runs/efficiency_*/summary.csv`.

## Repository layout

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for diagrams of the module layering, core types, run sequence, and training step.

- `include/` contains the C++ headers grouped by purpose, including models, polynomial bases, PDE operators, solvers, and training.
- `src/cli/` and `src/solvers/` contain the command-line entry point and solver factory.
- `tests/` contains the C++ test suite.
- `experiments/` contains bundled datasets and [commands for running the archived configurations](experiments/EXPERIMENTS.md).
- `totaldegree_inds/` contains the polynomial multi-index tables.

---

## Related repository

Code accompanying our work on FourierPINNs is available [here](https://github.com/madicooley/FourierPINNs).

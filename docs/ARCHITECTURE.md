# Architecture

This document describes how the PANN code base is put together. 

1. [System context](#1-system-context): what the program reads and writes.
2. [Module layering](#2-module-layering): how the headers depend on each other.
3. [Core types](#3-core-types): the model and solver class hierarchies.
4. [End-to-end run](#4-end-to-end-run-pann_cli-train): what happens during `pann_cli train`.
5. [One training step](#5-one-training-step): how a loss is built and turned into gradients.

The diagrams use real type, function, and file names, so you can search the source
for any label. They leave out members that do not affect the structure.

---

## 1. System context

`pann_cli` is the only executable. The Python scripts under `experiments/` do not
import any C++ code. They build command lines and run the binary as a subprocess,
one run per configuration. All inputs and outputs are files under `--datadir`.

```mermaid
flowchart LR
    subgraph inputs["Inputs"]
        cfg["JSON config<br/>experiments/*/configs/*.json"]
        flags["--key=value flags"]
        data["Datasets (.pt)<br/>XcolTrain, uTrain, XTest, uTest,<br/>XbndTrain, fTrain ..."]
        inds["Multi-index tables<br/>totaldegree_inds/*.txt"]
    end

    sweep["Experiment scripts<br/>experiments/_sweep.py, run_*.py"]
    cli(["pann_cli<br/>train | validate-config | help"])

    subgraph outputs["Outputs under --datadir"]
        direction LR
        o1["models/  trained weights (.pt)"]
        o2["stats/  csvs/  loss and error history"]
        o3["predictions/  coefficients/  (.pt)"]
        o4["logs/  args/  resolved config"]
        o5["poly_bases/  (optional)"]
    end

    torch[["LibTorch"]]
    json[["nlohmann/json"]]

    sweep -- "subprocess per run" --> cli
    cfg --> cli
    flags --> cli
    data --> cli
    inds --> cli
    cli --> outputs
    cli -. links .-> torch
    cli -. links .-> json
```

Test builds also fetch Catch2 and build a separate `pann_tests` executable from
`tests/`.

---

## 2. Module layering

Almost all of the library lives in headers under `include/`. CMake exposes it as the
`PANN_HEADERS` interface target. Only two places hold compiled `.cpp` files:
`src/solvers/SolverRunner.cpp` and `src/cli/`. Both are built into the
`pann_cli_runtime` static library, which `pann_cli` and the tests link against.

The arrows below show `#include` dependencies between directories. Each layer
depends only on the layers below it.

```mermaid
flowchart TB
    cli["<b>src/cli</b><br/>Main.cpp, CLI.cpp<br/>command parsing, log redirect, device/dtype"]
    runner["<b>src/solvers</b><br/>SolverRunner.cpp<br/>model name to solver type"]
    solvers["<b>solvers/</b><br/>DomainSolver, TrainedSolver, L2ProjectionSolver"]
    training["<b>training/</b><br/>ModelTrainer, LossAssembly, ManualPolyGradients,<br/>LossLambdaUpdater, LearningRateSchedule, StatsLogger"]
    pdes["<b>pdes/</b><br/>PDEOperators, BoundaryOperators, PDEUtils"]
    models["<b>models/</b><br/>CustomNetwork, NeuralNet, PolyLayer, PolyNet,<br/>Embedding, FinalLinearLayer"]
    basis["<b>basis/</b><br/>LegendreBasisBuilder, PolyBasisUtils, BasisStats"]
    data["<b>data/</b><br/>LoadedPDEDomain, DataBundle"]
    config["<b>config/</b><br/>ArgParser, Args"]
    utils["<b>utils/</b><br/>Metrics, NumericalConstants, utils"]

    cli --> runner
    cli --> config
    runner --> solvers
    solvers --> training
    solvers --> basis
    training --> pdes
    training --> models
    pdes --> models
    models --> data
    models --> config
    basis --> data
    basis --> config
    data --> utils
    config -.->|LearningRateSchedule.h only| training

    classDef compiled fill:#e8f0fe,stroke:#4a6fd0
    class cli,runner compiled
```

The dashed edge is the one include that goes against the layering:
`config/ArgParser.h` includes `training/LearningRateSchedule.h` so it can check
schedule options while parsing. `LearningRateSchedule.h` depends only on `utils/`,
so this does not create a cycle.

---

## 3. Core types

There are two class hierarchies. One is the models, which are LibTorch modules. The
other is the solvers, which own a domain and a model and decide how to fit the model.

```mermaid
classDiagram
    direction TB

    class Module["torch::nn::Module"]

    class CustomNetwork {
        <<abstract>>
        +forward(DataInputs) Tensor
        +getRegularizationLoss(DataInputs) Tensor
        +truncateCoeffs()
    }
    class VanillaNeuralNet {
        DNN branch, MLP
    }
    class VanillaPolyLayer {
        linear map on Legendre basis
        +forwardBasis(P) Tensor
    }
    class VanillaPolyNeuralNet {
        PANN, output = NN branch + poly branch
        +getOrthLoss(X, P) Tensor
    }
    class Embedding {
        Fourier / periodic features
    }
    class FinalLinearLayer {
        output layer with truncation mask
    }

    Module <|-- CustomNetwork
    CustomNetwork <|-- VanillaNeuralNet
    CustomNetwork <|-- VanillaPolyLayer
    CustomNetwork <|-- VanillaPolyNeuralNet
    VanillaPolyNeuralNet *-- VanillaNeuralNet : neuralnet
    VanillaPolyNeuralNet *-- VanillaPolyLayer : polylayer
    VanillaNeuralNet *-- "0..1" Embedding
    VanillaNeuralNet *-- FinalLinearLayer
    VanillaPolyLayer *-- FinalLinearLayer

    class DomainSolver {
        #domain : LoadedPDEDomain
        +loadDomainsFromFile(datadir)
    }
    class TrainedSolver~Net~ {
        +needs_poly_basis
        +setPolyBasis(args, datadir, save)
        +solvePDE(...)
        +solveRegression(...)
    }
    class L2ProjectionSolver {
        closed-form polynomial fit
        needs_poly_basis = false
    }
    class LoadedPDEDomain {
        train / test / bnd / IC tensors
        polynomial basis + preconditioners
    }
    class ModelTrainer~ModelType~ {
        +trainModel()
        stats_logger : StatsLogger
    }

    DomainSolver <|-- TrainedSolver~Net~
    DomainSolver <|-- L2ProjectionSolver
    DomainSolver o-- LoadedPDEDomain
    TrainedSolver~Net~ ..> ModelTrainer~ModelType~ : creates per solve
    TrainedSolver~Net~ o-- CustomNetwork : net
    ModelTrainer~ModelType~ --> LoadedPDEDomain
```

Notes:

- `TrainedSolver<Net>` is a template. `TrainedModelTraits<Net>` supplies the
  per-model details: whether the model needs a polynomial basis, which `Args`
  variant holds its settings, and the label for saved basis files. There are three
  aliases: `StandardNetSolver`, `PolyLayerSolver`, and `PolyNetSolver`.
- Solvers are picked at compile time, not through virtual calls. `runSolver` turns
  `--model` into a `ModelKind`, and `runWith<SolverT>` uses `if constexpr
  (SolverT::needs_poly_basis)` to decide whether to build a basis.
- Polynomial models never compute the basis themselves. `LegendreBasisBuilder`
  evaluates it once per point set and stores it in `LoadedPDEDomain`. The model
  receives it as `DataInputs.P.basis`. This is why `VanillaPolyNeuralNet::forward(X)`
  deliberately throws: you must call `forward(DataInputs)` instead.

---

## 4. End-to-end run: `pann_cli train`

```mermaid
sequenceDiagram
    autonumber
    actor User as User / _sweep.py
    participant CLI as CLI.cpp<br/>runPANNCLI
    participant AP as ArgParser
    participant SR as SolverRunner<br/>runSolver
    participant S as TrainedSolver#lt;Net#gt;
    participant D as LoadedPDEDomain
    participant T as ModelTrainer
    participant L as StatsLogger

    User->>CLI: pann_cli train --config=... --datadir=...
    CLI->>AP: parse(argv), merging JSON config and flags
    AP-->>CLI: Args
    CLI->>CLI: modelKindFromName(--model)<br/>write args/resolved_config_*.json<br/>redirect cout to logs/, pick device and dtype
    Note over CLI: validate-config stops here
    CLI->>SR: runSolver(kind, args, device, dtype, ctx)
    SR->>S: construct (seeds torch, creates domain)
    SR->>D: loadDomainsFromFile(datadir)
    opt needs_poly_basis (PolyLayer, PolyNet)
        SR->>S: setPolyBasis()
        S->>D: buildPolyBases (Legendre, totaldegree_inds)<br/>setPolyBasis, preconditioners
        S->>S: build Net with domain->getNPoly()
    end
    opt --load_pretrn_model
        SR->>S: loadModel(models/models_*.pt)
    end
    SR->>S: solvePDE() or solveRegression()
    S->>T: ModelTrainer(args, net, domain)
    S->>T: trainModel()
    activate T
    T->>T: optional polycoeff LBFGS warm start
    T->>T: Adam then LBFGS<br/>(order set by --training_order)
    T->>L: printStats / addTestPrediction during training
    deactivate T
    S->>L: saveStats, save*Predictions, saveCoefficientBundle
    S->>AP: saveArgCSVLine (csvs/)
    S->>S: saveModel (models/)
```

`L2ProjectionSolver` follows the same route through `runWith`. Instead of creating a
`ModelTrainer`, it builds a basis on quadrature nodes and solves the projection
directly.

---

## 5. One training step

This is one Adam epoch inside `runAdamTrainingStage` (`training/utils_trainer.h`).
An LBFGS step uses the same loss and backward functions inside the optimizer's
closure. The loss is built by `ModelTrainer::cacheCurrentTrainingStepContext()`,
which calls the functions in `training/LossAssembly.h` and stores the result in a
`TrainingStepContext`.

```mermaid
flowchart TD
    start([epoch]) --> lr["update learning rate<br/>LearningRateSchedule"]
    lr --> trunc{"truncate_interval<br/>reached?"}
    trunc -- yes --> tc["model.truncateCoeffs()<br/>refresh poly preconditioner"]
    trunc -- no --> batch
    tc --> batch["choose collocation batch<br/>setRandomCollocationBatch / clearBatch"]
    batch --> zg[zero_grad]
    zg --> reg["regularization loss<br/>L1 + PolyNet orthogonality (orth_typ)"]
    reg --> kind{"problem?"}

    kind -- regression --> rl["assembleRegressionLosses<br/>data_loss = mean (u(X) - u_true)^2"]
    kind -- forwardpde --> pde["assemblePDELosses"]

    subgraph pdeterms["PDE loss terms (pdes/)"]
        direction TB
        r["pde_loss: computePDEPrediction - f<br/>poisson, allencahn, kdv, greyscott<br/>(optional causal weighting)"]
        b["bnd_loss: Dirichlet or periodic residual"]
        ic["ic_loss: u(X_ic) - u_ic"]
    end
    pde --> r & b & ic
    r & b & ic --> w["applyPDELossWeights<br/>λ_res, λ_bnd, λ_ic"]

    rl --> total["total_loss"]
    w --> total
    total --> lam["LossLambdaUpdater<br/>(PDE only, every lambda_upd_interval)"]
    lam --> bw{"manual poly<br/>gradients active?"}
    bw -- no --> ag["loss.backward()"]
    bw -- yes --> mg["NN params: loss.backward()<br/>poly coeffs: computeCachedPolyGrad<br/>(closed form, from step cache)"]
    ag --> step["optimizer.step()"]
    mg --> step
    step --> log["StatsLogger: print, save test predictions"]
    log --> nan{"loss finite?"}
    nan -- yes --> start
    nan -- no --> stop([stop stage])
```

### Manual polynomial gradients

When `--use_manual_poly_grads` is set and the configuration supports it, the
polynomial coefficients are not in the autograd graph. While the loss is built,
`cachePolyTermGrad` stores each term's residual together with its polynomial design
matrix. Later, `computeCachedPolyGrad` combines those cached pieces into the
coefficient gradient in closed form, with no extra forward pass. `LossLambdaUpdater`
reads the per-term gradients from the same cache through `ExternalTermGrads`.

PolyNet falls back to plain autograd when the orthogonality loss is on, because that
loss couples the two branches. The routing decision is made in
`manual_poly_gradients::RoutingContext`.

---

## Glossary

| Term | Meaning |
|---|---|
| PANN | Polynomial-Augmented Neural Network: a DNN plus a Legendre polynomial expansion (`VanillaPolyNeuralNet`). |
| Collocation points (`Xcol`) | Interior points where the PDE residual or regression loss is evaluated. |
| Total-degree basis | All Legendre products whose degrees sum to at most `M`. The index tables in `totaldegree_inds/` are named `D<dim>_M<degree>`. |
| Orthogonality constraint (`orth_typ`) | A penalty that pushes the DNN output and the polynomial output to be orthogonal. |
| Truncation | Pruning small output coefficients during training (`truncateCoeffs`). This is the basis-pruning idea from the paper. |
| Periodic Legendre basis (`basis_typ=periodic_legendre`) | For `bnd_typ=periodic`: in each periodic dimension, P_k is replaced by φ_k = P_k + Σᵢ aᵢ P_{k+2i}, chosen so that φ_k and its first `periodic_basis_order − 1` derivatives agree at x = −1 and x = 1 (basis recombination, `LegendreBasisBuilder.h`). The polynomial branch is then periodic by construction. Same index set and `nPoly` as the plain basis. |
| Poly preconditioning (`poly_precond`) | Rescaling the basis columns. It is recomputed after truncation. |
| λ (lambda) reweighting | Adaptive weights on the PDE, boundary, and IC loss terms (`LossLambdaUpdater`). |
| Causal training | Weighting the PDE residual by time slab so that earlier times are fit first. |

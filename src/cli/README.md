# Networks CLI

Single entrypoint:
- `Main.cpp` -> `runPANNCLI()` in `CLI.cpp`
- Built target name: `PANNCLI`
- Binary name: `pann_cli`

Supported models:
- `--model=neuralnet` -> `StandardNetSolver`
- `--model=polylayer` -> `PolyLayerSolver`
- `--model=polynn` -> `PolyNetSolver`

Examples:
```bash
./pann_cli train --model=neuralnet --problem=forwardpde --datadir=/path/to/data/ --expid=run1 --run_solver=true
./pann_cli train --model=polylayer --problem=forwardpde --datadir=/path/to/data/ --expid=run2 --run_solver=true
./pann_cli train --model=polynn --problem=forwardpde --datadir=/path/to/data/ --expid=run3 --run_solver=true
```

Naive baseline (for timing comparisons):
- `--naive_pann=true` (polylayer, polynn) trains the same model without the precomputed
  bases or closed-form gradients: the basis is rebuilt in every forward pass and autograd
  does the rest. Requires `--use_manual_poly_grads=false`.
- `experiments/benchmark_naive.py` times it against the optimized versions.

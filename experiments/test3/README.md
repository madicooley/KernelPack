# Figure 4.6 · High-dimensional regression

This sweep uses the bundled `test3` Poisson-disk samples and 40,000 test
points at each dimension. Run it from the repository root after
[building the CLI](../../README.md#build-and-test-on-linux).

```sh
python3 experiments/test3/run_fig4_6.py
```

The full sweep runs **175 jobs** with seeds `49143`, `64607`, `58288`,
`35383`, and `59167`. DNN and PANN use tanh, cubic RePU, and ReLU.
PL runs once per dimension and seed.

| Dataset dimension | Training points | Degree-8 Legendre terms |
| ---: | ---: | ---: |
| 2 | 1,536 | 45 |
| 3 | 3,072 | 165 |
| 4 | 6,144 | 495 |
| 5 | 12,288 | 1,287 |
| 6 | 24,576 | 3,003 |



All models use an Adam min LR of `1e-5`, 20,000 Adam epochs, and up to
400 L-BFGS outer steps with 50 iterations per step and both tolerances at
`1e-9`. PANN uses constraint `E` at strength `1e-3`. PANN and PL use polynomial
preconditioning, manual polynomial gradients, and L1 and truncation at
`1e-4` on the applicable branches. DNN and PANN use three hidden layers
of width 100 with Torch default initialization.

```sh
python3 experiments/test3/run_fig4_6.py --dry-run
python3 experiments/test3/run_fig4_6.py --seeds 49143
python3 experiments/test3/run_fig4_6.py --smoke
```

The single-seed sweep runs 35 jobs at full training length. The smoke
command runs a dimension-2 case per model with one Adam epoch.
The runner writes job logs, `runs.csv`, and `summary.csv` under
`runs/fig4_6-*` by default. The summary reports relative L2 error and
wall-clock time in seconds. Use `--binary` to select another CLI build
or `--output` to choose a new output directory.

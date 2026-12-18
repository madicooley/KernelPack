# Figure 4.3 · Nonsmooth regression

This experiment fits `u(x) = x1² x2² sin(1/x1) sin(1/x2)` on `[-1, 1]²`
using the bundled Poisson-disk training data and 40,401 test points. Run
the commands from the repository root after
[building the CLI](../../README.md#build-and-test-on-linux).

```sh
python3 experiments/test2/run_fig4_3.py
```

| `c` | N=64 | N=256 | N=1,024 | N=4,096 | N=16,384 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.001 | 9 | 9 | 10 | 13 | 25 |
| 0.002 | 9 | 9 | 11 | 17 | 41 |
| 0.003 | 9 | 9 | 12 | 21 | 58 |

```sh
python3 experiments/test2/run_fig4_3.py --dry-run
python3 experiments/test2/run_fig4_3.py --seeds 49143
python3 experiments/test2/run_fig4_3.py --smoke
```

The reference seed runs 90 jobs at full training length. The smoke command
runs one case per model at `N=64`, with one Adam epoch for the trained
models. The runner writes job logs, `runs.csv`, and `summary.csv` under
`runs/fig4_3-*` by default. The summary reports relative L2 error and
wall-clock time in seconds. Use `--binary` to select another CLI build or
`--output` to choose a new output directory.

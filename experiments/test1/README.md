# Polynomial reproduction · Figures 4.1 and 4.2

This regression experiment fits the bivariate Legendre polynomial
`u(x) = P10(x1) P10(x2)` on `[-1, 1]²` using the bundled Poisson-disk samples
and 40,401 test points. Run the commands from the repository root after
[building the CLI](../../README.md#build-and-test-on-linux).

## Figure 4.1 sweep

Run the full sweep with Python 3.8 or newer.

```sh
python3 experiments/test1/run_fig4_1.py
```

The polynomial models use the Legendre degrees from Table B.4.

| `c` | N=256 | N=1024 | N=4096 | N=16384 |
| --- | ---: | ---: | ---: | ---: |
| 0.001 | 18 | 20 | 26 | 50 |
| 0.002 | 18 | 22 | 34 | 82 |
| 0.003 | 18 | 24 | 42 | 116 |

To preview the full grid or check one small run per model:

```sh
python3 experiments/test1/run_fig4_1.py --dry-run
python3 experiments/test1/run_fig4_1.py --smoke
```

The smoke run uses one Adam epoch for the trained models. Use
`--seeds 49143` without `--smoke` to run the full grid at the archived
reference seed with the full training schedules.

The runner executes jobs sequentially and writes to a new directory under
`runs/` by default. Use `--output` to choose a new directory and `--binary`
to point to a CLI built elsewhere. Each job has a console log and a
row in `runs.csv`. The `summary.csv` reports means, sample standard
deviations, and the number of completed jobs per setting. Timings are in
seconds. The runner continues through failed jobs, then returns a nonzero
exit status if any failed.


## Run a single archived configuration

Run the PANN configuration directly.

```sh
./build/src/cli/pann_cli train \
  --config=experiments/test1/configs/fig4_1_reproduce_pann.json
```

The CLI smoke test loads the dataset and constructs the polynomial basis and
model. It writes the resolved configuration under `experiments/test1/args/`.

```sh
./build/src/cli/pann_cli train \
  --config=experiments/test1/configs/fig4_1_reproduce_pann.json \
  --expid=fig4_1_smoke --run_solver=false --write_logs=false
```

## Figure 4.2 orthogonality sweep

Run all jobs from the repository root:

```sh
python3 experiments/test1/run_fig4_2.py
```

The sweep combines tanh, cubic RePU, and ReLU with nine PANN variants and
the same five seeds as Figure 4.1. Every job uses 4,096 training points and
a degree-26 Legendre basis with 378 terms. 


```sh
python3 experiments/test1/run_fig4_2.py --dry-run
python3 experiments/test1/run_fig4_2.py --seeds 49143
python3 experiments/test1/run_fig4_2.py --smoke
```


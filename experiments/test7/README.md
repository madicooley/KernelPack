# Figure 5.4 · Korteweg–de Vries equation

Run the PINN and PANN sweep from the repository root after
[building the CLI](../../README.md#build-and-test-on-linux).

```sh
python3 experiments/test7/run_fig5_4.py
```


## Preview and smoke test

```sh
python3 experiments/test7/run_fig5_4.py --dry-run
python3 experiments/test7/run_fig5_4.py --seeds 49143
python3 experiments/test7/run_fig5_4.py --smoke
```

The single-seed sweep runs 28 jobs at full length. The smoke command
checks both presets, all architectures, and both sampling methods with
one Adam epoch. The runner writes logs, `runs.csv`, and `summary.csv`
under `runs/fig5_4-*`. The summaries report relative L2 error and
wall-clock time in seconds. Use `--binary` to select another CLI build
or `--output` to choose a new output directory.

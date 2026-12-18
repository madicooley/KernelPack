# Figure 5.5 · Kuramoto–Sivashinsky equation

Run the PINN and PANN sweep from the repository root after
[building the CLI](../../README.md#build-and-test-on-linux).

```sh
python3 experiments/test8/run_fig5_5.py
```

## Preview and smoke test

```sh
python3 experiments/test8/run_fig5_5.py --dry-run
python3 experiments/test8/run_fig5_5.py --seeds 49143
python3 experiments/test8/run_fig5_5.py --smoke
```

The ModMLP jobs need about 13 GB of memory. The single-seed sweep runs
28 jobs at full length. The smoke command checks both presets, all
architectures, and both sampling methods with one Adam epoch. The runner writes logs, `runs.csv`, and `summary.csv`
under `runs/fig5_5-*`. The summaries report relative L2 error and
wall-clock time in seconds. Use `--binary` to select another CLI build
or `--output` to choose a new output directory.

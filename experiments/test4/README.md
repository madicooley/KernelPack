# Table 4.4 · California housing regression

Run the `test4` sweep from the repository root after
[building the CLI](../../README.md#build-and-test-on-linux).

```sh
python3 experiments/test4/run_table_4_4.py
```

The sweep runs **148 jobs** across the four bundled folds. 
Each fold loads 15,456 training samples and 5,152 test samples using
eight features. Each configuration contributes one result per fold.

| Model | Table settings |
| --- | --- |
| DNN | ReLU and tanh, without preconditioning |
| PANN | ReLU and tanh, degree-2 Legendre basis, constraints A–H at strength `1e-3`, with and without preconditioning |
| Optimized polynomial (PL) | Preconditioned Legendre bases of degrees 2, 4, and 6 |


```sh
python3 experiments/test4/run_table_4_4.py --dry-run
python3 experiments/test4/run_table_4_4.py --smoke
```

The smoke run checks one case per model on fold 0 with one Adam epoch.
The runner writes logs, `runs.csv`, and `summary.csv` under
`runs/table_4_4-*`. The summary reports means and sample standard
deviations across folds for relative L2 error and wall-clock time in
seconds. Use `--binary` to select another CLI build or `--output` for a
new output directory.

# Experiments

Each experiment below reproduces a figure or table from the paper using the
datasets bundled in its `data/` folder. The experiment links give the model
settings, configurations, and run commands.

| Experiment | Paper result | Problem | Target solution or dataset | Dimension |
| --- | --- | --- | --- | --- |
| [`test1`](test1/README.md) | Figures 4.1 and 4.2 (Sec. 4.1) | Regression | $P_{10}(x_1) P_{10}(x_2)$ | 2 |
| [`test2`](test2/README.md) | Figure 4.3 (Sec. 4.2) | Regression | $x_1^2 x_2^2 \sin(1/x_1) \sin(1/x_2)$ | 2 |
| [`test3`](test3/README.md) | Figure 4.6 (Sec. 4.4.1) | Regression | $5\pi^2 \sin(2\pi x_0) \prod_{i=1}^{d} \sin(\pi x_i)$ | 2–6 |
| [`test4`](test4/README.md) | Table 4.4 (Sec. 4.4.2) | Regression | California housing, normalized to $[-1, 1]$ | 8 |
| [`test5`](test5/README.md) | Figure 5.1 (Sec. 5.1) | Poisson, Dirichlet boundary | $P_{10}(x_1) P_{10}(x_2)$ | 2 |
| [`test6`](test6/README.md) | Figure 5.3 (Sec. 5.2) | Steady-state Allen–Cahn, Dirichlet boundary | $x_1^3 x_2^3 + 5 x_1 \cos(2\pi x_1) \cos(2\pi x_2)$ | 2 |
| [`test7`](test7/README.md) | Figure 5.4 (Sec. 5.3) | Korteweg–de Vries, periodic boundary | Reference solution with $u(x, 0) = \cos(\pi x)$ | 1 + time |
| [`test8`](test8/README.md) | Figure 5.5 (Sec. 5.4) | Kuramoto–Sivashinsky, periodic boundary | Reference solution with $u(x, 0) = \cos(x)$ | 1 + time |

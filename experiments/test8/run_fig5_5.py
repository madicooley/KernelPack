#!/usr/bin/env python3
"""Run the Figure 5.5 Kuramoto-Sivashinsky PINN and PANN comparison."""

from itertools import product
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent))

from _sweep import ROOT, run_sweep

PRESETS = {
    "PINN": ("neuralnet", "fig5_5_reproduce_pinn.json"),
    "PANN": ("polynn", "fig5_5_reproduce_pann.json"),
}
ARCHITECTURES = {
    "pinn50x3": {"width": 50, "depth": 3},
    "pinn50x5": {"width": 50, "depth": 5},
    "pinn100x3": {"width": 100, "depth": 3},
    "rff": {"width": 100, "depth": 3, "fourier_feat_embedd": "true"},
    "causal": {"width": 100, "depth": 3, "causal_training": "true"},
    "gradnorm": {"width": 100, "depth": 3, "loss_reweight_scheme": "grad"},
    "modmlp": {"width": 100, "depth": 3, "modified_mlp": "true"},
}
SAMPLINGS = ("poisson", "equispaced")
SERIES_FIELDS = ("method", "architecture", "sampling")


def runs(seeds, smoke):
    for method, sampling, architecture, seed in product(
        PRESETS, SAMPLINGS, ARCHITECTURES, seeds[:1] if smoke else seeds
    ):
        yield dict(method=method, model=PRESETS[method][0], architecture=architecture,
                   sampling=sampling, seed=seed,
                   expid=f"fig5_5_{method.lower()}_{architecture}_{sampling}_s{seed}")


def command(binary, output, run, smoke):
    config = EXPERIMENT / "configs" / PRESETS[run["method"]][1]
    overrides = {
        "datadir": f"{output}/",
        "totaldegree_inds_dir": ROOT / "totaldegree_inds" / "x_t2",
        "expid": run["expid"],
        "seed": run["seed"],
        "point_sampling": run["sampling"],
        "write_logs": "false",
        **ARCHITECTURES[run["architecture"]],
    }
    if smoke:
        overrides.update(training_order="adamonly", adam_max_epochs=1)
    return [str(binary), "train", f"--config={config}",
            *(f"--{key}={value}" for key, value in overrides.items())]


if __name__ == "__main__":
    sys.exit(run_sweep(EXPERIMENT, "fig5_5", __doc__, runs, command, SERIES_FIELDS,
                       "Check all presets, architectures, and samplings with one Adam epoch",
                       problem="forwardpde"))

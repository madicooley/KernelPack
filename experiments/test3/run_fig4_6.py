#!/usr/bin/env python3
"""Run the Figure 4.6 high-dimensional regression sweep."""

from itertools import product
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent))

from _sweep import ACTIVATIONS, MODELS, ROOT, run_sweep

SAMPLES_BY_DIMENSION = {2: 1536, 3: 3072, 4: 6144, 5: 12288, 6: 24576}
SERIES_FIELDS = ("method", "activation", "dim", "N")


def runs(seeds, smoke):
    dimensions = (2,) if smoke else SAMPLES_BY_DIMENSION
    activations = ACTIVATIONS[:1] if smoke else ACTIVATIONS
    for method in ("DNN", "PANN", "PL"):
        for dim, activation, seed in product(
            dimensions, ("",) if method == "PL" else activations, seeds[:1] if smoke else seeds
        ):
            parts = ["fig4_6", method.lower(), f"d{dim}", f"s{seed}"]
            if activation:
                parts.append(activation)
            yield dict(method=method, model=MODELS[method], activation=activation, dim=dim,
                       N=SAMPLES_BY_DIMENSION[dim], seed=seed, expid="_".join(parts))


def command(binary, output, run, smoke):
    config = EXPERIMENT / "configs" / f"fig4_6_reproduce_{run['method'].lower()}.json"
    overrides = {
        "datadir": f"{output}/",
        "totaldegree_inds_dir": ROOT / "totaldegree_inds",
        "dim": run["dim"],
        "Ncol_pts": run["N"],
        "seed": run["seed"],
        "expid": run["expid"],
        "write_logs": "false",
    }
    if run["activation"]:
        overrides["net_act"] = run["activation"]
    if smoke:
        overrides.update(training_order="adamonly", adam_max_epochs=1)
    return [str(binary), "train", f"--config={config}",
            *(f"--{key}={value}" for key, value in overrides.items())]


if __name__ == "__main__":
    sys.exit(run_sweep(EXPERIMENT, "fig4_6", __doc__, runs, command, SERIES_FIELDS,
                       "Check one dimension-2 case per model with one Adam epoch"))

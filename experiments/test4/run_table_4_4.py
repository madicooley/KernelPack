#!/usr/bin/env python3
"""Run the Table 4.4 California housing regression sweep."""

from itertools import product
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent))

from _sweep import MODELS, ROOT, run_sweep

CONFIG = EXPERIMENT / "configs/table_4_4_california.json"
SERIES_FIELDS = ("method", "activation", "constraint", "preconditioned", "ell")
CONSTRAINTS = "ABCDEFGH"


def runs(seeds, smoke):
    activations = ("relu", "tanh")
    variants = [
        *(("DNN", act, "none", False, "") for act in activations),
        *(("PANN", act, orth, precond, 2)
          for act, orth, precond in product(activations, CONSTRAINTS, (False, True))),
        *(("PL", "", "none", True, degree) for degree in (2, 4, 6)),
    ]
    if smoke:
        variants = [variants[0], ("PANN", "relu", "H", True, 2), variants[-1]]
    folds = (0,) if smoke else range(4)
    for variant, fold, seed in product(variants, folds, seeds[:1] if smoke else seeds):
        method, activation, constraint, preconditioned, ell = variant
        parts = ["table_4_4", method.lower(), f"f{fold}", f"s{seed}"]
        if activation:
            parts.append(activation)
        if method == "PANN":
            parts.extend((constraint, f"pre{int(preconditioned)}"))
        if ell:
            parts.append(f"e{ell}")
        yield dict(method=method, model=MODELS[method], activation=activation,
                   constraint=constraint, preconditioned=preconditioned, ell=ell,
                   fold=fold, seed=seed, expid="_".join(parts))


def command(binary, output, run, smoke):
    method = run["method"]
    overrides = {
        "datadir": f"{output}/",
        "totaldegree_inds_dir": ROOT / "totaldegree_inds",
        "model": run["model"],
        "expid": run["expid"],
        "fold_id": run["fold"],
        "seed": run["seed"],
        "orth_typ": run["constraint"],
        "orth_strength": 1e-3 if method == "PANN" else 0,
        "poly_precond": str(run["preconditioned"]).lower(),
        "nn_truncate": "true" if method == "PANN" else "false",
        "pn_truncate": "false" if method == "DNN" else "true",
        "lbfgs_max_lr": 1 if method == "PL" else 1e-4,
    }
    if run["activation"]:
        overrides["net_act"] = run["activation"]
    if run["ell"]:
        overrides["ell"] = run["ell"]
    if smoke:
        overrides.update(training_order="adamonly", adam_max_epochs=1)
    return [str(binary), "train", f"--config={CONFIG}",
            *(f"--{key}={value}" for key, value in overrides.items())]


if __name__ == "__main__":
    sys.exit(run_sweep(EXPERIMENT, "table_4_4", __doc__, runs, command, SERIES_FIELDS,
                       "Check one case per model on fold 0 with one Adam epoch",
                       default_seeds=(64607,)))

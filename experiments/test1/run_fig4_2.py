#!/usr/bin/env python3
"""Run the Figure 4.2 PANN orthogonality comparison."""

from itertools import product
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent))

from _sweep import ACTIVATIONS, ROOT, run_sweep

CONFIG = EXPERIMENT / "configs/fig4_2_orth_constraints_pann.json"
CONSTRAINTS = ("G", "E", "F", "A", "B", "C", "D", "l1", "none")
SERIES_FIELDS = ("activation", "constraint")


def runs(seeds, smoke):
    for activation, constraint, seed in product(
        ACTIVATIONS[:1] if smoke else ACTIVATIONS, CONSTRAINTS, seeds[:1] if smoke else seeds
    ):
        yield {
            "model": "polynn",
            "activation": activation,
            "constraint": constraint,
            "seed": seed,
            "expid": f"fig4_2_{activation}_{constraint}_s{seed}",
        }


def command(binary, output, run, smoke):
    constraint = run["constraint"]
    use_orthogonality = constraint not in ("l1", "none")
    l1_coefficient = 1e-5 if constraint == "l1" else 0
    overrides = {
        "datadir": f"{output}/",
        "totaldegree_inds_dir": ROOT / "totaldegree_inds",
        "expid": run["expid"],
        "seed": run["seed"],
        "net_act": run["activation"],
        "orth_typ": constraint if use_orthogonality else "none",
        "orth_strength": 1e-3 if use_orthogonality else 0,
        "nn_l1_reg_coeff": l1_coefficient,
        "pn_l1_reg_coeff": l1_coefficient,
        "write_logs": "false",
    }
    if smoke:
        overrides.update(training_order="adamonly", adam_max_epochs=1, polycoeff_lbfgs_init="false")
    return [str(binary), "train", f"--config={CONFIG}",
            *(f"--{key}={value}" for key, value in overrides.items())]


if __name__ == "__main__":
    sys.exit(run_sweep(EXPERIMENT, "fig4_2", __doc__, runs, command, SERIES_FIELDS,
                       "Check all nine variants with tanh and one Adam epoch"))

#!/usr/bin/env python3
"""Run the Figure 4.3 nonsmooth regression sweep."""

from functools import partial
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent))

from _sweep import SERIES_FIELDS, polynomial_command, polynomial_runs, run_sweep

CONFIG = EXPERIMENT / "configs/fig4_3_reproduce_pann.json"
SIZES = (64, 256, 1024, 4096, 16384)
DEGREES = {
    "0.001": (9, 9, 10, 13, 25),
    "0.002": (9, 9, 11, 17, 41),
    "0.003": (9, 9, 12, 21, 58),
}
TOLERANCE_BY_METHOD = {"DNN": "1e-9", "PANN": "1e-9", "PL": "1e-11"}


if __name__ == "__main__":
    runs = partial(polynomial_runs, name="fig4_3", sizes=SIZES, degrees=DEGREES)
    command = partial(polynomial_command, config=CONFIG, tolerance_by_method=TOLERANCE_BY_METHOD)
    sys.exit(run_sweep(EXPERIMENT, "fig4_3", __doc__, runs, command, SERIES_FIELDS,
                       "Check one small case per model"))

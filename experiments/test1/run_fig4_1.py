#!/usr/bin/env python3
"""Run the Figure 4.1 polynomial reproduction experiment."""

from functools import partial
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent))

from _sweep import SERIES_FIELDS, polynomial_command, polynomial_runs, run_sweep

CONFIG = EXPERIMENT / "configs/fig4_1_reproduce_pann.json"
SIZES = (256, 1024, 4096, 16384)
DEGREES = {
    "0.001": (18, 20, 26, 50),
    "0.002": (18, 22, 34, 82),
    "0.003": (18, 24, 42, 116),
}

if __name__ == "__main__":
    runs = partial(polynomial_runs, name="fig4_1", sizes=SIZES, degrees=DEGREES)
    command = partial(polynomial_command, config=CONFIG)
    sys.exit(run_sweep(EXPERIMENT, "fig4_1", __doc__, runs, command, SERIES_FIELDS,
                       "Check one small case per model"))

"""Execution and CSV reporting for the polynomial reproduction sweeps."""

import argparse
import csv
from datetime import datetime
from itertools import product
import math
from pathlib import Path
import shlex
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ACTIVATIONS = ("tanh", "repu", "relu")
SEEDS = (49143, 64607, 58288, 35383, 59167)
METRICS = ("relative_l2_error", "wall_seconds")


MODELS = {"PANN": "polynn", "DNN": "neuralnet", "PL": "polylayer", "L2": "l2projection"}
SERIES_FIELDS = ("method", "activation", "N", "c", "ell")


def polynomial_runs(seeds, smoke, *, name, sizes, degrees):
    sample_sizes = sizes[:1] if smoke else sizes
    activations = ACTIVATIONS[:1] if smoke else ACTIVATIONS
    degree_constants = tuple(degrees)[:1] if smoke else tuple(degrees)
    for method, model in MODELS.items():
        method_seeds = seeds[:1] if method == "L2" or smoke else seeds
        for n, activation, c, seed in product(
            sample_sizes,
            activations if method in ("PANN", "DNN") else ("",),
            degree_constants if method != "DNN" else ("",),
            method_seeds,
        ):
            ell = degrees[c][sizes.index(n)] if c else ""
            parts = [name, method.lower(), f"n{n}", f"s{seed}"]
            if activation:
                parts.append(activation)
            if c:
                parts.append(f"c{c}")
            yield dict(method=method, model=model, activation=activation, N=n,
                       c=c, ell=ell, seed=seed, expid="_".join(parts))


def polynomial_command(binary, output, run, smoke, *, config, tolerance_by_method=None):
    method = run["method"]
    overrides = {
        "datadir": f"{output}/",
        "totaldegree_inds_dir": ROOT / "totaldegree_inds",
        "model": run["model"],
        "expid": run["expid"],
        "Ncol_pts": run["N"],
        "seed": run["seed"],
        "write_logs": "false",
    }
    if run["ell"]:
        overrides["ell"] = run["ell"]
    if run["activation"]:
        overrides["net_act"] = run["activation"]
    if method != "PANN":
        overrides.update(nn_truncate="false", nn_l1_reg_coeff=0, orth_typ="none", orth_strength=0)
    if method in ("DNN", "L2"):
        overrides.update(pn_truncate="false", pn_l1_reg_coeff=0, polycoeff_lbfgs_init="false")
    if method == "DNN":
        overrides.update(poly_precond="false", use_manual_poly_grads="false")
    if tolerance_by_method and method in tolerance_by_method:
        tolerance = tolerance_by_method[method]
        overrides.update(lbfgs_tolerance_grad=tolerance, lbfgs_tolerance_change=tolerance)
    if smoke:
        overrides.update(training_order="adamonly", adam_max_epochs=1, polycoeff_lbfgs_init="false")
    return [str(binary), "train", f"--config={config}",
            *(f"--{key}={value}" for key, value in overrides.items())]


def final_metrics(path):
    wanted = {"TEST_ERRORS": "relative_l2_error", "TRAIN_WALL_TIMES": "wall_seconds"}
    values = {}
    section = None
    for line in path.read_text().splitlines():
        line = line.strip()
        if "_" in line and line.isupper():
            section = wanted.get(line)
        elif section and line:
            values[section] = float(line.split()[-1])
    if any(key not in values or not math.isfinite(values[key]) for key in METRICS):
        raise ValueError("missing or non-finite final statistics")
    # Both the trainer and the projection solver store wall times in milliseconds.
    values["wall_seconds"] /= 1000
    return values


def summarize(results, series_fields):
    groups = {}
    for row in results:
        key = tuple(row[field] for field in series_fields)
        groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        good = [row for row in rows if row["status"] == "ok"]
        summary = dict(zip(series_fields, key))
        summary.update(completed=len(good), planned=len(rows))
        for metric in METRICS:
            values = [row[metric] for row in good]
            summary[f"{metric}_mean"] = statistics.mean(values) if values else ""
            summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else ""
        yield summary


def write_summary(path, summary, series_fields):
    fields = (*series_fields, "completed", "planned",
              *(f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "std")))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)


def run_sweep(experiment, name, description, jobs_for, command, series_fields, smoke_help,
              *, default_seeds=SEEDS, problem="regression"):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--binary", type=Path, default=ROOT / "build/src/cli/pann_cli")
    parser.add_argument("--output", type=Path, help="New output directory for this sweep")
    parser.add_argument("--seeds", nargs="+", type=int, default=default_seeds)
    parser.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    parser.add_argument("--smoke", action="store_true", help=smoke_help)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be distinct")
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = (args.output or ROOT / "runs" / f"{name}-{timestamp}").resolve()
    binary = args.binary.resolve()
    jobs = list(jobs_for(args.seeds, args.smoke))
    if args.dry_run:
        for job in jobs:
            print(shlex.join(command(binary, output, job, args.smoke)))
        print(f"{len(jobs)} runs", file=sys.stderr)
        return 0

    if not binary.is_file():
        parser.error(f"CLI binary not found: {binary}")

    try:
        output.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"output directory already exists: {output}")
    (output / "data").symlink_to(experiment / "data", target_is_directory=True)
    (output / "runner_logs").mkdir()
    print(f"Writing {len(jobs)} runs to {output}", flush=True)

    results = []
    with (output / "runs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=(*jobs[0], *METRICS, "status", "message"))
        writer.writeheader()
        for index, job in enumerate(jobs, start=1):
            row = dict(job, status="ok")
            log_path = output / "runner_logs" / f"{job['expid']}.log"
            try:
                with log_path.open("w") as log:
                    argv = command(binary, output, job, args.smoke)
                    log.write(shlex.join(argv) + "\n")
                    log.flush()
                    subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=True)
                stats = output / "stats" / f"stats_{job['expid']}_{job['model']}_{problem}.txt"
                row.update(final_metrics(stats))
            except (OSError, ValueError, subprocess.CalledProcessError) as error:
                row.update(status="failed", message=str(error))
            writer.writerow(row)
            file.flush()
            results.append(row)
            print(f"[{index}/{len(jobs)}] {job['expid']}: {row['status']}", flush=True)

    summary = summarize(results, series_fields)
    write_summary(output / "summary.csv", summary, series_fields)
    failed = sum(row["status"] == "failed" for row in results)
    if failed:
        print(f"{failed} runs failed. See {output / 'runner_logs'}.", file=sys.stderr)
    return int(failed > 0)

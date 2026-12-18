#!/usr/bin/env python3
"""Time the PANN optimizations against a naive LibTorch PANN.

Three versions of the same model, trained from the same seed for a fixed number of Adam steps:

  naive        --naive_pann=true: the polynomial basis is rebuilt in every forward pass and
               every derivative and gradient comes from autograd
  precomputed  stored bases and derivative bases, coefficient gradients by autograd
  full         stored bases, coefficient gradients in closed form (the normal code)

The time per step leaves out the first step (warm-up) and testing/printing. Basis setup time is
reported separately. Peak memory is the most RAM the whole process held at once, so it also
counts LibTorch, the data and testing (Linux only). All versions must reach the same loss,
which is checked and reported.

With --network, times only the PANN's neural network, with no polynomial layer. It is a different
model, so only its time and memory are comparable with the PANN's, not its loss.

Example:
  python3 experiments/benchmark_naive.py --config experiments/test5/configs/fig5_1_reproduce_pann.json
"""

import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
ARMS = {
    "naive": {"naive_pann": "true", "use_manual_poly_grads": "false"},
    "precomputed": {"naive_pann": "false", "use_manual_poly_grads": "false"},
    "full": {"naive_pann": "false", "use_manual_poly_grads": "true"},
}
# The PANN's neural network alone, without the polynomial layer or its preconditioner.
NETWORK = {"naive_pann": "false", "use_manual_poly_grads": "false", "poly_precond": "false",
           "nn_truncate": "false", "pn_truncate": "false", "nn_l1_reg_coeff": 0,
           "pn_l1_reg_coeff": 0, "orth_typ": "none", "orth_strength": 0}


def read_sections(path):
    sections, current = {}, None
    for line in path.read_text().splitlines():
        line = line.strip()
        if "_" in line and line.isupper():
            current = sections.setdefault(line, [])
        elif not line:
            current = None
        elif current is not None:
            current.append(line)
    return sections


def run_measured(command, log):
    """Run a command and return its peak resident memory in MB."""
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    try:
        _, status, usage = os.wait4(process.pid, 0)
    except BaseException:  # e.g. Ctrl-C: do not leave the run behind
        process.kill()
        process.wait()
        raise
    process.returncode = -os.WTERMSIG(status) if os.WIFSIGNALED(status) else os.WEXITSTATUS(status)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    return usage.ru_maxrss / 1024  # Linux reports KiB


def run_once(args, output, config, model, arm, repeat):
    expid = f"{model}_{arm}_r{repeat}"
    settings = {
        "datadir": f"{output}/",
        "expid": expid,
        "model": model,
        "seed": args.seed,
        "write_logs": "false",
        "run_solver": "true",
        "training_order": "adamonly",
        "adam_max_epochs": args.steps,
        "adam_print_interval": args.steps,  # prints (and so records times) at steps 0 and --steps
        "polycoeff_lbfgs_init": "false",
        **(NETWORK if arm == "network" else ARMS[arm]),
    }
    if model == "polylayer":
        settings.update(nn_truncate="false", nn_l1_reg_coeff=0, orth_typ="none", orth_strength=0)
    settings.update(args.set)
    command = [str(args.binary), "train", f"--config={config}",
               *(f"--{key}={value}" for key, value in settings.items())]
    with (output / "runner_logs" / f"{expid}.log").open("w") as log:
        peak_mb = run_measured(command, log)

    problem = json.loads(config.read_text())["problem"]
    stats = read_sections(output / "stats" / f"stats_{expid}_{model}_{problem}.txt")
    times = [float(t) for t in stats["TRAIN_TIMES"]]
    iters = [float(i) for i in stats["TRAIN_ITERS"]]
    if len(times) < 2 or iters[-1] != args.steps:
        raise RuntimeError(f"{expid}: training stopped early")
    # "full" must really be on the closed-form path, not silently on the autograd one.
    log_text = (output / "runner_logs" / f"{expid}.log").read_text()
    if arm == "full" and ("active_manual_path    : none" in log_text
                          or "polynet_orth_fallback : true" in log_text):
        raise RuntimeError(f"{expid}: this configuration has no closed-form gradient path")
    return dict(model=model, arm=arm, repeat=repeat,
                ms_per_step=(times[-1] - times[0]) / (iters[-1] - iters[0]),
                setup_ms=float(stats.get("BASIS_SETUP_TIME", [0])[0]),  # none for the network alone
                peak_mem_mb=peak_mb,
                final_loss=float(stats["TRAIN_LOSSES"][-1]),
                test_error=float(stats["TEST_ERRORS"][-1]))


def summarize(rows):
    for model in dict.fromkeys(row["model"] for row in rows):
        groups = {arm: [r for r in rows if r["model"] == model and r["arm"] == arm] for arm in ARMS}
        naive = statistics.median(r["ms_per_step"] for r in groups["naive"])
        naive_mem = statistics.median(r["peak_mem_mb"] for r in groups["naive"])
        reference = groups["full"][0]["final_loss"]
        for arm, group in groups.items():
            times = [r["ms_per_step"] for r in group]
            memory = statistics.median(r["peak_mem_mb"] for r in group)
            loss = group[0]["final_loss"]
            yield dict(model=model, arm=arm, repeats=len(group),
                       ms_per_step=round(statistics.median(times), 4),
                       ms_per_step_min=round(min(times), 4), ms_per_step_max=round(max(times), 4),
                       speedup_vs_naive=round(naive / statistics.median(times), 2),
                       setup_ms=round(statistics.median(r["setup_ms"] for r in group), 1),
                       peak_mem_mb=round(memory, 1),
                       mem_saved_vs_naive_mb=round(naive_mem - memory, 1),
                       mem_vs_naive=round(memory / naive_mem, 3),
                       final_loss=loss,
                       loss_rel_diff=abs(loss - reference) / abs(reference))


def summarize_network(rows):
    times = [r["ms_per_step"] for r in rows]
    yield dict(model="neuralnet", arm="network", repeats=len(rows),
               ms_per_step=round(statistics.median(times), 4),
               ms_per_step_min=round(min(times), 4), ms_per_step_max=round(max(times), 4),
               peak_mem_mb=round(statistics.median(r["peak_mem_mb"] for r in rows), 1))


def write_csv(path, table):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="A PANN experiment config (JSON)")
    parser.add_argument("--models", nargs="+", choices=("polynn", "polylayer"), default=("polynn", "polylayer"),
                        help="polynn = PANN, polylayer = its polynomial part alone")
    parser.add_argument("--network", action="store_true",
                        help="Time only the neural network, without the polynomial layer")
    parser.add_argument("--steps", type=int, default=100, help="Timed Adam steps per run")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=49143)
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Extra config overrides, e.g. ell=10")
    parser.add_argument("--binary", type=Path, default=ROOT / "build/src/cli/pann_cli")
    parser.add_argument("--output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.steps < 1 or args.repeats < 1:
        parser.error("--steps and --repeats must be >= 1")
    if any("=" not in item for item in args.set):
        parser.error("--set takes KEY=VALUE pairs")
    args.set = dict(item.split("=", 1) for item in args.set)
    args.binary = args.binary.resolve()
    if not args.binary.is_file():
        parser.error(f"CLI binary not found: {args.binary}")
    config = args.config.resolve()
    output = (args.output or ROOT / "runs" / f"benchmark_naive-{datetime.now():%Y%m%d-%H%M%S}").resolve()
    output.mkdir(parents=True)
    (output / "data").symlink_to(config.parents[1] / "data", target_is_directory=True)
    (output / "runner_logs").mkdir()

    rows = []
    if args.network:
        comparisons = [[("neuralnet", "network")]]
    else:
        comparisons = [[(model, arm) for arm in ARMS] for model in args.models]
    for versions in comparisons:
        for repeat in range(args.repeats):
            # Interleaved and rotated, so drift in machine load or temperature hits every version alike.
            shift = repeat % len(versions)
            for model, arm in versions[shift:] + versions[:shift]:
                row = run_once(args, output, config, model, arm, repeat)
                rows.append(row)
                print(f"{model:9s} {arm:11s} run {repeat}: {row['ms_per_step']:.3f} ms/step, "
                      f"{row['peak_mem_mb']:.0f} MB peak", flush=True)

    summary = list(summarize_network(rows) if args.network else summarize(rows))
    write_csv(output / "runs.csv", rows)
    write_csv(output / "summary.csv", summary)

    if args.network:
        print(f"\n{'model':10s}{'version':13s}{'ms/step':>10s}{'peak MB':>10s}")
        for s in summary:
            print(f"{s['model']:10s}{s['arm']:13s}{s['ms_per_step']:10.3f}{s['peak_mem_mb']:10.0f}")
        print(f"\nWritten to {output}")
        return 0

    print(f"\n{'model':10s}{'version':13s}{'ms/step':>10s}{'speedup':>9s}{'setup ms':>10s}"
          f"{'peak MB':>10s}{'loss diff':>11s}")
    for s in summary:
        print(f"{s['model']:10s}{s['arm']:13s}{s['ms_per_step']:10.3f}{s['speedup_vs_naive']:8.2f}x"
              f"{s['setup_ms']:10.1f}{s['peak_mem_mb']:10.0f}{s['loss_rel_diff']:11.1e}")
    print(f"\nWritten to {output}")
    worst = max(s["loss_rel_diff"] for s in summary)
    if not math.isfinite(worst) or worst > 1e-2:
        print(f"WARNING: the versions' final losses differ by {worst:.1e} (relative); the timings may "
              "not compare the same training run.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

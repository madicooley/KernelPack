#!/usr/bin/env bash
# Run the efficiency benchmarks (Poisson, Allen-Cahn, KdV, KS), one after another:
# the PANN against its naive version, then its neural network alone.
# Results go to runs/efficiency_<problem>/. Finished problems are skipped.
#
#   bash experiments/run_efficiency.sh

set -uo pipefail
trap 'echo; echo "Stopped."; exit 130' INT
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

export OMP_NUM_THREADS=4  # one thread per physical core
STEPS=300
REPEATS=5
# A plain PANN: no orthogonality constraint, L1 regularization, or truncation.
PLAIN=(orth_typ=none orth_strength=0 nn_l1_reg_coeff=0 pn_l1_reg_coeff=0
       nn_truncate=false pn_truncate=false)

failed=()
MODE=()  # extra benchmark_naive.py options

benchmark() {  # benchmark NAME CONFIG [KEY=VALUE ...]
    local name=$1 config=$2
    shift 2
    local output=runs/efficiency_$name
    if [[ -f $output/summary.csv ]]; then
        echo "== $name: already done, skipping ($output)"
        return
    fi
    if [[ -e $output ]]; then
        echo "== $name: $output is left over from an unfinished run. Delete it and rerun."
        failed+=("$name")
        return
    fi
    echo "== $name: started $(date +%H:%M)"
    python3 experiments/benchmark_naive.py ${MODE[@]+"${MODE[@]}"} --config "$config" --set "${PLAIN[@]}" "$@" \
        --steps "$STEPS" --repeats "$REPEATS" --output "$output" 2>&1 | tee "runs/efficiency_$name.log" \
        || failed+=("$name")
}

mkdir -p runs
# The PANN against its naive version.
benchmark poisson   experiments/test5/configs/fig5_1_reproduce_pann.json
benchmark allencahn experiments/test6/configs/fig5_3_reproduce_pann.json
benchmark kdv       experiments/test7/configs/fig5_4_reproduce_pann.json Ncol_pts=4096
benchmark ks        experiments/test8/configs/fig5_5_reproduce_pann.json Ncol_pts=4096

# The neural network alone.
MODE=(--network)
benchmark poisson_network   experiments/test5/configs/fig5_1_reproduce_pann.json
benchmark allencahn_network experiments/test6/configs/fig5_3_reproduce_pann.json
benchmark kdv_network       experiments/test7/configs/fig5_4_reproduce_pann.json Ncol_pts=4096
benchmark ks_network        experiments/test8/configs/fig5_5_reproduce_pann.json Ncol_pts=4096

if ((${#failed[@]})); then
    echo "Failed or gave a warning: ${failed[*]}. See the messages above."
    exit 1
fi
echo "All benchmarks finished. Results are in runs/efficiency_*/summary.csv"

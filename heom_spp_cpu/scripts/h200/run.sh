#!/usr/bin/env bash
# On H200: bash scripts/h200/run.sh  (detaches and prints the results path).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$here/../.."
if [[ ${1:-} != --inside ]]; then
    parent=${OUT_PARENT:-"$HOME/results/heom_spp_cpu"}
    mkdir -p "$parent"
    root=$(mktemp -d "$parent/validation-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
    root=$(cd "$root" && pwd)
    session="heom-spp-${root##*/}"
    tmux new-session -d -s "$session" bash "$here/run.sh" --inside "$root"
    printf 'tmux %s\nResults %s\n' "$session" "$root"
    exit 0
fi
root=$2
exec > >(tee -a "$root/run.log") 2>&1
echo "$$" > "$root/pid"
py=${PYTHON:-"$HOME/envs/heom-spp-cpu/bin/python"}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
trap 'rc=$?; echo "$rc" > "$root/exit_code"' EXIT
git rev-parse HEAD > "$root/git-head"
cp "$here/"{run.sh,measure.py,probe_scaling.py,report.py} "$root/"
"$py" -m pip freeze > "$root/environment.txt"
measure() {
    local name=$1
    shift
    "$py" "$here/measure.py" "$root/$name.resources.json" "$py" -m heom_spp.cli "$@" >"$root/$name.log" 2>&1
}
compare() {
    "$py" -m heom_spp.cli compare "$root/$1" "$root/$2" --output "$root/$2-vs-$1.json" "${@:3}"
}
small=(--example one-qubit --bath static --modes-per-qubit 1 --levels 6
       --rotation-ns 1 --sigma 0.1 --heom-bond 6 --time-bond 6 --assembly-bond 32)
measure small-sparse run "${small[@]}" --engine dense --output "$root/small-sparse"
for dt in 0.2 0.1 0.05; do
    for engine in tdvp rk4; do
        name=small-$engine-$dt
        measure "$name" run "${small[@]}" --engine "$engine" --max-dt "$dt" --output "$root/$name"
        compare small-sparse "$name" --tolerance 2e-6
    done
done
"$py" - "$root" <<'PY'
from pathlib import Path
import sys
from heom_spp.native import ising_sqisw_layers
for n in (4, 5):
    ising_sqisw_layers(n, steps=1).save(Path(sys.argv[1]) / f"layers-{n}.json")
PY

target() (
    set -e
    local n=$1 slots=$2 workers=$3 hb=$4 tb=$5 dt=$6
    local common=(--layers-json "$root/layers-$n.json" --slot-limit "$slots" --square-native
                  --bath static --topology independent --sigma 0.001 --noise-coupling Z/2)
    local name=q$n-tdvp
    measure "$name" run "${common[@]}" --engine tdvp --workers "$workers" --levels 6 \
        --heom-bond "$hb" --time-bond "$tb" --assembly-bond 32 --max-dt "$dt" \
        --positivity-max-entries 1048576 --output "$root/$name"
)
reference() (
    set -e
    local n=$1 slots=$2 name=q$1-ref
    local common=(--layers-json "$root/layers-$n.json" --slot-limit "$slots" --square-native
                  --bath static --topology independent --sigma 0.001 --noise-coupling Z/2)
    for bond in 32 64; do
        measure "$name-$bond" reference "${common[@]}" --nodes 6 --time-bond "$bond" \
            --positivity-max-entries 1048576 --output "$root/$name-$bond"
    done
    compare "$name-32" "$name-64"
)
# Each size has its own solver and reference. Wait for every independent job on failure.
target 4 4 "${W4:-12}" 8 8 1 & p4=$!
target 5 2 "${W5:-4}" 4 4 2 & p5=$!
reference 4 4 & r4=$!
reference 5 2 & r5=$!
(
    for w in 1 2 4; do
        "$py" "$here/measure.py" "$root/probes-w$w.resources.json" "$py" "$here/probe_scaling.py" "$root" "$w"
    done
) & scaling=$!
failed=0
for pair in "4 $p4 $r4" "5 $p5 $r5"; do
    read -r n solver ref <<< "$pair"
    solver_status=0; ref_status=0
    wait "$solver" || solver_status=$?
    wait "$ref" || ref_status=$?
    if (( solver_status == 0 && ref_status == 0 )); then
        compare "q$n-ref-64" "q$n-tdvp" || failed=1
    else
        echo "q$n solver=$solver_status reference=$ref_status"
        failed=1
    fi
done
wait "$scaling" || failed=1
if (( failed == 0 )); then
    "$py" "$here/report.py" "$root"
fi
exit "$failed"

"""Five-qubit two-layer sensitivity scan against a saved static reference."""
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

AXES = {"heom_bond": (8, 16), "time_bond": (8, 16), "max_dt": (1.0, 0.5)}


def read(path):
    return json.loads(path.read_text())


def main(previous, out):
    base = previous / "q5-tdvp"
    ref = previous / "q5-ref-64"
    cfg = read(base / "config.json")
    if (cfg["heom_bond"], cfg["time_bond"], cfg["max_dt"], cfg["slot_limit"]) != (4, 4, 2, 2):
        raise ValueError("unexpected baseline")
    for filename in ("layers.json", "noise.json", "pulse_schedule.json"):
        if read(base / filename) != read(ref / filename):
            raise ValueError(f"reference mismatch: {filename}")
    if read(base / "summary.json")["model"]["n_qubits"] != 5:
        raise ValueError("expected five qubits")
    ref_info = read(ref / "summary.json")
    tolerance = 0.01 * ref_info["correlation_l2"]
    command = read(previous / "q5-tdvp.resources.json")["command"]
    baseline = read(previous / "q5-tdvp-vs-q5-ref-64.json")["joint_l2"]
    if Path(command[0]).resolve() != Path(sys.executable).resolve():
        raise ValueError("Python executable changed")
    package = Path(__file__).resolve().parents[2]
    for filename, digest in read(base / "summary.json")["source"]["source_sha256"].items():
        if sha256((package / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"solver source changed: {filename}")
    manifest = dict(previous=str(previous), baseline_joint_l2=baseline, tolerance=tolerance,
                    axes=AXES, workers=cfg["workers"],
                    reference_sha256=sha256((ref / "spp.npz").read_bytes()).hexdigest())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    env = {**os.environ, **dict.fromkeys(("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                         "OMP_NUM_THREADS", "BLIS_NUM_THREADS"), "1")}
    def scan(axis):
        records = []
        option = "--" + axis.replace("_", "-")
        for level, value in enumerate(AXES[axis], 1):
            name = f"{axis}-{value:g}"
            case = out / name
            args = command.copy()
            args[args.index("--output") + 1] = str(case)
            args[args.index(option) + 1] = str(value)
            costs = out / f"{name}.resources.json"
            diff = out / f"{name}.comparison.json"
            print(f"start {name}", flush=True)
            with (out / f"{name}.log").open("x") as log:
                subprocess.run([sys.executable, str(Path(__file__).with_name("measure.py")),
                                str(costs), *args], env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                actual = read(case / "config.json")
                if actual != {**cfg, axis: value, "output": str(case)}:
                    raise ValueError(f"{name}: other options changed")
                for filename in ("layers.json", "noise.json", "pulse_schedule.json"):
                    if read(case / filename) != read(ref / filename):
                        raise ValueError(f"{name}: {filename} changed")
                subprocess.run([sys.executable, "-m", "heom_spp.cli", "compare",
                                str(ref), str(case), "--output", str(diff)],
                               env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            error = read(diff)
            cost = read(costs)
            prob = read(case / "summary.json")["probability"]
            reduction = baseline - error["joint_l2"]
            row = dict(axis=axis, refinement_factor=2**level, value=value, joint_l2=error["joint_l2"],
                       l2_reduction=reduction, improvement_factor=baseline/error["joint_l2"] if error["joint_l2"] else None,
                       marginal_max_abs=error["marginal_max_abs"], negative_mass=prob["negative_mass"],
                       normalization_error=prob["normalization_error"], meets_l2_target=error["joint_l2"] <= tolerance,
                       wall_seconds=cost["wall_seconds"], peak_tree_rss_GiB=cost["sampled_tree_rss_bytes"]/2**30)
            (out / f"{name}.metrics.json").write_text(json.dumps(row, indent=2))
            print(f"finished {name}: L2={row['joint_l2']:.6g}, reduction={reduction:.6g}", flush=True)
            records.append(row)
        return records

    with ThreadPoolExecutor(max_workers=len(AXES)) as pool:
        rows = [row for pair in pool.map(scan, AXES) for row in pair]
    rows.sort(key=lambda r: (r["refinement_factor"], -r["l2_reduction"]))
    with (out / "ranking.csv").open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for factor in (2, 4):
        group = [r for r in rows if r["refinement_factor"] == factor]
        largest = max(group, key=lambda r: abs(r["l2_reduction"]))
        best = group[0]
        print(f"{factor}x refinement: largest absolute change {largest['axis']}, "
              f"signed reduction {largest['l2_reduction']:.6g}; "
              f"lowest L2 {best['axis']}={best['value']}, L2={best['joint_l2']:.6g}", flush=True)


if __name__ == "__main__":
    previous, out = map(Path, sys.argv[1:])
    try:
        main(previous, out)
    except BaseException:
        (out / "exit_code").write_text("1\n")
        raise
    (out / "exit_code").write_text("0\n")

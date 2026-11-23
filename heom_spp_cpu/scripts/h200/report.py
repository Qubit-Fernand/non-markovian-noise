"""Summarize completed validation runs without reading their large tensors."""
import json
from pathlib import Path
import sys


def main():
    folder = Path(sys.argv[1])
    def read(name):
        return json.loads((folder / name).read_text())

    rows = []
    for n in (4, 5):
        name = f"q{n}-tdvp"
        ref = read(f"q{n}-ref-64/summary.json")
        run = read(f"{name}/summary.json")
        cost = read(f"{name}.resources.json")
        delta = read(f"{name}-vs-q{n}-ref-64.json")
        signal = ref["correlation_l2"]
        target = 0.01 * signal
        quadrature_change = ref["quadrature"]["quadrature_check_l2"]
        bond_change = read(f"q{n}-ref-64-vs-q{n}-ref-32.json")["joint_l2"]
        rows.append(dict(qubits=n, layers=len(run["construction"]), workers=run["config"]["workers"],
                         seconds=cost["wall_seconds"], construction_seconds=run["construction_seconds"],
                         peak_tree_rss_GiB=cost["sampled_tree_rss_bytes"]/2**30,
                         joint_l2=delta["joint_l2"], marginal_max_abs=delta["marginal_max_abs"],
                         correlation_l2=signal, tolerance=target,
                         reference_node_change=quadrature_change, reference_bond_change=bond_change,
                         within_tolerance=all(e <= target for e in (delta["joint_l2"], quadrature_change, bond_change)),
                         probability=run["probability"], stages=run["construction"]))
    (folder / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
    for row in rows:
        print(f'{row["qubits"]} qubits, {row["layers"]} layers: {row["seconds"]:.1f} s, '
              f'{row["peak_tree_rss_GiB"]:.2f} GiB, L2={row["joint_l2"]:.3e}, '
              f'target={row["tolerance"]:.3e}, pass={row["within_tolerance"]}')


if __name__ == "__main__":
    main()

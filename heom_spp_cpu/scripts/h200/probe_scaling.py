"""Measure a fixed sample of first-layer five-qubit TDVP responses on Linux."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
from heom_spp.cli import argument_parser, make_model
from heom_spp.pauli import paulis

# Set once per spawned process, including the single-process case.
def initialize(layers):
    global engine, slots, probes, root
    args = argument_parser().parse_args([
        "run", "--output", ".", "--layers-json", layers, "--slot-limit", "2",
        "--square-native", "--bath", "static", "--sigma", "0.001", "--levels", "6",
        "--engine", "tdvp", "--heom-bond", "4", "--max-dt", "2",
    ])
    engine, slots, _ = make_model(args)
    engine.prepare(slots)
    probes = paulis(engine.n)
    root = engine.root()


def response(label):
    memory = engine.response(slots[0], probes[label], root)
    return memory.value([0] * len(memory.cores))


def main():
    folder, workers = Path(sys.argv[1]), int(sys.argv[2])
    layers = str(folder / "layers-5.json")
    labels = np.random.default_rng(19).choice(1024, 32, replace=False).tolist()
    start = time.perf_counter()
    if workers == 1:
        initialize(layers)
        values = list(map(response, labels))
    else:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                 initializer=initialize, initargs=(layers,)) as pool:
            values = list(pool.map(response, labels, chunksize=2))
    seconds = time.perf_counter() - start
    report = dict(workers=workers, layer=0, root_bath=True, labels=labels, seconds=seconds,
                  probes_per_second=len(labels)/seconds,
                  root_values=[[float(v.real), float(v.imag)] for v in values])
    if workers > 1:
        serial = json.loads((folder / "probes-w1.json").read_text())
        expected = np.array([complex(*v) for v in serial["root_values"]])
        assert labels == serial["labels"]
        report["maximum_root_value_difference"] = float(np.max(np.abs(expected - values)))
        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-10)
    (folder / f"probes-w{workers}.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

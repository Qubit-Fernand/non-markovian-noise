"""Enumerate a one-qubit, two-slot correlated SPP and both mitigation kernels."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import Truncation, walsh
from .circuits import response_tensor
from .demo import versions
from .heom import DenseHermiteHEOM, Mode, Segment, Slot
from .mitigation import amplify, pseudoinverse_dense
from .pauli import X, Z
from .process import build_spp, probability_report


def real_table(mps):
    values = mps.dense()
    np.testing.assert_allclose(values.imag, 0, atol=1e-13)
    return values.real


def write_table(path, axes, columns):
    with path.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow([*axes, *columns])
        for i, first in enumerate("IXYZ"):
            for j, second in enumerate("IXYZ"):
                writer.writerow([first, second, *(table[i, j] for table in columns.values())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new results directory")
    output = parser.parse_args().output
    duration, sigma, gamma, levels = 0.7, 0.55, 0.2, 10
    rcond = 1e-12
    slots = [Slot((Segment(0*Z, duration),), "idle")] * 2
    model = DenseHermiteHEOM([Mode(Z/2, sigma, gamma, levels)])
    p, _ = build_spp(model, slots, time_truncation=Truncation(cutoff=1e-14))
    quality = probability_report(p)
    if not quality["valid"]:
        raise ValueError(f"Invalid SPP: {quality}")
    history = real_table(p)
    f = real_table(walsh(p, 1))
    q = pseudoinverse_dense(p, 1, rcond=rcond)
    correction = real_table(q)
    fq = real_table(walsh(q, 1))

    # C[c,d] = p(c XOR d), with a packed history 4*a1 + a2.
    labels = np.arange(history.size)
    convolution = history.ravel()[np.bitwise_xor.outer(labels, labels)]
    delta = np.eye(1, history.size).ravel()
    oracle = np.linalg.pinv(convolution, rcond=rcond) @ delta
    np.testing.assert_allclose(correction.ravel(), oracle, atol=1e-13, rtol=0)
    corrected = (convolution @ correction.ravel()).reshape(4, 4)
    response = response_tensor(slots, X, initial=np.ones(2)/np.sqrt(2))
    histories = {"p": history}
    spectra = {"F_p": f}
    expectations = {1: float(np.sum(history * response))}
    direct = history.ravel()
    for gain in (2, 3):
        amplified, _ = amplify(p, 1, gain)
        table = real_table(amplified)
        direct = convolution @ direct
        np.testing.assert_allclose(table.ravel(), direct, atol=1e-13, rtol=0)
        np.testing.assert_allclose(real_table(walsh(amplified, 1)), f**gain, atol=1e-13, rtol=0)
        histories[f"p_gain_{gain}"] = table
        spectra[f"F_p_power_{gain}"] = f**gain
        expectations[gain] = float(np.sum(table * response))
    histories.update(q_pec=correction, p_convolved_q=corrected)
    spectra.update(F_q=fq, F_p_times_F_q=f*fq)
    overhead = float(np.sum(np.abs(correction)))
    summary = dict(
        model="one shared stationary OU mode, operator Z/2, two idle slots, gate-after",
        duration_per_slot=duration, sigma=sigma, gamma=gamma, levels=levels,
        time_units="arbitrary", time_svd_cutoff=1e-14, rcond=rcond, versions=versions(),
        probability=quality, min_abs_F_p=float(np.min(np.abs(f))),
        retained_modes=int(np.sum(np.abs(f) > rcond*np.max(np.abs(f)))),
        p_ZZ_independent=float(history[3, :].sum()*history[:, 3].sum()),
        pec_gamma=overhead, pec_gamma_squared=overhead**2,
        pec_error_to_pinv_max=float(np.max(np.abs(correction.ravel()-oracle))),
        pec_residual_to_identity_max=float(np.max(np.abs(corrected.ravel()-delta))),
        initial="|+>", observable="X", ideal=float(response[0, 0]), gains=expectations,
        richardson_123=3*expectations[1]-3*expectations[2]+expectations[3],
        pec_expectation=float(np.sum(corrected*response)),
    )
    output.mkdir(parents=True, exist_ok=False)
    write_table(output/"histories.csv", ("a1", "a2"), histories)
    write_table(output/"walsh.csv", ("b1", "b2"), spectra)
    (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")


if __name__ == "__main__":
    main()

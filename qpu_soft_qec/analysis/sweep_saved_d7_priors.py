"""重用已分類的 d=7 IQ，離線測試 9 組 Stim prior；不重 fit、不送 QPU。"""

from pathlib import Path

import numpy as np
from softinfo.decode import SoftMatcher

from qpu_soft_qec.analysis.decode_rep_hardware import (
    load_calibrated_circuit_noise,
)
from qpu_soft_qec.config import DATA_DIR
from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


BASE_FILE = DATA_DIR / (
    "rep7_sub0_calczidle_v1_leakoff_tau1_cz1_kde_fixed.npz"
)
SNAPSHOT = DATA_DIR / (
    "noise_snapshots/d7_qec_dcbsos247qes73bna790_properties.json"
)

SCALES = (0.5, 1.0, 2.0)


def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(
            f"找不到 {path}。請把 BASE_FILE 改成已完成的 "
            "d=7 calibrated-CZ/idle、leakage-off 輸出檔。"
        )
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def scale_tag(value):
    return f"{value:g}".replace(".", "p")


def main():
    base = load_npz(BASE_FILE)

    measurements = np.asarray(
        base["kde_fixed_measurements"], dtype=bool
    )
    p_soft = np.asarray(base["kde_fixed_p_soft"], dtype=float)
    p_static = np.asarray(base["kde_fixed_p_static"], dtype=float)

    distance = int(np.asarray(base["distance"]).item())
    rounds = int(np.asarray(base["rounds"]).item())
    chain = [int(q) for q in np.asarray(base["physical_chain"]).ravel()]
    qec_job_id = str(np.asarray(base["job_id"]).item())

    if distance != 7:
        raise ValueError(f"BASE_FILE distance={distance}，預期 d=7")
    if measurements.shape != p_soft.shape:
        raise ValueError(
            f"measurements {measurements.shape} 和 "
            f"p_soft {p_soft.shape} shape 不一致"
        )

    shots = measurements.shape[0]
    print(f"Reusing classified data: {BASE_FILE}")
    print(f"QEC job={qec_job_id}, d={distance}, rounds={rounds}, shots={shots}")
    print(f"measurements={measurements.shape}, p_static={p_static.shape}")
    print("Readout classifiers will NOT be refit.")

    results = {
        "job_id": np.asarray(qec_job_id),
        "distance": np.asarray(distance),
        "rounds": np.asarray(rounds),
        "shots": np.asarray(shots),
        "physical_chain": np.asarray(chain),
        "base_file": np.asarray(str(BASE_FILE)),
    }

    for tau_scale in SCALES:
        for cz_scale in SCALES:
            noise = load_calibrated_circuit_noise(
                chain=chain,
                snapshot_path=SNAPSHOT,
                tau_scale=tau_scale,
                cz_scale=cz_scale,
            )

            circuit = make_stim_rep3_no_reset(
                rounds=rounds,
                distance=distance,
                p2=0.0,
                p_data_x=0.0,
                p_h_ancilla=np.asarray(base["p_h_ancilla"], dtype=float),
                p_h_data=np.asarray(base["p_h_data"], dtype=float),
                p2_left=noise["p2_left"],
                p2_right=noise["p2_right"],
                idle_pauli_data=noise["idle_pauli_data"],
            )

            matcher = SoftMatcher(circuit)

            static_fail = np.asarray(
                matcher.decode_static(measurements, p_static),
                dtype=bool,
            ).ravel()
            dynamic_fail = np.asarray(
                matcher.decode_soft(measurements, p_soft),
                dtype=bool,
            ).ravel()

            static_only = int(np.sum(static_fail & ~dynamic_fail))
            dynamic_only = int(np.sum(dynamic_fail & ~static_fail))
            disagree = int(np.sum(static_fail != dynamic_fail))

            tag = (
                f"tau{scale_tag(tau_scale)}_"
                f"cz{scale_tag(cz_scale)}"
            )

            results[f"{tag}_static_fail"] = static_fail
            results[f"{tag}_dynamic_fail"] = dynamic_fail
            results[f"{tag}_p2_left"] = noise["p2_left"]
            results[f"{tag}_p2_right"] = noise["p2_right"]
            results[f"{tag}_idle_pauli_data"] = np.asarray(
                noise["idle_pauli_data"], dtype=float
            )

            print(
                f"{tag}: static={int(static_fail.sum())}/{shots}, "
                f"dynamic={int(dynamic_fail.sum())}/{shots}, "
                f"static-only={static_only}, "
                f"dynamic-only={dynamic_only}, "
                f"disagree={disagree}"
            )

    output_path = DATA_DIR / "d7_calibrated_prior_sweep.npz"
    np.savez_compressed(output_path, **results)
    print("Saved:", output_path)


if __name__ == "__main__":
    main()

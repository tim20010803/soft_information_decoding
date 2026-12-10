"""重用五條 d=3 子鏈的已分類資料，離線測 9 組 CZ/idle priors。"""

import json
from pathlib import Path

import numpy as np
from softinfo.decode import SoftMatcher

from qpu_soft_qec.config import DATA_DIR
from qpu_soft_qec.analysis.decode_rep_hardware import (
    load_calibrated_circuit_noise,
)
from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


SNAPSHOT = DATA_DIR / (
    "noise_snapshots/d7_qec_dcbsos247qes73bna790_properties.json"
)
SCALES = (0.5, 1.0, 2.0)


def load_npz(path):
    if not path.exists():
        raise FileNotFoundError(f"找不到檔案：{path}")
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def tag_scale(x):
    return f"{x:g}".replace(".", "p")


def main():
    if not SNAPSHOT.exists():
        raise FileNotFoundError(f"找不到 backend snapshot：{SNAPSHOT}")

    all_results = {}
    summary = []
    expected_job_id = None

    for sub in range(5):
        base_path = DATA_DIR / (
            f"rep3_no_reset_50round_subchain_{sub}_off_kde_fixed_decode.npz"
        )
        base = load_npz(base_path)

        job_id = str(np.asarray(base["job_id"]).item())
        if expected_job_id is None:
            expected_job_id = job_id
        elif job_id != expected_job_id:
            raise ValueError(
                f"子鏈 QEC job ID 不一致：{expected_job_id} vs {job_id}"
            )

        chain = [
            int(q) for q in np.asarray(base["physical_chain"]).ravel()
        ]
        if len(chain) != 5:
            raise ValueError(f"預期 d=3 chain 長度 5，收到：{chain}")

        measurements = np.asarray(
            base["kde_fixed_measurements"], dtype=bool
        )
        p_soft = np.asarray(base["kde_fixed_p_soft"], dtype=float)
        p_static = np.asarray(base["kde_fixed_p_static"], dtype=float)
        p_h_ancilla = np.asarray(base["p_h_ancilla"], dtype=float)
        p_h_data = np.asarray(base["p_h_data"], dtype=float)

        if measurements.shape != p_soft.shape:
            raise ValueError(
                f"subchain {sub}: measurements/p_soft shape 不一致"
            )

        shots = measurements.shape[0]
        rounds = int(np.asarray(base["rounds"]).item())

        # 舊版 scalar-prior 結果，作為同一批 shots 的配對參考。
        old_static = np.asarray(
            base["kde_fixed_static_fail"], dtype=bool
        ).ravel()
        old_dynamic = np.asarray(
            base["kde_fixed_dynamic_fail"], dtype=bool
        ).ravel()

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
                    distance=3,
                    p2=0.0,
                    p_data_x=0.0,
                    p_h_ancilla=p_h_ancilla,
                    p_h_data=p_h_data,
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

                key = f"sub{sub}_tau{tag_scale(tau_scale)}_cz{tag_scale(cz_scale)}"

                all_results[f"{key}_static_fail"] = static_fail
                all_results[f"{key}_dynamic_fail"] = dynamic_fail

                row = {
                    "subchain": sub,
                    "chain": chain,
                    "tau_scale": tau_scale,
                    "cz_scale": cz_scale,
                    "shots": shots,
                    "static_failures": int(static_fail.sum()),
                    "dynamic_failures": int(dynamic_fail.sum()),
                    "static_only": int(np.sum(static_fail & ~dynamic_fail)),
                    "dynamic_only": int(np.sum(dynamic_fail & ~static_fail)),
                    "disagree": int(np.sum(static_fail != dynamic_fail)),
                    "static_changed_vs_placeholder": int(
                        np.sum(static_fail != old_static)
                    ),
                    "dynamic_changed_vs_placeholder": int(
                        np.sum(dynamic_fail != old_dynamic)
                    ),
                }
                summary.append(row)

                print(
                    f"d3 sub{sub} tau={tau_scale:g} cz={cz_scale:g}: "
                    f"static={row['static_failures']}/{shots}, "
                    f"dynamic={row['dynamic_failures']}/{shots}, "
                    f"static-only={row['static_only']}, "
                    f"dynamic-only={row['dynamic_only']}, "
                    f"changed(old)={row['static_changed_vs_placeholder']}/"
                    f"{row['dynamic_changed_vs_placeholder']}"
                )

    output_npz = DATA_DIR / "d3_calibrated_prior_sweep_masks.npz"
    np.savez_compressed(
        output_npz,
        job_id=np.asarray(expected_job_id),
        snapshot=np.asarray(str(SNAPSHOT)),
        **all_results,
    )

    output_json = DATA_DIR / "d3_calibrated_prior_sweep_summary.json"
    output_json.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved masks: {output_npz}")
    print(f"Saved summary: {output_json}")


if __name__ == "__main__":
    main()

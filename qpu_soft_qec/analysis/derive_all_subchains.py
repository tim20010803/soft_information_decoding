"""從 d=7 job 擷取全部連續 d=3/d=5 子鏈。離線操作，不提交 QPU。"""

import json
from pathlib import Path

import numpy as np

from qpu_soft_qec.config import (
    LOGICAL_STATE,
    physical_chain_for_distance,
    state_tag,
)


DATA_DIR = Path("qpu_soft_qec/data")

SOURCE_DISTANCE = 7
SOURCE_CHAIN = physical_chain_for_distance(SOURCE_DISTANCE)

# 邏輯態沿用 config.LOGICAL_STATE；calibration 與 pair rates 各態共用。
TAG = state_tag(LOGICAL_STATE)
QEC_SOURCE = DATA_DIR / f"rep7_no_reset_50round{TAG}_iq.npz"
TERMINAL_SOURCE = DATA_DIR / "readout_calibration_d7_latest.npz"
MID_SOURCE = DATA_DIR / "midcircuit_calibration_d7_latest.npz"
PAIR_RATES_SOURCE = DATA_DIR / "pair_flip_rates_d7_20261208_170051.json"


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def get_columns(source_qubits, target_qubits, label):
    source_qubits = [int(q) for q in source_qubits]
    target_qubits = [int(q) for q in target_qubits]
    missing = [q for q in target_qubits if q not in source_qubits]
    if missing:
        raise ValueError(f"{label} 缺少 qubits: {missing}")
    return [source_qubits.index(q) for q in target_qubits]


def main():
    for path in (QEC_SOURCE, TERMINAL_SOURCE, MID_SOURCE, PAIR_RATES_SOURCE):
        if not path.exists():
            raise FileNotFoundError(f"找不到來源檔案：{path}")

    qec = load_npz(QEC_SOURCE)
    terminal = load_npz(TERMINAL_SOURCE)
    mid = load_npz(MID_SOURCE)
    rates = json.loads(PAIR_RATES_SOURCE.read_text(encoding="utf-8"))

    source_chain = [int(q) for q in qec["physical_qubits"]]
    expected_chain = [int(q) for q in SOURCE_CHAIN]
    if source_chain != expected_chain:
        raise ValueError(
            f"QEC archive chain={source_chain}，預期={expected_chain}"
        )

    rounds = int(np.asarray(qec["rounds"]).item())
    shots = len(qec["data"])
    source_data = source_chain[::2]
    source_ancilla = source_chain[1::2]

    terminal_source_qubits = [int(q) for q in terminal["physical_qubits"]]
    mid_source_qubits = [int(q) for q in mid["physical_qubits"]]

    rates_by_qubit = {
        int(item["qubit"]): item for item in rates["results"]
    }

    for target_distance in (5, 3):
        n_windows = SOURCE_DISTANCE - target_distance + 1

        for window_index in range(n_windows):
            # 依 data-qubit index 滑動；對應交錯 chain 的偶數起點。
            chain_start = 2 * window_index
            target_chain = source_chain[
                chain_start : chain_start + (2 * target_distance - 1)
            ]
            target_data = target_chain[::2]
            target_ancilla = target_chain[1::2]

            data_cols = get_columns(
                source_data, target_data, "QEC data"
            )
            ancilla_cols = get_columns(
                source_ancilla, target_ancilla, "QEC ancilla"
            )

            tag = f"d{target_distance}_subchain_{window_index}"

            # ----- 擷取 QEC IQ -----
            derived_qec = dict(qec)
            for r in range(rounds):
                name = f"syn_{r}"
                derived_qec[name] = qec[name][:, ancilla_cols]
                if derived_qec[name].shape != (shots, target_distance - 1):
                    raise ValueError(
                        f"{tag} {name} shape 錯誤：{derived_qec[name].shape}"
                    )

            derived_qec["data"] = qec["data"][:, data_cols]
            if derived_qec["data"].shape != (shots, target_distance):
                raise ValueError(
                    f"{tag} data shape 錯誤：{derived_qec['data'].shape}"
                )

            derived_qec.update({
                "distance": np.asarray(target_distance),
                "physical_chain": np.asarray(target_chain),
                "physical_qubits": np.asarray(target_chain),
                "source_distance": np.asarray(SOURCE_DISTANCE),
                "subchain_index": np.asarray(window_index),
                "subchain_start_data_index": np.asarray(window_index),
                "derivation": np.asarray(
                    "contiguous subchain extracted from one d=7 QEC job"
                ),
            })

            qec_out = DATA_DIR / (
                f"rep{target_distance}_no_reset_{rounds}round{TAG}_"
                f"subchain_{window_index}_iq.npz"
            )
            np.savez_compressed(qec_out, **derived_qec)

            # ----- 擷取 calibration IQ -----
            terminal_cols = get_columns(
                terminal_source_qubits, target_data, "terminal calibration"
            )
            mid_cols = get_columns(
                mid_source_qubits, target_ancilla, "measure_2 calibration"
            )

            derived_terminal = dict(terminal)
            derived_mid = dict(mid)

            for name in ("first0", "second0", "first1", "second1"):
                derived_terminal[name] = terminal[name][:, terminal_cols]
                derived_mid[name] = mid[name][:, mid_cols]

            derived_terminal.update({
                "physical_qubits": np.asarray(target_data),
                "physical_chain": np.asarray(target_chain),
                "distance": np.asarray(target_distance),
                "source_distance": np.asarray(SOURCE_DISTANCE),
                "subchain_index": np.asarray(window_index),
            })
            derived_mid.update({
                "physical_qubits": np.asarray(target_ancilla),
                "physical_chain": np.asarray(target_chain),
                "distance": np.asarray(target_distance),
                "source_distance": np.asarray(SOURCE_DISTANCE),
                "subchain_index": np.asarray(window_index),
            })

            terminal_out = DATA_DIR / (
                f"readout_calibration_{tag}.npz"
            )
            mid_out = DATA_DIR / (
                f"midcircuit_calibration_{tag}.npz"
            )
            np.savez_compressed(terminal_out, **derived_terminal)
            np.savez_compressed(mid_out, **derived_mid)

            # ----- 擷取 pair-rate JSON -----
            needed = set(target_data + target_ancilla)
            missing_rates = sorted(needed - set(rates_by_qubit))
            if missing_rates:
                raise ValueError(f"{tag} rates 缺少 qubits: {missing_rates}")

            derived_rates = dict(rates)
            derived_rates.update({
                "distance": target_distance,
                "source_distance": SOURCE_DISTANCE,
                "subchain_index": window_index,
                "subchain_start_data_index": window_index,
                "physical_chain": target_chain,
                "derivation": (
                    "qubit-specific rates selected from d=7 calibration"
                ),
                "results": [
                    rates_by_qubit[q]
                    for q in target_ancilla + target_data
                ],
            })

            rates_out = DATA_DIR / f"pair_flip_rates_{tag}.json"
            rates_out.write_text(
                json.dumps(derived_rates, indent=2),
                encoding="utf-8",
            )

            print(f"\n{tag}")
            print("  chain:", target_chain)
            print("  data:", target_data)
            print("  ancilla:", target_ancilla)
            print("  QEC:", qec_out)
            print("  terminal calibration:", terminal_out)
            print("  measure_2 calibration:", mid_out)
            print("  pair rates:", rates_out)
            print(
                f"  rounds={rounds}, shots={shots}, "
                f"syn shape={(shots, target_distance - 1)}, "
                f"data shape={(shots, target_distance)}"
            )


if __name__ == "__main__":
    main()

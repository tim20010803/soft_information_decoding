"""從 d=7 archive 擷取巢狀 d=5 子鏈；只做離線分析，不提交 QPU job。"""

import json
from pathlib import Path

import numpy as np

from qpu_soft_qec.config import physical_chain_for_distance


DATA_DIR = Path("qpu_soft_qec/data")

SOURCE_DISTANCE = 7
TARGET_DISTANCE = 5

QEC_SOURCE = DATA_DIR / "rep7_no_reset_50round_iq.npz"
TERMINAL_SOURCE = DATA_DIR / "readout_calibration_d7_latest.npz"
MID_SOURCE = DATA_DIR / "midcircuit_calibration_d7_latest.npz"
PAIR_RATES_SOURCE = DATA_DIR / "pair_flip_rates_d7_20261208_170051.json"

QEC_TARGET = DATA_DIR / "rep5_no_reset_50round_iq.npz"
TERMINAL_TARGET = DATA_DIR / "readout_calibration_d5_latest.npz"
MID_TARGET = DATA_DIR / "midcircuit_calibration_d5_latest.npz"
PAIR_RATES_TARGET = DATA_DIR / "pair_flip_rates_d5_20261208_subchain_from_d7.json"


def load_npz(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def column_indices(source_ids, target_ids, label):
    source_ids = [int(q) for q in source_ids]
    target_ids = [int(q) for q in target_ids]
    missing = [q for q in target_ids if q not in source_ids]
    if missing:
        raise ValueError(f"{label} source 缺少 qubits: {missing}")
    return [source_ids.index(q) for q in target_ids]


def derive_calibration(source_path, target_path, target_qubits, label):
    source = load_npz(source_path)
    source_qubits = [int(q) for q in source["physical_qubits"]]
    columns = column_indices(source_qubits, target_qubits, label)

    derived = dict(source)
    for name in ("first0", "second0", "first1", "second1"):
        derived[name] = source[name][:, columns]

    derived["physical_qubits"] = np.asarray(target_qubits)
    derived["distance"] = np.asarray(TARGET_DISTANCE)
    derived["physical_chain"] = np.asarray(
        physical_chain_for_distance(TARGET_DISTANCE)
    )
    derived["derived_from_distance"] = np.asarray(SOURCE_DISTANCE)
    derived["derivation"] = np.asarray("nested subchain selected from d=7 calibration")

    for name in ("first0", "second0", "first1", "second1"):
        print(f"{label}.{name}: {source[name].shape} -> {derived[name].shape}")

    np.savez_compressed(target_path, **derived)
    print("Saved:", target_path)


def main():
    for path in (QEC_SOURCE, TERMINAL_SOURCE, MID_SOURCE, PAIR_RATES_SOURCE):
        if not path.exists():
            raise FileNotFoundError(f"找不到來源檔案：{path}")

    source_chain = physical_chain_for_distance(SOURCE_DISTANCE)
    target_chain = physical_chain_for_distance(TARGET_DISTANCE)

    source_data = source_chain[::2]
    source_ancilla = source_chain[1::2]
    target_data = target_chain[::2]
    target_ancilla = target_chain[1::2]

    print("Source d=7 chain:", source_chain)
    print("Target d=5 chain:", target_chain)
    print("Target data:", target_data)
    print("Target ancilla:", target_ancilla)

    # ---- 從 d=7 QEC IQ 取出 d=5 data/ancilla 欄 ----
    qec = load_npz(QEC_SOURCE)
    rounds = int(np.asarray(qec["rounds"]).item())
    shots = int(np.asarray(qec["shots"]).item())

    source_physical = [int(q) for q in qec["physical_qubits"]]
    if source_physical != source_chain:
        raise ValueError(
            f"QEC physical_qubits={source_physical}，預期 d=7 chain={source_chain}"
        )

    data_cols = column_indices(source_data, target_data, "QEC data")
    ancilla_cols = column_indices(source_ancilla, target_ancilla, "QEC ancilla")

    qec_derived = dict(qec)
    for r in range(rounds):
        name = f"syn_{r}"
        qec_derived[name] = qec[name][:, ancilla_cols]

    qec_derived["data"] = qec["data"][:, data_cols]
    qec_derived["distance"] = np.asarray(TARGET_DISTANCE)
    qec_derived["physical_qubits"] = np.asarray(target_chain)
    qec_derived["derived_from_distance"] = np.asarray(SOURCE_DISTANCE)
    qec_derived["derivation"] = np.asarray(
        "nested d=5 subchain selected from d=7 QEC job"
    )

    expected_syn = (shots, TARGET_DISTANCE - 1)
    expected_data = (shots, TARGET_DISTANCE)

    for r in range(rounds):
        name = f"syn_{r}"
        if qec_derived[name].shape != expected_syn:
            raise ValueError(f"{name}: unexpected shape {qec_derived[name].shape}")

    if qec_derived["data"].shape != expected_data:
        raise ValueError(
            f"data: unexpected shape {qec_derived['data'].shape}"
        )

    np.savez_compressed(QEC_TARGET, **qec_derived)
    print(
        f"Saved: {QEC_TARGET}; rounds={rounds}, shots={shots}, "
        f"syn shape={expected_syn}, data shape={expected_data}"
    )

    # ---- 從 d=7 calibration 擷取 d=5 qubit 欄 ----
    derive_calibration(
        TERMINAL_SOURCE,
        TERMINAL_TARGET,
        target_data,
        "terminal",
    )
    derive_calibration(
        MID_SOURCE,
        MID_TARGET,
        target_ancilla,
        "measure_2",
    )

    # ---- 從 d=7 pair-rate JSON 篩選 d=5 所需 qubits ----
    rates = json.loads(PAIR_RATES_SOURCE.read_text(encoding="utf-8"))
    needed = set(target_data + target_ancilla)

    filtered_results = [
        item for item in rates["results"]
        if int(item["qubit"]) in needed
    ]
    found = {int(item["qubit"]) for item in filtered_results}

    if found != needed:
        raise ValueError(
            f"pair-rate JSON 缺少 qubits: {sorted(needed - found)}"
        )

    rates["source_distance"] = SOURCE_DISTANCE
    rates["distance"] = TARGET_DISTANCE
    rates["derivation"] = "nested qubit subset selected from d=7 calibration rates"
    rates["results"] = filtered_results

    PAIR_RATES_TARGET.write_text(
        json.dumps(rates, indent=2),
        encoding="utf-8",
    )
    print("Saved:", PAIR_RATES_TARGET)
    print("Selected pair-rate qubits:", sorted(found))


if __name__ == "__main__":
    main()

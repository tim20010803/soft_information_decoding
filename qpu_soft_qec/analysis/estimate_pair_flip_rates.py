"""離線分析指定 distance 的雙量測校準 pair rates；不提交 QPU job。"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
from softinfo import Readout, postselect

from qpu_soft_qec.config import DISTANCE, KDE_FIXED_BANDWIDTH


DATA_DIR = Path("qpu_soft_qec/data")
TERMINAL_FILE = DATA_DIR / f"readout_calibration_d{DISTANCE}_latest.npz"
MID_FILE = DATA_DIR / f"midcircuit_calibration_d{DISTANCE}_latest.npz"


def load_calibration(path: Path, expected_distance: int, expected_width: int):
    if not path.exists():
        raise FileNotFoundError(f"找不到校準檔：{path}")

    with np.load(path, allow_pickle=False) as f:
        cal = {key: f[key] for key in f.files}

    distance = int(cal["distance"])
    if distance != expected_distance:
        raise ValueError(
            f"{path} 的 distance={distance}，預期 {expected_distance}"
        )

    qubits = [int(q) for q in cal["physical_qubits"]]
    if len(qubits) != expected_width:
        raise ValueError(
            f"{path} 有 {len(qubits)} 個 qubit 欄位，"
            f"預期 {expected_width}: {qubits}"
        )

    arrays = ("first0", "second0", "first1", "second1")
    shots = int(cal["shots_per_circuit"])

    for name in arrays:
        expected_shape = (shots, expected_width)
        if cal[name].shape != expected_shape:
            raise ValueError(
                f"{path}:{name} shape={cal[name].shape}，"
                f"預期 {expected_shape}"
            )

    return cal


def pair_counts(first_bits, second_bits):
    """回傳 00、01、10、11 計數；pair 順序是 first、second。"""
    first_bits = np.asarray(first_bits, dtype=np.uint8).ravel()
    second_bits = np.asarray(second_bits, dtype=np.uint8).ravel()

    if first_bits.shape != second_bits.shape:
        raise ValueError("first/second bit array shape 不相同")

    code = 2 * first_bits + second_bits
    counts = np.bincount(code, minlength=4)

    return {
        "00": int(counts[0]),
        "01": int(counts[1]),
        "10": int(counts[2]),
        "11": int(counts[3]),
    }


def estimate_channel(cal, column, qubit, readout_type):
    first0 = cal["first0"][:, column]
    second0 = cal["second0"][:, column]
    first1 = cal["first1"][:, column]
    second1 = cal["second1"][:, column]

    # postselect 只用來選 KDE training IQ；
    # pair counts 仍使用所有原始校準 shots。
    train0, train1 = postselect(first0, second0, first1, second1)
    if len(train0) == 0 or len(train1) == 0:
        raise ValueError(f"Q{qubit}: postselect 後有一類沒有 training IQ")

    model = Readout(
        train0,
        train1,
        bandwidth=KDE_FIXED_BANDWIDTH,
    )

    def classify(iq):
        bits, _ = model(iq, leakage=False)
        return np.asarray(bits, dtype=np.uint8).ravel()

    pairs0 = pair_counts(classify(first0), classify(second0))
    pairs1 = pair_counts(classify(first1), classify(second1))

    n0 = sum(pairs0.values())
    n1 = sum(pairs1.values())

    # 沿用目前分析所採用的 pair 定義：
    # prepared |0>: 10=soft, 11=hard
    # prepared |1>: 01=soft, 00=hard
    ps0 = pairs0["10"] / n0
    ph0 = pairs0["11"] / n0
    ps1 = pairs1["01"] / n1
    ph1 = pairs1["00"] / n1

    result = {
        "readout_type": readout_type,
        "qubit": int(qubit),
        "training_kept_0": int(len(train0)),
        "training_kept_1": int(len(train1)),
        "shots_0": int(n0),
        "shots_1": int(n1),
        "pairs_0": pairs0,
        "pairs_1": pairs1,
        "p_s_0": float(ps0),
        "p_h_0": float(ph0),
        "p_s_1": float(ps1),
        "p_h_1": float(ph1),
        "p_s_mean": float(0.5 * (ps0 + ps1)),
        "p_h_mean": float(0.5 * (ph0 + ph1)),
    }

    print(f"\n{readout_type} Q{qubit}")
    print(
        f"  KDE training kept: |0> {len(train0)}/{n0}, "
        f"|1> {len(train1)}/{n1}"
    )
    print("  |0> pair counts:", pairs0)
    print("  |1> pair counts:", pairs1)
    print(f"  |0>: p_s={ps0:.6%}, p_h={ph0:.6%}")
    print(f"  |1>: p_s={ps1:.6%}, p_h={ph1:.6%}")
    print(
        f"  equal-state mean: "
        f"p_s={result['p_s_mean']:.6%}, "
        f"p_h={result['p_h_mean']:.6%}"
    )

    return result


def main():
    distance = int(DISTANCE)

    terminal = load_calibration(
        TERMINAL_FILE,
        expected_distance=distance,
        expected_width=distance,
    )
    mid = load_calibration(
        MID_FILE,
        expected_distance=distance,
        expected_width=distance - 1,
    )

    print("Distance:", distance)
    print("Terminal calibration job:", str(terminal["job_id"].item()))
    print("Measure_2 calibration job:", str(mid["job_id"].item()))
    print("Terminal qubits:", [int(q) for q in terminal["physical_qubits"]])
    print("Ancilla qubits:", [int(q) for q in mid["physical_qubits"]])
    print("KDE bandwidth:", KDE_FIXED_BANDWIDTH)

    results = []

    for column, qubit in enumerate(mid["physical_qubits"]):
        results.append(
            estimate_channel(mid, column, int(qubit), "measure_2")
        )

    for column, qubit in enumerate(terminal["physical_qubits"]):
        results.append(
            estimate_channel(terminal, column, int(qubit), "terminal")
        )

    output = {
        "distance": distance,
        "kde_bandwidth": float(KDE_FIXED_BANDWIDTH),
        "measure2_calibration_job_id": str(mid["job_id"].item()),
        "terminal_calibration_job_id": str(terminal["job_id"].item()),
        "measure2_submitted_utc": str(mid["submitted_utc"].item()),
        "terminal_submitted_utc": str(terminal["submitted_utc"].item()),
        "results": results,
    }

    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = DATA_DIR / f"pair_flip_rates_d{distance}_{tag}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print("\nSaved rates:", output_path)


if __name__ == "__main__":
    main()

"""從已保存的 d=7 job snapshot 計算暫定 CZ/idle priors；離線，不提交 QPU。"""

import json
from pathlib import Path

import numpy as np


PATH = Path(
    "qpu_soft_qec/data/noise_snapshots/"
    "d7_qec_dcbsos247qes73bna790_properties.json"
)

DATA_QUBITS = [115, 95, 86, 97, 99, 108, 117]
ANCILLA_QUBITS = [105, 96, 87, 98, 109, 118]
CZ_PAIRS = [
    (115, 105), (105, 95),
    (95, 96), (96, 86),
    (86, 87), (87, 97),
    (97, 98), (98, 99),
    (99, 109), (109, 108),
    (108, 118), (118, 117),
]

snapshot = json.loads(PATH.read_text(encoding="utf-8"))

def value(section, key):
    item = section[key]
    if isinstance(item, dict) and "unavailable" in item:
        raise ValueError(f"property unavailable: {item}")
    return float(item)

# 暫定假設：每輪 data idle time 等於 ancilla 平均 readout_length。
tau = float(np.mean([
    value(snapshot["qubits"], str(q))  # replaced below
    for q in []
])) if False else float(np.mean([
    float(snapshot["qubits"][str(q)]["readout_length_seconds"])
    for q in ANCILLA_QUBITS
]))

print("Snapshot:", PATH)
print("QEC job:", snapshot["job_id"])
print("Properties last update:", snapshot["properties_last_update_date"])
print(f"Provisional tau: {tau * 1e6:.4f} us")
print("ASSUMPTION: tau = mean ancilla readout_length; not verified measure_2 idle time.")

gate_errors = []
print("\nCZ edges: raw backend gate_error and approximate Stim p")
for a, b in CZ_PAIRS:
    key = f"{a}-{b}"
    r = float(snapshot["cz"][key]["gate_error"])
    gate_errors.append(r)

    # 僅在 average-infidelity + isotropic two-qubit depolarizing 假設下使用。
    p_stim_approx = 1.25 * r

    print(
        f"CZ {a}-{b}: "
        f"gate_error={r:.8f}, "
        f"approx_DEPOLARIZE2_p={p_stim_approx:.8f}"
    )

print(f"\nMean raw CZ gate_error: {np.mean(gate_errors):.8f}")
print(f"Mean approximate Stim p: {1.25 * np.mean(gate_errors):.8f}")
print("Current placeholder p2: 0.00200000")

print("\nData-qubit idle Pauli probabilities per round:")
print("qubit       pX           pY           pZ        pX+pY")
for q in DATA_QUBITS:
    t1 = float(snapshot["qubits"][str(q)]["T1_seconds"])
    t2 = float(snapshot["qubits"][str(q)]["T2_seconds"])

    one_minus_t1 = 1 - np.exp(-tau / t1)
    one_minus_t2 = 1 - np.exp(-tau / t2)

    p_x = one_minus_t1 / 4
    p_y = p_x
    p_z = one_minus_t2 / 2 - one_minus_t1 / 4

    print(
        f"Q{q:<5} "
        f"{p_x:.8f}  {p_y:.8f}  {p_z:.8f}  {p_x + p_y:.8f}"
    )

print(
    "\nThese are provisional model inputs, not measured logical-error "
    "probabilities. Do not replace decoder priors automatically."
)

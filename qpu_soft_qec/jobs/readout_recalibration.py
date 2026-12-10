"""提交或處理一次 terminal + measure_2 IQ readout recalibration."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import truststore
truststore.inject_into_ssl()

import matplotlib.pyplot as plt
import numpy as np
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2
from qiskit_ibm_runtime.circuit import MidCircuitMeasure
from softinfo import postselect

from qpu_soft_qec.ibm_connection import connect_to_ibm

from qpu_soft_qec.config import (
    BACKEND_NAME,
    MEAS_TYPE,
    DISTANCE,
    physical_chain_for_distance,
)

DATA_DIR = Path("qpu_soft_qec/data")
CAL_SHOTS = 4096

PHYSICAL_CHAIN = physical_chain_for_distance(DISTANCE)
DATA_QUBITS = PHYSICAL_CHAIN[::2]
ANCILLA_QUBITS = PHYSICAL_CHAIN[1::2]

MANIFEST = DATA_DIR / f"readout_recalibration_d{DISTANCE}_job.json"


def make_terminal_calibration(
    prepare_one: bool,
    n_data: int,
) -> QuantumCircuit:
    """對 n_data 顆 data qubits 做連續兩次 terminal measurement。"""
    first = ClassicalRegister(n_data, "first")
    second = ClassicalRegister(n_data, "second")

    circuit = QuantumCircuit(n_data)
    circuit.add_register(first)
    circuit.add_register(second)

    if prepare_one:
        circuit.x(range(n_data))

    circuit.measure(range(n_data), first)
    circuit.barrier()
    circuit.measure(range(n_data), second)
    return circuit


def make_midcircuit_calibration(
    prepare_one: bool,
    n_ancilla: int,
) -> QuantumCircuit:
    """對 n_ancilla 顆 ancilla 做連續兩次 measure_2，不做 reset。"""
    first = ClassicalRegister(n_ancilla, "first")
    second = ClassicalRegister(n_ancilla, "second")

    circuit = QuantumCircuit(n_ancilla)
    circuit.add_register(first)
    circuit.add_register(second)

    if prepare_one:
        circuit.x(range(n_ancilla))

    for q in range(n_ancilla):
        circuit.append(MidCircuitMeasure(), [q], [first[q]])

    circuit.barrier()

    for q in range(n_ancilla):
        circuit.append(MidCircuitMeasure(), [q], [second[q]])

    expected_bit = int(prepare_one)
    for q in range(n_ancilla):
        with circuit.if_test((second[q], 1 - expected_bit)):
            circuit.x(q)

    return circuit


def status_name(job):
    status = job.status()
    return getattr(status, "name", str(status).split(".")[-1]).upper()


def submit_job() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if MANIFEST.exists():
        previous = json.loads(MANIFEST.read_text(encoding="utf-8"))
        service = connect_to_ibm()
        previous_job = service.job(previous["job_id"])
        previous_status = status_name(previous_job)

        if previous_status not in {"DONE", "ERROR", "CANCELLED"}:
            raise RuntimeError(
                f"已有校準 job 尚未結束：{previous['job_id']} "
                f"({previous_status})。不要重複提交；稍後執行 --process。"
            )

    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    if "measure_2" not in backend.target.operation_names:
        raise RuntimeError(f"{BACKEND_NAME} 不支援 measure_2")

    circuits = [
        make_terminal_calibration(False, len(DATA_QUBITS)),
        make_terminal_calibration(True, len(DATA_QUBITS)),
        make_midcircuit_calibration(False, len(ANCILLA_QUBITS)),
        make_midcircuit_calibration(True, len(ANCILLA_QUBITS)),
    ]
    layouts = [
        DATA_QUBITS,
        DATA_QUBITS,
        ANCILLA_QUBITS,
        ANCILLA_QUBITS,
    ]

    compiled = []

    for circuit, layout in zip(circuits, layouts):
        pm = generate_preset_pass_manager(
            backend=backend,
            optimization_level=0,
            initial_layout=layout,
        )
        compiled.append(pm.run(circuit))


    print("Backend:", BACKEND_NAME)
    print("Shots per circuit:", CAL_SHOTS)
    print("Circuits: terminal |000>, terminal |111>, measure_2 |00>, measure_2 |11>")
    for i, circuit in enumerate(compiled):
        print(
            f"circuit {i}: width={circuit.num_qubits}, "
            f"operations={circuit.count_ops()}"
        )

    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE

    # 這行會提交一個包含四個校準電路的 QPU job。
    job = sampler.run(compiled, shots=CAL_SHOTS)

    manifest = {
        "job_id": job.job_id(),
        "backend": BACKEND_NAME,
        "distance": DISTANCE,
        "shots_per_circuit": CAL_SHOTS,
        "physical_chain": PHYSICAL_CHAIN,
        "data_qubits": DATA_QUBITS,
        "ancilla_qubits": ANCILLA_QUBITS,
        "submitted_utc": datetime.now(timezone.utc).isoformat(),
    }

    MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Submitted Job ID:", job.job_id())
    print("Saved manifest:", MANIFEST)
    print("完成後執行：uv run python -m qpu_soft_qec.jobs.readout_recalibration --process")


def load_npz_if_exists(path: Path):
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def selected_clouds(cal, qubits):
    """回傳每顆 qubit post-select 後的 |0>, |1> 第一次量測 IQ。"""
    columns = {int(q): j for j, q in enumerate(cal["physical_qubits"])}
    clouds = {}

    for qubit in qubits:
        j = columns[qubit]
        iq0, iq1 = postselect(
            cal["first0"][:, j],
            cal["second0"][:, j],
            cal["first1"][:, j],
            cal["second1"][:, j],
        )
        clouds[qubit] = (iq0, iq1)

        print(
            f"Q{qubit}: "
            f"|0> kept {len(iq0)}/{len(cal['first0'])}, "
            f"|1> kept {len(iq1)}/{len(cal['first1'])}"
        )

    return clouds


# def plot_new_and_old(new_terminal, new_mid, tag: str) -> Path:
#     """畫 3 顆 data + 2 顆 ancilla 的 IQ；有舊檔時疊加舊點雲。"""
#     old_terminal = load_npz_if_exists(DATA_DIR / "readout_calibration.npz")
#     old_mid = load_npz_if_exists(DATA_DIR / "midcircuit_calibration_iq.npz")

#     new_t_clouds = selected_clouds(new_terminal, DATA_QUBITS)
#     new_m_clouds = selected_clouds(new_mid, ANCILLA_QUBITS)

#     old_t_clouds = (
#         selected_clouds(old_terminal, DATA_QUBITS)
#         if old_terminal is not None
#         else {}
#     )
#     old_m_clouds = (
#         selected_clouds(old_mid, ANCILLA_QUBITS)
#         if old_mid is not None
#         else {}
#     )

#     all_qubits = DATA_QUBITS + ANCILLA_QUBITS
#     fig, axes = plt.subplots(1, 5, figsize=(19, 4))

#     for ax, qubit in zip(axes, all_qubits):
#         is_ancilla = qubit in ANCILLA_QUBITS
#         current = new_m_clouds[qubit] if is_ancilla else new_t_clouds[qubit]
#         previous = old_m_clouds.get(qubit) if is_ancilla else old_t_clouds.get(qubit)

#         if previous is not None:
#             ax.scatter(
#                 previous[0].real, previous[0].imag,
#                 s=9, marker="x", alpha=0.25, color="tab:blue",
#                 label="old |0>",
#             )
#             ax.scatter(
#                 previous[1].real, previous[1].imag,
#                 s=9, marker="x", alpha=0.25, color="tab:orange",
#                 label="old |1>",
#             )

#         ax.scatter(
#             current[0].real, current[0].imag,
#             s=10, alpha=0.55, color="tab:blue",
#             label="fresh |0>",
#         )
#         ax.scatter(
#             current[1].real, current[1].imag,
#             s=10, alpha=0.55, color="tab:orange",
#             label="fresh |1>",
#         )

#         ax.set_title(f"Q{qubit} ({'measure_2' if is_ancilla else 'terminal'})")
#         ax.set_xlabel("I")
#         ax.set_ylabel("Q")
#         ax.grid(alpha=0.25)
#         ax.set_aspect("equal", adjustable="datalim")

#     axes[0].legend(fontsize=7)
#     fig.suptitle("Readout IQ clouds: old calibration vs fresh calibration")
#     fig.tight_layout()

#     output = DATA_DIR / f"readout_clouds_{tag}.png"
#     fig.savefig(output, dpi=180)
#     plt.show()
#     plt.close(fig)
#     return output


def process_job() -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"找不到 {MANIFEST}；請先執行程式的 --submit。"
        )

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    service = connect_to_ibm()
    job = service.job(manifest["job_id"])
    status = status_name(job)
    distance = int(manifest["distance"])
    shots = int(manifest["shots_per_circuit"])
    data_qubits = [int(q) for q in manifest["data_qubits"]]
    ancilla_qubits = [int(q) for q in manifest["ancilla_qubits"]]

    n_data = distance
    n_ancilla = distance - 1

    if len(data_qubits) != n_data:
        raise ValueError(
            f"manifest data qubit 數錯誤：{data_qubits}, distance={distance}"
        )
    if len(ancilla_qubits) != n_ancilla:
        raise ValueError(
            f"manifest ancilla qubit 數錯誤：{ancilla_qubits}, distance={distance}"
        )

    print("Job ID:", manifest["job_id"])
    print("Status:", status)

    if status != "DONE":
        if status == "ERROR":
            print("Job error:", job.error_message())
        else:
            print("還沒完成；稍後再執行 --process，不要重新提交。")
        return

    result = job.result()
    print("Returned registers:", list(result[0].data.keys()))

    # Sampler pubs 順序：terminal |000>, terminal |111>,
    #                   measure_2 |00>, measure_2 |11>
    terminal = {
        "first0": np.asarray(result[0].data.first),
        "second0": np.asarray(result[0].data.second),
        "first1": np.asarray(result[1].data.first),
        "second1": np.asarray(result[1].data.second),
        "physical_qubits": np.asarray(data_qubits),
    }

    mid = {
        "first0": np.asarray(result[2].data.first),
        "second0": np.asarray(result[2].data.second),
        "first1": np.asarray(result[3].data.first),
        "second1": np.asarray(result[3].data.second),
        "physical_qubits": np.asarray(ancilla_qubits),
    }


    for name in ("first0", "second0", "first1", "second1"):
        expected_terminal = (shots, n_data)
        expected_mid = (shots, n_ancilla)

        if terminal[name].shape != expected_terminal:
            raise ValueError(
                f"terminal.{name}: 預期 {expected_terminal}，"
                f"實際 {terminal[name].shape}"
            )

        if mid[name].shape != expected_mid:
            raise ValueError(
                f"mid.{name}: 預期 {expected_mid}，實際 {mid[name].shape}"
            )


    tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    metadata = {
        "job_id": np.asarray(manifest["job_id"]),
        "backend": np.asarray(manifest["backend"]),
        "distance": np.asarray(distance),
        "shots_per_circuit": np.asarray(shots),
        "physical_chain": np.asarray(manifest["physical_chain"]),
        "submitted_utc": np.asarray(manifest["submitted_utc"]),
    }

    terminal_archive = DATA_DIR / f"terminal_calibration_d{distance}_{tag}.npz"
    mid_archive = DATA_DIR / f"measure2_calibration_d{distance}_{tag}.npz"


    np.savez_compressed(terminal_archive, **terminal, **metadata)
    np.savez_compressed(mid_archive, **mid, **metadata)

    np.savez_compressed(
        DATA_DIR / f"readout_calibration_d{distance}_latest.npz",
        **terminal, **metadata
    )
    np.savez_compressed(
        DATA_DIR / f"midcircuit_calibration_d{distance}_latest.npz",
        **mid, **metadata
    )

    print("Saved terminal calibration:", terminal_archive)
    print("Saved measure_2 calibration:", mid_archive)

    # plot_path = plot_new_and_old(terminal, mid, tag)
    # print("Saved IQ comparison plot:", plot_path)
    print("Fresh calibration files:")
    print("  qpu_soft_qec/data/readout_calibration_latest.npz")
    print("  qpu_soft_qec/data/midcircuit_calibration_latest.npz")

def main():
    if ACTION == "submit":
        submit_job()
    elif ACTION == "process":
        process_job()
    else:
        raise ValueError(
            f"ACTION={ACTION!r} 無效；請設定成 'submit' 或 'process'"
        )

# 手動選擇動作：只能是 "submit" 或 "process"
ACTION = "process"

if __name__ == "__main__":
    main()

"""提交目前 config 指定距離的 no-reset repetition-code IQ 工作。"""

import truststore
truststore.inject_into_ssl()

from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.circuits.repetition_memory import make_repetition_memory
from qpu_soft_qec.config import (
    BACKEND_NAME,
    DISTANCE,
    LOGICAL_STATE,
    MEAS_TYPE,
    PHYSICAL_QUBITS,
    QEC_JOB_ID_FILE,
    ROUNDS,
    SHOTS,
)


def main():
    circuit = make_repetition_memory(
        rounds=ROUNDS,
        distance=DISTANCE,
        logical_state=LOGICAL_STATE,
    )
    ops = circuit.count_ops()

    expected_measure2 = ROUNDS * (DISTANCE - 1)
    expected_measurements = expected_measure2 + DISTANCE

    if ops.get("reset", 0) or ops.get("if_else", 0):
        raise ValueError(f"電路仍含 reset/條件操作：{ops}")

    if ops.get("measure_2", 0) != expected_measure2:
        raise ValueError(
            f"預期 {expected_measure2} 個 measure_2，實際為 {ops}"
        )

    if circuit.num_qubits != 2 * DISTANCE - 1:
        raise ValueError(
            f"電路預期 {2 * DISTANCE - 1} qubits，"
            f"實際 {circuit.num_qubits}"
        )

    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    if "measure_2" not in backend.target.operation_names:
        raise RuntimeError(f"{BACKEND_NAME} 不支援 measure_2")

    if len(PHYSICAL_QUBITS) != circuit.num_qubits:
        raise ValueError(
            f"initial_layout 有 {len(PHYSICAL_QUBITS)} 顆 qubits，"
            f"電路有 {circuit.num_qubits} 顆"
        )

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=0,
        initial_layout=PHYSICAL_QUBITS,
    )
    compiled = pass_manager.run(circuit)

    if compiled.count_ops().get("measure_2", 0) != expected_measure2:
        raise ValueError(
            "transpile 後 measure_2 數量改變："
            f"{compiled.count_ops()}"
        )

    print("Backend:", BACKEND_NAME)
    print("Distance:", DISTANCE)
    print("Logical state:", LOGICAL_STATE)
    print("Rounds:", ROUNDS)
    print("Shots:", SHOTS)
    print("Physical chain:", PHYSICAL_QUBITS)
    print("Data physical qubits:", PHYSICAL_QUBITS[::2])
    print("Ancilla physical qubits:", PHYSICAL_QUBITS[1::2])
    print("Expected measurements:", expected_measurements)
    print("Compiled width:", compiled.num_qubits)
    print("Compiled operations:", compiled.count_ops())

    # 只有執行到 sampler.run 才會送出 QPU job。
    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE
    job = sampler.run([compiled], shots=SHOTS)

    job_id_path = Path(QEC_JOB_ID_FILE)
    job_id_path.parent.mkdir(parents=True, exist_ok=True)
    job_id_path.write_text(job.job_id(), encoding="utf-8")

    print("Submitted Job ID:", job.job_id())
    print("Saved Job ID:", job_id_path)
    print("程式不會等待結果；工作完成後再執行 fetch。")


if __name__ == "__main__":
    main()

"""提交 d=3、兩輪、no-reset repetition-code IQ 資料。"""

import truststore
truststore.inject_into_ssl()

from pathlib import Path

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.circuits.repetition_memory import make_repetition_memory
from qpu_soft_qec.config import (
    BACKEND_NAME,
    MEAS_TYPE,
    REPETITION_BENCHMARK_JOB_ID_FILE,
    REPETITION_BENCHMARK_SHOTS,
    REPETITION_PHYSICAL_QUBITS,
    REPETITION_ROUNDS,
)


def main():
    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    circuit = make_repetition_memory(rounds=REPETITION_ROUNDS)
    ops = circuit.count_ops()

    # 防止不小心送到舊版有 reset 的電路。
    if ops.get("reset", 0) or ops.get("if_else", 0):
        raise ValueError(f"電路仍含 reset/條件操作：{ops}")

    expected_measure2 = 2 * REPETITION_ROUNDS
    if ops.get("measure_2", 0) != expected_measure2:
        raise ValueError(
            f"預期 {expected_measure2} 個 measure_2，實際為 {ops}"
        )

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=0,
        initial_layout=REPETITION_PHYSICAL_QUBITS,
    )
    compiled = pass_manager.run(circuit)

    mapping = compiled.layout.initial_index_layout(filter_ancillas=True)
    print("Backend:", BACKEND_NAME)
    print("Rounds:", REPETITION_ROUNDS)
    print("Physical qubits:", REPETITION_PHYSICAL_QUBITS)
    print("Shots:", REPETITION_BENCHMARK_SHOTS)
    print("Measurement type:", MEAS_TYPE)
    print("Mapping:", mapping)
    print("Operations:", compiled.count_ops())

    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE

    # 這行會提交 QPU 工作。
    job = sampler.run([compiled], shots=REPETITION_BENCHMARK_SHOTS)

    job_id_path = Path(REPETITION_BENCHMARK_JOB_ID_FILE)
    job_id_path.parent.mkdir(parents=True, exist_ok=True)
    job_id_path.write_text(job.job_id(), encoding="utf-8")

    print("Submitted Job ID:", job.job_id())
    print("Saved Job ID:", job_id_path)
    print("程式不會等待結果；之後再執行 fetch 程式。")


if __name__ == "__main__":
    main()

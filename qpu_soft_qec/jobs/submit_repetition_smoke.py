"""提交小型 d=3 repetition-code IQ smoke test。"""

# 先注入 Windows 系統憑證，之後才載入 Qiskit Runtime。
import truststore
truststore.inject_into_ssl()

from pathlib import Path  # noqa: E402

from qiskit.transpiler import generate_preset_pass_manager  # noqa: E402
from qiskit_ibm_runtime import SamplerV2  # noqa: E402

from qpu_soft_qec.ibm_connection import connect_to_ibm  # noqa: E402
from qpu_soft_qec.circuits.repetition_memory import (  # noqa: E402
    make_repetition_memory,
)
from qpu_soft_qec.config import (  # noqa: E402
    BACKEND_NAME,
    MEAS_TYPE,
    REPETITION_JOB_ID_FILE,
    REPETITION_PHYSICAL_QUBITS,
    REPETITION_ROUNDS,
    REPETITION_SMOKE_SHOTS,
)


def main() -> None:
    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    circuit = make_repetition_memory(rounds=REPETITION_ROUNDS)

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=0,
        initial_layout=REPETITION_PHYSICAL_QUBITS,
    )
    compiled = pass_manager.run(circuit)

    print("Backend:", BACKEND_NAME)
    print("Physical qubits:", REPETITION_PHYSICAL_QUBITS)
    print("Shots:", REPETITION_SMOKE_SHOTS)
    print("Measurement type:", MEAS_TYPE)
    print(
        "Initial mapping:",
        compiled.layout.initial_index_layout(filter_ancillas=True),
    )
    print("Operations:", compiled.count_ops())

    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE

    # 這行會真的提交 QPU 工作。
    job = sampler.run([compiled], shots=REPETITION_SMOKE_SHOTS)
    job_id = job.job_id()

    job_id_path = Path(REPETITION_JOB_ID_FILE)
    job_id_path.parent.mkdir(parents=True, exist_ok=True)
    job_id_path.write_text(job_id, encoding="utf-8")

    print("Submitted. Job ID:", job_id)
    print("Saved Job ID to:", job_id_path)
    print("程式不會等待結果；稍後用 fetch_repetition_smoke.py 取回。")


if __name__ == "__main__":
    main()

"""提交兩個 ancilla 的 measure_2 IQ 校準 job。"""

from pathlib import Path

import truststore
truststore.inject_into_ssl()

from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.circuits.midcircuit_calibration import (
    make_midcircuit_calibration_circuits,
)
from qpu_soft_qec.config import (
    BACKEND_NAME,
    MEAS_TYPE,
    MIDCIRCUIT_CALIBRATION_JOB_ID_FILE,
    MIDCIRCUIT_CALIBRATION_QUBITS,
    MIDCIRCUIT_CALIBRATION_SHOTS,
)


def main():
    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    if "measure_2" not in backend.target.operation_names:
        raise RuntimeError(f"{BACKEND_NAME} 不支援 measure_2")

    circuits = make_midcircuit_calibration_circuits()

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=0,
        initial_layout=MIDCIRCUIT_CALIBRATION_QUBITS,
    )
    compiled = [pass_manager.run(circuit) for circuit in circuits]

    for label, circuit in zip(("prepare_00", "prepare_11"), compiled):
        print(f"\n{label}")
        print("Initial layout:", circuit.layout.initial_index_layout(filter_ancillas=True))
        print("Operations:", circuit.count_ops())

    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE

    # 這行會提交 QPU 工作。
    job = sampler.run(compiled, shots=MIDCIRCUIT_CALIBRATION_SHOTS)

    job_id_path = Path(MIDCIRCUIT_CALIBRATION_JOB_ID_FILE)
    job_id_path.parent.mkdir(parents=True, exist_ok=True)
    job_id_path.write_text(job.job_id(), encoding="utf-8")

    print("\nSubmitted job:", job.job_id())
    print("Saved job ID:", job_id_path)
    print("程式不等待工作完成。")


if __name__ == "__main__":
    main()

"""對指定的 13-qubit 路徑收集 |0>/|1> kerneled-IQ 校準資料。"""

import argparse
from pathlib import Path

# 必須先注入系統憑證，之後再載入 Qiskit Runtime。
from qpu_soft_qec.ibm_connection import connect_to_ibm

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

from qpu_soft_qec.circuits.readout_calibration import make_calibration_circuits
from qpu_soft_qec.config import (
    BACKEND_NAME,
    CALIBRATION_OUTPUT,
    MEAS_TYPE,
    PHYSICAL_CHAIN,
    SHOTS_PER_STATE,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="明確提交校準工作到 QPU；預設只做 dry run。",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    circuits = make_calibration_circuits(len(PHYSICAL_CHAIN))

    if not args.submit:
        print("DRY RUN：沒有連線，也沒有提交 QPU 工作。")
        print(f"Backend: {BACKEND_NAME}")
        print(f"Physical qubits: {PHYSICAL_CHAIN}")
        print(f"Shots per state: {SHOTS_PER_STATE}")
        print(f"Total shots: {2 * SHOTS_PER_STATE}")
        print(f"Measurement type: {MEAS_TYPE}")
        print("\n|0> circuit:")
        print(circuits[0].draw())
        print("|1> circuit:")
        print(circuits[1].draw())
        return

    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=0,
        initial_layout=PHYSICAL_CHAIN,
    )
    isa_circuits = [pass_manager.run(circuit) for circuit in circuits]

    print("Transpiled circuit widths:", [qc.num_qubits for qc in isa_circuits])
    print("Submitting one calibration job...")
    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE

    job = sampler.run(isa_circuits, shots=SHOTS_PER_STATE)
    print("Job ID:", job.job_id())

    result = job.result()
    
    # |0> 電路的第一次、第二次量測 IQ
    first0 = np.asarray(result[0].data.first)
    second0 = np.asarray(result[0].data.second)

    # |1> 電路的第一次、第二次量測 IQ
    first1 = np.asarray(result[1].data.first)
    second1 = np.asarray(result[1].data.second)

    expected_shape = (SHOTS_PER_STATE, len(PHYSICAL_CHAIN))

    for name, iq in [
        ("first0", first0),
        ("second0", second0),
        ("first1", first1),
        ("second1", second1),
    ]:
        print(f"{name}: shape={iq.shape}, dtype={iq.dtype}")
        if iq.shape != expected_shape:
            raise ValueError(
                f"{name} 預期 shape 為 {expected_shape}，實際是 {iq.shape}"
            )

    output_path = Path(CALIBRATION_OUTPUT)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        first0=first0,
        second0=second0,
        first1=first1,
        second1=second1,
        physical_qubits=np.asarray(PHYSICAL_CHAIN),
        backend=BACKEND_NAME,
        shots_per_state=SHOTS_PER_STATE,
        job_id=job.job_id(),
    )

    print("Saved:", output_path)

if __name__ == "__main__":
    main()

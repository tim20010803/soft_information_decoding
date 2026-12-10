"""小型 kerneled-IQ 測試；預設不提交 QPU 工作。"""

import argparse
from pathlib import Path

import numpy as np
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_ibm_runtime import SamplerV2

from qpu_soft_qec.circuits.readout_calibration import make_calibration_circuits
from qpu_soft_qec.config import (
    BACKEND_NAME,
    MEAS_TYPE,
    PHYSICAL_QUBIT,
    SHOTS_PER_STATE,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--submit",
        action="store_true",
        help="明確提交一個小型 QPU 測試 job。",
    )
    return parser


def submit_smoke_test() -> None:
    # 延後匯入：dry-run 不需要載入連線程式。
    from qpu_soft_qec.ibm_connection import connect_to_ibm

    service = connect_to_ibm()
    backend = service.backend(BACKEND_NAME)

    circuit_0, circuit_1 = make_calibration_circuits()

    pass_manager = generate_preset_pass_manager(
        backend=backend,
        optimization_level=0,
        initial_layout=[PHYSICAL_QUBIT],
    )
    transpiled = [
        pass_manager.run(circuit_0),
        pass_manager.run(circuit_1),
    ]

    sampler = SamplerV2(mode=backend)
    sampler.options.execution.meas_type = MEAS_TYPE

    print(f"Backend: {BACKEND_NAME}")
    print(f"Physical qubit: {PHYSICAL_QUBIT}")
    print(f"Shots per state: {SHOTS_PER_STATE}")
    print(f"Total shots: {2 * SHOTS_PER_STATE}")
    print(f"Measurement type: {MEAS_TYPE}")
    print("Submitting one QPU job...")

    job = sampler.run(transpiled, shots=SHOTS_PER_STATE)
    print("Job ID:", job.job_id())

    result = job.result()

    # kerneled 格式預期為 shots × classical bits 的複數 IQ 陣列。
    iq_0 = np.asarray(result[0].data.ro)
    iq_1 = np.asarray(result[1].data.ro)

    print("IQ |0>:", "shape =", iq_0.shape, "dtype =", iq_0.dtype)
    print("IQ |1>:", "shape =", iq_1.shape, "dtype =", iq_1.dtype)

    output_path = Path("qpu_soft_qec/data/readout_smoke.npz")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        iq0=iq_0,
        iq1=iq_1,
        backend=BACKEND_NAME,
        physical_qubit=PHYSICAL_QUBIT,
        shots_per_state=SHOTS_PER_STATE,
    )

    print("Saved data to:", output_path)


def main() -> None:
    args = build_parser().parse_args()

    if not args.submit:
        circuit_0, circuit_1 = make_calibration_circuits()
        print("DRY RUN — 沒有連線，也沒有提交 QPU 工作。")
        print(f"Backend setting: {BACKEND_NAME}")
        print(f"Physical qubit setting: {PHYSICAL_QUBIT}")
        print(f"Shots if submitted: {2 * SHOTS_PER_STATE} total")
        print("\n|0> circuit:")
        print(circuit_0.draw())
        print("|1> circuit:")
        print(circuit_1.draw())
        print("\n檢查無誤後，才加 --submit 送出。")
        return

    submit_smoke_test()


if __name__ == "__main__":
    main()

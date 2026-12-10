"""下載目前 config 指定距離的 no-reset repetition-code IQ。"""

import truststore
truststore.inject_into_ssl()

from pathlib import Path

import numpy as np

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.config import (
    BACKEND_NAME,
    DISTANCE,
    LOGICAL_STATE,
    PHYSICAL_QUBITS,
    QEC_JOB_ID_FILE,
    QEC_RESULT_FILE,
    ROUNDS,
    SHOTS,
)


def main():
    job_id_path = Path(QEC_JOB_ID_FILE)
    if not job_id_path.exists():
        raise FileNotFoundError(f"找不到 Job ID 檔案：{job_id_path}")

    job_id = job_id_path.read_text(encoding="utf-8").strip()
    service = connect_to_ibm()
    job = service.job(job_id)

    status = job.status()
    status_name = getattr(status, "name", str(status).split(".")[-1]).upper()

    print("Backend:", BACKEND_NAME)
    print("Distance:", DISTANCE)
    print("Logical state:", LOGICAL_STATE)
    print("Rounds:", ROUNDS)
    print("Job ID:", job_id)
    print("Status:", status_name)

    if status_name != "DONE":
        if status_name == "ERROR":
            print("Job error:", job.error_message())
        else:
            print("尚未完成；稍後重跑 fetch，不要重新提交。")
        return

    pub = job.result()[0]
    print("Returned registers:", list(pub.data.keys()))

    n_ancilla = DISTANCE - 1
    arrays = {
        f"syn_{round_index}": np.asarray(
            getattr(pub.data, f"syn_{round_index}")
        )
        for round_index in range(ROUNDS)
    }
    arrays["data"] = np.asarray(pub.data.data)

    expected_shapes = {
        **{
            f"syn_{round_index}": (SHOTS, n_ancilla)
            for round_index in range(ROUNDS)
        },
        "data": (SHOTS, DISTANCE),
    }

    for name, array in arrays.items():
        print(f"{name}: shape={array.shape}, dtype={array.dtype}")

        expected = expected_shapes[name]
        if array.shape != expected:
            raise ValueError(
                f"{name} 預期 shape={expected}，實際={array.shape}"
            )

    output_path = Path(QEC_RESULT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        **arrays,
        job_id=job_id,
        backend=BACKEND_NAME,
        distance=DISTANCE,
        rounds=ROUNDS,
        shots=SHOTS,
        physical_qubits=np.asarray(PHYSICAL_QUBITS),
        logical_state=np.asarray(LOGICAL_STATE),
    )
    print("Saved:", output_path)


if __name__ == "__main__":
    main()

"""查詢並下載已提交的 no-reset repetition-code IQ。"""

import truststore
truststore.inject_into_ssl()

from pathlib import Path

import numpy as np

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.config import (
    REPETITION_BENCHMARK_JOB_ID_FILE,
    REPETITION_BENCHMARK_RESULT_FILE,
    REPETITION_BENCHMARK_SHOTS,
    REPETITION_ROUNDS,
)


def main():
    job_id_path = Path(REPETITION_BENCHMARK_JOB_ID_FILE)
    if not job_id_path.exists():
        raise FileNotFoundError(f"找不到 Job ID 檔案：{job_id_path}")

    job_id = job_id_path.read_text(encoding="utf-8").strip()
    service = connect_to_ibm()
    job = service.job(job_id)

    status = job.status()
    status_name = getattr(status, "name", str(status).split(".")[-1]).upper()

    print("Job ID:", job_id)
    print("Status:", status_name)

    if status_name != "DONE":
        if status_name == "ERROR":
            print("Job error:", job.error_message())
        else:
            print("尚未完成；稍後重跑本程式即可，不要重新提交。")
        return

    pub = job.result()[0]
    print("Returned registers:", list(pub.data.keys()))

    arrays = {
        f"syn_{r}": np.asarray(getattr(pub.data, f"syn_{r}"))
        for r in range(REPETITION_ROUNDS)
    }
    arrays["data"] = np.asarray(pub.data.data)


    for name, array in arrays.items():
        print(f"{name}: shape={array.shape}, dtype={array.dtype}")

    expected_shapes = {
        **{
            f"syn_{r}": (REPETITION_BENCHMARK_SHOTS, 2)
            for r in range(REPETITION_ROUNDS)
        },
        "data": (REPETITION_BENCHMARK_SHOTS, 3),
    }

    for name, expected in expected_shapes.items():
        if arrays[name].shape != expected:
            raise ValueError(
                f"{name} 預期 shape={expected}，實際={arrays[name].shape}"
            )


    output_path = Path(REPETITION_BENCHMARK_RESULT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        **arrays,
        job_id=job_id,
        rounds=REPETITION_ROUNDS,
        logical_state=0,
    )
    print("Saved:", output_path)


if __name__ == "__main__":
    main()

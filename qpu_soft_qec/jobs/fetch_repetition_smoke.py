"""查詢並下載已完成的 repetition-code smoke-test IQ。"""

import truststore
truststore.inject_into_ssl()

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from qpu_soft_qec.ibm_connection import connect_to_ibm  # noqa: E402
from qpu_soft_qec.config import (  # noqa: E402
    REPETITION_JOB_ID_FILE,
    REPETITION_RESULT_FILE,
)


def main() -> None:
    job_id_path = Path(REPETITION_JOB_ID_FILE)
    if not job_id_path.exists():
        raise FileNotFoundError(
            f"找不到 {job_id_path}；請先執行 submit_repetition_smoke.py"
        )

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
            print("工作尚未完成；稍後再執行本程式即可。")
        return

    # 只有 DONE 才取結果，避免在 QUEUED 時卡在這裡。
    pub = job.result()[0]
    print("Returned registers:", list(pub.data.keys()))

    arrays = {}
    for register_name in ("syn_0", "syn_1", "data"):
        if not hasattr(pub.data, register_name):
            print(f"Missing register: {register_name}")
            continue

        values = np.asarray(getattr(pub.data, register_name))
        arrays[register_name] = values
        print(
            f"{register_name}: shape={values.shape}, dtype={values.dtype}"
        )

    if not arrays:
        raise RuntimeError(
            "結果中沒有預期的 classical registers；"
            "請保留錯誤訊息與 Returned registers 輸出以便檢查。"
        )

    output_path = Path(REPETITION_RESULT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays, job_id=job_id)

    print("Saved IQ/result data to:", output_path)


if __name__ == "__main__":
    main()

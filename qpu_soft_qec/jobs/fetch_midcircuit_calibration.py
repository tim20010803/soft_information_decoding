"""查詢並下載 measure_2 ancilla 校準資料。"""

from pathlib import Path

import numpy as np

from qpu_soft_qec.ibm_connection import connect_to_ibm
from qpu_soft_qec.config import (
    MIDCIRCUIT_CALIBRATION_JOB_ID_FILE,
    MIDCIRCUIT_CALIBRATION_QUBITS,
    MIDCIRCUIT_CALIBRATION_RESULT_FILE,
)


def main():
    job_id_path = Path(MIDCIRCUIT_CALIBRATION_JOB_ID_FILE)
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
            print("尚未完成。稍後重跑這支程式即可；不要重新提交校準 job。")
        return

    result = job.result()
    print("Returned registers:", list(result[0].data.keys()))

    # result[0] 是準備 |00> 的電路
    first0 = np.asarray(result[0].data.first)
    second0 = np.asarray(result[0].data.second)

    # result[1] 是準備 |11> 的電路
    first1 = np.asarray(result[1].data.first)
    second1 = np.asarray(result[1].data.second)

    for name, iq in [
        ("first0", first0),
        ("second0", second0),
        ("first1", first1),
        ("second1", second1),
    ]:
        print(f"{name}: shape={iq.shape}, dtype={iq.dtype}")
        
    output_path = Path(MIDCIRCUIT_CALIBRATION_RESULT_FILE)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        output_path,
        first0=first0,
        second0=second0,
        first1=first1,
        second1=second1,
        physical_qubits=np.asarray(MIDCIRCUIT_CALIBRATION_QUBITS),
        job_id=job_id,
    )

    print("Saved:", output_path)

if __name__ == "__main__":
    main()

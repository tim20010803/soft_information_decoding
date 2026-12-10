"""擷取既有 IBM jobs 執行時的 backend properties；不提交 QPU job。"""

import json
from datetime import datetime, timezone
from pathlib import Path

import truststore
truststore.inject_into_ssl()

from qpu_soft_qec.ibm_connection import connect_to_ibm


DATA_DIR = Path("qpu_soft_qec/data/noise_snapshots")
DATA_DIR.mkdir(parents=True, exist_ok=True)

JOBS = {
    "d7_qec": "dcbsos247qes73bna790",
    "d7_readout_calibration": "dcbsb6co36ts73d696k0",
}

# 依 d=7 transpile audit 的 CZ pair。
PHYSICAL_QUBITS = [
    115, 105, 95, 96, 86, 87, 97,
    98, 99, 109, 108, 118, 117,
]

CZ_PAIRS = [
    (115, 105),
    (105, 95),
    (95, 96),
    (96, 86),
    (86, 87),
    (87, 97),
    (97, 98),
    (98, 99),
    (99, 109),
    (109, 108),
    (108, 118),
    (118, 117),
]


def safe_call(obj, method_name, *args):
    """呼叫 properties method；缺值或版本差異時回傳錯誤字串。"""
    method = getattr(obj, method_name, None)
    if method is None:
        return {"unavailable": f"no method {method_name}"}

    try:
        value = method(*args)
        if hasattr(value, "isoformat"):
            return value.isoformat()
        return value
    except Exception as exc:
        return {"unavailable": f"{type(exc).__name__}: {exc}"}


def as_jsonable(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return value


def main():
    service = connect_to_ibm()

    for label, job_id in JOBS.items():
        print(f"\n===== {label}: {job_id} =====")
        job = service.job(job_id)

        backend = job.backend()
        print("Backend:", getattr(backend, "name", backend))
        print("Status:", job.status())
        print("Creation date:", getattr(job, "creation_date", None))

        try:
            metrics = job.metrics()
        except Exception as exc:
            metrics = {"unavailable": f"{type(exc).__name__}: {exc}"}

        print("Job metrics:", metrics)

        # 關鍵：取這個既有 job 使用的 properties snapshot，
        # 而非重新查詢 backend 的 current properties。
        properties = job.properties()

        if properties is None:
            print(
                "ERROR: job.properties() 沒有回傳 snapshot。"
                "請貼此 job 的上述 metadata 和錯誤/輸出。"
            )
            continue

        snapshot = {
            "label": label,
            "job_id": job_id,
            "backend": getattr(backend, "name", str(backend)),
            "job_status": str(job.status()),
            "job_creation_date": str(getattr(job, "creation_date", None)),
            "retrieved_utc": datetime.now(timezone.utc).isoformat(),
            "properties_last_update_date": str(
                getattr(properties, "last_update_date", None)
            ),
            "physical_qubits": PHYSICAL_QUBITS,
            "cz_pairs": [list(pair) for pair in CZ_PAIRS],
            "job_metrics": metrics,
            "qubits": {},
            "cz": {},
            "single_qubit_gates": {},
            "raw_backend_properties": as_jsonable(properties),
        }

        print(
            "Properties last update:",
            getattr(properties, "last_update_date", None),
        )

        for qubit in PHYSICAL_QUBITS:
            row = {
                "T1_seconds": safe_call(properties, "t1", qubit),
                "T2_seconds": safe_call(properties, "t2", qubit),
                "readout_error": safe_call(
                    properties, "readout_error", qubit
                ),
                "readout_length_seconds": safe_call(
                    properties, "readout_length", qubit
                ),
            }
            snapshot["qubits"][str(qubit)] = row
            print(f"Q{qubit}:", row)

        for pair in CZ_PAIRS:
            pair_key = f"{pair[0]}-{pair[1]}"
            row = {
                "gate_error": safe_call(
                    properties, "gate_error", "cz", pair
                ),
                "gate_length_seconds": safe_call(
                    properties, "gate_length", "cz", pair
                ),
            }
            snapshot["cz"][pair_key] = row
            print(f"CZ {pair_key}:", row)

        # SX 是 transpiled circuit 中使用的單 qubit pulse gate。
        for qubit in PHYSICAL_QUBITS:
            key = str(qubit)
            row = {
                "gate_error": safe_call(
                    properties, "gate_error", "sx", [qubit]
                ),
                "gate_length_seconds": safe_call(
                    properties, "gate_length", "sx", [qubit]
                ),
            }
            snapshot["single_qubit_gates"][key] = row
            print(f"SX Q{qubit}:", row)

        # 保存完整資料，避免只抄摘要而丟失其他參數。
        out_path = DATA_DIR / f"{label}_{job_id}_properties.json"
        out_path.write_text(
            json.dumps(snapshot, indent=2, default=str),
            encoding="utf-8",
        )
        print("Saved snapshot:", out_path)


if __name__ == "__main__":
    main()

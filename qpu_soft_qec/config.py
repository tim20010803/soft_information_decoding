"""QPU soft-readout repetition-code 實驗設定。"""

from pathlib import Path


BACKEND_NAME = "ibm_chicago"
MEAS_TYPE = "kerneled"

# 由中央往外巢狀使用；位置順序為 data-ancilla-data-...-data。
PHYSICAL_CHAIN = [
    115, 105, 95, 96, 86, 87, 97,
    98, 99, 109, 108, 118, 117,
]

# 執行不同 code distance 時，改這個值。
DISTANCE = 7
ROUNDS = 50
SHOTS = 8192

# 邏輯態："Z0"=|0...0>、"Z1"=|1...1>（bit-flip code）；
#         "X0"=|+...+>、"X1"=|-...->（phase-flip code，ancilla 量 XX）。
# 只做 Z0 時 data 幾乎不會翻轉（|0> 不受 T1 影響），邏輯錯誤太少，比不出 hard/soft。
LOGICAL_STATE = "Z1"
LOGICAL_STATES = ("Z0", "Z1", "X0", "X1")


def state_tag(state: str) -> str:
    """檔名用的邏輯態標籤；Z0 為空字串，沿用舊檔名。"""
    if state not in LOGICAL_STATES:
        raise ValueError(f"LOGICAL_STATE 必須是 {LOGICAL_STATES}，收到 {state!r}")
    return "" if state == "Z0" else f"_{state}"

# Stim decoder 的簡化 prior；不是 QPU gate error 的直接量測值。
STIM_P2_DEPOLARIZE = 0.002
STIM_DATA_X_ERROR = 0.001

# Readout classifier 設定。
READOUT_MODEL = "kde_fixed"
KDE_FIXED_BANDWIDTH = 0.6
KDE_BANDWIDTH_CANDIDATES = (0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.1)
KDE_CV_FOLDS = 5

# "off"、"calibration_tail" 或 "paper_kde_001"
LEAKAGE_MODE = "off"
LEAKAGE_TAIL_FRACTION = 0.01
LEAKAGE_DENSITY_THRESHOLD = 0.01

DATA_DIR = Path("qpu_soft_qec/data")


def physical_chain_for_distance(distance: int) -> list[int]:
    """從 PHYSICAL_CHAIN 取中央對稱的 2d-1 顆實體 qubits。"""
    if distance < 3 or distance % 2 == 0:
        raise ValueError("distance 必須是大於等於 3 的奇數")

    n_qubits = 2 * distance - 1
    if n_qubits > len(PHYSICAL_CHAIN):
        raise ValueError(
            f"d={distance} 需要 {n_qubits} 顆 qubits，"
            f"但 PHYSICAL_CHAIN 只有 {len(PHYSICAL_CHAIN)} 顆"
        )

    start = (len(PHYSICAL_CHAIN) - n_qubits) // 2
    chain = PHYSICAL_CHAIN[start : start + n_qubits]

    if len(chain) != n_qubits:
        raise ValueError("physical chain 長度計算錯誤")
    if len(set(chain)) != len(chain):
        raise ValueError("PHYSICAL_CHAIN 有重複 qubit")

    return chain


def data_physical_qubits_for_distance(distance: int) -> list[int]:
    """依交錯 chain 順序回傳 D0, D1, ... 的實體 qubit。"""
    return physical_chain_for_distance(distance)[::2]


def ancilla_physical_qubits_for_distance(distance: int) -> list[int]:
    """依交錯 chain 順序回傳 A0, A1, ... 的實體 qubit。"""
    return physical_chain_for_distance(distance)[1::2]


# 依目前 DISTANCE 產生工作設定。
PHYSICAL_QUBITS = physical_chain_for_distance(DISTANCE)
DATA_PHYSICAL_QUBITS = data_physical_qubits_for_distance(DISTANCE)
ANCILLA_PHYSICAL_QUBITS = ancilla_physical_qubits_for_distance(DISTANCE)

QEC_JOB_ID_FILE = str(
    DATA_DIR / f"rep{DISTANCE}_no_reset_{ROUNDS}round{state_tag(LOGICAL_STATE)}_job_id.txt"
)
QEC_RESULT_FILE = str(
    DATA_DIR / f"rep{DISTANCE}_no_reset_{ROUNDS}round{state_tag(LOGICAL_STATE)}_iq.npz"
)

# 相容仍 import 舊名稱的程式；確認全專案無使用後再移除。
REPETITION_ROUNDS = ROUNDS
REPETITION_BENCHMARK_SHOTS = SHOTS
REPETITION_PHYSICAL_QUBITS = PHYSICAL_QUBITS
REPETITION_BENCHMARK_JOB_ID_FILE = QEC_JOB_ID_FILE
REPETITION_BENCHMARK_RESULT_FILE = QEC_RESULT_FILE

# 舊 smoke-test 設定先保留，避免尚未更新的 smoke scripts 失效。
REPETITION_SMOKE_SHOTS = 64
REPETITION_JOB_ID_FILE = str(DATA_DIR / "repetition_smoke_job_id.txt")
REPETITION_RESULT_FILE = str(DATA_DIR / "repetition_smoke_iq.npz")

# 舊 midcircuit calibration script 可能仍會使用；本身尚未參數化到任意 d。
MIDCIRCUIT_CALIBRATION_QUBITS = [87, 98]
MIDCIRCUIT_CALIBRATION_SHOTS = 1024
MIDCIRCUIT_CALIBRATION_JOB_ID_FILE = str(
    DATA_DIR / "midcircuit_calibration_job_id.txt"
)
MIDCIRCUIT_CALIBRATION_RESULT_FILE = str(
    DATA_DIR / "midcircuit_calibration_iq.npz"
)

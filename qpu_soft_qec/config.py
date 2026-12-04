"""QPU soft-readout 實驗設定。"""

BACKEND_NAME = "ibm_chicago"

# 由中央往外做巢狀 distance 比較。
# 每個距離依序使用 data–ancilla–data–...–data。
PHYSICAL_CHAIN = [
    115, 105, 95, 96, 86, 87, 97,
    98, 99, 109, 108, 118, 117,
]

SHOTS_PER_STATE = 1024
MEAS_TYPE = "kerneled"

CALIBRATION_OUTPUT = "qpu_soft_qec/data/readout_calibration.npz"

# Readout classifier: "kde_fixed"、"kde_cv" 或 "two_gaussian"
READOUT_MODEL = "two_gaussian"

# 論文相近的讀出流程使用 no-reset；可選 "no_reset" 或 "active_reset"
ANCILLA_RESET_MODE = "no_reset"

# Leakage policy:
# "off"                 暫時關閉
# "repo_density_cutoff" 使用目前專案實作的雙類密度門檻
LEAKAGE_MODE = "off"
LEAKAGE_DENSITY_THRESHOLD = 0.01

# d=3、兩輪的 Stim error model 起始參數。
# 這些是解碼圖權重模型的近似值，不是由 QPU 校準直接等同換算而來。
STIM_P2_DEPOLARIZE = 0.002
STIM_DATA_X_ERROR = 0.001

# 預定實驗資料
REPETITION_PHYSICAL_QUBITS = [86, 87, 97, 98, 99]

# 固定 KDE 與 CV 搜尋範圍；值是在 Readout 標準化後的座標單位
KDE_FIXED_BANDWIDTH = 0.6
KDE_BANDWIDTH_CANDIDATES = (0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.1)
KDE_CV_FOLDS = 5

REPETITION_SMOKE_SHOTS = 64

REPETITION_JOB_ID_FILE = "qpu_soft_qec/data/repetition_smoke_job_id.txt"
REPETITION_RESULT_FILE = "qpu_soft_qec/data/repetition_smoke_iq.npz"

MIDCIRCUIT_CALIBRATION_QUBITS = [87, 98]
MIDCIRCUIT_CALIBRATION_SHOTS = 1024
MIDCIRCUIT_CALIBRATION_JOB_ID_FILE = (
    "qpu_soft_qec/data/midcircuit_calibration_job_id.txt"
)
MIDCIRCUIT_CALIBRATION_RESULT_FILE = (
    "qpu_soft_qec/data/midcircuit_calibration_iq.npz"
)

REPETITION_BENCHMARK_JOB_ID_FILE = (
    "qpu_soft_qec/data/rep3_no_reset_job_id.txt"
)
REPETITION_BENCHMARK_RESULT_FILE = (
    "qpu_soft_qec/data/rep3_no_reset_iq.npz"
)

REPETITION_ROUNDS = 100
REPETITION_BENCHMARK_SHOTS = 8192

REPETITION_BENCHMARK_JOB_ID_FILE = (
    "qpu_soft_qec/data/rep3_no_reset_5round_job_id.txt"
)
REPETITION_BENCHMARK_RESULT_FILE = (
    "qpu_soft_qec/data/rep3_no_reset_5round_iq.npz"
)

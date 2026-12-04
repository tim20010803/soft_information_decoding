"""離線分析 d=3、5-round no-reset QPU IQ，配對比較 hard / soft decoding。"""

import numpy as np

from softinfo import postselect
from softinfo.decode import SoftMatcher

from qpu_soft_qec.analysis.readout_models import fit_readout_model
from qpu_soft_qec.config import (
    KDE_BANDWIDTH_CANDIDATES,
    KDE_CV_FOLDS,
    KDE_FIXED_BANDWIDTH,
    STIM_DATA_X_ERROR,
    STIM_P2_DEPOLARIZE,
)
from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


# 這次 5-round QPU 資料
QEC_FILE = "qpu_soft_qec/data/rep3_no_reset_5round_iq.npz"

# 校準資料：ancilla 使用 measure_2 校準；
# 最後 data 量測使用 terminal-readout 校準。
TERMINAL_CAL_FILE = "qpu_soft_qec/data/readout_calibration.npz"
MID_CAL_FILE = "qpu_soft_qec/data/midcircuit_calibration_iq.npz"

OUTPUT_FILE = "qpu_soft_qec/data/rep3_no_reset_5round_decode_comparison.npz"

ROUNDS = 5
ANCILLA_QUBITS = [87, 98]
DATA_QUBITS = [86, 97, 99]

# 先跑一種模型，驗證整條 5-round 解碼流程。
# 想跑完三種模型時，改成：
# MODEL_NAMES = ("kde_fixed", "kde_cv", "two_gaussian")
MODEL_NAMES = ("two_gaussian",)

SEED = 2026


def load_npz(path):
    """讀取 npz，並複製出獨立陣列，關閉檔案後仍可使用。"""
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file.files}


def calibration_train_test(iq0, iq1, seed):
    """固定切出 80% 訓練、20% held-out 校準資料。"""
    rng = np.random.default_rng(seed)

    order0 = rng.permutation(len(iq0))
    order1 = rng.permutation(len(iq1))

    cut0 = int(0.8 * len(iq0))
    cut1 = int(0.8 * len(iq1))

    train0, test0 = iq0[order0[:cut0]], iq0[order0[cut0:]]
    train1, test1 = iq1[order1[:cut1]], iq1[order1[cut1:]]

    return train0, test0, train1, test1


def fit_one_channel(iq0, iq1, channel_label, seed):
    """對一個讀出通道建立模型，並用 held-out 樣本估固定 hard error rate。"""
    train0, test0, train1, test1 = calibration_train_test(
        iq0, iq1, seed
    )

    fitted_models = {}
    fixed_error_rates = {}

    for model_name in MODEL_NAMES:
        model, info = fit_readout_model(
            model_name,
            train0,
            train1,
            fixed_bandwidth=KDE_FIXED_BANDWIDTH,
            bandwidth_candidates=KDE_BANDWIDTH_CANDIDATES,
            cv_folds=KDE_CV_FOLDS,
        )

        # held-out calibration IQ 的硬分類錯誤數。
        z0, _ = model(test0, leakage=False)
        z1, _ = model(test1, leakage=False)

        errors = int(np.count_nonzero(z0 != 0) + np.count_nonzero(z1 != 1))
        total = len(z0) + len(z1)

        # Jeffreys 平滑，避免零錯誤時估出 p=0。
        fixed_p = (errors + 0.5) / (total + 1)
        fixed_p = float(np.clip(fixed_p, 1e-6, 0.49))

        fitted_models[model_name] = model
        fixed_error_rates[model_name] = fixed_p

        accuracy = 1 - errors / total
        print(
            f"{channel_label} | {model_name}: "
            f"held-out accuracy={accuracy:.3%}, "
            f"errors={errors}/{total}, "
            f"fixed hard p={fixed_p:.6f}, "
            f"model info={info}"
        )

    return fitted_models, fixed_error_rates


def classify_register(iq_array, qubit_order, models_for_qubits):
    """逐欄分類 IQ；回傳硬判讀 bits 和逐筆 p_s。"""
    if iq_array.ndim != 2 or iq_array.shape[1] != len(qubit_order):
        raise ValueError(
            f"IQ array 應有 {len(qubit_order)} 欄，實際 shape={iq_array.shape}"
        )

    bits = np.zeros(iq_array.shape, dtype=np.uint8)
    p_soft = np.zeros(iq_array.shape, dtype=float)

    for column, physical_qubit in enumerate(qubit_order):
        bit, uncertainty = models_for_qubits[int(physical_qubit)](
            iq_array[:, column],
            leakage=False,
        )

        bits[:, column] = np.asarray(bit, dtype=np.uint8)
        p_soft[:, column] = np.asarray(uncertainty, dtype=float)

    return bits, p_soft


def wilson_interval(errors, shots, z=1.96):
    """二項比例的近似 95% Wilson 區間。"""
    rate = errors / shots
    denominator = 1 + z**2 / shots
    center = (rate + z**2 / (2 * shots)) / denominator
    margin = (
        z
        * np.sqrt(rate * (1 - rate) / shots + z**2 / (4 * shots**2))
        / denominator
    )
    return center - margin, center + margin


def main():
    qec = load_npz(QEC_FILE)
    terminal = load_npz(TERMINAL_CAL_FILE)
    mid = load_npz(MID_CAL_FILE)

    # 五輪 syndrome IQ；每輪 2 個 ancilla。
    syn_iq_by_round = [
        qec[f"syn_{round_index}"]
        for round_index in range(ROUNDS)
    ]
    data_iq = qec["data"]
    shots = len(data_iq)

    # 檢查輸入資料形狀。
    for round_index, syn_iq in enumerate(syn_iq_by_round):
        if syn_iq.shape != (shots, 2):
            raise ValueError(
                f"syn_{round_index} 預期 {(shots, 2)}，實際 {syn_iq.shape}"
            )

    if data_iq.shape != (shots, 3):
        raise ValueError(
            f"data 預期 {(shots, 3)}，實際 {data_iq.shape}"
        )

    terminal_column = {
        int(qubit): index
        for index, qubit in enumerate(terminal["physical_qubits"])
    }
    mid_column = {
        int(qubit): index
        for index, qubit in enumerate(mid["physical_qubits"])
    }

    # 每種模型各自存各 qubit 的 classifier 和固定 hard error rate。
    models = {
        name: {}
        for name in MODEL_NAMES
    }
    fixed_p = {
        name: {}
        for name in MODEL_NAMES
    }

    # Ancilla：用 measure_2 雙量測校準，逐顆 post-select。
    for qubit in ANCILLA_QUBITS:
        column = mid_column[qubit]

        iq0, iq1 = postselect(
            mid["first0"][:, column],
            mid["second0"][:, column],
            mid["first1"][:, column],
            mid["second1"][:, column],
        )

        print(
            f"\nQ{qubit} measure_2 calibration kept: "
            f"|0> {len(iq0)}/{len(mid['first0'])}, "
            f"|1> {len(iq1)}/{len(mid['first1'])}"
        )

        channel_models, channel_errors = fit_one_channel(
            iq0,
            iq1,
            channel_label=f"Q{qubit} measure_2",
            seed=SEED + qubit,
        )

        for name in MODEL_NAMES:
            models[name][qubit] = channel_models[name]
            fixed_p[name][qubit] = channel_errors[name]

    # Data qubits：用 terminal-readout 雙量測校準，逐顆 post-select。
    for qubit in DATA_QUBITS:
        column = terminal_column[qubit]

        iq0, iq1 = postselect(
            terminal["first0"][:, column],
            terminal["second0"][:, column],
            terminal["first1"][:, column],
            terminal["second1"][:, column],
        )

        print(
            f"\nQ{qubit} terminal calibration kept: "
            f"|0> {len(iq0)}/{len(terminal['first0'])}, "
            f"|1> {len(iq1)}/{len(terminal['first1'])}"
        )

        channel_models, channel_errors = fit_one_channel(
            iq0,
            iq1,
            channel_label=f"Q{qubit} terminal",
            seed=SEED + qubit,
        )

        for name in MODEL_NAMES:
            models[name][qubit] = channel_models[name]
            fixed_p[name][qubit] = channel_errors[name]

    # 建立與 Qiskit 電路相同 rounds、相同 measurement 數的 Stim circuit。
    stim_circuit = make_stim_rep3_no_reset(
        rounds=ROUNDS,
        p2=STIM_P2_DEPOLARIZE,
        p_data_x=STIM_DATA_X_ERROR,
    )

    expected_measurements = 2 * ROUNDS + 3
    if stim_circuit.num_measurements != expected_measurements:
        raise ValueError(
            f"Stim 預期 {expected_measurements} measurements，"
            f"實際 {stim_circuit.num_measurements}"
        )

    # Measurement 順序：
    # syn_0[0], syn_0[1], ..., syn_4[0], syn_4[1], data[0:3]
    matcher = SoftMatcher(stim_circuit)
    converter = stim_circuit.compile_m2d_converter()

    output = {
        "job_id": str(qec["job_id"].item()),
        "rounds": np.asarray(ROUNDS),
        "shots": np.asarray(shots),
    }

    for model_name in MODEL_NAMES:
        ancilla_models = {
            qubit: models[model_name][qubit]
            for qubit in ANCILLA_QUBITS
        }
        data_models = {
            qubit: models[model_name][qubit]
            for qubit in DATA_QUBITS
        }

        # 每輪都按 [Q87, Q98] 欄位順序分類。
        syndrome_bits = []
        syndrome_ps = []

        for syn_iq in syn_iq_by_round:
            bits, ps = classify_register(
                syn_iq,
                ANCILLA_QUBITS,
                ancilla_models,
            )
            syndrome_bits.append(bits)
            syndrome_ps.append(ps)

        final_data_bits, final_data_ps = classify_register(
            data_iq,
            DATA_QUBITS,
            data_models,
        )

        # 與 Stim measurement order 一致：每輪兩個 syndrome，最後三個 data。
        measurements = np.concatenate(
            [*syndrome_bits, final_data_bits],
            axis=1,
        ).astype(bool)

        p_soft = np.concatenate(
            [*syndrome_ps, final_data_ps],
            axis=1,
        )

        # Hard baseline：每個讀出通道一個由校準分類錯誤率估出的固定 p。
        p_hard = np.asarray(
            [
                fixed_p[model_name][87],
                fixed_p[model_name][98],
            ] * ROUNDS
            + [
                fixed_p[model_name][86],
                fixed_p[model_name][97],
                fixed_p[model_name][99],
            ],
            dtype=float,
        )

        if measurements.shape != (shots, expected_measurements):
            raise ValueError(
                f"measurements shape 錯誤：{measurements.shape}"
            )
        if p_soft.shape != (shots, expected_measurements):
            raise ValueError(f"p_soft shape 錯誤：{p_soft.shape}")
        if p_hard.shape != (expected_measurements,):
            raise ValueError(f"p_hard shape 錯誤：{p_hard.shape}")

        # 同一批硬體 shots：只改 decoder 使用固定 p 還是逐筆 p_s。
        hard_fail = matcher.decode_static(measurements, p_hard)
        soft_fail = matcher.decode_soft(measurements, p_soft)

        # 直接從 Stim circuit 取得觀察到的 detectors / observable。
        detectors, observables = converter.convert(
            measurements=measurements,
            separate_observables=True,
        )

        hard_fail = np.asarray(hard_fail, dtype=bool).reshape(-1)
        soft_fail = np.asarray(soft_fail, dtype=bool).reshape(-1)
        raw_observable = np.asarray(observables[:, 0], dtype=bool)

        print(f"\n=== {model_name} ===")
        print("measurements:", measurements.shape)
        print("detectors:", detectors.shape)
        print("p_soft:", p_soft.shape)
        print("fixed p by measurement:", p_hard)
        print("detector event rates:", detectors.mean(axis=0))
        print("raw observable 1:", int(raw_observable.sum()), "/", shots)

        for decoder_name, failures in (
            ("hard/static", hard_fail),
            ("per-shot soft", soft_fail),
        ):
            errors = int(failures.sum())
            low, high = wilson_interval(errors, shots)
            print(
                f"{decoder_name}: {errors}/{shots} = {errors / shots:.4%}; "
                f"95% Wilson CI [{low:.4%}, {high:.4%}]"
            )

        print("hard fail, soft success:", int(np.sum(hard_fail & ~soft_fail)))
        print("soft fail, hard success:", int(np.sum(soft_fail & ~hard_fail)))
        print("hard/soft disagree:", int(np.sum(hard_fail != soft_fail)))

        output[f"{model_name}_measurements"] = measurements
        output[f"{model_name}_p_soft"] = p_soft
        output[f"{model_name}_p_hard"] = p_hard
        output[f"{model_name}_detectors"] = detectors
        output[f"{model_name}_observables"] = observables
        output[f"{model_name}_hard_fail"] = hard_fail
        output[f"{model_name}_soft_fail"] = soft_fail

    np.savez_compressed(OUTPUT_FILE, **output)
    print("\nSaved:", OUTPUT_FILE)


if __name__ == "__main__":
    main()

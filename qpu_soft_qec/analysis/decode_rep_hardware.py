"""離線分析 d=3、5-round no-reset QPU IQ，配對比較 hard / soft decoding。"""

import numpy as np

from softinfo import postselect
from softinfo.decode import SoftMatcher

from qpu_soft_qec.analysis.readout_models import fit_readout_model
from qpu_soft_qec.config import (
    DATA_DIR,
    DISTANCE,
    KDE_BANDWIDTH_CANDIDATES,
    KDE_CV_FOLDS,
    KDE_FIXED_BANDWIDTH,
    LEAKAGE_MODE,
    LEAKAGE_TAIL_FRACTION,
    PHYSICAL_CHAIN,
    QEC_RESULT_FILE,
    STIM_DATA_X_ERROR,
    STIM_P2_DEPOLARIZE,
    physical_chain_for_distance,
)
import json
from pathlib import Path

from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


# # 數值來自你最後貼出的 KDE + softinfo.postselect pair-rate 結果。
# P_H_ANCILLA = np.asarray(
#     [0.00390625, 0.0008544921875],
#     dtype=float,
# )
# P_H_DATA = np.asarray(
#     [0.0047607421875, 0.001708984375, 0.002685546875],
#     dtype=float,
# )
# P_S_ANCILLA = np.asarray(
#     [0.0023193359375, 0.0003662109375],
#     dtype=float,
# )
# P_S_DATA = np.asarray(
#     [0.0009765625, 0.001708984375, 0.001953125],
#     dtype=float,
# )

# 先跑一種模型，驗證整條 5-round 解碼流程。
# 想跑完三種模型時，改成：
MODEL_NAMES = ("kde_fixed",)
# MODEL_NAMES = (READOUT_MODEL,)

SEED = 2026


def load_npz(path):
    """讀取 npz，並複製出獨立陣列，關閉檔案後仍可使用。"""
    with np.load(path, allow_pickle=False) as file:
        return {key: file[key] for key in file.files}

def paths_for_subchain(distance, subchain_index):
    """取得指定巢狀子鏈的 QEC、校準與 pair-rate 檔案。"""
    tag = f"d{distance}_subchain_{subchain_index}"

    qec_file = DATA_DIR / (
        f"rep{distance}_no_reset_50round_subchain_{subchain_index}_iq.npz"
    )
    terminal_file = DATA_DIR / f"readout_calibration_{tag}.npz"
    mid_file = DATA_DIR / f"midcircuit_calibration_{tag}.npz"
    rates_file = DATA_DIR / f"pair_flip_rates_{tag}.json"

    return qec_file, terminal_file, mid_file, rates_file

def load_pair_rates(rates_path, ancilla_qubits, data_qubits):
    """依 physical qubit ID 從指定子鏈 JSON 取得 p_s、p_h。"""
    if not rates_path.exists():
        raise FileNotFoundError(f"找不到 pair-rate 檔案：{rates_path}")

    payload = json.loads(rates_path.read_text(encoding="utf-8"))
    rates = {
        int(item["qubit"]): item
        for item in payload["results"]
    }

    required = list(ancilla_qubits) + list(data_qubits)
    missing = [q for q in required if q not in rates]
    if missing:
        raise ValueError(
            f"{rates_path} 缺少 qubits：{missing}"
        )

    p_s_ancilla = np.asarray(
        [rates[q]["p_s_mean"] for q in ancilla_qubits],
        dtype=float,
    )
    p_h_ancilla = np.asarray(
        [rates[q]["p_h_mean"] for q in ancilla_qubits],
        dtype=float,
    )
    p_s_data = np.asarray(
        [rates[q]["p_s_mean"] for q in data_qubits],
        dtype=float,
    )
    p_h_data = np.asarray(
        [rates[q]["p_h_mean"] for q in data_qubits],
        dtype=float,
    )

    return p_s_ancilla, p_h_ancilla, p_s_data, p_h_data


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
        if hasattr(model, "fit_outlier_threshold"):
            threshold = model.fit_outlier_threshold(
                train0,
                train1,
                tail_fraction=LEAKAGE_TAIL_FRACTION,
            )
            print(
                f"{channel_label} | {model_name}: "
                f"outlier log-density threshold={threshold:.6g}"
            )


        # held-out calibration IQ：同時檢查 hard labels 與逐筆 p_s。
        z0, ps0 = model(test0, leakage=False)
        z1, ps1 = model(test1, leakage=False)

        if hasattr(model, "density_ps"):
            log_f0, log_f1 = model.log_densities(
                np.concatenate([test0, test1])
            )
            supported = np.isfinite(np.logaddexp(log_f0, log_f1))

            model_ps = np.concatenate([ps0, ps1])
            kde_ps = model.density_ps(np.concatenate([test0, test1]))

            if supported.any():
                diff = np.abs(model_ps[supported] - kde_ps[supported])
                print(
                    f"{channel_label} | KDE p_s consistency "
                    f"(supported only): "
                    f"mean abs diff={diff.mean():.6g}, "
                    f"max abs diff={diff.max():.6g}, "
                    f"unsupported={int((~supported).sum())}"
                )
            else:
                print(f"{channel_label} | no KDE-supported held-out points")

            print(
                f"{channel_label} | KDE p_s consistency: "
                f"mean abs diff="
                f"{np.mean(np.abs(model_ps - kde_ps)):.6g}, "
                f"max abs diff="
                f"{np.max(np.abs(model_ps - kde_ps)):.6g}"
            )

            test_iq = np.concatenate([test0, test1])
            print(
                f"{channel_label} | paper KDE-tail held-out flag rate="
                f"{model.outlier_mask(test_iq).mean():.4%}"
            )


        report_ps_calibration(
            z0=z0,
            p0=ps0,
            z1=z1,
            p1=ps1,
            label=channel_label + f" | {model_name}",
        )

        errors0 = int(np.count_nonzero(z0 != 0))
        errors1 = int(np.count_nonzero(z1 != 1))

        # 各狀態分開做 Jeffreys 平滑，再讓 |0>、|1> 等權。
        p0_error = (errors0 + 0.5) / (len(z0) + 1)
        p1_error = (errors1 + 0.5) / (len(z1) + 1)
        fixed_p = float(np.clip(0.5 * (p0_error + p1_error), 1e-6, 0.49))

        errors = errors0 + errors1
        total = len(z0) + len(z1)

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


def classify_register(iq_array, qubit_order, models_for_qubits, leakage_mode):
    bits = np.zeros(iq_array.shape, dtype=np.uint8)
    p_soft = np.zeros(iq_array.shape, dtype=float)
    flags = np.zeros(iq_array.shape, dtype=bool)

    leakage_enabled = leakage_mode != "off"
    if leakage_mode not in ("off", "calibration_tail", "paper_kde_001"):
        raise ValueError(f"不支援的 LEAKAGE_MODE: {leakage_mode}")


    for column, physical_qubit in enumerate(qubit_order):
        model = models_for_qubits[int(physical_qubit)]
        iq_column = iq_array[:, column]

        # wrapper 的 __call__ 不開 tail；先算分類 bit 與原始 p_s。
        bits[:, column], p_soft[:, column] = model(
            iq_column,
            leakage=False,
        )

        if leakage_enabled:
            if not hasattr(model, "outlier_mask"):
                raise TypeError(
                    f"Q{physical_qubit} 的模型不支援 {leakage_mode}"
                )

            # 每批 IQ 只算一次 tail mask，再讓同一份 mask 設 flags 與 p_s。
            mask = model.outlier_mask(iq_column)
            flags[:, column] = mask
            p_soft[mask, column] = 0.5


    return bits, p_soft, flags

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

def report_ps_calibration(z0, p0, z1, p1, label, bins=8):
    """以 held-out 的 |0>, |1> 校準樣本檢查逐筆 p_soft。

    合併結果時給 |0>、|1> 各 50% 權重，避免 post-selection 留存數
    不同而改變兩種準備狀態在總體檢查中的權重。
    """
    z0 = np.asarray(z0).ravel()
    z1 = np.asarray(z1).ravel()
    p0 = np.asarray(p0, dtype=float).ravel()
    p1 = np.asarray(p1, dtype=float).ravel()

    if min(len(z0), len(z1)) == 0:
        raise ValueError(f"{label}: held-out 的 |0> 或 |1> 沒有樣本")

    y = np.concatenate([
        np.zeros(len(z0), dtype=np.uint8),
        np.ones(len(z1), dtype=np.uint8),
    ])
    z = np.concatenate([z0, z1])
    p = np.concatenate([p0, p1])
    error = (z != y).astype(float)

    # 等權重比較兩種準備狀態，不讓留存數較多的一類主導結果。
    weight = np.concatenate([
        np.full(len(z0), 0.5 / len(z0)),
        np.full(len(z1), 0.5 / len(z1)),
    ])

    predicted = float(np.sum(weight * p))
    observed = float(np.sum(weight * error))

    print(
        f"{label} | p_s calibration (balanced |0>/|1>): "
        f"mean predicted={predicted:.6%}, "
        f"observed error={observed:.6%}"
    )
    print(
        f"  held-out class errors: "
        f"|0> {int(np.sum(z0 != 0))}/{len(z0)}, "
        f"|1> {int(np.sum(z1 != 1))}/{len(z1)}"
    )
    print("  bin       n    mean p_s    observed error")

    order = np.argsort(p)
    chunks = np.array_split(order, min(bins, len(order)))

    for i, idx in enumerate(chunks):
        if len(idx) == 0:
            continue
        w = weight[idx]
        w = w / w.sum()

        mean_p = float(np.sum(w * p[idx]))
        observed_error = float(np.sum(w * error[idx]))
        print(
            f"  {i + 1:>3}    {len(idx):>5}    "
            f"{mean_p:>9.4%}    {observed_error:>14.4%}"
        )


def main(distance, subchain_index):
    distance = int(distance)
    subchain_index = int(subchain_index)

    qec_file, terminal_file, mid_file, rates_file = paths_for_subchain(
        distance,
        subchain_index,
    )

    # 先載入 archive，再從 QEC archive 取得該子鏈的實際 qubit 順序。
    qec = load_npz(qec_file)
    terminal = load_npz(terminal_file)
    mid = load_npz(mid_file)

    if "physical_chain" not in qec:
        raise ValueError(f"{qec_file} 沒有 physical_chain metadata")

    chain = [int(q) for q in qec["physical_chain"]]
    data_qubits = chain[::2]
    ancilla_qubits = chain[1::2]

    if len(chain) != 2 * distance - 1:
        raise ValueError(
            f"d={distance} 子鏈 chain 長度錯誤：{chain}"
        )

    rounds = int(np.asarray(qec["rounds"]).item())
    shots = len(qec["data"])
    qec_job_id = str(np.asarray(qec["job_id"]).item())

    print("Distance:", distance)
    print("Subchain index:", subchain_index)
    print("Physical chain:", chain)
    print("Data qubits:", data_qubits)
    print("Ancilla qubits:", ancilla_qubits)
    print("QEC file:", qec_file)
    print("Terminal calibration:", terminal_file)
    print("measure_2 calibration:", mid_file)
    print("Pair-rate file:", rates_file)
    print("QEC Job ID:", qec_job_id)
    print("Rounds:", rounds)
    print("Shots:", shots)

    shots = len(qec["data"])
    n_data = distance
    n_ancilla = distance - 1
    expected_measurements = rounds * n_ancilla + n_data

    qec_job_id = str(np.asarray(qec["job_id"]).item())
    print("QEC Job ID:", qec_job_id)
    print("Rounds:", rounds)
    print("Shots:", shots)
    print("Subchain index:", subchain_index)
    print("Pair-rate file:", rates_file)

    # 若 archive 有 distance metadata，就檢查；舊 d=3 archive 可能沒有。
    if "distance" in qec and int(qec["distance"]) != distance:
        raise ValueError(
            f"QEC archive distance={qec['distance']}，設定 distance={distance}"
        )

    if len(data_qubits) != n_data or len(ancilla_qubits) != n_ancilla:
        raise ValueError("physical chain 的 data/ancilla 數量與 distance 不符")

    syn_iq_by_round = [
        np.asarray(qec[f"syn_{r}"])
        for r in range(rounds)
    ]
    data_iq = np.asarray(qec["data"])

    for r, syn_iq in enumerate(syn_iq_by_round):
        if syn_iq.shape != (shots, n_ancilla):
            raise ValueError(
                f"syn_{r}: 預期 {(shots, n_ancilla)}，"
                f"實際 {syn_iq.shape}"
            )

    if data_iq.shape != (shots, n_data):
        raise ValueError(
            f"data: 預期 {(shots, n_data)}，實際 {data_iq.shape}"
        )

    terminal_qubits = [int(q) for q in terminal["physical_qubits"]]
    mid_qubits = [int(q) for q in mid["physical_qubits"]]
    terminal_column = {q: i for i, q in enumerate(terminal_qubits)}
    mid_column = {q: i for i, q in enumerate(mid_qubits)}

    missing_terminal = [q for q in data_qubits if q not in terminal_column]
    missing_mid = [q for q in ancilla_qubits if q not in mid_column]
    if missing_terminal or missing_mid:
        raise ValueError(
            f"校準缺少 data qubits={missing_terminal} "
            f"或 ancilla qubits={missing_mid}"
        )

    # 每顆實體 qubit 建立自己的 readout classifier。
    models = {name: {} for name in MODEL_NAMES}

    for qubit in ancilla_qubits:
        col = mid_column[qubit]
        iq0, iq1 = postselect(
            mid["first0"][:, col],
            mid["second0"][:, col],
            mid["first1"][:, col],
            mid["second1"][:, col],
        )

        print(
            f"\nQ{qubit} measure_2 training kept: "
            f"|0> {len(iq0)}/{len(mid['first0'])}, "
            f"|1> {len(iq1)}/{len(mid['first1'])}"
        )

        channel_models, _ = fit_one_channel(
            iq0,
            iq1,
            channel_label=f"Q{qubit} measure_2",
            seed=SEED + qubit,
        )
        for model_name in MODEL_NAMES:
            models[model_name][qubit] = channel_models[model_name]

    for qubit in data_qubits:
        col = terminal_column[qubit]
        iq0, iq1 = postselect(
            terminal["first0"][:, col],
            terminal["second0"][:, col],
            terminal["first1"][:, col],
            terminal["second1"][:, col],
        )

        print(
            f"\nQ{qubit} terminal training kept: "
            f"|0> {len(iq0)}/{len(terminal['first0'])}, "
            f"|1> {len(iq1)}/{len(terminal['first1'])}"
        )

        channel_models, _ = fit_one_channel(
            iq0,
            iq1,
            channel_label=f"Q{qubit} terminal",
            seed=SEED + qubit,
        )
        for model_name in MODEL_NAMES:
            models[model_name][qubit] = channel_models[model_name]

    p_s_ancilla, p_h_ancilla, p_s_data, p_h_data = load_pair_rates(
        rates_file,
        ancilla_qubits,
        data_qubits,
    )


    print("\np_s ancilla:", p_s_ancilla)
    print("p_h ancilla:", p_h_ancilla)
    print("p_s data:", p_s_data)
    print("p_h data:", p_h_data)

    stim_circuit = make_stim_rep3_no_reset(
        rounds=rounds,
        distance=distance,
        p2=STIM_P2_DEPOLARIZE,
        p_data_x=STIM_DATA_X_ERROR,
        p_h_ancilla=p_h_ancilla,
        p_h_data=p_h_data,
    )

    if stim_circuit.num_measurements != expected_measurements:
        raise ValueError(
            f"Stim measurements={stim_circuit.num_measurements}，"
            f"預期 {expected_measurements}"
        )

    expected_detectors = (rounds + 1) * n_ancilla
    if stim_circuit.num_detectors != expected_detectors:
        raise ValueError(
            f"Stim detectors={stim_circuit.num_detectors}，"
            f"預期 {expected_detectors}"
        )

    matcher = SoftMatcher(stim_circuit)
    converter = stim_circuit.compile_m2d_converter()

    output = {
        "job_id": np.asarray(qec_job_id),
        "distance": np.asarray(distance),
        "rounds": np.asarray(rounds),
        "shots": np.asarray(shots),
        "physical_chain": np.asarray(chain),
        "data_qubits": np.asarray(data_qubits),
        "ancilla_qubits": np.asarray(ancilla_qubits),
        "p_s_ancilla": p_s_ancilla,
        "p_h_ancilla": p_h_ancilla,
        "p_s_data": p_s_data,
        "p_h_data": p_h_data,
    }

    for model_name in MODEL_NAMES:
        ancilla_models = {
            q: models[model_name][q] for q in ancilla_qubits
        }
        data_models = {
            q: models[model_name][q] for q in data_qubits
        }

        syndrome_bits = []
        syndrome_ps = []
        flags_by_round = []

        for syn_iq in syn_iq_by_round:
            bits, ps, flags = classify_register(
                syn_iq,
                ancilla_qubits,
                ancilla_models,
                LEAKAGE_MODE,
            )
            syndrome_bits.append(bits)
            syndrome_ps.append(ps)
            flags_by_round.append(flags)

        final_data_bits, final_data_ps, data_flags = classify_register(
            data_iq,
            data_qubits,
            data_models,
            LEAKAGE_MODE,
        )

        flags = np.concatenate([*flags_by_round, data_flags], axis=1)
        print(
            f"\n疑似異常量測：{int(flags.sum())}/{flags.size} "
            f"({flags.mean():.4%})"
        )

        measurements = np.concatenate(
            [*syndrome_bits, final_data_bits],
            axis=1,
        ).astype(bool)

        p_soft = np.concatenate(
            [*syndrome_ps, final_data_ps],
            axis=1,
        )

        # 每輪依 ancilla 順序，最後依 data 順序。
        p_static = np.concatenate(
            [
                np.tile(p_s_ancilla, rounds),
                p_s_data,
            ]
        )

        if measurements.shape != (shots, expected_measurements):
            raise ValueError(f"measurements shape 錯誤：{measurements.shape}")
        if p_soft.shape != (shots, expected_measurements):
            raise ValueError(f"p_soft shape 錯誤：{p_soft.shape}")
        if p_static.shape != (expected_measurements,):
            raise ValueError(f"p_static shape 錯誤：{p_static.shape}")

        static_fail = np.asarray(
            matcher.decode_static(measurements, p_static),
            dtype=bool,
        ).reshape(-1)
        dynamic_fail = np.asarray(
            matcher.decode_soft(measurements, p_soft),
            dtype=bool,
        ).reshape(-1)

        detectors, observables = converter.convert(
            measurements=measurements,
            separate_observables=True,
        )

        raw_observable = np.asarray(observables[:, 0], dtype=bool)

        print(f"\n=== {model_name}, d={distance} ===")
        print("measurements:", measurements.shape)
        print("detectors:", detectors.shape)
        print("raw observable 1:", int(raw_observable.sum()), "/", shots)

        for name, failures in (
            ("static calibrated p_s", static_fail),
            ("dynamic per-shot p_s", dynamic_fail),
        ):
            errors = int(failures.sum())
            low, high = wilson_interval(errors, shots)
            print(
                f"{name}: {errors}/{shots} = {errors / shots:.4%}; "
                f"95% Wilson CI [{low:.4%}, {high:.4%}]"
            )

        print(
            "static fail, dynamic success:",
            int(np.sum(static_fail & ~dynamic_fail)),
        )
        print(
            "dynamic fail, static success:",
            int(np.sum(dynamic_fail & ~static_fail)),
        )
        print(
            "static/dynamic disagree:",
            int(np.sum(static_fail != dynamic_fail)),
        )

        output[f"{model_name}_measurements"] = measurements
        output[f"{model_name}_p_soft"] = p_soft
        output[f"{model_name}_p_static"] = p_static
        output[f"{model_name}_flags"] = flags
        output[f"{model_name}_detectors"] = detectors
        output[f"{model_name}_observables"] = observables
        output[f"{model_name}_static_fail"] = static_fail
        output[f"{model_name}_dynamic_fail"] = dynamic_fail

    output_file = (
        DATA_DIR
        / f"rep{distance}_no_reset_50round_subchain_{subchain_index}_"
        f"{LEAKAGE_MODE}_{'_'.join(MODEL_NAMES)}_decode.npz"
    )

    np.savez_compressed(output_file, **output)
    print("\nSaved:", output_file)

if __name__ == "__main__":
    # 先確認 8 組輸入都存在，避免解到一半才發現缺檔。
    jobs = [
        *((5, i) for i in range(3)),
        *((3, i) for i in range(5)),
    ]

    for distance, subchain_index in jobs:
        paths = paths_for_subchain(distance, subchain_index)
        missing = [str(path) for path in paths if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"d={distance} subchain={subchain_index} 缺少檔案：\n"
                + "\n".join(missing)
            )

    print("All 8 subchain inputs found. Starting offline decoding.")

    for distance, subchain_index in jobs:
        print(
            f"\n\n######## d={distance}, "
            f"subchain={subchain_index} ########"
        )
        main(distance, subchain_index)

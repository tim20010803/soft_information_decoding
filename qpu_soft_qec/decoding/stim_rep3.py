"""d=3、no-reset repetition-code Stim circuit。"""

import stim


def make_stim_rep3_no_reset(
    rounds: int = 2,
    p2: float = 0.002,
    p_data_x: float = 0.001,
) -> stim.Circuit:
    """建立 d=3 bit-flip repetition-code 的 Stim circuit。

    Virtual qubits:
        0=D0, 1=A0, 2=D1, 3=A1, 4=D2

    Measurement order:
        每輪依序為兩個 ancilla raw readouts，最後為三顆 data。
        rounds=2 時：
        syn_0[0], syn_0[1], syn_1[0], syn_1[1], data[0:3]

    Ancilla 不 reset；每輪 raw readout 各自設 detector。
    """
    if rounds < 1:
        raise ValueError("rounds 必須至少為 1")

    c = stim.Circuit()
    c.append("R", [0, 1, 2, 3, 4])

    for round_index in range(rounds):
        # 第一層：D0 -> A0、D1 -> A1
        c.append("CX", [0, 1, 2, 3])
        c.append("DEPOLARIZE2", [0, 1, 2, 3], p2)

        # 第二層：D1 -> A0、D2 -> A1
        c.append("CX", [2, 1, 4, 3])
        c.append("DEPOLARIZE2", [2, 1, 4, 3], p2)

        # 初步的簡化 data X-error 模型。
        c.append("X_ERROR", [0, 2, 4], p_data_x)

        # 與 Qiskit syn_r register 的 ancilla 順序一致。
        c.append("M", [1, 3])

        # raw ancilla measurement 作為本輪 detector。
        for ancilla_index in range(2):
            current_raw = stim.target_rec(-2 + ancilla_index)

            if round_index < 2:
                # round 0、1：detector 等於當輪 raw readout。
                c.append("DETECTOR", [current_raw])
            else:
                # round >= 2：current raw XOR 兩輪前的 raw。
                two_rounds_ago_raw = stim.target_rec(-6 + ancilla_index)
                c.append("DETECTOR", [current_raw, two_rounds_ago_raw])

    # 最後量 D0,D1,D2。
    c.append("M", [0, 2, 4])

    # 最後 data parity 與最後一次 parity extraction 的 syndrome 比較。
    # no-reset 下，最後的 syndrome = 最後兩輪 raw ancilla readouts 的 XOR。
    # rounds=1 時，初始 ancilla 是 |0>，所以只需最後一輪 raw readout。
    for ancilla_index, data_pair in [
        (0, (stim.target_rec(-3), stim.target_rec(-2))),
        (1, (stim.target_rec(-2), stim.target_rec(-1))),
    ]:
        targets = list(data_pair)
        last_raw_offset = 5 - ancilla_index
        targets.append(stim.target_rec(-last_raw_offset))

        if rounds >= 2:
            previous_raw_offset = 7 - ancilla_index
            targets.append(stim.target_rec(-previous_raw_offset))

        c.append("DETECTOR", targets)

    # Logical Z observable：data[0] 的最終 Z 讀出。
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-3)], 0)

    return c

"""d=3、no-reset repetition-code Stim circuit。"""

import stim

def make_stim_rep3_no_reset(
    rounds: int = 2,
    p2: float = 0.002,
    p_data_x: float = 0.001,
    p_h_ancilla=(0.0, 0.0),
    p_h_data=(0.0, 0.0, 0.0),
    distance: int = 3,
    p2_left=None,
    p2_right=None,
    idle_pauli_data=None,
    logical_state: str = "Z0",
) -> stim.Circuit:
    """建立可指定奇數 distance 的 no-reset repetition-code Stim circuit。

    Virtual qubits:
        D0, A0, D1, A1, ..., A_(d-2), D_(d-1)

    p2_left[j] 是 D_j--A_j 這條實體 CZ 邊的近似 Stim DEPOLARIZE2 p。
    p2_right[j] 是 D_(j+1)--A_j 這條實體 CZ 邊的近似 Stim DEPOLARIZE2 p。

    idle_pauli_data[j] = (pX, pY, pZ)，是在每輪 data noise 插入點
    套用到 D_j 的 PAULI_CHANNEL_1 機率。

    若 idle_pauli_data=None，沿用舊的每輪 X_ERROR(p_data_x)。
    新校準模型請用 p_data_x=0，避免重複計入。

    logical_state 與 circuits.repetition_memory 相同（"Z0"、"Z1"、"X0"、"X1"）。
    X basis：ancilla 前後 H、CX ancilla -> data、最後 data 先 H 再量；
    此時 idle 的 Z（pZ）才是會被偵測到的錯誤。SoftMatcher 以無雜訊參考樣本
    計算 detector/observable，所以邏輯 1 會自動正確處理。
    """
    if logical_state not in ("Z0", "Z1", "X0", "X1"):
        raise ValueError("logical_state 必須是 Z0、Z1、X0 或 X1")
    xbasis = logical_state[0] == "X"
    logical = int(logical_state[1])
    if distance < 3 or distance % 2 == 0:
        raise ValueError("distance 必須是大於等於 3 的奇數")
    if rounds < 1:
        raise ValueError("rounds 必須至少為 1")
    if not 0 <= p2 <= 1:
        raise ValueError("p2 必須在 [0, 1]")
    if not 0 <= p_data_x <= 1:
        raise ValueError("p_data_x 必須在 [0, 1]")

    n_data = distance
    n_ancilla = distance - 1
    data_qubits = [2 * j for j in range(n_data)]
    ancilla_qubits = [2 * j + 1 for j in range(n_ancilla)]

    def probabilities(values, count, fallback, name):
        values = [fallback] * count if values is None else list(values)
        if len(values) != count:
            raise ValueError(f"{name} 預期 {count} 個值，收到 {len(values)}")
        values = tuple(float(p) for p in values)
        if any(not 0 <= p <= 1 for p in values):
            raise ValueError(f"{name} 的每個值都必須在 [0, 1]")
        return values

    p2_left = probabilities(p2_left, n_ancilla, p2, "p2_left")
    p2_right = probabilities(p2_right, n_ancilla, p2, "p2_right")

    p_h_ancilla = probabilities(
        p_h_ancilla, n_ancilla, 0.0, "p_h_ancilla"
    )
    p_h_data = probabilities(p_h_data, n_data, 0.0, "p_h_data")

    if idle_pauli_data is not None:
        if p_data_x != 0:
            raise ValueError(
                "指定 idle_pauli_data 時請設 p_data_x=0，避免重複計入"
            )

        idle_pauli_data = tuple(
            tuple(float(p) for p in channel)
            for channel in idle_pauli_data
        )
        if len(idle_pauli_data) != n_data:
            raise ValueError(
                f"idle_pauli_data 預期 {n_data} 組，"
                f"收到 {len(idle_pauli_data)} 組"
            )
        for j, channel in enumerate(idle_pauli_data):
            if len(channel) != 3:
                raise ValueError(
                    f"idle_pauli_data[{j}] 必須是 (pX, pY, pZ)"
                )
            if any(p < 0 or p > 1 for p in channel):
                raise ValueError(
                    f"idle_pauli_data[{j}] 的機率必須在 [0, 1]"
                )
            if sum(channel) > 1:
                raise ValueError(
                    f"idle_pauli_data[{j}] 的 pX+pY+pZ 必須 <= 1"
                )

    circuit = stim.Circuit()
    circuit.append("R", list(range(2 * distance - 1)))
    if xbasis:
        circuit.append("H", data_qubits)
        if logical:
            circuit.append("Z", data_qubits)
    elif logical:
        circuit.append("X", data_qubits)

    def rec_target(measurement_index: int, measurements_so_far: int):
        return stim.target_rec(measurement_index - measurements_so_far)

    def cx(data, ancilla):
        circuit.append("CX", [ancilla, data] if xbasis else [data, ancilla])

    for round_index in range(rounds):
        if xbasis:
            circuit.append("H", ancilla_qubits)

        # 第一層：D_j -- A_j；每條實體 CZ 邊使用自己的近似 prior。
        for j, ancilla in enumerate(ancilla_qubits):
            data = data_qubits[j]
            cx(data, ancilla)
            if p2_left[j] > 0:
                circuit.append("DEPOLARIZE2", [data, ancilla], p2_left[j])

        # 第二層：D_(j+1) -- A_j。
        for j, ancilla in enumerate(ancilla_qubits):
            data = data_qubits[j + 1]
            cx(data, ancilla)
            if p2_right[j] > 0:
                circuit.append("DEPOLARIZE2", [data, ancilla], p2_right[j])

        # 舊版簡化模型；新 idle model 不應同時啟用這項。
        if idle_pauli_data is None and p_data_x > 0:
            circuit.append("X_ERROR", data_qubits, p_data_x)

        # 暫定 data idle Pauli channel：每顆 data qubit 各用自己的 T1/T2。
        if idle_pauli_data is not None:
            for qubit, (p_x, p_y, p_z) in zip(
                data_qubits, idle_pauli_data
            ):
                if p_x + p_y + p_z > 0:
                    circuit.append(
                        "PAULI_CHANNEL_1",
                        [qubit],
                        [p_x, p_y, p_z],
                    )

        if xbasis:
            circuit.append("H", ancilla_qubits)

        # 簡化 hard state-flip prior，放在 ancilla 量測前。
        for qubit, probability in zip(ancilla_qubits, p_h_ancilla):
            if probability > 0:
                circuit.append("X_ERROR", [qubit], probability)

        circuit.append("M", ancilla_qubits)

        measurements_so_far = (round_index + 1) * n_ancilla

        for ancilla_index in range(n_ancilla):
            current_index = round_index * n_ancilla + ancilla_index
            current_raw = rec_target(current_index, measurements_so_far)

            if round_index < 2:
                circuit.append("DETECTOR", [current_raw])
            else:
                two_rounds_ago_index = (
                    (round_index - 2) * n_ancilla + ancilla_index
                )
                old_raw = rec_target(
                    two_rounds_ago_index,
                    measurements_so_far,
                )
                circuit.append("DETECTOR", [current_raw, old_raw])

    if xbasis:
        circuit.append("H", data_qubits)

    # Terminal data hard-flip prior（X basis 時放在 H 之後，代表讀出時的翻轉）。
    for qubit, probability in zip(data_qubits, p_h_data):
        if probability > 0:
            circuit.append("X_ERROR", [qubit], probability)

    circuit.append("M", data_qubits)

    measurements_so_far = rounds * n_ancilla + n_data

    for ancilla_index in range(n_ancilla):
        left_data_index = rounds * n_ancilla + ancilla_index
        right_data_index = left_data_index + 1

        targets = [
            rec_target(left_data_index, measurements_so_far),
            rec_target(right_data_index, measurements_so_far),
        ]

        last_raw_index = (
            (rounds - 1) * n_ancilla + ancilla_index
        )
        targets.append(rec_target(last_raw_index, measurements_so_far))

        if rounds >= 2:
            previous_raw_index = (
                (rounds - 2) * n_ancilla + ancilla_index
            )
            targets.append(
                rec_target(previous_raw_index, measurements_so_far)
            )

        circuit.append("DETECTOR", targets)

    logical_z_index = rounds * n_ancilla
    circuit.append(
        "OBSERVABLE_INCLUDE",
        [rec_target(logical_z_index, measurements_so_far)],
        0,
    )

    return circuit

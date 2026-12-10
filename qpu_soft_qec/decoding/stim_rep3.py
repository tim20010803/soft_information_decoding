"""d=3、no-reset repetition-code Stim circuit。"""

import stim

def make_stim_rep3_no_reset(
    rounds: int = 2,
    p2: float = 0.002,
    p_data_x: float = 0.001,
    p_h_ancilla=(0.0, 0.0),
    p_h_data=(0.0, 0.0, 0.0),
    distance: int = 3,
) -> stim.Circuit:
    """建立可指定奇數 distance 的 bit-flip repetition-code Stim circuit。

    Virtual qubits 按 [D0, A0, D1, A1, ..., D_(d-1)] 排列。

    Measurements:
        每輪依序量 d-1 個 ancilla，最後量 d 個 data。
        measurement order:
        syn_0[0:d-1], syn_1[0:d-1], ..., data[0:d]

    Ancilla 不 reset。p_h_ancilla 和 p_h_data 是量測前 X_ERROR
    的簡化 hard-flip prior，不是完整硬體 measurement instrument model。
    """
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

    p_h_ancilla = tuple(float(p) for p in p_h_ancilla)
    p_h_data = tuple(float(p) for p in p_h_data)

    if len(p_h_ancilla) != n_ancilla:
        raise ValueError(
            f"distance={distance} 需要 {n_ancilla} 個 p_h_ancilla，"
            f"實際收到 {len(p_h_ancilla)} 個"
        )
    if len(p_h_data) != n_data:
        raise ValueError(
            f"distance={distance} 需要 {n_data} 個 p_h_data，"
            f"實際收到 {len(p_h_data)} 個"
        )
    if any(not 0 <= p <= 1 for p in (*p_h_ancilla, *p_h_data)):
        raise ValueError("所有 hard-flip probabilities 必須在 [0, 1]")

    data_qubits = [2 * j for j in range(n_data)]
    ancilla_qubits = [2 * j + 1 for j in range(n_ancilla)]

    circuit = stim.Circuit()
    circuit.append("R", list(range(2 * distance - 1)))

    def rec_target(measurement_index: int, measurements_so_far: int):
        """用絕對 measurement index 建 Stim 的相對 rec target。"""
        return stim.target_rec(measurement_index - measurements_so_far)

    for round_index in range(rounds):
        # 第一層：D_j -> A_j。
        left_pairs = [
            qubit
            for data_qubit, ancilla_qubit in zip(
                data_qubits[:-1], ancilla_qubits
            )
            for qubit in (data_qubit, ancilla_qubit)
        ]
        circuit.append("CX", left_pairs)
        if p2 > 0:
            circuit.append("DEPOLARIZE2", left_pairs, p2)

        # 第二層：D_(j+1) -> A_j。
        right_pairs = [
            qubit
            for data_qubit, ancilla_qubit in zip(
                data_qubits[1:], ancilla_qubits
            )
            for qubit in (data_qubit, ancilla_qubit)
        ]
        circuit.append("CX", right_pairs)
        if p2 > 0:
            circuit.append("DEPOLARIZE2", right_pairs, p2)

        # 簡化的每輪 data X-error prior。
        if p_data_x > 0:
            circuit.append("X_ERROR", data_qubits, p_data_x)

        # Ancilla hard-flip prior：放在該輪 ancilla measurement 前。
        for qubit, probability in zip(ancilla_qubits, p_h_ancilla):
            if probability > 0:
                circuit.append("X_ERROR", [qubit], probability)

        # 每輪依 A0, A1, ... 順序量測。
        circuit.append("M", ancilla_qubits)

        measurements_so_far = (round_index + 1) * n_ancilla

        for ancilla_index in range(n_ancilla):
            current_index = round_index * n_ancilla + ancilla_index
            current_raw = rec_target(current_index, measurements_so_far)

            if round_index < 2:
                # no-reset 電路前兩輪的 detector 定義。
                circuit.append("DETECTOR", [current_raw])
            else:
                # 後續 detector：目前 raw XOR 兩輪前的 raw。
                two_rounds_ago_index = (
                    (round_index - 2) * n_ancilla + ancilla_index
                )
                old_raw = rec_target(
                    two_rounds_ago_index,
                    measurements_so_far,
                )
                circuit.append("DETECTOR", [current_raw, old_raw])

    # Terminal data hard-flip prior。
    for qubit, probability in zip(data_qubits, p_h_data):
        if probability > 0:
            circuit.append("X_ERROR", [qubit], probability)

    # 最後量測 D0, D1, ..., D_(d-1)。
    circuit.append("M", data_qubits)

    measurements_so_far = rounds * n_ancilla + n_data

    # 最終 detector：data 相鄰 pair parity，與最後的 parity extraction 比較。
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

    # Logical Z 的一個 data-qubit representative。
    logical_z_index = rounds * n_ancilla
    circuit.append(
        "OBSERVABLE_INCLUDE",
        [rec_target(logical_z_index, measurements_so_far)],
        0,
    )

    return circuit

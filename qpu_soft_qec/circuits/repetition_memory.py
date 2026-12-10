"""可指定奇數 distance 與邏輯態的 no-reset repetition-code memory circuit。"""

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit_ibm_runtime.circuit import MidCircuitMeasure

LOGICAL_STATES = ("Z0", "Z1", "X0", "X1")


def make_repetition_memory(
    rounds: int = 2,
    distance: int = 3,
    logical_state: str = "Z0",
) -> QuantumCircuit:
    """準備邏輯態，no-reset 重複量 d-1 個 stabilizers，最後量 data。

    logical_state:
        "Z0" |0...0>、"Z1" |1...1>：量 Z_j Z_(j+1)，CX data -> ancilla。
        "X0" |+...+>、"X1" |-...->：量 X_j X_(j+1)，ancilla 前後加 H，
                                    CX ancilla -> data；最後 data 先 H 再量。
    沒有 reset 時，X basis 的 ancilla 量測結果同樣是 m_(t-1) xor parity，
    所以 detector 定義（m_t xor m_(t-2)）和 Z basis 完全相同。

    Virtual qubits 依序交錯排列：
        D0, A0, D1, A1, ..., A_(d-2), D_(d-1)

    每輪 ClassicalRegister syn_r 的欄位順序是 A0, A1, ...
    最後 data register 的欄位順序是 D0, D1, ...
    """
    if rounds < 1:
        raise ValueError("rounds 必須至少為 1")
    if distance < 3 or distance % 2 == 0:
        raise ValueError("distance 必須是大於等於 3 的奇數")
    if logical_state not in LOGICAL_STATES:
        raise ValueError(f"logical_state 必須是 {LOGICAL_STATES}")

    xbasis = logical_state[0] == "X"
    logical = int(logical_state[1])

    n_data = distance
    n_ancilla = distance - 1
    n_qubits = n_data + n_ancilla

    data = list(range(0, n_qubits, 2))
    ancillas = list(range(1, n_qubits, 2))

    circuit = QuantumCircuit(
        n_qubits,
        name=f"rep{distance}_memory_{rounds}r_{logical_state}",
    )

    syndrome_registers = []
    for round_index in range(rounds):
        reg = ClassicalRegister(n_ancilla, f"syn_{round_index}")
        circuit.add_register(reg)
        syndrome_registers.append(reg)

    final_data = ClassicalRegister(n_data, "data")
    circuit.add_register(final_data)

    # 邏輯態準備
    if xbasis:
        circuit.h(data)
        if logical:
            circuit.z(data)
    elif logical:
        circuit.x(data)
    circuit.barrier()

    for syndrome in syndrome_registers:
        if xbasis:
            circuit.h(ancillas)

        # 第一層：D_j -- A_j；第二層：D_(j+1) -- A_j。
        # 順序與 Stim 模型一致，決定 diagonal edge 的方向。
        for layer in (data[:-1], data[1:]):
            for d_q, a_q in zip(layer, ancillas):
                if xbasis:
                    circuit.cx(a_q, d_q)
                else:
                    circuit.cx(d_q, a_q)

        if xbasis:
            circuit.h(ancillas)

        circuit.barrier()

        # no-reset 中途量測；保留 raw syndrome，不條件修正 ancilla。
        for ancilla_index, ancilla in enumerate(ancillas):
            circuit.append(
                MidCircuitMeasure(),
                [ancilla],
                [syndrome[ancilla_index]],
            )

        circuit.barrier()

    if xbasis:
        circuit.h(data)
    circuit.measure(data, final_data)
    return circuit

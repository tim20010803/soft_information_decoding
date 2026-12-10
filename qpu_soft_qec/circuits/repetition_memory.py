"""可指定奇數 distance 的 bit-flip repetition-code memory circuit。"""

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit_ibm_runtime.circuit import MidCircuitMeasure


def make_repetition_memory(
    rounds: int = 2,
    distance: int = 3,
) -> QuantumCircuit:
    """準備 |0...0>，no-reset 重複量 d-1 個 ZZ stabilizers，最後量 data。

    Virtual qubits 依序交錯排列：
        D0, A0, D1, A1, ..., A_(d-2), D_(d-1)

    每輪 ClassicalRegister syn_r 的欄位順序是 A0, A1, ...
    最後 data register 的欄位順序是 D0, D1, ...
    """
    if rounds < 1:
        raise ValueError("rounds 必須至少為 1")
    if distance < 3 or distance % 2 == 0:
        raise ValueError("distance 必須是大於等於 3 的奇數")

    n_data = distance
    n_ancilla = distance - 1
    n_qubits = n_data + n_ancilla

    data = list(range(0, n_qubits, 2))
    ancillas = list(range(1, n_qubits, 2))

    circuit = QuantumCircuit(
        n_qubits,
        name=f"rep{distance}_memory_{rounds}r",
    )

    syndrome_registers = []
    for round_index in range(rounds):
        reg = ClassicalRegister(n_ancilla, f"syn_{round_index}")
        circuit.add_register(reg)
        syndrome_registers.append(reg)

    final_data = ClassicalRegister(n_data, "data")
    circuit.add_register(final_data)

    for syndrome in syndrome_registers:
        # 第一層：D_j -> A_j。各 CX 彼此不共用 qubit。
        for j in range(n_ancilla):
            circuit.cx(data[j], ancillas[j])

        # 第二層：D_(j+1) -> A_j。
        for j in range(n_ancilla):
            circuit.cx(data[j + 1], ancillas[j])

        circuit.barrier()

        # no-reset 中途量測；保留 raw syndrome，不條件修正 ancilla。
        for ancilla_index, ancilla in enumerate(ancillas):
            circuit.append(
                MidCircuitMeasure(),
                [ancilla],
                [syndrome[ancilla_index]],
            )

        circuit.barrier()

    circuit.measure(data, final_data)
    return circuit

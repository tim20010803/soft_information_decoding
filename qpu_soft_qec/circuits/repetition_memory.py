"""d=3 bit-flip repetition-code memory circuit."""

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit_ibm_runtime.circuit import MidCircuitMeasure


def make_repetition_memory(rounds: int = 2) -> QuantumCircuit:
    """準備 |000>，重複量兩個 ZZ stabilizers，最後量測資料 qubits。

    Virtual qubits:
        q0 = D0, q1 = A0, q2 = D1, q3 = A1, q4 = D2
    """
    if rounds < 1:
        raise ValueError("rounds 必須至少是 1")

    circuit = QuantumCircuit(5, name=f"rep3_memory_{rounds}r")

    syndrome_registers = []
    for r in range(rounds):
        reg = ClassicalRegister(2, f"syn_{r}")
        circuit.add_register(reg)
        syndrome_registers.append(reg)

    final_data = ClassicalRegister(3, "data")
    circuit.add_register(final_data)

    data = [0, 2, 4]
    ancillas = [1, 3]

    for syndrome in syndrome_registers:
        # A0 累積 D0 XOR D1；A1 累積 D1 XOR D2。
        circuit.cx(data[0], ancillas[0])
        circuit.cx(data[1], ancillas[0])
        circuit.cx(data[1], ancillas[1])
        circuit.cx(data[2], ancillas[1])
        circuit.barrier()

        # 使用專為中途量測調校的 measure_2，保留 syndrome 結果。
        for ancilla_index, ancilla in enumerate(ancillas):
            circuit.append(
                MidCircuitMeasure(),
                [ancilla],
                [syndrome[ancilla_index]],
            )

        # # 測量結果為 1 時做 X，讓 ancilla 回到 |0>，供下一輪使用。
        # for ancilla_index, ancilla in enumerate(ancillas):
        #     with circuit.if_test((syndrome[ancilla_index], 1)):
        #         circuit.x(ancilla)

        circuit.barrier()

    circuit.measure(data, final_data)
    return circuit

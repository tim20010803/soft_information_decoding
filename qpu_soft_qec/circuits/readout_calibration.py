"""建立連續兩次量測的 kerneled-IQ 校準電路。"""

from qiskit import ClassicalRegister, QuantumCircuit


def make_calibration_circuit(
    n_qubits: int,
    prepare_one: bool,
) -> QuantumCircuit:
    """準備全 |0> 或全 |1>，再連續量測兩次並分開記錄。"""
    first = ClassicalRegister(n_qubits, "first")
    second = ClassicalRegister(n_qubits, "second")

    circuit = QuantumCircuit(n_qubits)
    circuit.add_register(first)
    circuit.add_register(second)

    if prepare_one:
        circuit.x(range(n_qubits))

    # 兩次量測分開存，方便之後對每顆 qubit 做 post-selection。
    circuit.measure(range(n_qubits), first)

    circuit.barrier()

    circuit.measure(range(n_qubits), second)


    return circuit


def make_calibration_circuits(
    n_qubits: int,
) -> tuple[QuantumCircuit, QuantumCircuit]:
    """回傳全 |0> 與全 |1> 的雙量測校準電路。"""
    return (
        make_calibration_circuit(n_qubits, prepare_one=False),
        make_calibration_circuit(n_qubits, prepare_one=True),
    )

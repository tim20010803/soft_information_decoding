"""為兩個 ancilla 建立雙次 measure_2 校準電路。"""

from qiskit import ClassicalRegister, QuantumCircuit
from qiskit_ibm_runtime.circuit import MidCircuitMeasure


def make_midcircuit_calibration(prepare_one: bool) -> QuantumCircuit:
    """準備 |00> 或 |11>，每顆 ancilla 連續 measure_2 兩次。"""
    first = ClassicalRegister(2, "first")
    second = ClassicalRegister(2, "second")

    circuit = QuantumCircuit(
        2,
        name="measure2_cal_11" if prepare_one else "measure2_cal_00",
    )
    circuit.add_register(first)
    circuit.add_register(second)

    if prepare_one:
        circuit.x([0, 1])

    # 第一次 measure_2
    for q in range(2):
        circuit.append(MidCircuitMeasure(), [q], [first[q]])

    circuit.barrier()

    # 第二次 measure_2；中間不 reset、不翻轉狀態
    for q in range(2):
        circuit.append(MidCircuitMeasure(), [q], [second[q]])

    # 只在兩次讀值都完成後清理量子態。
    # 這些操作不會改變已記錄的 first/second IQ。
    target_bit = int(prepare_one)
    for q in range(2):
        with circuit.if_test((second[q], 1 - target_bit)):
            circuit.x(q)

    return circuit


def make_midcircuit_calibration_circuits():
    """回傳準備 |00> 與 |11> 的雙量測校準電路。"""
    return (
        make_midcircuit_calibration(prepare_one=False),
        make_midcircuit_calibration(prepare_one=True),
    )

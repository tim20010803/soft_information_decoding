from qpu_soft_qec.circuits.repetition_memory import make_repetition_memory
from qpu_soft_qec.config import physical_chain_for_distance


ROUNDS = 5

for distance in (3, 5, 7):
    circuit = make_repetition_memory(
        rounds=ROUNDS,
        distance=distance,
    )
    ops = circuit.count_ops()

    expected_measure2 = ROUNDS * (distance - 1)
    expected_measurements = expected_measure2 + distance

    assert circuit.num_qubits == 2 * distance - 1
    assert ops.get("measure_2", 0) == expected_measure2
    assert ops.get("reset", 0) == 0
    assert ops.get("if_else", 0) == 0
    assert len(physical_chain_for_distance(distance)) == 2 * distance - 1

    print(
        f"d={distance}, rounds={ROUNDS}, "
        f"circuit_qubits={circuit.num_qubits}, "
        f"measure_2={ops.get('measure_2', 0)}, "
        f"total_measurements={expected_measurements}, "
        f"chain={physical_chain_for_distance(distance)}, "
        f"operations={ops}"
    )

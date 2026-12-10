from softinfo.decode import SoftMatcher

from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


ROUNDS = 5

for distance in (3, 5, 7):
    n_ancilla = distance - 1
    expected_measurements = ROUNDS * n_ancilla + distance
    expected_detectors = ROUNDS * n_ancilla + n_ancilla

    circuit = make_stim_rep3_no_reset(
        rounds=ROUNDS,
        distance=distance,
        p2=0.002,
        p_data_x=0.001,
        p_h_ancilla=[0.0005] * n_ancilla,
        p_h_data=[0.0005] * distance,
    )

    assert circuit.num_measurements == expected_measurements, (
        distance,
        circuit.num_measurements,
        expected_measurements,
    )
    assert circuit.num_detectors == expected_detectors, (
        distance,
        circuit.num_detectors,
        expected_detectors,
    )
    assert circuit.num_observables == 1

    # 檢查 SoftMatcher 能否由此 circuit 建圖。
    matcher = SoftMatcher(circuit)

    print(
        f"d={distance}, rounds={ROUNDS}, "
        f"qubits={circuit.num_qubits}, "
        f"measurements={circuit.num_measurements}, "
        f"detectors={circuit.num_detectors}, "
        f"matcher_edges={len(matcher.p_base)}"
    )

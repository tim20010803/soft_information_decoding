from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset

cases = [
    ("A0 hard flip only", (0.01, 0.0), (0.0, 0.0, 0.0)),
    ("A1 hard flip only", (0.0, 0.01), (0.0, 0.0, 0.0)),
    ("D0 terminal hard flip only", (0.0, 0.0), (0.01, 0.0, 0.0)),
]

for name, p_h_ancilla, p_h_data in cases:
    circuit = make_stim_rep3_no_reset(
        rounds=5,
        p2=0.0,
        p_data_x=0.0,
        p_h_ancilla=p_h_ancilla,
        p_h_data=p_h_data,
    )
    print(f"\n===== {name} =====")
    print(circuit.detector_error_model(decompose_errors=True))

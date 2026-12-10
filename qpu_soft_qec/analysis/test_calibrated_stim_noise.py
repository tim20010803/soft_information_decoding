import json
from pathlib import Path

import numpy as np

from qpu_soft_qec.analysis.decode_rep_hardware import (
    load_calibrated_circuit_noise,
)
from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


snapshot = Path(
    "qpu_soft_qec/data/noise_snapshots/"
    "d7_qec_dcbsos247qes73bna790_properties.json"
)
chain = [115, 105, 95, 96, 86, 87, 97, 98, 99, 109, 108, 118, 117]

noise = load_calibrated_circuit_noise(
    chain,
    snapshot,
    tau_scale=1.0,
    cz_scale=1.0,
)

circuit = make_stim_rep3_no_reset(
    rounds=5,
    distance=7,
    p2=0,
    p_data_x=0,
    p_h_ancilla=[0.001] * 6,
    p_h_data=[0.001] * 7,
    p2_left=noise["p2_left"],
    p2_right=noise["p2_right"],
    idle_pauli_data=noise["idle_pauli_data"],
)

assert circuit.num_measurements == 37
assert circuit.num_detectors == 36
assert circuit.num_observables == 1

dem = circuit.detector_error_model(decompose_errors=True)
print("measurements:", circuit.num_measurements)
print("detectors:", circuit.num_detectors)
print("CZ left:", noise["p2_left"])
print("CZ right:", noise["p2_right"])
print("tau (us):", noise["tau_seconds"] * 1e6)
print("idle channels:", noise["idle_pauli_data"])
print("DEM instructions:", len(list(dem)))
print("Stim calibrated-noise smoke test passed.")

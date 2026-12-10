"""本機檢查 Stim detectors 是否可建成 SoftMatcher graph。"""

import numpy as np

from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset
from softinfo.decode import SoftMatcher


circuit = make_stim_rep3_no_reset()
converter = circuit.compile_m2d_converter()

baseline = np.zeros((1, circuit.num_measurements), dtype=bool)
det0, obs0 = converter.convert(
    measurements=baseline,
    separate_observables=True,
)

print(
    "measurements / detectors / observables:",
    circuit.num_measurements,
    circuit.num_detectors,
    circuit.num_observables,
)

max_detector_effects = 0

for measurement_index in range(circuit.num_measurements):
    flipped = baseline.copy()
    flipped[0, measurement_index] = True

    det, obs = converter.convert(
        measurements=flipped,
        separate_observables=True,
    )

    detector_indices = np.flatnonzero(det[0] ^ det0[0])
    observable_indices = np.flatnonzero(obs[0] ^ obs0[0])
    max_detector_effects = max(max_detector_effects, len(detector_indices))

    print(
        f"measurement {measurement_index}: "
        f"detectors={detector_indices.tolist()}, "
        f"observables={observable_indices.tolist()}"
    )

print("Maximum detectors flipped by one measurement:", max_detector_effects)

if max_detector_effects > 2:
    raise ValueError("仍有 measurement flip 連到超過兩個 detectors")

# 這行若成功，表示 H 的每欄符合 PyMatching 的 graphlike 限制。
matcher = SoftMatcher(circuit)
print("SoftMatcher graph construction: OK")

# 只測程式介面與輸出形狀，不代表 QPU benchmark。
synthetic_measurements = circuit.compile_sampler(seed=2026).sample(20).astype(bool)
p_soft = np.full(synthetic_measurements.shape, 0.01)
p_hard = np.full(circuit.num_measurements, 0.01)

soft_fail = matcher.decode_soft(synthetic_measurements, p_soft)
hard_fail = matcher.decode_static(synthetic_measurements, p_hard)

print("Synthetic measurement shape:", synthetic_measurements.shape)
print("Synthetic soft output shape:", soft_fail.shape)
print("Synthetic hard output shape:", hard_fail.shape)
print("介面測試通過；這不是實驗結果。")

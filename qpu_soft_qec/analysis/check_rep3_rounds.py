"""本機檢查 no-reset repetition-code 各 rounds 和 SoftMatcher。"""

import numpy as np

from softinfo.decode import SoftMatcher
from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset


for rounds in (1, 2, 5):
    circuit = make_stim_rep3_no_reset(rounds=rounds)

    expected_measurements = 2 * rounds + 3
    expected_detectors = 2 * rounds + 2

    print(f"\nrounds={rounds}")
    print("measurements:", circuit.num_measurements)
    print("detectors:", circuit.num_detectors)
    print("observables:", circuit.num_observables)

    assert circuit.num_measurements == expected_measurements
    assert circuit.num_detectors == expected_detectors
    assert circuit.num_observables == 1

    # 檢查零噪聲樣本：理想情況下所有 measurements/detectors/observable 均為 0。
    noiseless = make_stim_rep3_no_reset(
        rounds=rounds,
        p2=0,
        p_data_x=0,
    )
    measurements = noiseless.compile_sampler(seed=1).sample(8).astype(bool)

    detectors, observables = noiseless.compile_m2d_converter().convert(
        measurements=measurements,
        separate_observables=True,
    )

    assert not measurements.any()
    assert not detectors.any()
    assert not observables.any()

    # 檢查每個 measurement flip 觸發不超過兩個 detectors。
    converter = noiseless.compile_m2d_converter()
    baseline = np.zeros((1, noiseless.num_measurements), dtype=bool)
    baseline_det, baseline_obs = converter.convert(
        measurements=baseline,
        separate_observables=True,
    )

    max_detector_effects = 0
    for column in range(noiseless.num_measurements):
        flipped = baseline.copy()
        flipped[0, column] = True

        det, _ = converter.convert(
            measurements=flipped,
            separate_observables=True,
        )
        count = int(np.count_nonzero(det[0] ^ baseline_det[0]))
        max_detector_effects = max(max_detector_effects, count)

    print("max detectors affected by one measurement:", max_detector_effects)
    assert max_detector_effects <= 2

    # 確認 DEM 和 SoftMatcher 可以建立。
    circuit.detector_error_model(decompose_errors=True)
    matcher = SoftMatcher(circuit)

    fake_measurements = circuit.compile_sampler(seed=rounds).sample(20).astype(bool)
    p_soft = np.full(fake_measurements.shape, 0.01)
    p_hard = np.full(circuit.num_measurements, 0.01)

    soft_result = matcher.decode_soft(fake_measurements, p_soft)
    hard_result = matcher.decode_static(fake_measurements, p_hard)

    assert soft_result.shape == (20,)
    assert hard_result.shape == (20,)
    print("SoftMatcher:", "OK")

print("\nAll local checks passed.")

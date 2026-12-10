import numpy as np

from pathlib import Path

DATA_DIR = Path("qpu_soft_qec/data")

PLACEHOLDER = DATA_DIR / "rep7_no_reset_50round_off_kde_fixed_decode.npz"
CALIBRATED = DATA_DIR / (
    "rep7_no_reset_50round_subchain_0_"
    "off_kde_fixed_off_kde_fixed_calczidle_tau1_cz1_decode.npz"
)


def load(path):
    if not path.exists():
        raise FileNotFoundError(f"找不到檔案：{path}")
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


old = load(PLACEHOLDER)
new = load(CALIBRATED)

old_job = str(np.asarray(old["job_id"]).item())
new_job = str(np.asarray(new["job_id"]).item())

print("placeholder:", PLACEHOLDER)
print("calibrated:", CALIBRATED)
print("QEC jobs:", old_job, new_job)

if old_job != new_job:
    raise ValueError("兩份結果不是同一個 QEC job，不能當成配對比較")

old_meas = np.asarray(old["kde_fixed_measurements"], dtype=bool)
new_meas = np.asarray(new["kde_fixed_measurements"], dtype=bool)

if old_meas.shape != new_meas.shape:
    raise ValueError(
        f"measurement shapes 不同：{old_meas.shape} vs {new_meas.shape}"
    )

print("measurement bit differences:", int(np.count_nonzero(old_meas != new_meas)))

for label, key in (
    ("static", "kde_fixed_static_fail"),
    ("dynamic", "kde_fixed_dynamic_fail"),
):
    a = np.asarray(old[key], dtype=bool).ravel()
    b = np.asarray(new[key], dtype=bool).ravel()

    if a.shape != b.shape:
        raise ValueError(f"{label} failure mask shapes 不同")

    print(f"\n{label}:")
    print("  placeholder failures:", int(a.sum()))
    print("  calibrated failures:", int(b.sum()))
    print("  shots whose failure label changed:", int(np.count_nonzero(a != b)))
    print("  placeholder fail -> calibrated success:",
          int(np.sum(a & ~b)))
    print("  placeholder success -> calibrated fail:",
          int(np.sum(~a & b)))

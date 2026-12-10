import numpy as np

OFF_FILE = (
    "qpu_soft_qec/data/"
    "rep3_no_reset_50round_kde_vs_gaussian_hardprior.npz"
)
ON_FILE = (
    "qpu_soft_qec/data/"
    "rep3_no_reset_50round_kde_tail_static_dynamic.npz"
)

with np.load(OFF_FILE, allow_pickle=False) as f:
    off = {k: f[k] for k in f.files}

with np.load(ON_FILE, allow_pickle=False) as f:
    on = {k: f[k] for k in f.files}

print("off rounds/shots/job:", off["rounds"], off["shots"], off["job_id"])
print("on  rounds/shots/job:", on["rounds"], on["shots"], on["job_id"])

for key in (
    "kde_fixed_measurements",
    "kde_fixed_static_fail",
    "kde_fixed_dynamic_fail",
    "kde_fixed_p_soft",
):
    if key not in off or key not in on:
        raise KeyError(f"缺少欄位 {key!r}；請檢查兩個 NPZ 的 keys")

measurements_off = np.asarray(off["kde_fixed_measurements"], dtype=bool)
measurements_on = np.asarray(on["kde_fixed_measurements"], dtype=bool)
static_off = np.asarray(off["kde_fixed_static_fail"], dtype=bool).ravel()
static_on = np.asarray(on["kde_fixed_static_fail"], dtype=bool).ravel()
dynamic_off = np.asarray(off["kde_fixed_dynamic_fail"], dtype=bool).ravel()
dynamic_on = np.asarray(on["kde_fixed_dynamic_fail"], dtype=bool).ravel()
ps_off = np.asarray(off["kde_fixed_p_soft"], dtype=float)
ps_on = np.asarray(on["kde_fixed_p_soft"], dtype=float)

print("\n=== input identity ===")
print("measurement bit differences:", int(np.count_nonzero(measurements_off != measurements_on)))

print("\n=== p_soft: tail off vs on ===")
changed = np.abs(ps_off - ps_on) > 1e-12
print("p_soft entries changed:", int(changed.sum()), "/", changed.size)
print("shots with any p_soft changed:", int(np.any(changed, axis=1).sum()))

print("\n=== per-shot decoder outputs ===")
print("static failure masks changed:", int(np.count_nonzero(static_off != static_on)))
print("dynamic failure masks changed:", int(np.count_nonzero(dynamic_off != dynamic_on)))
print("dynamic failures off/on:", int(dynamic_off.sum()), int(dynamic_on.sum()))

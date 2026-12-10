import numpy as np

NPZ = "qpu_soft_qec/data/rep3_no_reset_50round_kde_vs_gaussian_hardprior.npz"

with np.load(NPZ, allow_pickle=False) as f:
    d = {key: f[key] for key in f.files}

print("rounds:", d.get("rounds"))
print("shots:", d.get("shots"))
print("job_id:", d.get("job_id"))
print("keys:", sorted(d))

a = "kde_fixed"
b = "two_gaussian"

def arr(key):
    full = f"{key}"
    if full not in d:
        raise KeyError(f"找不到 {full!r}；請核對上方 keys")
    return np.asarray(d[full])

meas_a = arr(f"{a}_measurements").astype(bool)
meas_b = arr(f"{b}_measurements").astype(bool)
ps_a = arr(f"{a}_p_soft").astype(float)
ps_b = arr(f"{b}_p_soft").astype(float)

static_a = arr(f"{a}_static_fail").astype(bool).ravel()
static_b = arr(f"{b}_static_fail").astype(bool).ravel()
dynamic_a = arr(f"{a}_dynamic_fail").astype(bool).ravel()
dynamic_b = arr(f"{b}_dynamic_fail").astype(bool)

print("\n=== KDE vs Gaussian ===")
print("measurement bit differences:", int(np.count_nonzero(meas_a != meas_b)))
print("shots with any bit difference:", int(np.any(meas_a != meas_b, axis=1).sum()))

absdiff = np.abs(ps_a - ps_b)
print("p_soft mean abs difference:", float(absdiff.mean()))
print("p_soft max abs difference:", float(absdiff.max()))
print("p_soft entries differing > 1e-12:",
      int(np.count_nonzero(absdiff > 1e-12)))

print("static failure masks differ:",
      int(np.count_nonzero(static_a != static_b)))
print("dynamic failure masks differ:",
      int(np.count_nonzero(dynamic_a != dynamic_b)))

print("\n=== Paired counts within each model ===")
for name, static, dynamic in (
    ("KDE", static_a, dynamic_a),
    ("Gaussian", static_b, dynamic_b),
):
    print(
        f"{name}: static={int(static.sum())}, "
        f"dynamic={int(dynamic.sum())}, "
        f"static-only success={int(np.sum(static & ~dynamic))}, "
        f"dynamic-only success={int(np.sum(dynamic & ~static))}, "
        f"different failure labels={int(np.sum(static != dynamic))}"
    )

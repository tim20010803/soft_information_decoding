import numpy as np
from pathlib import Path

from qpu_soft_qec.config import DATA_DIR


SWEEP_FILE = DATA_DIR / "d7_calibrated_prior_sweep.npz"
PLACEHOLDER_FILE = DATA_DIR / "rep7_no_reset_50round_off_kde_fixed_decode.npz"

scales = (0.5, 1.0, 2.0)


def load(path):
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


sweep = load(SWEEP_FILE)
placeholder = load(PLACEHOLDER_FILE)

if str(np.asarray(sweep["job_id"]).item()) != str(
    np.asarray(placeholder["job_id"]).item()
):
    raise ValueError("兩個 archive 不是同一個 QEC job")

for decoder, base_key in (
    ("static", "kde_fixed_static_fail"),
    ("dynamic", "kde_fixed_dynamic_fail"),
):
    base = np.asarray(placeholder[base_key], dtype=bool).ravel()
    print(f"\n{decoder}: placeholder failures={int(base.sum())}")

    for tau in scales:
        for cz in scales:
            tag = (
                f"tau{tau:g}".replace(".", "p")
                + "_"
                + f"cz{cz:g}".replace(".", "p")
            )
            key = f"{tag}_{decoder}_fail"
            current = np.asarray(sweep[key], dtype=bool).ravel()

            changed = np.flatnonzero(base != current)
            print(
                f"{tag}: failures={int(current.sum())}, "
                f"changed vs placeholder={len(changed)}, "
                f"placeholder fail -> success={int(np.sum(base & ~current))}, "
                f"success -> fail={int(np.sum(~base & current))}, "
                f"shot indices={changed.tolist()}"
            )

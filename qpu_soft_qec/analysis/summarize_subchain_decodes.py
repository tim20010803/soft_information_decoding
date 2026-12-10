"""彙整已保存的 d=3/d=5 子鏈及 d=7 解碼結果；離線讀檔。"""

from pathlib import Path

import numpy as np


DATA_DIR = Path("qpu_soft_qec/data")


def wilson(errors, shots, z=1.96):
    rate = errors / shots
    denom = 1 + z * z / shots
    center = (rate + z * z / (2 * shots)) / denom
    margin = (
        z
        * np.sqrt(rate * (1 - rate) / shots + z * z / (4 * shots * shots))
        / denom
    )
    return center - margin, center + margin


def scalar(npz, key):
    value = np.asarray(npz[key])
    return value.item() if value.ndim == 0 else value


def summarize(path):
    with np.load(path, allow_pickle=False) as f:
        d = {key: f[key] for key in f.files}

    static = np.asarray(d["kde_fixed_static_fail"], dtype=bool).ravel()
    dynamic = np.asarray(d["kde_fixed_dynamic_fail"], dtype=bool).ravel()

    if static.shape != dynamic.shape:
        raise ValueError(f"{path}: static/dynamic shape 不同")

    shots = len(static)
    static_n = int(static.sum())
    dynamic_n = int(dynamic.sum())

    # True 代表 decoder failure。
    static_fail_dynamic_success = int(np.sum(static & ~dynamic))
    dynamic_fail_static_success = int(np.sum(dynamic & ~static))
    disagree = int(np.sum(static != dynamic))

    static_ci = wilson(static_n, shots)
    dynamic_ci = wilson(dynamic_n, shots)

    distance = int(scalar(d, "distance"))
    rounds = int(scalar(d, "rounds"))
    job_id = str(scalar(d, "job_id"))

    if "subchain_index" in d:
        subchain = int(scalar(d, "subchain_index"))
    else:
        subchain = "-"

    if "physical_chain" in d:
        chain = [int(q) for q in np.asarray(d["physical_chain"]).ravel()]
    else:
        chain = []

    return {
        "file": path.name,
        "d": distance,
        "sub": subchain,
        "rounds": rounds,
        "shots": shots,
        "job": job_id,
        "chain": chain,
        "static": static_n,
        "static_ci": static_ci,
        "dynamic": dynamic_n,
        "dynamic_ci": dynamic_ci,
        "static_fail_dynamic_success": static_fail_dynamic_success,
        "dynamic_fail_static_success": dynamic_fail_static_success,
        "disagree": disagree,
    }


def main():
    expected = [
        DATA_DIR / f"rep{d}_no_reset_50round_subchain_{i}_off_kde_fixed_decode.npz"
        for d, count in ((5, 3), (3, 5))
        for i in range(count)
    ]
    expected.append(
        DATA_DIR / "rep7_no_reset_50round_off_kde_fixed_decode.npz"
    )

    missing = [path for path in expected if not path.exists()]
    if missing:
        print("缺少以下輸出檔：")
        for path in missing:
            print(" ", path)

    rows = [summarize(path) for path in expected if path.exists()]

    print(
        "\nd  sub  static     dynamic    static fail/"
        "dynamic success   dynamic fail/static success   disagree"
    )
    print("-" * 104)

    for r in rows:
        print(
            f"{r['d']:<3} {str(r['sub']):<4} "
            f"{r['static']:>4}/{r['shots']:<5} "
            f"{r['dynamic']:>4}/{r['shots']:<5} "
            f"{r['static_fail_dynamic_success']:>8} "
            f"{r['dynamic_fail_static_success']:>12} "
            f"{r['disagree']:>10}"
        )
        print(
            f"    95% Wilson: static "
            f"[{r['static_ci'][0]:.4%}, {r['static_ci'][1]:.4%}], "
            f"dynamic [{r['dynamic_ci'][0]:.4%}, "
            f"{r['dynamic_ci'][1]:.4%}]"
        )
        print(f"    job={r['job']}; chain={r['chain']}")

    print("\n注意：這些子鏈共用同一個 d=7 job，彼此重疊，不能視為獨立樣本。")


if __name__ == "__main__":
    main()

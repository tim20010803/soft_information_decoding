"""在校準與 QEC 的 IQ 上加同一個 per-qubit Gaussian noise，離線模擬讀出較差 (SNR 較低) 的機器。

    uv run python -m qpu_soft_qec.analysis.degrade_readout --k 2 --out qpu_soft_qec/data/degraded_k2 \
        --qec A_L0_iq.npz A_L1_iq.npz --terminal A_terminal.npz --mid A_mid.npz

noise 標準差 = k * 該 qubit 校準 cloud 的 sigma，所以 SNR 變成原本的 1/sqrt(1+k^2)。
只改讀出，不改 qubit 本身的物理錯誤；而且加的是理想 Gaussian，soft information 最容易處理，
結果是「讀出錯誤佔比變高時」的偏樂觀估計。輸出檔可直接餵給 decode_fixed。
"""

import argparse
from pathlib import Path

import numpy as np
from softinfo import postselect

from qpu_soft_qec.analysis.robust_readout import RobustReadout

ARRAYS = ("first0", "second0", "first1", "second1")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qec", nargs="+", type=Path, required=True)
    ap.add_argument("--terminal", type=Path, required=True)
    ap.add_argument("--mid", type=Path, required=True)
    ap.add_argument("--k", type=float, required=True, help="加的 noise / 原本 cloud sigma")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    noise = lambda shape, s: args.k * s * (rng.normal(size=shape) + 1j * rng.normal(size=shape))

    sigma, err = {}, []
    for path in (args.terminal, args.mid):
        c = dict(np.load(path, allow_pickle=False))
        for col, q in enumerate(np.ravel(c["physical_qubits"])):
            raw = [c[a][:, col] for a in ARRAYS]
            m = RobustReadout(*postselect(*raw))
            sigma[int(q)] = s = float(np.sqrt(np.mean([np.trace(v) / 2 for v in m.cov])))
            for a in ARRAYS:
                c[a][:, col] = c[a][:, col] + noise(c[a][:, col].shape, s)
            raw = [c[a][:, col] for a in ARRAYS]
            m = RobustReadout(*postselect(*raw))
            err.append(0.5 * (m(raw[0])[0].mean() + 1 - m(raw[2])[0].mean()))
        np.savez_compressed(args.out / path.name, **c)

    for path in args.qec:
        q = dict(np.load(path, allow_pickle=False))
        chain = [int(v) for v in np.ravel(q["physical_qubits"])]
        for key in (k for k in q if k.startswith("syn_")):
            for j, a in enumerate(chain[1::2]):
                q[key][:, j] = q[key][:, j] + noise(q[key][:, j].shape, sigma[a])
        for j, dq in enumerate(chain[::2]):
            q["data"][:, j] = q["data"][:, j] + noise(q["data"][:, j].shape, sigma[dq])
        np.savez_compressed(args.out / path.name, **q)
    print(f"k={args.k}: assignment error 中位數 {np.median(err):.2%} (範圍 {min(err):.2%}-{max(err):.2%})")
    print(f"已寫入 {args.out}")


if __name__ == "__main__":
    main()

"""比較不同機器 (或同一台不同次) 的 static / soft：logical error 對 d、soft gain 對 d。

    uv run python -m qpu_soft_qec.plot.compare_backends A_result.json B_result.json \
        --labels ibm_chicago ibm_fez --out compare.png

輸入是 decode_fixed --save 產生的 JSON。預設畫 logical error per round (加 --total 改畫總錯誤率)。圖下方會列出每台機器每輪的錯誤預算
(hard flip / 讀錯 / data error 的中位數) 和讀出 assignment error，
因為 soft gain 的大小主要取決於讀錯佔總錯誤的比例，比較時要一起看。
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from qpu_soft_qec.plot.paper_figures import print_lambda, rate, ratio

COLORS = ["#257de0", "#f47230", "#00b894", "#8e44ad"]      # 依序使用，不循環
TXT, SEC = "#191919", "#666666"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+")
    ap.add_argument("--state", default="L1", choices=("L0", "L1"), help="畫哪個 logical state (預設 |1>_L)")
    ap.add_argument("--min-fail", type=int, default=15, help="失敗數少於這個的 d 不畫 gain")
    ap.add_argument("--out", type=Path, default=Path("compare_backends.png"))
    ap.add_argument("--total", action="store_true", help="畫 T 輪後的總 logical error (預設畫每輪)")
    args = ap.parse_args()
    if len(args.results) > len(COLORS):
        ap.error(f"最多比較 {len(COLORS)} 組")
    runs = [json.loads(p.read_text()) for p in args.results]
    labels = args.labels or [r["backend"] for r in runs]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": SEC, "xtick.color": SEC,
                         "ytick.color": SEC, "axes.labelcolor": TXT})
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    notes, all_d = [], set()
    print(f"{'':14} {'d':>3} {'static':>8} {'soft':>8} {'gain':>6}")
    for run, label, col in zip(runs, labels, COLORS):
        res = run["results"][args.state]
        ds = sorted(int(d) for d in res)
        all_d |= set(ds)
        n = np.array([res[str(d)]["samples"] for d in ds], float)
        st = np.array([res[str(d)]["static"] for d in ds], float)
        so = np.array([res[str(d)]["soft"] for d in ds], float)
        T = run.get("rounds", 50)
        for y, ls, kind, extra in ((st, "--", "static", dict(mfc="white", lw=1.6)), (so, "-", "soft", dict(lw=2))):
            ok = y > 0
            val, _ = rate(y, n, T, args.total)
            ax[0].plot(np.array(ds)[ok], val[ok], color=col, ls=ls, marker="o",
                       label=label if kind == "soft" else None, **extra)
            if not args.total:
                print_lambda(f"{label}, {kind}", np.array(ds)[ok], val[ok])
        ok = (st >= args.min_fail) & (so >= args.min_fail)
        g, err = ratio(st, so, n, T, args.total)
        ax[1].errorbar(np.array(ds)[ok], g[ok], yerr=err[ok], color=col, marker="o", lw=2, label=label)
        for d, a, b in zip(ds, st, so):
            print(f"{label:14} {d:>3} {int(a):>8} {int(b):>8} {a / b if b else float('nan'):>6.2f}")
        b = run["budget_per_round"].get(args.state, {})
        ro = run.get("readout_assign_median", {})
        notes.append(f"{label}: readout {ro.get('ancilla', np.nan):.2%} (ancilla) / {ro.get('data', np.nan):.2%} (data); "
                     f"per round: hard {b.get('hard', np.nan):.2%}, misread {b.get('misread', np.nan):.2%}, "
                     f"data {b.get('data', np.nan):.2%}")
    ax[0].set_yscale("log")
    ax[0].set_ylabel(("logical error after T rounds" if args.total else "logical error per round")
                     + f", |{args.state[1]}>_L")
    ax[0].set_title("solid = soft, dashed = static", loc="left", color=TXT)
    ax[1].axhline(1, color=SEC, lw=0.8)
    ax[1].set_ylabel("static / soft" + ("" if args.total else " (per round)"))
    ax[1].set_title("soft gain vs distance", loc="left", color=TXT)
    for a in ax:
        a.set_xlabel("distance d")
        a.set_xticks(sorted(all_d))
        a.grid(alpha=0.25, lw=0.6)
        a.legend(frameon=False, fontsize=8)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.text(0.01, 0.01, "\n".join(notes) + "\nError bars: Poisson; sub-chains share shots, so they are optimistic.",
             color=SEC, fontsize=8, va="bottom")
    fig.tight_layout(rect=(0, 0.04 + 0.035 * len(notes), 1, 1))
    fig.savefig(args.out, dpi=150)
    print("\n" + "\n".join(notes))
    print(f"圖已存到 {args.out}")


if __name__ == "__main__":
    main()

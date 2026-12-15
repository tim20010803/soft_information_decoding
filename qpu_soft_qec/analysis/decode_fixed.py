"""修正版離線解碼：漂移校正 + support 外不再強制 z=0 + p_ij 校準 edge prior。不提交 QPU job。

    uv run python -m qpu_soft_qec.analysis.decode_fixed                      # 現有的 d=7 資料
    uv run python -m qpu_soft_qec.analysis.decode_fixed --distances 3 5 7 9 \
        --qec A_iq.npz B_iq.npz --terminal readout.npz --mid midcircuit.npz  # 其他資料

一條長鏈會自動拆成所有較短的子鏈 (論文 App. E)，不需要先跑 derive_all_subchains。
"""

import argparse
import math
from pathlib import Path

import numpy as np
from softinfo import Readout, postselect, subset_columns
from softinfo.decode import SoftMatcher

from qpu_soft_qec.analysis.robust_readout import RobustReadout
from qpu_soft_qec.decoding.edge_calibration import decode_crossfit
from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset

DATA = Path("qpu_soft_qec/data")
ARRAYS = ("first0", "second0", "first1", "second1")


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def mcnemar(b, c):
    """配對雙尾 exact test；b、c 為只有其中一邊失敗的 shots 數。"""
    n = b + c
    if n == 0:
        return 1.0
    log = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2)
           for k in range(min(b, c) + 1)]
    return min(1.0, 2 * sum(map(math.exp, log)))


def classify(qec, cal, leakage, report=True):
    """回傳 (新 z, 新 p_s, 舊 z, 舊 p_s)，欄位順序為 rounds * ancilla + data。"""
    rounds = int(qec["rounds"])
    chain = [int(q) for q in np.ravel(qec["physical_qubits"])]
    d = (len(chain) + 1) // 2
    syn = np.stack([qec[f"syn_{r}"] for r in range(rounds)], 1)      # [shots, T, d-1]
    shots, m = len(syn), rounds * (d - 1) + d
    z, p = np.zeros((shots, m), bool), np.zeros((shots, m))
    z_old, p_old = z.copy(), p.copy()
    if report:
        print(f"\n{'qubit':>6} {'type':>8} {'IQ drift(sigma)':>16} {'舊 model 的 z=0/p=0.5':>22} "
              f"{'p_h(11,00)':>11} {'p_h 含量完才翻':>14}")
    for i, q in enumerate(chain):
        kind, j = ("data", i // 2) if i % 2 == 0 else ("ancilla", i // 2)
        source = cal[kind]
        col = [int(v) for v in np.ravel(source["physical_qubits"])].index(q)
        raw = [source[a][:, col] for a in ARRAYS]
        iq0, iq1 = postselect(*raw)
        old, new = Readout(iq0, iq1), RobustReadout(iq0, iq1)
        bits = [new(v)[0] for v in raw]                              # 校準本身不套漂移
        x = qec["data"][:, j] if kind == "data" else syn[:, :, j]
        drift = np.linalg.norm(new.fit_drift(x))
        cols = [rounds * (d - 1) + j] if kind == "data" else [t * (d - 1) + j for t in range(rounds)]
        x = x.reshape(shots, -1)
        a, b = new(x, leakage=leakage)
        z[:, cols], p[:, cols] = a.astype(bool), b
        a, b = old(x, leakage=False)
        z_old[:, cols], p_old[:, cols] = a.astype(bool), b
        if report:
            f0, s0, f1, s1 = bits
            ph = 0.5 * (np.mean(f0 & s0) + np.mean((1 - f1) & (1 - s1)))
            soft = 0.5 * (np.mean(f0 & (1 - s0)) + np.mean((1 - f1) & s1))
            late = 0.5 * (np.mean((1 - f0) & s0) + np.mean(f1 & (1 - s1)))
            flag = "  <-- 漂移" if drift > 0.3 else ""
            print(f"{q:>6} {kind:>8} {drift:>16.2f} {new.unsupported(x).mean():>21.3%} "
                  f"{ph:>11.3%} {ph + max(0, late - soft):>13.3%}{flag}")
    if int(qec.get("logical_state", 0)):                              # |1>_L：data 全翻，syndrome 不變
        z[:, -d:] ^= True
        z_old[:, -d:] ^= True
    return z, p, z_old, p_old, rounds, d


def matcher_for(d, rounds, p2=0.002, p_x=0.001, p_h=0.003):
    """起始 prior 只用來定出 graph 結構；數值之後由 p_ij 蓋掉。"""
    return SoftMatcher(make_stim_rep3_no_reset(
        rounds=rounds, distance=d, p2=p2, p_data_x=p_x,
        p_h_ancilla=[p_h] * (d - 1), p_h_data=[p_h] * d))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--qec", nargs="+", type=Path, default=[DATA / "rep7_no_reset_50round_iq.npz"])
    ap.add_argument("--terminal", type=Path, default=DATA / "readout_calibration_d7_latest.npz")
    ap.add_argument("--mid", type=Path, default=DATA / "midcircuit_calibration_d7_latest.npz")
    ap.add_argument("--distances", nargs="+", type=int, default=[3, 5, 7])
    ap.add_argument("--no-leakage", action="store_true", help="不把 >5 sigma 的離群點設成 p_s=0.5")
    ap.add_argument("--no-old", action="store_true", help="略過舊 readout 的對照")
    args = ap.parse_args()
    cal = {"data": load(args.terminal), "ancilla": load(args.mid)}

    # totals[d] = 每檔的 [shots, 4] = 各 shot 在所有子鏈上的失敗數 (old static, old soft, new static, new soft)
    totals, tests = {}, {}
    for path in args.qec:
        print(f"\n===== {path} =====")
        z, p, z_old, p_old, rounds, d_full = classify(load(path), cal, not args.no_leakage)
        for d in args.distances:
            if d > d_full:
                continue
            m, per_shot = matcher_for(d, rounds), np.zeros((len(z), 4), int)
            for start in range(d_full - d + 1):
                cols = subset_columns(start, d, d_full, rounds)
                st, so, rates = decode_crossfit(m, z[:, cols], p[:, cols], rounds)
                per_shot[:, 2] += st
                per_shot[:, 3] += so
                bc = tests.setdefault(d, [0, 0])
                bc[0] += int((st & ~so).sum())
                bc[1] += int((so & ~st).sum())
                if not args.no_old:
                    per_shot[:, 0] += np.ravel(m.decode_static(z_old[:, cols], p_old[:, cols].mean(0)))
                    per_shot[:, 1] += np.ravel(m.decode_soft(z_old[:, cols], p_old[:, cols]))
            totals.setdefault(d, []).append((per_shot, d_full - d + 1))
            if d == min(args.distances):
                last = rates
        print("\nedge prior 檢查 (d={}, 最後一條子鏈的每顆 ancilla)".format(min(args.distances)))
        print("  hard flip (p_ij)         ", np.round(last["hard_pij"], 5))
        print("  soft flip (p_ij)         ", np.round(last["soft_pij"], 5))
        print("  soft flip (KDE 平均 p_s) ", np.round(last["soft_kde_mean"], 5))
        print("  KDE 說 p_s~0 的讀值，實際讀錯率", np.round(last["soft_floor"], 5),
              " (>1e-4 就代表 KDE 太有自信，已用 p_ij 分箱校正)")

    print(f"\n{'d':>3} {'samples':>9} {'舊讀出 st':>9} {'舊 soft':>8} {'新 static':>9} {'新 soft':>8} "
          f"{'static/soft':>12} {'p':>9}")
    for d in sorted(totals):
        n = sum(len(s) * k for s, k in totals[d])
        e = np.concatenate([s for s, _ in totals[d]]).sum(0)
        b, c = tests[d]
        ratio = f"{e[2] / e[3]:.2f}" if e[3] else "-"
        old = ("-", "-") if args.no_old else (e[0], e[1])
        print(f"{d:>3} {n:>9} {old[0]:>9} {old[1]:>8} {e[2]:>9} {e[3]:>8} {ratio:>12} {mcnemar(b, c):>9.1e}"
              + ("   <- 失敗太少，分不出高下" if b + c < 25 and mcnemar(b, c) > 0.05 else ""))
    print("\n舊讀出 = softinfo.Readout + 預設 prior (沒有 p_ij 校準)，只作對照。")
    print("p = McNemar exact test (只看 static/soft 判定不同的 shots)。子鏈共用同一批 shots，p 會略為樂觀。")


if __name__ == "__main__":
    main()

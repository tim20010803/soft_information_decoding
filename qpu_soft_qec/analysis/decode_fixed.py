"""修正版離線解碼：漂移校正 + support 外不再強制 z=0 + p_ij 校準 edge prior。不提交 QPU job。

    uv run python -m qpu_soft_qec.analysis.decode_fixed                      # 現有的 d=7 資料
    uv run python -m qpu_soft_qec.analysis.decode_fixed --distances 3 5 7 9 \
        --qec A_iq.npz B_iq.npz --terminal readout.npz --mid midcircuit.npz  # 其他資料

一條長鏈會自動拆成所有較短的子鏈 (論文 App. E)，不需要先跑 derive_all_subchains。
"""

import argparse
import json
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
    """回傳 (新 z, 新 p_s, 舊 z, 舊 p_s, rounds, d, health)，欄位順序為 rounds * ancilla + data。

    health: {physical qubit: {"kind", "p_h_late"}}，給 find_bad_qubits 用。
    """
    rounds = int(qec["rounds"])
    chain = [int(q) for q in np.ravel(qec["physical_qubits"])]
    d = (len(chain) + 1) // 2
    syn = np.stack([qec[f"syn_{r}"] for r in range(rounds)], 1)      # [shots, T, d-1]
    shots, m = len(syn), rounds * (d - 1) + d
    z, p = np.zeros((shots, m), bool), np.zeros((shots, m))
    z_old, p_old = z.copy(), p.copy()
    health = {}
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
        f0, s0, f1, s1 = bits
        ph = 0.5 * (np.mean(f0 & s0) + np.mean((1 - f1) & (1 - s1)))
        soft = 0.5 * (np.mean(f0 & (1 - s0)) + np.mean((1 - f1) & s1))
        late = 0.5 * (np.mean((1 - f0) & s0) + np.mean(f1 & (1 - s1)))
        health[q] = {"kind": kind, "p_h_late": float(ph + max(0, late - soft)),
                     "assign": float(0.5 * (np.mean(f0) + np.mean(1 - f1)))}
        if report:
            flag = "  <-- 漂移" if drift > 0.3 else ""
            print(f"{q:>6} {kind:>8} {drift:>16.2f} {new.unsupported(x).mean():>21.3%} "
                  f"{ph:>11.3%} {ph + max(0, late - soft):>13.3%}{flag}")
    if int(qec.get("logical_state", 0)):                              # |1>_L：data 全翻，syndrome 不變
        z[:, -d:] ^= True
        z_old[:, -d:] ^= True
    return z, p, z_old, p_old, rounds, d, health


def leak_events(z, rounds, d):
    """每顆 ancilla 每個 shot 出現 leakage 類事件的機率。

    事件 = 同一顆 ancilla 的 detector 連續觸發 >= 4 輪，或 8 輪內觸發 >= 6 次。
    independent 錯誤下這種事幾乎不會發生 (~1e-5)；leak 的 qubit 會一直讓鄰近 ancilla 觸發。
    """
    det, _ = matcher_for(d, rounds).m2d.convert(measurements=z, separate_observables=True)
    x = det.reshape(len(z), rounds + 1, d - 1)[:, :rounds]
    run, cur = np.zeros((len(z), d - 1), int), np.zeros((len(z), d - 1), int)
    for t in range(rounds):
        cur = np.where(x[:, t], cur + 1, 0)
        run = np.maximum(run, cur)
    cs = np.cumsum(np.pad(x, ((0, 0), (1, 0), (0, 0))), 1)
    dense = ((cs[:, 8:] - cs[:, :-8]) >= 6).any(1)
    return ((run >= 4) | dense).mean(0)


def find_bad_qubits(health, events, chain, factor=2.0):
    """和同類 qubit 的中位數比，超過 factor 倍就列為壞 qubit。回傳 {qubit: 原因}。"""
    bad = {}
    for kind in ("data", "ancilla"):
        qs = [q for q in chain if health[q]["kind"] == kind]
        med = np.median([health[q]["p_h_late"] for q in qs])
        for q in qs:
            v = health[q]["p_h_late"]
            if v > factor * med:
                bad.setdefault(q, []).append(f"p_h(含量完才翻) {v:.2%}，中位數 {med:.2%}")
    anc = chain[1::2]
    med = np.median(events)
    for q, v in zip(anc, events):
        if v > factor * med:
            bad.setdefault(q, []).append(f"leakage 類事件 {v:.2%}/shot，中位數 {med:.2%}")
    return bad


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
    ap.add_argument("--leak-rule", choices=("density", "sigma", "off"), default="density",
                    help="哪些讀值當成 leak、p_s 設 0.5。density = 論文 (KDE 密度 < 0.01)；sigma = 離兩團 >5 sigma")
    ap.add_argument("--no-old", action="store_true", help="略過舊 readout 的對照")
    ap.add_argument("--save", type=Path, help="把結果和每輪錯誤預算存成 JSON，給 plot.compare_backends 用")
    args = ap.parse_args()
    cal = {"data": load(args.terminal), "ancilla": load(args.mid)}

    # stats[(state, d)] = [old static, old soft, new static, new soft, static-only, soft-only, samples]
    stats, bad, last = {}, {}, None
    budget, assign, backend = {}, {}, None
    for path in args.qec:
        print(f"\n===== {path} =====")
        qec = load(path)
        state = int(qec.get("logical_state", 0))
        z, p, z_old, p_old, rounds, d_full, health = classify(qec, cal, False if args.leak_rule == "off" else args.leak_rule)
        chain = [int(q) for q in np.ravel(qec["physical_qubits"])]
        events = leak_events(z, rounds, d_full)
        from qpu_soft_qec.jobs.screen_chain import medians, screen_stats
        budget[state] = medians(screen_stats(z, d_full, rounds))
        for q, h in health.items():
            assign.setdefault(h["kind"], {})[q] = h["assign"]
        backend = str(qec.get("backend", backend or "unknown"))
        for q, why in find_bad_qubits(health, events, chain).items():
            bad.setdefault(q, [])
            for w in why:                         # p_h 來自校準，與 logical state 無關
                w = w if w.startswith("p_h") else f"|{state}>_L: {w}"
                if w not in bad[q]:
                    bad[q].append(w)
        for d in args.distances:
            if d > d_full:
                continue
            m, row = matcher_for(d, rounds), stats.setdefault((state, d), np.zeros(7, int))
            for start in range(d_full - d + 1):
                cols = subset_columns(start, d, d_full, rounds)
                st, so, rates = decode_crossfit(m, z[:, cols], p[:, cols], rounds)
                row += [0, 0, st.sum(), so.sum(), (st & ~so).sum(), (so & ~st).sum(), len(st)]
                if not args.no_old:
                    row[0] += np.ravel(m.decode_static(z_old[:, cols], p_old[:, cols].mean(0))).sum()
                    row[1] += np.ravel(m.decode_soft(z_old[:, cols], p_old[:, cols])).sum()
                if d == min(args.distances):
                    last = rates
        if last is not None:
            print("\nedge prior 檢查 (d={}, 最後一條子鏈的每顆 ancilla)".format(min(args.distances)))
            print("  hard flip (p_ij)         ", np.round(last["hard_pij"], 5))
            print("  soft flip (p_ij)         ", np.round(last["soft_pij"], 5))
            print("  soft flip (KDE 平均 p_s) ", np.round(last["soft_kde_mean"], 5))
            print("  KDE 說 p_s~0 的讀值，實際讀錯率", np.round(last["soft_floor"], 5),
                  " (>1e-4 就代表 KDE 太有自信，已用 p_ij 分箱校正)")

    states = sorted({s for s, _ in stats})
    groups = [(f"|{s}>_L", (s,)) for s in states] + ([("合併", tuple(states))] if len(states) > 1 else [])
    for name, members in groups:
        print(f"\n{name}")
        print(f"{'d':>3} {'samples':>9} {'舊讀出 st':>9} {'舊 soft':>8} {'新 static':>9} {'新 soft':>8} "
              f"{'static LER':>11} {'soft LER':>10} {'static/soft':>12} {'p':>9}")
        for d in sorted({d for _, d in stats}):
            e = sum(stats[(s, d)] for s in members if (s, d) in stats)
            if np.ndim(e) == 0:
                continue
            n, b, c = e[6], e[4], e[5]
            ratio = f"{e[2] / e[3]:.2f}" if e[3] else "-"
            old = ("-", "-") if args.no_old else (e[0], e[1])
            note = "   <- 失敗太少，分不出高下" if b + c < 25 and mcnemar(b, c) > 0.05 else ""
            print(f"{d:>3} {n:>9} {old[0]:>9} {old[1]:>8} {e[2]:>9} {e[3]:>8} {e[2] / n:>11.4%} "
                  f"{e[3] / n:>10.4%} {ratio:>12} {mcnemar(b, c):>9.1e}{note}")
    print("\n舊讀出 = softinfo.Readout + 預設 prior (沒有 p_ij 校準)，只作對照。")
    print("p = McNemar exact test (只看 static/soft 判定不同的 shots)。子鏈共用同一批 shots，p 會略為樂觀。")

    if args.save:
        args.save.write_text(json.dumps({
            "backend": backend, "qec": [str(p) for p in args.qec], "leak_rule": args.leak_rule,
            "rounds": int(rounds),
            "readout_assign_median": {k: float(np.median(list(v.values()))) for k, v in assign.items()},
            "budget_per_round": {f"L{s}": v for s, v in budget.items()},
            "results": {f"L{s}": {str(d): dict(zip(("static", "soft", "static_only", "soft_only", "samples"),
                                                  map(int, stats[(s, d)][2:])))
                                  for (s2, d) in sorted(stats) if s2 == s}
                        for s in states},
        }, indent=1))
        print(f"\n結果已存到 {args.save}")

    if bad:
        out = args.qec[0].with_name(args.qec[0].name.replace("_L0_iq", "").replace("_L1_iq", "")
                                    .replace("_iq", "").replace(".npz", "") + "_bad_qubits.json")
        out.write_text(json.dumps({str(q): why for q, why in sorted(bad.items())}, ensure_ascii=False, indent=1))
        print("\n壞 qubit (和同類中位數比 > 2 倍)：")
        for q, why in sorted(bad.items()):
            print(f"  {q:>4}: " + "；".join(why))
        print(f"已寫入 {out}\n下次選鏈：paper_experiment plan --exclude-file {out}")


if __name__ == "__main__":
    main()

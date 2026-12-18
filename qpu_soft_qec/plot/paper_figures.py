"""畫 soft vs static 的兩種圖：一條鏈所有子鏈的結果 (chain)、不同讀出品質的比較 (readout)。

資料用 paper_experiment fetch 存下來的檔名前綴 PREFIX，也就是
PREFIX_L0_iq.npz、PREFIX_L1_iq.npz、PREFIX_terminal.npz、PREFIX_mid.npz。

1) 一條鏈：|0>_L、|1>_L 的 logical error 對 d，以及 soft gain 對 d
    uv run python -m qpu_soft_qec.plot.paper_figures chain qpu_soft_qec/data/paper_d21_T50 \
        --distances 3 5 7 9 11 13 15 17 19 21 --clean-from 93 --out run2.png

   --clean-from Q：另外畫一組只用鏈上 Q 之後 (含 Q) 的子鏈，Q 是 data qubit。
   --bad Q1 Q2 ...：另外畫一組不含這些 qubit 的子鏈。兩者可以一起用。

2) 不同讀出品質：先用 degrade_readout 做出降質版本，再一起畫 (只畫 |1>_L)
    uv run python -m qpu_soft_qec.analysis.degrade_readout --k 1.2 --out qpu_soft_qec/data/deg_k1.2 \
        --qec P_L0_iq.npz P_L1_iq.npz --terminal P_terminal.npz --mid P_mid.npz
    uv run python -m qpu_soft_qec.plot.paper_figures readout \
        --set original qpu_soft_qec/data/paper_d21_T50 \
        --set k=1.2 qpu_soft_qec/data/deg_k1.2/paper_d21_T50 \
        --set k=2 qpu_soft_qec/data/deg_k2/paper_d21_T50 \
        --distances 3 5 7 9 11 13 15 --out readout.png

預設畫 logical error per round：eps = (1 - (1 - 2 P_L)^(1/T)) / 2，P_L 是 T 輪後的總錯誤率；
soft gain 是每輪錯誤率的比值。加 --total 改畫總錯誤率。終端機會印出 Lambda = eps(d) / eps(d+2)。

解碼結果存在 PREFIX_subchains_<leak rule>.npz；同樣的 d 第二次畫圖會直接讀取，不會重新解碼。
解碼和 decode_fixed 完全相同 (p_s 分箱校正、論文 leakage 規則、2-fold cross-fit)。
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
from softinfo import subset_columns

from qpu_soft_qec.analysis.decode_fixed import classify, load, matcher_for, mcnemar
from qpu_soft_qec.decoding.edge_calibration import decode_crossfit

COLORS = ["#257de0", "#f47230", "#00b894", "#8e44ad"]      # 依序使用，不循環
TXT, SEC = "#191919", "#666666"

# ------------------------------------------------------------------ decoding
_DATA = {}


def _init(data):
    _DATA.update(data)


def _decode(task):
    state, d, start = task
    z, p, rounds, d_full = _DATA[state]
    cols = subset_columns(start, d, d_full, rounds)
    st, so, _ = decode_crossfit(matcher_for(d, rounds), z[:, cols], p[:, cols], rounds)
    return task, np.ravel(st), np.ravel(so)


def decode_prefix(prefix, distances, states=(0, 1), leak_rule="density", jobs=2):
    """回傳 (results, info)。results[(state, d, start)] = (static 失敗 [shots], soft 失敗 [shots])。"""
    prefix = str(prefix)
    cache = Path(f"{prefix}_subchains_{leak_rule}.npz")
    results, info = {}, None
    if cache.exists():
        with np.load(cache) as f:
            for key in f.files:
                if key == "info":
                    info = json.loads(str(f[key]))
                    continue
                kind, s, d, start = key.split("_")
                results.setdefault((int(s), int(d), int(start)), [None, None])[kind == "soft"] = f[key]
        results = {k: tuple(v) for k, v in results.items()}
    if info is not None:                           # 全部都算過了：不用重新讀 IQ
        need = [(s, d, start) for s in states for d in distances if d <= info["d_full"]
                for start in range(info["d_full"] - d + 1)]
        if all(t in results for t in need):
            return results, info

    cal = {"data": load(f"{prefix}_terminal.npz"), "ancilla": load(f"{prefix}_mid.npz")}
    data, chains, assign = {}, {}, []
    for s in states:
        qec = load(f"{prefix}_L{s}_iq.npz")
        z, p, _, _, rounds, d_full, health = classify(qec, cal, False if leak_rule == "off" else leak_rule,
                                                      report=False)
        data[s] = (z, p, rounds, d_full)
        chains[s] = [int(q) for q in np.ravel(qec["physical_qubits"])]
        assign += [h["assign"] for h in health.values() if h["kind"] == "ancilla"]
    d_full = data[states[0]][3]
    todo = [(s, d, start) for s in states for d in distances if d <= d_full
            for start in range(d_full - d + 1) if (s, d, start) not in results]
    if todo:
        print(f"{prefix}: 解碼 {len(todo)} 條子鏈 ...", flush=True)
        with ProcessPoolExecutor(jobs, initializer=_init, initargs=(data,)) as ex:
            for task, st, so in ex.map(_decode, todo, chunksize=1):
                results[task] = (st, so)
    info = {"chain": chains[states[0]], "d_full": d_full, "rounds": data[states[0]][2],
            "shots": len(data[states[0]][0]), "readout": float(np.median(assign))}
    if todo:
        np.savez_compressed(cache, info=json.dumps(info),
                            **{f"{kind}_{s}_{d}_{start}": v[i] for (s, d, start), v in results.items()
                               for i, kind in enumerate(("static", "soft"))})
    return results, info


def totals(results, state, d, keep=lambda start: True):
    """所有符合 keep 的子鏈加總：static 失敗、soft 失敗、只有 static 錯、只有 soft 錯、樣本數。"""
    st = so = b = c = n = 0
    for (s, dd, start), (a, x) in results.items():
        if s == state and dd == d and keep(start):
            st += a.sum(); so += x.sum(); b += (a & ~x).sum(); c += (x & ~a).sum(); n += len(a)
    return st, so, b, c, n


# ------------------------------------------------------------------ plotting
def per_round(fails, n, rounds):
    """T 輪的總 logical error P 換成每輪 eps = (1 - (1 - 2P)^(1/T)) / 2，並傳遞 Poisson 誤差。"""
    fails, n = np.asarray(fails, float), np.asarray(n, float)
    P = np.clip(fails / n, 0, 0.4999)
    eps = 0.5 * (1 - (1 - 2 * P) ** (1 / rounds))
    deps = (1 - 2 * P) ** (1 / rounds - 1) / rounds          # d eps / d P
    return eps, deps * np.sqrt(fails) / n


def rate(fails, n, rounds, total):
    return (np.asarray(fails, float) / n, np.sqrt(fails) / n) if total else per_round(fails, n, rounds)


def ratio(st, so, n, rounds, total):
    """static / soft，以每輪 (或總) 錯誤率計算。"""
    a, ea = rate(st, n, rounds, total)
    b, eb = rate(so, n, rounds, total)
    g = a / np.where(b > 0, b, np.nan)
    return g, g * np.sqrt((ea / np.where(a > 0, a, np.nan)) ** 2 + (eb / np.where(b > 0, b, np.nan)) ** 2)


def print_lambda(label, ds, eps):
    ds, eps = list(ds), list(eps)
    pairs = [f"d{ds[i]}->{ds[i + 1]}: {eps[i] / eps[i + 1]:.2f}"
             for i in range(len(ds) - 1) if eps[i] > 0 and eps[i + 1] > 0]
    if pairs:
        print(f"  Lambda ({label}): " + "  ".join(pairs))


def style(ax, ds):
    for a in np.ravel(ax):
        a.set_xlabel("distance d")
        a.set_xticks(ds)
        a.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)


def setup():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": SEC, "xtick.color": SEC,
                         "ytick.color": SEC, "axes.labelcolor": TXT})


def plot_chain(args):
    results, info = decode_prefix(args.prefix, args.distances, leak_rule=args.leak_rule, jobs=args.jobs)
    chain, d_full = info["chain"], info["d_full"]
    data = chain[::2]
    # 每組是 (名稱, 給定 d 時回傳「這條子鏈要不要算」的函式)
    groups = [("all sub-chains", lambda d: lambda start: True)]
    if args.clean_from is not None:
        first = data.index(args.clean_from)
        groups.append((f"from qubit {args.clean_from}", lambda d: lambda start: start >= first))
    if args.bad:
        bad = set(args.bad)
        groups.append(("without bad qubits",
                       lambda d: lambda start: not set(chain[2 * start:2 * (start + d) - 1]) & bad))
    ds = [d for d in args.distances if d <= d_full]
    T = info["rounds"]
    ylabel = f"logical error after {T} rounds" if args.total else "logical error per round"

    setup()
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
    markers, lines = ("o", "s", "D"), ("-", "--", ":")
    print(f"{'group':22} {'state':>5} {'d':>3} {'samples':>8} {'static':>7} {'soft':>7} {'gain':>6} {'p':>8}"
          + ("" if args.total else "   (gain = 每輪錯誤率的比值)"))
    for g, (name, fn) in enumerate(groups):
        for k, state in enumerate((0, 1)):
            rows = [(d, *totals(results, state, d, fn(d))) for d in ds]
            rows = [r for r in rows if r[5] > 0]
            for d, st, so, b, c, n in rows:
                gr = ratio(st, so, n, T, args.total)[0] if so else float("nan")
                print(f"{name:22} {f'|{state}>':>5} {d:>3} {n:>8} {st:>7} {so:>7} "
                      f"{gr:>6.2f} {mcnemar(b, c):>8.1e}")
            if not rows:
                continue
            d_, st, so, _, _, n = map(np.array, zip(*rows))
            for col, y, kind in ((COLORS[0], st, "static"), (COLORS[1], so, "soft")):
                ok = y > 0
                val, err = rate(y, n, T, args.total)
                ax[k].errorbar(d_[ok], val[ok], yerr=err[ok], color=col, ls=lines[g],
                               marker=markers[g], ms=6, lw=2, label=f"{kind}, {name}")
                if not args.total:
                    print_lambda(f"{name}, |{state}>, {kind}", d_[ok], val[ok])
            if state == 1:
                ok = (st >= args.min_fail) & (so >= args.min_fail)
                gain, err = ratio(st, so, n, T, args.total)
                ax[2].errorbar(d_[ok], gain[ok], yerr=err[ok], color=[SEC, TXT, COLORS[2]][g], ls=lines[g],
                               marker=markers[g], ms=6, lw=2, label=name)
    for k in (0, 1):
        ax[k].set_yscale("log")
        ax[k].set_ylabel(ylabel)
        ax[k].set_title(f"|{k}>_L", loc="left", color=TXT)
    ax[0].legend(frameon=False, fontsize=8)
    ax[2].axhline(1, color=SEC, lw=0.8)
    ax[2].set_ylabel("static / soft (|1>_L" + (")" if args.total else ", per round)"))
    ax[2].set_title("soft gain", loc="left", color=TXT)
    ax[2].legend(frameon=False, fontsize=8)
    style(ax, ds)
    fig.text(0.01, 0.005, f"{Path(args.prefix).name}, T={info['rounds']}, {info['shots']} shots per state, "
             f"leak rule: {args.leak_rule}, ancilla readout median {info['readout']:.2%}. "
             "Error bars: Poisson (sub-chains share shots, so they are optimistic).", color=SEC, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=150)
    print(f"圖已存到 {args.out}")


def plot_readout(args):
    setup()
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
    if len(args.set) > len(COLORS):
        raise SystemExit(f"最多 {len(COLORS)} 組 --set")
    ds_all = set()
    print(f"{'set':22} {'d':>3} {'samples':>8} {'static':>7} {'soft':>7} {'gain':>6} {'p':>8}")
    for (label, prefix), col, mk in zip(args.set, COLORS, ("o", "s", "D", "^")):
        results, info = decode_prefix(prefix, args.distances, states=(1,), leak_rule=args.leak_rule,
                                      jobs=args.jobs)
        ds = [d for d in args.distances if d <= info["d_full"]]
        ds_all |= set(ds)
        rows = [totals(results, 1, d) for d in ds]
        st, so, b, c, n = map(np.array, zip(*rows))
        for d, r in zip(ds, rows):
            g = ratio(r[0], r[1], r[4], info["rounds"], args.total)[0] if r[1] else float("nan")
            print(f"{label:22} {d:>3} {r[4]:>8} {r[0]:>7} {r[1]:>7} {g:>6.2f} {mcnemar(r[2], r[3]):>8.1e}")
        name = f"{label} (readout {info['readout']:.2%})"
        T = info["rounds"]
        for y, ls, kind, extra in ((st, "--", "static", dict(mfc="white", lw=1.6)), (so, "-", "soft", dict(lw=2))):
            ok = y > 0
            val, _ = rate(y, n, T, args.total)
            ax[0].plot(np.array(ds)[ok], val[ok], color=col, ls=ls, marker=mk, ms=6,
                       label=name if kind == "soft" else None, **extra)
            if not args.total:
                print_lambda(f"{label}, {kind}", np.array(ds)[ok], val[ok])
        ok = (st >= args.min_fail) & (so >= 5)
        gain, err = ratio(st, so, n, T, args.total)
        ax[1].errorbar(np.array(ds)[ok], gain[ok], yerr=err[ok], color=col, marker=mk, ms=6, lw=2, label=name)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("logical error " + ("after T rounds" if args.total else "per round") + ", |1>_L")
    ax[0].set_title("solid = soft, dashed = static", loc="left", color=TXT)
    ax[0].legend(frameon=False, fontsize=8, loc="lower left")
    ax[1].set_yscale("log")
    ticks = [0.7, 1, 1.5, 2, 3, 5]
    ax[1].set_yticks(ticks)
    ax[1].set_yticklabels([f"{t:g}" for t in ticks])
    ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].axhline(1, color=SEC, lw=0.8)
    ax[1].set_ylabel("static / soft")
    ax[1].set_title("soft gain vs distance", loc="left", color=TXT)
    ax[1].legend(frameon=False, fontsize=8, loc="upper left")
    style(ax, sorted(ds_all))
    fig.text(0.01, 0.005, f"leak rule: {args.leak_rule}. Readout = median ancilla assignment error from the "
             "in-job calibration. Degraded sets are simulated (Gaussian noise added to IQ).",
             color=SEC, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=150)
    print(f"圖已存到 {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("chain", "readout"):
        p = sub.add_parser(name)
        p.add_argument("--distances", type=int, nargs="+", default=[3, 5, 7, 9, 11, 13, 15])
        p.add_argument("--leak-rule", choices=("density", "sigma", "off"), default="density")
        p.add_argument("--min-fail", type=int, default=20, help="失敗數少於這個的 d 不畫 gain")
        p.add_argument("--jobs", type=int, default=2, help="平行解碼的 process 數")
        p.add_argument("--total", action="store_true", help="畫 T 輪後的總 logical error (預設畫每輪)")
        p.add_argument("--out", type=Path, default=Path(f"{name}.png"))
        if name == "chain":
            p.add_argument("prefix")
            p.add_argument("--clean-from", type=int, help="另畫一組只用這顆 data qubit 之後的子鏈")
            p.add_argument("--bad", type=int, nargs="+", help="另畫一組不含這些 qubit 的子鏈")
        else:
            p.add_argument("--set", nargs=2, action="append", metavar=("LABEL", "PREFIX"), required=True)
    args = ap.parse_args()
    (plot_chain if args.mode == "chain" else plot_readout)(args)


if __name__ == "__main__":
    main()

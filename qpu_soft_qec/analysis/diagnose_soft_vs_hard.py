"""診斷 decode_rep_hardware.py 的輸出：soft 比 hard 差是統計漲落，還是 p_s 過度自信？

    python -m qpu_soft_qec.analysis.diagnose_soft_vs_hard qpu_soft_qec/data/rep7_sub0_..._kde_fixed.npz
    python -m qpu_soft_qec.analysis.diagnose_soft_vs_hard <file> --redecode --max-shots 2000

1. McNemar 精確檢定：只看 static/dynamic 結果不同的 shots，判斷差異是否顯著。
2. QEC 資料上 per-shot p_s 的平均 vs. static p_s（校準 pair rate）。
   若 QEC 的平均 p_s 遠小於 static p_s，代表 KDE 在 QEC 情境下過度自信：
   distance-2 soft edge 幾乎全被設成 p=1e-12（權重 ~27.6），
   而 static 用 p_s_mean（權重 ~6），soft 就會比 hard 差。
3. --redecode：用存下的 noise 參數重建 Stim circuit，試 p_s 下限
   p = max(p_s(mu), f * p_static)。若加下限後 soft 反超 hard，原因就是過度自信。
"""
import argparse

import numpy as np
from scipy.stats import binomtest


def mcnemar(static_fail, dynamic_fail):
    b = int(np.sum(static_fail & ~dynamic_fail))  # soft 救回
    c = int(np.sum(~static_fail & dynamic_fail))  # soft 弄壞
    p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    return b, c, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--model", default="kde_fixed")
    ap.add_argument("--redecode", action="store_true")
    ap.add_argument("--max-shots", type=int, default=None)
    ap.add_argument("--floors", type=float, nargs="*", default=[0.1, 0.3, 1.0])
    a = ap.parse_args()

    f = np.load(a.file)
    k = a.model
    d, T = int(f["distance"]), int(f["rounds"])
    n = d - 1
    ps, pst = f[f"{k}_p_soft"], f[f"{k}_p_static"]
    sf, df = f[f"{k}_static_fail"].astype(bool), f[f"{k}_dynamic_fail"].astype(bool)
    shots = len(sf)

    print(f"d={d} T={T} shots={shots}")
    print(f"static  errors {sf.sum()} ({sf.mean():.4%})   dynamic errors {df.sum()} ({df.mean():.4%})")
    b, c, p = mcnemar(sf, df)
    print(f"McNemar: soft 救回 {b}, soft 弄壞 {c}, 雙尾 p = {p:.3g}"
          + ("  -> 差異不顯著，可能只是漲落" if p > 0.05 else "  -> 差異顯著"))

    anc = ps[:, : T * n].reshape(shots, T, n)
    anc_static = pst[: T * n].reshape(T, n)[0]
    print("\nancilla   static p_s   QEC mean p_s   QEC/static   frac p_s<1e-6   frac p_s>0.1")
    for j in range(n):
        x = anc[:, :, j]
        print(f"  A{j}     {anc_static[j]:.5f}      {x.mean():.5f}       {x.mean() / anc_static[j]:6.2f}"
              f"        {np.mean(x < 1e-6):.3f}          {np.mean(x > 0.1):.4f}")
    print("mean QEC p_s by round (first 5, last 5):",
          np.round(anc.mean(axis=(0, 2))[:5], 5), np.round(anc.mean(axis=(0, 2))[-5:], 5))
    dat = ps[:, T * n:]
    print("data      static p_s:", np.round(pst[T * n:], 5), " QEC mean p_s:", np.round(dat.mean(0), 5))
    print("\n判讀：QEC/static 遠小於 1（例如 < 0.3）且 frac p_s<1e-6 很高 -> KDE 過度自信；"
          "\n      p_s 隨輪數上升 -> leakage 累積（LEAKAGE_MODE='off' 時 soft 會吃虧）。")

    if not a.redecode:
        return

    from softinfo.decode import SoftMatcher
    from qpu_soft_qec.decoding.stim_rep3 import make_stim_rep3_no_reset

    circ = make_stim_rep3_no_reset(
        rounds=T, distance=d, p2=0.0, p_data_x=0.0,
        p_h_ancilla=f["p_h_ancilla"], p_h_data=f["p_h_data"],
        p2_left=f["p2_left"], p2_right=f["p2_right"],
        idle_pauli_data=[tuple(r) for r in f["idle_pauli_data"]],
    )
    m = SoftMatcher(circ)
    meas = f[f"{k}_measurements"].astype(bool)
    sel = slice(None, a.max_shots)
    meas, ps_s, sf_s = meas[sel], ps[sel], sf[sel]
    print(f"\n重新解碼 {len(meas)} shots（static 錯誤 {sf_s.sum()}）")
    for fl in a.floors:
        e = np.asarray(m.decode_soft(meas, np.maximum(ps_s, fl * pst)), bool).reshape(-1)
        b, c, p = mcnemar(sf_s, e)
        print(f"  floor {fl:>4} x p_static: errors {e.sum()} ({e.mean():.4%}); 救回 {b} 弄壞 {c} p={p:.3g}")


if __name__ == "__main__":
    main()

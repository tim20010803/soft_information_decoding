"""由 QEC 資料本身的 detection events 校準 matching graph 的 edge prior (p_ij method)。

為什麼需要：
- 雙量測校準的 p_h 只數 |0>:11 / |1>:00，漏掉「第一次讀對、量完之後才翻」的 hard flip
  (|1>:10、|0>:01)。no-reset 電路裡這種翻轉每輪都會發生。
- p_h 低估時，soft flip 的 (t, t+2) edge 會顯得太便宜；per-shot reweight 又放大這件事，
  於是 soft decoding 反而輸給 static。

edge 依 (dt, da) 分類：
    (1, 0) hard flip        (2, 0) soft flip      (0, 1) data error
    (1, 1) 兩層 CX 之間的 data error              單一 detector -> boundary
"""

import numpy as np

# p_s 分箱的邊界；用來把 KDE 的 p_s 對到實際的讀錯率
SOFT_BINS = np.array([0, 1e-6, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.2, 0.51])


def xor_remove(total, part):
    """total = base (+) part，解出 base。"""
    return (total - part) / (1 - 2 * part)


def _pij(xi, xj):
    """兩個 detector 序列 [shots, k] 的 p_ij，先對 k 平均 moment 再代公式。"""
    mi, mj = xi.mean(0), xj.mean(0)
    num = np.mean((xi & xj).mean(0) - mi * mj)
    den = np.mean(1 - 2 * mi - 2 * mj + 4 * (xi & xj).mean(0))
    return 0.5 - 0.5 * np.sqrt(max(0.0, 1 - 4 * num / den))


def fit_soft_map(x, ps_anc, lo, hi, min_count=400):
    """在每個 p_s 分箱裡用 (t, t+2) 的 p_ij 量實際讀錯率，回傳每顆 ancilla 的 (p_s 中心, 實際率)。

    KDE 的 p_s 在真機上兩端都不準：很有把握的點 (p_s~1e-9) 實際約 1e-3 會讀錯，
    中間的點反而高估。只對平均值的校正看不到這件事，所以要分箱。
    """
    n = x.shape[2]
    X = x[:, lo:hi]
    Y = x[:, lo + 2:hi + 2]
    P = ps_anc[:, lo:hi]

    def binned(xs, ys, ps):
        idx = np.digitize(ps, SOFT_BINS) - 1
        centers, rates, counts = [], [], []
        for b in range(len(SOFT_BINS) - 1):
            m = idx == b
            if m.sum() < min_count:
                centers.append(np.nan); rates.append(np.nan); counts.append(int(m.sum()))
                continue
            centers.append(ps[m].mean())
            rates.append(_pij(xs[m][:, None], ys[m][:, None]))
            counts.append(int(m.sum()))
        return np.array(centers), np.array(rates), np.array(counts)

    pooled = binned(X.ravel(), Y.ravel(), P.ravel())
    maps = []
    for a in range(n):
        c, r, cnt = binned(X[..., a].ravel(), Y[..., a].ravel(), P[..., a].ravel())
        bad = np.isnan(r)
        c[bad], r[bad] = pooled[0][bad], pooled[1][bad]   # 樣本太少的分箱用全部 ancilla 的值
        ok = ~np.isnan(r)
        c, r = c[ok], np.maximum.accumulate(np.clip(r[ok], 1e-6, 0.5))   # 單調
        maps.append((c, r))
    return maps


def apply_soft_map(p_soft, maps, rounds):
    """把 ancilla 欄位的 p_s 換成實際讀錯率；data 欄位不動。"""
    p = np.array(p_soft, float, copy=True)
    n = len(maps)
    for a, (c, r) in enumerate(maps):
        cols = np.arange(rounds) * n + a
        v = p[..., cols]
        p[..., cols] = np.interp(np.log10(np.clip(v, 1e-12, None)), np.log10(np.clip(c, 1e-12, None)), r)
    return p


def edge_detectors(matcher):
    H = matcher.H
    return [tuple(np.sort(H.indices[H.indptr[k]:H.indptr[k + 1]])) for k in range(H.shape[1])]


def calibrate_matcher(matcher, measurements, p_soft, rounds, min_ratio=0.2):
    """就地更新 matcher.p_base；回傳診斷用的 edge rates。

    measurements / p_soft 請用「不是要拿來解碼」的那一半 shots (cross-fit)。
    """
    det, _ = matcher.m2d.convert(
        measurements=np.asarray(measurements, bool), separate_observables=True
    )
    n = det.shape[1] // (rounds + 1)
    if rounds < 8:
        raise ValueError("rounds 太少，bulk p_ij 估不準；請用 rounds >= 8")
    x = det.reshape(len(det), rounds + 1, n)
    lo, hi = 2, rounds - 3                       # bulk，避開開頭與結尾
    ps = np.asarray(p_soft, float).mean(0)
    ps_anc = ps[: rounds * n].reshape(rounds, n).mean(0)
    ps_data = ps[rounds * n:]

    hard = np.array([_pij(x[:, lo:hi, a], x[:, lo + 1:hi + 1, a]) for a in range(n)])
    soft = np.array([_pij(x[:, lo:hi, a], x[:, lo + 2:hi + 2, a]) for a in range(n)])
    data = np.array([_pij(x[:, lo:hi, a], x[:, lo:hi, a + 1]) for a in range(n - 1)])
    diag = np.array([_pij(x[:, lo:hi, a], x[:, lo + 1:hi + 1, a + 1]) for a in range(n - 1)])
    last = np.array([_pij(x[:, rounds:, a], x[:, rounds:, a + 1]) for a in range(n - 1)])

    # boundary：<x_a> 扣掉所有已知 edge 之後剩下的部分
    def boundary(a, b):
        keep = (1 - 2 * hard[a]) ** 2 * (1 - 2 * soft[a]) ** 2
        keep *= (1 - 2 * data[b]) * (1 - 2 * diag[b])
        mean = x[:, lo:hi, a].mean()
        return float(np.clip(0.5 * (1 - (1 - 2 * mean) / keep), 0, 0.5))

    edge_b = {0: boundary(0, 0), n - 1: boundary(n - 1, n - 2)}

    # 最後一輪 (t = T) 的 boundary 是最外側兩顆 data qubit 的 terminal 讀值
    def last_boundary(a, b, q):
        keep = (1 - 2 * hard[a]) * (1 - 2 * soft[a]) ** 2
        keep *= (1 - 2 * last[b]) * (1 - 2 * diag[b])
        mean = x[:, rounds, a].mean()
        total = float(np.clip(0.5 * (1 - (1 - 2 * mean) / keep), 0, 0.5))
        return float(np.clip(xor_remove(total, ps_data[q]), 0, 0.5))

    edge_last = {0: last_boundary(0, 0, 0), n - 1: last_boundary(n - 1, n - 2, n)}

    # KDE 沒解釋到的 soft flip = 「很有信心但讀錯」，加成所有 (t, t+2) edge 的底
    soft_map = fit_soft_map(x, np.asarray(p_soft, float)[:, : rounds * n].reshape(len(x), rounds, n), lo, hi)
    soft_floor = np.array([r[0] for _, r in soft_map])
    last_base = np.clip(xor_remove(last, ps_data[1:-1]), 0, 0.5)

    old = matcher.p_base.copy()
    new = old.copy()
    for k, dets in enumerate(edge_detectors(matcher)):
        t = [i // n for i in dets]
        a = [i % n for i in dets]
        if len(dets) == 1:
            table = edge_b if t[0] < rounds else edge_last
            if a[0] in table:
                new[k] = max(table[a[0]], min_ratio * old[k])
            continue
        dt, da = t[1] - t[0], a[1] - a[0]
        if (dt, da) == (1, 0):
            p = hard[a[0]]
        elif (dt, da) == (2, 0):
            new[k] = 0.0          # 讀錯率改由 soft_map 逐 shot 給
            continue
        elif (dt, da) == (0, 1):
            p = last_base[a[0]] if t[0] == rounds else data[a[0]]
        elif (dt, da) == (1, 1):
            p = diag[a[0]]
        else:
            continue
        new[k] = max(p, min_ratio * old[k])
    matcher.p_base = new

    dets_all = edge_detectors(matcher)
    prior_hard = np.array([
        np.mean([old[k] for k, e in enumerate(dets_all)
                 if len(e) == 2 and e[1] - e[0] == n and e[0] % n == a])
        for a in range(n)
    ])
    prior_data = np.array([
        np.mean([old[k] for k, e in enumerate(dets_all)
                 if len(e) == 2 and e[1] - e[0] == 1 and e[0] % n == a
                 and e[1] % n == a + 1 and e[0] // n < rounds])
        for a in range(n - 1)
    ])
    return {
        "hard_pij": hard, "hard_prior": prior_hard,
        "soft_pij": soft, "soft_kde_mean": ps_anc, "soft_floor": soft_floor, "soft_map": soft_map,
        "data_pij": data, "data_prior": prior_data, "diag_pij": diag,
    }


def leak_mask(matcher, measurements, rounds, window=8, hits=5, pad=4):
    """由 syndrome 找 leakage 類事件：某 ancilla 在 window 輪內觸發 >= hits 次。

    回傳和 p_soft 同形狀的 bool mask，標出事件期間 (前後再加 pad 輪) 該 ancilla 的量測。
    """
    det, _ = matcher.m2d.convert(measurements=np.asarray(measurements, bool), separate_observables=True)
    n = det.shape[1] // (rounds + 1)
    x = det.reshape(len(det), rounds + 1, n)[:, :rounds].astype(int)
    cs = np.cumsum(np.pad(x, ((0, 0), (1, 0), (0, 0))), 1)
    dense = (cs[:, window:] - cs[:, :-window]) >= hits          # [shots, rounds-window+1, n]
    flag = np.zeros_like(x, bool)
    for s in range(dense.shape[1]):
        lo, hi = max(0, s - pad), min(rounds, s + window + pad)
        flag[:, lo:hi] |= dense[:, s:s + 1]
    mask = np.zeros((len(det), rounds * n + n + 1), bool)
    mask[:, : rounds * n] = flag.reshape(len(det), -1)
    return mask[:, : np.asarray(measurements).shape[1]]


def decode_crossfit(matcher, measurements, p_soft, rounds, mix=0.0, erasure=False, static_erasure=False):
    """2-fold cross-fit：一半 shots 校準、解另一半。回傳 (static_fail, soft_fail, rates)。

    static 與 soft 共用同一組 base prior；唯一差別是 p_s 用平均值或 per-shot 值，
    所以兩者的差就是 soft information 本身的貢獻。
    erasure=True 時 soft 另外使用 leak_mask (只看 syndrome，不看 IQ)；
    static_erasure=True 讓 static 也用同一個 mask，這樣兩者的差仍然只來自 IQ 的 soft information。
    """
    measurements = np.asarray(measurements, bool)
    p_soft = np.asarray(p_soft, float)
    base = matcher.p_base.copy()
    static = np.zeros(len(measurements), bool)
    soft = np.zeros(len(measurements), bool)
    rates = []
    for fold in (0, 1):
        test = np.arange(len(measurements)) % 2 == fold
        matcher.p_base = base.copy()
        rates.append(calibrate_matcher(matcher, measurements[~test], p_soft[~test], rounds))
        smap = rates[-1].pop("soft_map")
        mean_ps = apply_soft_map(p_soft[~test], smap, rounds).mean(0)
        if static_erasure:                        # static 也用 leakage 旗標 (平均 p_s，旗標處 0.5)
            ps_static = np.where(leak_mask(matcher, measurements[test], rounds), 0.5, mean_ps)
            static[test] = np.ravel(matcher.decode_soft(measurements[test], ps_static))
        else:
            static[test] = np.ravel(matcher.decode_static(measurements[test], mean_ps))
        ps_test = apply_soft_map(p_soft[test], smap, rounds)
        if mix:                                   # 和平均值混合，避免單一 shot 的權重太極端
            ps_test = (1 - mix) * ps_test + mix * mean_ps
        if erasure:                               # leakage 類事件期間，該 ancilla 的讀值當成不可信
            ps_test = np.where(leak_mask(matcher, measurements[test], rounds), 0.5, ps_test)
        soft[test] = np.ravel(matcher.decode_soft(measurements[test], ps_test))
    matcher.p_base = base
    return static, soft, {k: np.mean([r[k] for r in rates], axis=0) for k in rates[0]}

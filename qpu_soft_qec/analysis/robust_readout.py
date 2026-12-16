"""KDE readout，修掉 softinfo.Readout 在 KDE support 之外的行為，並校正 IQ 漂移。

softinfo.Readout 用 Epanechnikov kernel (有限範圍)。IQ 點若離兩類校準點都超過一個
bandwidth，f0 = f1 = 0，它會回傳 z = 0、p_s = 0.5，而且 leakage=False 也一樣。
校準與 QEC 分成兩個 job 時 IQ 雲會漂移，這種點就會大量出現：bit 被強制寫成 0，
那條 edge 的 weight 變成 0。

這裡的密度是 (1-eta) * KDE + eta * Gaussian：support 內和論文的 KDE 幾乎相同，support 外由
Gaussian 尾巴決定 z 與 p_s。真正的 leakage 另外用 Mahalanobis 距離判斷。
"""

import numpy as np
from softinfo import Readout


def _xy(iq):
    iq = np.asarray(iq)
    return np.stack([iq.real, iq.imag], -1).astype(float)


class RobustReadout:
    def __init__(self, iq0, iq1, bandwidth=0.6, eta=0.01, leak_sigma=5.0):
        self.kde = Readout(iq0, iq1, bandwidth=bandwidth)
        self.eta, self.leak_sigma, self.shift = eta, leak_sigma, 0j
        self.mean, self.cov = zip(*(self._robust_gaussian(_xy(v)) for v in (iq0, iq1)))
        self.prec = [np.linalg.inv(c) for c in self.cov]
        # 密度換成 softinfo 的 z-scored 座標，才能和 KDE 相加
        jac = np.prod(self.kde.std)
        self.norm = [jac / (2 * np.pi * np.sqrt(np.linalg.det(c))) for c in self.cov]

    @staticmethod
    def _robust_gaussian(pts, n_iter=10, cut=3.0):
        """截尾 Gaussian：避開 T1 decay 的拖尾。"""
        mean, cov = np.median(pts, 0), np.cov(pts, rowvar=False)
        for _ in range(n_iter):
            d = pts - mean
            m2 = np.einsum("ni,ij,nj->n", d, np.linalg.inv(cov), d)
            keep = pts[m2 < cut**2]
            # 截在 3 sigma 的二維 Gaussian，covariance 會縮小約 5%
            mean, cov = keep.mean(0), np.cov(keep, rowvar=False) / 0.95
        return mean, cov

    def _m2(self, pts, s):
        d = pts - self.mean[s]
        return np.einsum("...i,ij,...j->...", d, self.prec[s], d)

    def _em_shift(self, iq, n_iter=40):
        """cluster 中心允許一個共同平移，EM 求該平移 (不需要 label)。"""
        pts, shift, w = _xy(iq).reshape(-1, 2), np.zeros(2), 0.5
        for _ in range(n_iter):
            m2 = np.stack([self._m2(pts - shift, s) for s in (0, 1)])
            like = np.exp(-0.5 * m2) * np.array(self.norm)[:, None]
            like *= np.array([1 - w, w])[:, None]
            r = like / np.clip(like.sum(0), 1e-300, None)
            r *= m2.min(0) < 16                   # leakage / decay 不參與
            tot = max(r.sum(), 1e-12)
            shift = sum((r[s][:, None] * (pts - self.mean[s])).sum(0) for s in (0, 1)) / tot
            w = float(np.clip(r[1].sum() / tot, 1e-3, 1 - 1e-3))
        return shift

    def fit_drift(self, iq):
        """用 QEC IQ 估整體平移並套用；回傳平移量，單位為 cloud sigma。"""
        shift = self._em_shift(iq)
        self.shift = shift[0] + 1j * shift[1]
        sigma = np.sqrt(np.mean([np.trace(c) / 2 for c in self.cov]))
        return shift / sigma

    def outlier_mask(self, iq):
        pts = _xy(np.asarray(iq) - self.shift)
        return np.minimum(self._m2(pts, 0), self._m2(pts, 1)) > self.leak_sigma**2

    def unsupported(self, iq):
        """原本 softinfo.Readout 會回傳 (z=0, p_s=0.5) 的點；只作診斷。"""
        s = self.kde.scale(iq)
        return np.maximum(*(self.kde.lookup(f, s) for f in self.kde.f)) <= 0

    def leaked(self, iq, rule="density"):
        """rule="density"：論文 Sec. II F，兩個 KDE 密度都 < 0.01 (softinfo 預設)。
        rule="sigma"：離兩團都超過 leak_sigma 個 sigma (較嚴格，幾乎不會觸發)。"""
        if rule == "density":
            return self.kde.leaked(np.asarray(iq) - self.shift)
        return self.outlier_mask(iq)

    def __call__(self, iq, leakage=False):
        x = np.asarray(iq) - self.shift
        s, pts = self.kde.scale(x), _xy(x)
        m2 = [self._m2(pts, k) for k in (0, 1)]
        f = [(1 - self.eta) * self.kde.lookup(self.kde.f[k], s)
             + self.eta * self.norm[k] * np.exp(-0.5 * m2[k]) for k in (0, 1)]
        tot = f[0] + f[1]
        far = tot < 1e-30                         # 數值下溢，直接比 Mahalanobis
        z = np.where(far, m2[1] < m2[0], f[1] > f[0]).astype(np.uint8)
        p = np.where(far, 0.5, np.minimum(*f) / np.where(far, 1, tot))
        if leakage:                               # leakage=True 或 "density" / "sigma"
            rule = "density" if leakage is True else leakage
            p = np.where(self.leaked(iq, rule), 0.5, p)
        return z, p

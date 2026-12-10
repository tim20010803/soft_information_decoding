"""可替換的 IQ readout 模型：固定 KDE、CV KDE、兩類二維 Gaussian。"""

import numpy as np
from scipy.stats import multivariate_normal
from softinfo import Readout
from sklearn.neighbors import KernelDensity

class KDEReadoutWithPaperTail:
    """保留 softinfo.Readout 的 bit/p_s，另用 Epanechnikov KDE 標記 outlier。

    outlier 規則：z-scored IQ 上，f0(x) < 0.01 且 f1(x) < 0.01。
    """
    def __init__(self, base_model, iq0, iq1, bandwidth=0.6, threshold=0.01):
        self.base_model = base_model
        self.threshold = float(threshold)

        x0 = self._to_xy(iq0)
        x1 = self._to_xy(iq1)
        pooled = np.vstack([x0, x1])

        self.center = pooled.mean(axis=0)
        self.scale = pooled.std(axis=0)
        self.scale[self.scale < 1e-12] = 1.0

        x0z = (x0 - self.center) / self.scale
        x1z = (x1 - self.center) / self.scale

        self.kde0 = KernelDensity(
            kernel="epanechnikov",
            bandwidth=float(bandwidth),
            algorithm="kd_tree",
        ).fit(x0z)

        self.kde1 = KernelDensity(
            kernel="epanechnikov",
            bandwidth=float(bandwidth),
            algorithm="kd_tree",
        ).fit(x1z)

    @staticmethod
    def _to_xy(iq):
        iq = np.asarray(iq).ravel()
        return np.column_stack((iq.real, iq.imag))

    def log_densities(self, iq):
        xz = (self._to_xy(iq) - self.center) / self.scale
        return self.kde0.score_samples(xz), self.kde1.score_samples(xz)

    def density_ps(self, iq):
        """由 KDE 密度計算等先驗 p_s；兩類都無密度時視為最大模糊。"""
        log_f0, log_f1 = self.log_densities(iq)
        log_norm = np.logaddexp(log_f0, log_f1)

        result = np.full(log_norm.shape, 0.5, dtype=float)
        valid = np.isfinite(log_norm)
        result[valid] = np.exp(
            np.minimum(log_f0[valid], log_f1[valid]) - log_norm[valid]
        )
        return result

    def fit_outlier_threshold(self, iq0=None, iq1=None, tail_fraction=None):
        # 這裡不是 calibration-tail 分位數；採 density < 0.01 的固定門檻。
        return float(np.log(self.threshold))

    def outlier_mask(self, iq):
        log_f0, log_f1 = self.log_densities(iq)
        log_threshold = np.log(self.threshold)
        return (log_f0 < log_threshold) & (log_f1 < log_threshold)

    def __call__(self, iq, leakage=False):
        z, p_soft = self.base_model(iq, leakage=False)
        p_soft = np.asarray(p_soft, dtype=float).copy()

        if leakage:
            p_soft[self.outlier_mask(iq)] = 0.5

        return z, p_soft


class TwoGaussianReadout:
    """每個準備狀態各使用一個二維 Gaussian 密度模型。"""

    def __init__(self, iq0, iq1, covariance_ridge=1e-6):
        x0 = self._to_xy(iq0)
        x1 = self._to_xy(iq1)

        self.mean0, self.cov0 = self._fit_gaussian(x0, covariance_ridge)
        self.mean1, self.cov1 = self._fit_gaussian(x1, covariance_ridge)
        self.outlier_log_density_threshold = None

    @staticmethod
    def _to_xy(iq):
        iq = np.asarray(iq).ravel()
        return np.column_stack((iq.real, iq.imag))

    @staticmethod
    def _fit_gaussian(points, ridge):
        mean = points.mean(axis=0)
        covariance = np.cov(points, rowvar=False)

        # 避免 covariance 矩陣因數值誤差而不可逆
        scale = max(float(np.trace(covariance) / 2), 1e-12)
        covariance = covariance + np.eye(2) * ridge * scale
        return mean, covariance

    def log_densities(self, iq):
        """回傳每筆 IQ 在 |0>、|1> Gaussian 下的 log density。"""
        points = self._to_xy(iq)

        log_f0 = multivariate_normal.logpdf(
            points, mean=self.mean0, cov=self.cov0
        )
        log_f1 = multivariate_normal.logpdf(
            points, mean=self.mean1, cov=self.cov1
        )
        return log_f0, log_f1


    def fit_outlier_threshold(self, iq0, iq1, tail_fraction=0.01):
        """只用已知校準資料，設定低密度分布外門檻。"""
        if not 0 < tail_fraction < 0.5:
            raise ValueError("tail_fraction 必須介於 0 和 0.5 之間")

        log_f0_on_0, log_f1_on_0 = self.log_densities(iq0)
        log_f0_on_1, log_f1_on_1 = self.log_densities(iq1)

        # 點只要被任一類模型合理支持，就不算低密度異常。
        best_log_density = np.concatenate([
            np.maximum(log_f0_on_0, log_f1_on_0),
            np.maximum(log_f0_on_1, log_f1_on_1),
        ])

        self.outlier_log_density_threshold = float(
            np.quantile(best_log_density, tail_fraction)
        )
        return self.outlier_log_density_threshold


    def outlier_mask(self, iq):
        """標記兩種狀態模型都支持度偏低的點。"""
        if self.outlier_log_density_threshold is None:
            raise RuntimeError(
                "尚未設定 outlier 門檻；請先呼叫 fit_outlier_threshold()"
            )

        log_f0, log_f1 = self.log_densities(iq)
        best_log_density = np.maximum(log_f0, log_f1)

        return best_log_density < self.outlier_log_density_threshold


    def __call__(self, iq, leakage=False):
        log_f0, log_f1 = self.log_densities(iq)

        # hard label 照常由兩類密度較大者決定。
        z = (log_f1 > log_f0).astype(np.uint8)

        # Readout 的 p_s：所選分類的估計錯誤機率。
        log_min = np.minimum(log_f0, log_f1)
        p_soft = np.exp(log_min - np.logaddexp(log_f0, log_f1))

        # 疑似異常點不刪除 shot；保留 bit，但令其 soft confidence 中性。
        if leakage:
            p_soft[self.outlier_mask(iq)] = 0.5

        return z, p_soft



def _log_loss_for_labeled_iq(model, iq0, iq1):
    """已知兩群標籤時，計算模型給正確標籤的平均負對數機率。"""
    z0, p0 = model(iq0, leakage=False)
    z1, p1 = model(iq1, leakage=False)


    # p_soft 是被選分類的錯誤機率；正確分類的機率是 1-p_soft
    prob_true0 = np.where(z0 == 0, 1 - p0, p0)
    prob_true1 = np.where(z1 == 1, 1 - p1, p1)

    prob_true = np.concatenate((prob_true0, prob_true1))
    return float(-np.log(np.clip(prob_true, 1e-12, 1.0)).mean())


def select_kde_bandwidth(
    iq0,
    iq1,
    candidates,
    folds=5,
    seed=2026,
):
    """用分層 K-fold CV 的平均 log loss 選 KDE bandwidth。"""
    rng = np.random.default_rng(seed)
    folds0 = np.array_split(rng.permutation(len(iq0)), folds)
    folds1 = np.array_split(rng.permutation(len(iq1)), folds)

    scores = {}

    for bandwidth in candidates:
        fold_losses = []

        for val0_idx, val1_idx in zip(folds0, folds1):
            train0_mask = np.ones(len(iq0), dtype=bool)
            train1_mask = np.ones(len(iq1), dtype=bool)
            train0_mask[val0_idx] = False
            train1_mask[val1_idx] = False

            # 與教學中的 Readout 相同，但關閉 leakage override，
            # 讓 bandwidth 選擇依據密度模型本身。
            model = Readout(
                iq0[train0_mask],
                iq1[train1_mask],
                bandwidth=float(bandwidth),
            )

            fold_losses.append(
                _log_loss_for_labeled_iq(
                    model,
                    iq0[val0_idx],
                    iq1[val1_idx],
                )
            )

        scores[float(bandwidth)] = float(np.mean(fold_losses))

    best_bandwidth = min(scores, key=scores.get)
    return best_bandwidth, scores


def fit_readout_model(
    model_name,
    iq0,
    iq1,
    fixed_bandwidth=0.6,
    bandwidth_candidates=(0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.1),
    cv_folds=5,
):
    """依模型名稱建立並回傳 readout model 與模型資訊。"""
    if model_name == "kde_fixed":
        base_model = Readout(iq0, iq1, bandwidth=fixed_bandwidth)
        model = KDEReadoutWithPaperTail(
            base_model,
            iq0,
            iq1,
            bandwidth=fixed_bandwidth,
            threshold=0.01,
        )
        return model, {
            "bandwidth": float(fixed_bandwidth),
            "tail_rule": "both KDE densities < 0.01",
        }

    if model_name == "kde_cv":
        bandwidth, cv_scores = select_kde_bandwidth(
            iq0,
            iq1,
            candidates=bandwidth_candidates,
            folds=cv_folds,
        )
        model = Readout(iq0, iq1, bandwidth=bandwidth)
        return model, {
            "bandwidth": bandwidth,
            "cv_log_loss_by_bandwidth": cv_scores,
        }

    if model_name == "two_gaussian":
        model = TwoGaussianReadout(iq0, iq1)
        return model, {}

    raise ValueError(
        f"未知模型 {model_name!r}；"
        "請使用 'kde_fixed'、'kde_cv' 或 'two_gaussian'。"
    )

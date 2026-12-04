"""可替換的 IQ readout 模型：固定 KDE、CV KDE、兩類二維 Gaussian。"""

import numpy as np
from scipy.stats import multivariate_normal
from softinfo import Readout


class TwoGaussianReadout:
    """每個準備狀態各使用一個二維 Gaussian 密度模型。"""

    def __init__(self, iq0, iq1, covariance_ridge=1e-6):
        x0 = self._to_xy(iq0)
        x1 = self._to_xy(iq1)

        self.mean0, self.cov0 = self._fit_gaussian(x0, covariance_ridge)
        self.mean1, self.cov1 = self._fit_gaussian(x1, covariance_ridge)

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

    def __call__(self, iq, leakage=False):
        points = self._to_xy(iq)

        log_f0 = multivariate_normal.logpdf(
            points, mean=self.mean0, cov=self.cov0
        )
        log_f1 = multivariate_normal.logpdf(
            points, mean=self.mean1, cov=self.cov1
        )

        # 最大概似分類：哪一類密度較高，就判成哪個狀態
        z = (log_f1 > log_f0).astype(np.uint8)

        # min(f0, f1)/(f0+f1) 的穩定數值算法
        log_min = np.minimum(log_f0, log_f1)
        p_soft = np.exp(log_min - np.logaddexp(log_f0, log_f1))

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
        model = Readout(iq0, iq1, bandwidth=fixed_bandwidth)
        return model, {"bandwidth": float(fixed_bandwidth)}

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

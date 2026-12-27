"""模型层：从朴素基线到梯度提升，统一 fit / predict 接口（输入为 DataFrame）。

说明：为了让流水线在只装了 numpy/pandas 的机器上也能跑，岭回归用 numpy 闭式解实现；
scikit-learn / xgboost 为可选增强，装了就自动启用。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import FEATURES


class RuleModel:
    """单特征规则模型：直接取某一列作为预测值（朴素基线）。"""

    def __init__(self, column: str):
        self.column = column

    def fit(self, X: pd.DataFrame, y: pd.Series):
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.column].to_numpy(dtype=float)


class RidgeNumpy:
    """标准化 + 闭式解岭回归，避免对 scikit-learn 的硬依赖。"""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha

    def fit(self, X: pd.DataFrame, y: pd.Series):
        X = np.asarray(X[FEATURES], dtype=float)
        y = np.asarray(y, dtype=float)
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        Xs = (X - self.mu_) / self.sd_
        A = np.hstack([np.ones((len(Xs), 1)), Xs])
        reg = self.alpha * np.eye(A.shape[1])
        reg[0, 0] = 0.0  # 不惩罚截距
        self.w_ = np.linalg.solve(A.T @ A + reg, A.T @ y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Xs = (np.asarray(X[FEATURES], dtype=float) - self.mu_) / self.sd_
        return np.hstack([np.ones((len(Xs), 1)), Xs]) @ self.w_


def _sklearn_available() -> bool:
    try:
        import sklearn  # noqa: F401
        return True
    except Exception:
        return False


class SklearnModel:
    def __init__(self, kind: str):
        from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor

        if kind == "hgb":
            self.model = HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.06, l2_regularization=1.0,
                early_stopping=True, validation_fraction=0.15, random_state=0,
            )
        elif kind == "gbr":
            # 经典梯度提升树：单线程，避免在受限环境里开进程池
            self.model = GradientBoostingRegressor(
                n_estimators=400, learning_rate=0.05, max_depth=3,
                subsample=0.9, random_state=0,
            )
        elif kind == "rf":
            self.model = RandomForestRegressor(
                n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=1
            )
        else:
            raise ValueError(kind)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.model.fit(X[FEATURES], y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(X[FEATURES])


MODEL_NAMES = {
    "naive": "朴素法（昨日用量）",
    "seasonal_naive": "周季节朴素（上周同日）",
    "ma7": "7 日移动平均",
    "ridge": "岭回归",
    "hgb": "梯度提升树（HistGBDT）",
    "gbr": "梯度提升树（GBDT）",
    "rf": "随机森林",
}


def make_model(name: str):
    if name == "naive":
        return RuleModel("lag1")
    if name == "seasonal_naive":
        return RuleModel("lag7")
    if name == "ma7":
        return RuleModel("roll_mean_7")
    if name == "ridge":
        return RidgeNumpy(alpha=1.0)
    if name in ("hgb", "rf", "gbr"):
        if not _sklearn_available():
            print(f"[提示] 未安装 scikit-learn，{name} 自动退回岭回归")
            return RidgeNumpy(alpha=1.0)
        return SklearnModel(name)
    raise ValueError(f"未知模型: {name}")


def available_models() -> list[str]:
    names = ["naive", "seasonal_naive", "ma7", "ridge"]
    if _sklearn_available():
        names += ["gbr"]
    return names

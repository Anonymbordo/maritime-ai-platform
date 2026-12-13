"""Yıpranma tahmini + bakım durumu + anomali skoru."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, r2_score

from .data import TARGETS, THRESHOLDS

try:
    from lightgbm import LGBMRegressor

    def _regressor():
        return LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63,
                             subsample=0.8, subsample_freq=1, colsample_bytree=0.9, verbose=-1)
except ImportError:  # lightgbm yoksa sklearn
    from sklearn.ensemble import HistGradientBoostingRegressor

    def _regressor():
        return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05)


class DecayModel:
    def __init__(self, features: list[str]):
        self.features = features
        self.models = {t: _regressor() for t in TARGETS}
        self.anomaly = IsolationForest(n_estimators=200, contamination=0.01, random_state=0)

    def fit(self, df: pd.DataFrame) -> "DecayModel":
        X = df[self.features]
        for t in TARGETS:
            self.models[t].fit(X, df[t])
        self.anomaly.fit(X)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[self.features]
        out = pd.DataFrame(index=df.index)
        for t in TARGETS:
            out[f"{t}_pred"] = self.models[t].predict(X)
            out[f"{t}_durum"] = [status(t, v) for v in out[f"{t}_pred"]]
        out["anomali_skoru"] = -self.anomaly.score_samples(X)  # yüksek = olağandışı
        out["anomali"] = self.anomaly.predict(X) == -1
        return out

    def evaluate(self, df: pd.DataFrame) -> dict:
        pred = self.predict(df)
        res = {}
        for t in TARGETS:
            y, p = df[t].values, pred[f"{t}_pred"].values
            res[t] = {"MAE": float(mean_absolute_error(y, p)), "R2": float(r2_score(y, p))}
            # durum sınıflandırma doğruluğu (normal/uyari/kritik)
            true_s = np.array([status(t, v) for v in y])
            res[t]["durum_dogrulugu"] = float((true_s == pred[f"{t}_durum"].values).mean())
        return res

    def save(self, path: str | Path):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "DecayModel":
        return joblib.load(path)


def status(target: str, value: float) -> str:
    th = THRESHOLDS[target]
    if value <= th["kritik"]:
        return "kritik"
    if value <= th["uyari"]:
        return "uyari"
    return "normal"


def hours_to_threshold(history_hours: np.ndarray, history_decay: np.ndarray, threshold: float) -> float | None:
    """Zaman serisinde doğrusal eğilimle eşiğe kalan süre (saat). Eğilim yoksa None."""
    if len(history_hours) < 3:
        return None
    slope, intercept = np.polyfit(history_hours, history_decay, 1)
    if slope >= 0:
        return None
    t_hit = (threshold - intercept) / slope
    return max(0.0, float(t_hit - history_hours[-1]))

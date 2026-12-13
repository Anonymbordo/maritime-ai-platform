"""Panel/demo için bir teknenin zaman içinde yıpranmasını simüle eder.

Veri setindeki satırları yıpranma katsayısı azalan sırayla örnekleyerek
'sefer günlüğü' oluşturur; model her kayıt için tahmin üretir.
"""
import numpy as np
import pandas as pd

from .data import THRESHOLDS
from .model import DecayModel, hours_to_threshold


def voyage_log(df: pd.DataFrame, n_steps: int = 60, hours_per_step: float = 50, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # uyarı bölgesinde biten bir senaryo: kritik eşiğe kalan süre pozitif çıkar
    kc_path = np.linspace(1.0, 0.960, n_steps) + rng.normal(0, 0.0008, n_steps)
    kt_path = np.linspace(1.0, 0.981, n_steps) + rng.normal(0, 0.0004, n_steps)
    rows = []
    for i, (kc, kt) in enumerate(zip(kc_path, kt_path)):
        d = (df["comp_decay"] - kc).abs() + 2 * (df["turbine_decay"] - kt).abs()
        row = df.loc[d.nsmallest(20).sample(1, random_state=int(rng.integers(1e9))).index[0]].copy()
        row["saat"] = i * hours_per_step
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def analyze(model: DecayModel, log: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    pred = model.predict(log)
    out = pd.concat([log, pred], axis=1)
    summary = {}
    for t in ("comp_decay", "turbine_decay"):
        h = hours_to_threshold(out["saat"].values[-10:], out[f"{t}_pred"].values[-10:], THRESHOLDS[t]["kritik"])
        summary[t] = {"son_tahmin": float(out[f"{t}_pred"].iloc[-1]),
                      "durum": out[f"{t}_durum"].iloc[-1],
                      "kritik_esige_kalan_saat": h}
    return out, summary

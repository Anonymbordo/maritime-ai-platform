"""UCI 'Condition Based Maintenance of Naval Propulsion Plants' veri yükleyici.

data.txt: boşlukla ayrılmış 18 sütun (16 sensör + 2 yıpranma katsayısı).
Kompresör katsayısı [0.95, 1.00], türbin katsayısı [0.975, 1.00]; 1.00 = yeni.
"""
from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "lever_position", "ship_speed_kn", "gt_shaft_torque", "gt_rpm", "gg_rpm",
    "stbd_prop_torque", "port_prop_torque", "hp_turbine_exit_temp_T48",
    "comp_inlet_temp_T1", "comp_outlet_temp_T2", "hp_turbine_exit_press_P48",
    "comp_inlet_press_P1", "comp_outlet_press_P2", "exhaust_press_Pexh",
    "turbine_injection_control_TIC", "fuel_flow_mf",
]
TARGETS = ["comp_decay", "turbine_decay"]
COLUMNS = FEATURES + TARGETS

# Uyarı eşikleri (demo amaçlı; gerçek kurulumda üretici değerleri kullanılır)
THRESHOLDS = {
    "comp_decay": {"uyari": 0.965, "kritik": 0.955},
    "turbine_decay": {"uyari": 0.983, "kritik": 0.978},
}


def load(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS, engine="python")
    # Bazı sütunlar sabit (T1, P1) — modelde bilgi taşımaz, ayrıca atılır
    return df


def informative_features(df: pd.DataFrame) -> list[str]:
    return [c for c in FEATURES if df[c].std() > 1e-9]


def synthetic(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Gerçek veri yokken kodu test etmek için kaba sentetik veri (fiziksel model DEĞİL)."""
    rng = np.random.default_rng(seed)
    lever = rng.choice(np.linspace(1.138, 9.3, 9), n)
    speed = lever * 3
    kc = rng.uniform(0.95, 1.0, n)
    kt = rng.uniform(0.975, 1.0, n)
    base = lever / 9.3
    fuel = 0.1 + 1.5 * base * (1 + 2.0 * (1 - kc) + 3.0 * (1 - kt)) + rng.normal(0, 0.005, n)
    t48 = 450 + 700 * base * (1 + 1.5 * (1 - kc) + 2.5 * (1 - kt)) + rng.normal(0, 2, n)
    t2 = 520 + 200 * base * (1 + 2.5 * (1 - kc)) + rng.normal(0, 1, n)
    p2 = 5 + 17 * base * (1 - 1.8 * (1 - kc)) + rng.normal(0, 0.05, n)
    df = pd.DataFrame({
        "lever_position": lever, "ship_speed_kn": speed,
        "gt_shaft_torque": 250 + 72000 * base ** 2, "gt_rpm": 1300 + 2300 * base,
        "gg_rpm": 6600 + 3100 * base, "stbd_prop_torque": 5 + 640 * base ** 2,
        "port_prop_torque": 5 + 640 * base ** 2, "hp_turbine_exit_temp_T48": t48,
        "comp_inlet_temp_T1": 288.0, "comp_outlet_temp_T2": t2,
        "hp_turbine_exit_press_P48": 1.1 + 3.5 * base * (1 + (1 - kt)),
        "comp_inlet_press_P1": 0.998, "comp_outlet_press_P2": p2,
        "exhaust_press_Pexh": 1.02 + 0.03 * base,
        "turbine_injection_control_TIC": 10 + 80 * base * (1 + 2 * (1 - kt)),
        "fuel_flow_mf": fuel, "comp_decay": kc, "turbine_decay": kt,
    })
    return df[COLUMNS]

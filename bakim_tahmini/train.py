"""Eğitim + değerlendirme.

python -m bakim_tahmini.train --data data/naval/data.txt
python -m bakim_tahmini.train --synthetic        # veri yokken kod testi

Değerlendirme iki şekilde yapılır:
1) rastgele %20 test,
2) 'görülmemiş yıpranma' testi: belirli kompresör katsayısı değerleri eğitimden
   tamamen çıkarılır — modelin ezber değil genelleme yaptığını gösterir.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .data import informative_features, load, synthetic
from .model import DecayModel

OUT = Path(__file__).parent / "artifacts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()

    df = synthetic() if a.synthetic or not a.data else load(a.data)
    feats = informative_features(df)
    print(f"{len(df)} satır, {len(feats)} bilgi taşıyan sensör")

    tr, te = train_test_split(df, test_size=0.2, random_state=42)
    m = DecayModel(feats).fit(tr)
    res_random = m.evaluate(te)

    levels = np.sort(df["comp_decay"].round(3).unique())
    held = set(levels[1::5])  # her 5 seviyeden birini tamamen dışarıda bırak
    mask = df["comp_decay"].round(3).isin(held)
    m2 = DecayModel(feats).fit(df[~mask])
    res_unseen = m2.evaluate(df[mask]) if mask.any() else {}

    report = {"rastgele_test": res_random, "gorulmemis_yipranma_test": res_unseen,
              "features": feats, "n": len(df), "synthetic": bool(a.synthetic or not a.data)}
    print(json.dumps(report, indent=1, ensure_ascii=False))

    OUT.mkdir(exist_ok=True)
    DecayModel(feats).fit(df).save(OUT / "decay_model.joblib")
    (OUT / "report.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print("Model ->", OUT / "decay_model.joblib")


if __name__ == "__main__":
    main()

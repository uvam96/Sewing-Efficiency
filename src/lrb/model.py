"""Load trained models and produce predictions, intervals, flags and explanations."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from .features import FEATURES

MODEL_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class Models:
    regressor: object
    classifier: object
    meta: dict
    explainer: object

    def interval_halfwidth(self, teams: pd.Series) -> np.ndarray:
        """Conformal half-width: per team (Mondrian) when chosen and available, else global."""
        if self.meta["interval_method"] == "team":
            per_team = self.meta["q_team"]
            return teams.astype(int).astype(str).map(per_team).fillna(self.meta["q_global"]).to_numpy(float)
        return np.full(len(teams), self.meta["q_global"])


def load_models(model_dir: Path = MODEL_DIR) -> Models:
    reg = joblib.load(model_dir / "regressor.joblib")
    clf = joblib.load(model_dir / "classifier.joblib")
    meta = json.loads((model_dir / "metadata.json").read_text())
    return Models(reg, clf, meta, shap.TreeExplainer(clf))


def risk_level(p: float, threshold: float) -> str:
    if p >= threshold:
        return "At risk"
    if p >= threshold / 2:
        return "Watch"
    return "OK"


def predict(models: Models, rows: pd.DataFrame, threshold: float | None = None) -> pd.DataFrame:
    """Return one row per line with predicted efficiency, interval, risk score and flag."""
    X = rows[FEATURES]
    pred = models.regressor.predict(X)
    q = models.interval_halfwidth(rows["team"])
    p_miss = models.classifier.predict_proba(X)[:, 1]
    thr = models.meta["threshold"] if threshold is None else threshold
    out = pd.DataFrame({
        "team": rows["team"].astype(int).to_numpy(),
        "target": rows["targeted_productivity"].to_numpy(),
        "predicted": pred,
        "low": np.clip(pred - q, 0, None),
        "high": pred + q,
        "p_miss": p_miss,
        "flag": [risk_level(p, thr) for p in p_miss],
    })
    if "actual_productivity" in rows and rows["actual_productivity"].notna().any():
        out["actual"] = rows["actual_productivity"].to_numpy()
        out["missed"] = out["actual"] < out["target"]
    return out.sort_values("p_miss", ascending=False).reset_index(drop=True)


def explain(models: Models, rows: pd.DataFrame) -> np.ndarray:
    """SHAP contributions of each feature to P(miss target), shape (n_rows, n_features)."""
    sv = models.explainer.shap_values(rows[FEATURES])
    if isinstance(sv, list):  # older shap: list per class
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    return sv[:, :, 1] if sv.ndim == 3 else sv

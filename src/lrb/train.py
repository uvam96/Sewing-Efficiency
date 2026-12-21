"""Train the Line Risk Board models with a time-ordered split.

    python -m lrb.train            (run from the src/ folder, or with src on PYTHONPATH)

Split by date: first 60% train, next 15% calibration, last 25% test.
- Regressor (Random Forest) predicts the day's efficiency.
- Split conformal intervals: global and per team (Mondrian), calibrated on the calibration weeks.
- Classifier (class-weighted Random Forest) predicts P(efficiency < target);
  its decision threshold is chosen on the calibration weeks only.
All reported metrics come from the test weeks, which the models never see.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (average_precision_score, f1_score, mean_absolute_error,
                             precision_score, r2_score, recall_score)

from .features import FEATURES, add_history, clean

ROOT = Path(__file__).resolve().parents[2]
SEED = 42
ALPHA = 0.10           # 90% nominal interval coverage
MIN_TEAM_CAL = 8       # fewer calibration days than this -> fall back to the global width


def conformal_q(residuals: np.ndarray, alpha: float = ALPHA) -> float:
    n = len(residuals)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(np.abs(residuals), level, method="higher"))


def best_threshold(y: np.ndarray, p: np.ndarray) -> float:
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def flag_metrics(y, flag, p=None) -> dict:
    m = {"precision": precision_score(y, flag, zero_division=0),
         "recall": recall_score(y, flag, zero_division=0),
         "f1": f1_score(y, flag, zero_division=0)}
    if p is not None:
        m["pr_auc"] = average_precision_score(y, p)
    return {k: round(float(v), 3) for k, v in m.items()}


def main(data_path: Path = ROOT / "data" / "garments_worker_productivity.csv",
         model_dir: Path = ROOT / "models") -> dict:
    df = add_history(clean(pd.read_csv(data_path))).dropna(subset=["lag1_actual"]).reset_index(drop=True)
    df["below_target"] = df["below_target"].astype(int)
    dates = np.sort(df["date"].unique())
    d_cal, d_test = dates[int(len(dates) * 0.60)], dates[int(len(dates) * 0.75)]
    tr, cal, te = df[df.date < d_cal], df[(df.date >= d_cal) & (df.date < d_test)], df[df.date >= d_test]

    # ---- efficiency regressor + conformal intervals
    reg = RandomForestRegressor(n_estimators=400, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
    reg.fit(tr[FEATURES], tr["actual_productivity"])
    res_cal = cal["actual_productivity"].to_numpy() - reg.predict(cal[FEATURES])
    q_global = conformal_q(res_cal)
    q_team = {}
    for team, r in pd.Series(res_cal, index=cal["team"].to_numpy()).groupby(level=0):
        q_team[str(int(team))] = conformal_q(r.to_numpy()) if len(r) >= MIN_TEAM_CAL else q_global

    pred_te = reg.predict(te[FEATURES])
    y_te = te["actual_productivity"].to_numpy()
    q_te_team = te["team"].astype(int).astype(str).map(q_team).fillna(q_global).to_numpy()
    coverage = {
        "global": {"coverage": round(float(np.mean(np.abs(y_te - pred_te) <= q_global)), 3),
                   "mean_halfwidth": round(q_global, 3)},
        "team": {"coverage": round(float(np.mean(np.abs(y_te - pred_te) <= q_te_team)), 3),
                 "mean_halfwidth": round(float(q_te_team.mean()), 3)},
    }
    # Per-team (Mondrian) widths rest on only ~8-9 calibration days per team, so a team that
    # happened to hit target every calibration day gets a near-zero width. The deployed app
    # therefore uses the global width; per-team results are kept in the metadata as an experiment.
    interval_method = "global"

    # ---- early-warning classifier
    clf = RandomForestClassifier(n_estimators=500, min_samples_leaf=3, class_weight="balanced_subsample",
                                 random_state=SEED, n_jobs=-1)
    clf.fit(tr[FEATURES], tr["below_target"])
    thr = best_threshold(cal["below_target"].to_numpy(), clf.predict_proba(cal[FEATURES])[:, 1])
    p_te = clf.predict_proba(te[FEATURES])[:, 1]
    yb = te["below_target"].to_numpy()

    early_warning = {
        "Line Risk Board classifier": flag_metrics(yb, (p_te >= thr).astype(int), p_te),
        "Baseline: flag if missed yesterday": flag_metrics(yb, (te["lag1_gap"] < 0).astype(int).to_numpy()),
        "Baseline: flag every line": flag_metrics(yb, np.ones_like(yb)),
        "Baseline: never flag (predict target)": flag_metrics(yb, np.zeros_like(yb)),
    }
    regression = {
        "Random Forest regressor": {"mae": round(mean_absolute_error(y_te, pred_te), 3), "r2": round(r2_score(y_te, pred_te), 3)},
        "Baseline: predict target": {"mae": round(mean_absolute_error(y_te, te["targeted_productivity"]), 3),
                                     "r2": round(r2_score(y_te, te["targeted_productivity"]), 3)},
    }

    meta = {
        "trained_on": str(date.today()),
        "features": FEATURES,
        "threshold": thr,
        "q_global": round(q_global, 4),
        "q_team": {k: round(v, 4) for k, v in q_team.items()},
        "interval_method": interval_method,
        "alpha": ALPHA,
        "periods": {
            "train": [str(tr.date.min().date()), str(tr.date.max().date()), int(len(tr))],
            "calibration": [str(cal.date.min().date()), str(cal.date.max().date()), int(len(cal))],
            "test": [str(te.date.min().date()), str(te.date.max().date()), int(len(te))],
        },
        "test_base_rate": round(float(yb.mean()), 3),
        "calibration_base_rate": round(float(cal["below_target"].mean()), 3),
        "train_base_rate": round(float(tr["below_target"].mean()), 3),
        "early_warning": early_warning,
        "regression": regression,
        "interval_coverage": coverage,
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }
    model_dir.mkdir(exist_ok=True)
    joblib.dump(reg, model_dir / "regressor.joblib", compress=3)
    joblib.dump(clf, model_dir / "classifier.joblib", compress=3)
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

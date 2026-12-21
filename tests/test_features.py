import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lrb.features import FEATURES, add_history, clean, plan_for_date, validate  # noqa: E402
from lrb.model import load_models, predict  # noqa: E402

SAMPLE = ROOT / "data" / "garments_worker_productivity.csv"


@pytest.fixture(scope="module")
def raw():
    return pd.read_csv(SAMPLE)


def test_sample_file_is_valid(raw):
    assert validate(raw) == []


def test_clean_keeps_sewing_only(raw):
    df = clean(raw)
    assert len(df) == 691
    assert df["wip"].notna().all()


def test_validate_reports_missing_columns(raw):
    problems = validate(raw.drop(columns=["smv"]))
    assert problems and "smv" in problems[0]


def test_validate_reports_out_of_range(raw):
    bad = raw.copy()
    bad.loc[0, "targeted_productivity"] = 5
    assert any("targeted_productivity" in p for p in validate(bad))


def test_history_uses_only_earlier_days(raw):
    """No leakage: changing a day's outcome must not change that day's features."""
    df = clean(raw)
    day = sorted(df.date.unique())[10]
    before = plan_for_date(df, day)[FEATURES]
    tampered = df.copy()
    tampered.loc[tampered.date == day, "actual_productivity"] = 0.01
    after = plan_for_date(tampered, day)[FEATURES]
    pd.testing.assert_frame_equal(before, after)


def test_lag_matches_previous_day(raw):
    h = add_history(clean(raw))
    t = h[h.team == 3].sort_values("date")
    assert t["lag1_actual"].iloc[1] == pytest.approx(t["actual_productivity"].iloc[0])


def test_planned_day_with_blank_outcome(raw):
    df = clean(raw)
    last = df.date.max()
    df.loc[df.date == last, "actual_productivity"] = None
    rows = plan_for_date(df, last)
    assert len(rows) > 0 and rows["lag1_actual"].notna().all()


def test_predictions_are_well_formed(raw):
    m = load_models()
    rows = plan_for_date(clean(raw), "2015-03-01")
    out = predict(m, rows)
    assert out["p_miss"].between(0, 1).all()
    assert (out["low"] <= out["predicted"]).all() and (out["predicted"] <= out["high"]).all()
    assert set(out["flag"]) <= {"At risk", "Watch", "OK"}

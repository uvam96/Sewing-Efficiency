"""Data cleaning, validation and start-of-shift feature construction.

Every feature here is known before the shift starts: the production plan for the day
and each team's own results from earlier days. Nothing recorded during or after the
shift being predicted (idle time, idle workers, incentive, actual output) is used.
"""
from __future__ import annotations

import pandas as pd

# Columns a planner fills in for the day being predicted
PLAN_COLUMNS = ["date", "team", "targeted_productivity", "smv", "wip",
                "no_of_style_change", "no_of_workers"]
# History needs the achieved efficiency for earlier days
REQUIRED_COLUMNS = PLAN_COLUMNS + ["actual_productivity"]

FEATURES = ["team", "dow", "targeted_productivity", "smv", "wip", "no_of_style_change",
            "no_of_workers", "lag1_actual", "lag1_gap", "roll3_actual"]

FEATURE_LABELS = {
    "team": "Team",
    "dow": "Day of week",
    "targeted_productivity": "Daily target",
    "smv": "Style SMV",
    "wip": "Work in progress",
    "no_of_style_change": "Style changes",
    "no_of_workers": "Team size",
    "lag1_actual": "Yesterday's efficiency",
    "lag1_gap": "Yesterday's gap to target",
    "roll3_actual": "3-day average efficiency",
}

NUMERIC_RANGES = {  # loose sanity limits used by validate()
    "targeted_productivity": (0.0, 1.5),
    "smv": (0.0, 200.0),
    "wip": (0.0, 100000.0),
    "no_of_style_change": (0.0, 10.0),
    "no_of_workers": (1.0, 200.0),
    "actual_productivity": (0.0, 2.0),
}


def validate(df: pd.DataFrame) -> list[str]:
    """Return a list of human-readable problems; an empty list means the file is usable."""
    problems = []
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        problems.append("Missing columns: " + ", ".join(missing))
        return problems
    dates = pd.to_datetime(df["date"], errors="coerce", format="mixed")
    if dates.isna().any():
        problems.append(f"{int(dates.isna().sum())} rows have a date that cannot be read")
    for col, (lo, hi) in NUMERIC_RANGES.items():
        vals = pd.to_numeric(df[col], errors="coerce")
        # actual_productivity may be blank for the day being planned
        bad_type = vals.isna() & df[col].notna()
        if bad_type.any():
            problems.append(f"{col}: {int(bad_type.sum())} values are not numbers")
        out = vals.notna() & ((vals < lo) | (vals > hi))
        if out.any():
            problems.append(f"{col}: {int(out.sum())} values outside {lo}–{hi}")
    plan_missing = df[[c for c in PLAN_COLUMNS if c != "date"]].isna().sum()
    for col, n in plan_missing.items():
        if col == "wip" and n:
            continue  # handled in clean(): finishing rows; sewing rows filled with team median
        if n:
            problems.append(f"{col}: {int(n)} missing values")
    if "team" in df and "date" in df:
        dup = df.assign(_d=dates).duplicated(["team", "_d"]).sum()
        if "department" in df.columns:
            dup = df.assign(_d=dates, _dep=df["department"].astype(str).str.strip()).duplicated(["team", "_d", "_dep"]).sum()
        if dup:
            problems.append(f"{int(dup)} duplicate team-day rows")
    return problems


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix known label issues, keep the sewing department, parse dates and sort."""
    out = df.copy()
    if "department" in out.columns:
        dept = out["department"].astype(str).str.strip().str.lower().replace({"sweing": "sewing"})
        out = out[dept == "sewing"].copy()
    out["date"] = pd.to_datetime(out["date"], format="mixed")
    for c in REQUIRED_COLUMNS[1:]:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["wip"] = out["wip"].fillna(out.groupby("team")["wip"].transform("median"))
    return out.sort_values(["date", "team"]).reset_index(drop=True)


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Add lagged team-history features. Each is shifted by one working day per team,
    so a row never sees its own day's outcome."""
    out = df.sort_values(["team", "date"]).copy()
    out["dow"] = out["date"].dt.dayofweek
    out["gap"] = out["actual_productivity"] - out["targeted_productivity"]
    g = out.groupby("team")
    out["lag1_actual"] = g["actual_productivity"].shift(1)
    out["lag1_gap"] = g["gap"].shift(1)
    out["roll3_actual"] = g["actual_productivity"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    out["below_target"] = (out["gap"] < 0).astype("Int64").where(out["actual_productivity"].notna())
    return out.sort_values(["date", "team"]).reset_index(drop=True)


def plan_for_date(df: pd.DataFrame, plan_date) -> pd.DataFrame:
    """Rows for one planning date, with history built only from earlier dates."""
    plan_date = pd.Timestamp(plan_date)
    hist = add_history(df[df["date"] <= plan_date])
    rows = hist[hist["date"] == plan_date]
    return rows.dropna(subset=["lag1_actual"]).reset_index(drop=True)


def plannable_dates(df: pd.DataFrame) -> list[pd.Timestamp]:
    """Dates for which at least one team has a previous day of history."""
    h = add_history(df).dropna(subset=["lag1_actual"])
    return sorted(h["date"].unique())

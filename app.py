"""Line Risk Board: early warning of sewing line efficiency shortfalls.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lrb.features import (FEATURE_LABELS, FEATURES, REQUIRED_COLUMNS, clean,  # noqa: E402
                          plan_for_date, plannable_dates, validate)
from lrb.model import explain, load_models, predict, risk_level  # noqa: E402

SAMPLE = ROOT / "data" / "garments_worker_productivity.csv"
FLAG_COLOURS = {"At risk": "#f8d7da", "Watch": "#fff3cd", "OK": "#d1e7dd"}

st.set_page_config(page_title="Line Risk Board", layout="wide")


@st.cache_resource
def get_models():
    """Load saved models; if they are missing or were saved with another scikit-learn
    version, retrain them from the bundled data (takes under a minute)."""
    import warnings
    import sklearn
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            m = load_models()
        if m.meta["versions"]["scikit-learn"] == sklearn.__version__:
            return m
    except Exception:
        pass
    from lrb.train import main as train
    with st.spinner("Training models for this environment..."):
        train()
    return load_models()


@st.cache_data
def read_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def fmt_value(feature: str, v) -> str:
    if feature == "dow":
        return DOW[int(v)]
    if feature in ("team", "no_of_style_change", "wip"):
        return f"{int(round(float(v))):,}"
    if feature == "no_of_workers":
        return f"{float(v):g}"
    return f"{float(v):.2f}"


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


# ------------------------------------------------------------------ sidebar: data
models = get_models()
meta = models.meta
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

st.sidebar.title("Line Risk Board")
st.sidebar.caption("Early warning of sewing lines likely to miss today's efficiency target, "
                   "using only information known before the shift starts.")

thr = st.sidebar.slider(
    "Flag lines with a risk score of at least", 0.05, 0.95, float(meta["threshold"]), 0.01,
    format="%.2f",
    help=f"Default {meta['threshold']:.2f} was tuned on the calibration weeks. Raise it to flag fewer lines.")
source = st.sidebar.radio("Data", ["Sample factory data (UCI)", "Upload a CSV"], index=0)
raw, problems = None, []
if source == "Upload a CSV":
    up = st.sidebar.file_uploader("Production history and today's plan (CSV)", type="csv")
    if up is not None:
        raw = read_csv(up)
        problems = validate(raw)
else:
    raw = read_csv(SAMPLE)

if raw is None:
    st.info("Upload a CSV in the sidebar, or switch to the sample data. "
            "The **Data** tab explains the format and has a template.")
    data = None
elif problems:
    data = None
    st.error("The file can't be used yet:\n\n- " + "\n- ".join(problems))
else:
    data = clean(raw)

plan_date, rows, board = None, None, None
if data is not None and len(data):
    dates = plannable_dates(data)
    if not dates:
        st.error("No date has an earlier day of history for any team, so nothing can be predicted.")
    else:
        default = len(dates) - 1
        if source.startswith("Sample"):
            test_start = pd.Timestamp(meta["periods"]["test"][0])
            later = [i for i, d in enumerate(dates) if d >= test_start]
            default = later[0] if later else default
        plan_date = st.sidebar.selectbox("Planning date", dates, index=default,
                                         format_func=lambda d: pd.Timestamp(d).strftime("%a %d %b %Y"))
        show_actual = st.sidebar.toggle("Show what actually happened", value=False,
                                        help="For past dates only: reveals the achieved efficiency so you can "
                                             "check the flags. A planner would not have this before the shift.")
        rows = plan_for_date(data, plan_date)
        board = predict(models, rows, threshold=thr)
        if not show_actual:
            board = board.drop(columns=[c for c in ("actual", "missed") if c in board])
        board = board.merge(rows[["team", "lag1_gap"]].assign(team=lambda d: d.team.astype(int)), on="team")
        board["missed_yesterday"] = np.where(board["lag1_gap"] < 0, "Yes", "No")

if source.startswith("Sample") and plan_date is not None and pd.Timestamp(plan_date) < pd.Timestamp(meta["periods"]["test"][0]):
    st.sidebar.warning("This date was used to train or calibrate the model, so its flags look better "
                       "than they would on new data. Dates from "
                       f"{pd.Timestamp(meta['periods']['test'][0]).strftime('%d %b %Y')} are unseen.")

tab_board, tab_why, tab_whatif, tab_data, tab_card = st.tabs(
    ["Risk board", "Why this flag", "What-if", "Data", "Model card"])

# ------------------------------------------------------------------ 1. risk board
with tab_board:
    if board is None:
        st.write("No predictions to show yet.")
    else:
        st.subheader(f"Sewing lines for {pd.Timestamp(plan_date).strftime('%A %d %B %Y')}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Lines planned", len(board))
        c2.metric("At risk", int((board.flag == "At risk").sum()))
        c3.metric("Watch", int((board.flag == "Watch").sum()))
        c4.metric("Missed target yesterday", int((board.missed_yesterday == "Yes").sum()))

        view = pd.DataFrame({
            "Team": board.team,
            "Flag": board.flag,
            "Risk score": board.p_miss,
            "Target": board.target,
            "Predicted efficiency": board.predicted,
            f"Range ({int((1 - meta['alpha']) * 100)}%)": [f"{lo:.2f}–{hi:.2f}" for lo, hi in zip(board.low, board.high)],
            "Missed yesterday": board.missed_yesterday,
        })
        if "actual" in board:
            view["Actual efficiency"] = board.actual
            view["Missed target"] = np.where(board.missed, "Yes", "No")

        styled = view.style.apply(
            lambda col: [f"background-color: {FLAG_COLOURS[v]}" for v in col], subset=["Flag"]
        ).format({"Target": "{:.2f}", "Predicted efficiency": "{:.2f}", "Risk score": "{:.0%}",
                  **({"Actual efficiency": "{:.2f}"} if "actual" in board else {})})
        st.dataframe(styled, hide_index=True, use_container_width=True)
        st.caption(f"**At risk**: risk score ≥ {pct(thr)}; **Watch**: ≥ {pct(thr / 2)}. "
                   "The risk score ranks lines by how likely they are to miss target; because the model was trained "
                   "with balanced class weights, it is not a calibrated probability. The range is a conformal interval with "
                   f"{int((1 - meta['alpha']) * 100)}% nominal coverage. "
                   "\"Missed yesterday\" is a simple signal shown alongside the model; on the test weeks it was "
                   "a strong baseline (see Model card).")

        if "actual" in board:
            flagged = board.flag == "At risk"
            caught = int((flagged & board.missed).sum())
            st.info(f"On this day {int(board.missed.sum())} line(s) missed target. "
                    f"The board flagged {int(flagged.sum())} line(s) as At risk, and {caught} of them did miss.")

# ------------------------------------------------------------------ 2. explanation
with tab_why:
    if board is None:
        st.write("No predictions to show yet.")
    else:
        team = st.selectbox("Team", board.team.tolist(), key="why_team")
        r = rows[rows.team.astype(int) == team]
        sv = explain(models, r)[0]
        b = board[board.team == team].iloc[0]
        st.markdown(f"**Team {team}: {b.flag}.** Risk score **{pct(b.p_miss)}**; "
                    f"predicted efficiency {b.predicted:.2f} against a target of {b.target:.2f}.")
        contrib = pd.DataFrame({
            "Factor": [FEATURE_LABELS[f] for f in FEATURES],
            "Value": [fmt_value(f, r.iloc[0][f]) for f in FEATURES],
            "Effect on risk score (points)": sv * 100,
        })
        contrib["Direction"] = np.where(contrib.iloc[:, 2] >= 0, "Raises risk", "Lowers risk")
        contrib["Label"] = contrib.Factor + " = " + contrib.Value
        chart = alt.Chart(contrib).mark_bar().encode(
            x=alt.X("Effect on risk score (points):Q"),
            y=alt.Y("Label:N", sort=alt.EncodingSortField("Effect on risk score (points)", op="sum", order="descending"), title=None,
                    axis=alt.Axis(labelLimit=320, labelOverlap=False)),
            color=alt.Color("Direction:N", scale=alt.Scale(domain=["Raises risk", "Lowers risk"], range=["#c0504d", "#4f81bd"]),
                            legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["Factor", "Value", alt.Tooltip("Effect on risk score (points):Q", format=".1f")],
        ).properties(height=360)
        st.altair_chart(chart, use_container_width=True)
        top = contrib.reindex(contrib.iloc[:, 2].abs().sort_values(ascending=False).index).head(3)
        st.write("Biggest factors: " + "; ".join(
            f"{t.Factor} ({t.Value}) {t.Direction.lower()} by {abs(t.iloc[2]):.1f} points" for _, t in top.iterrows()) + ".")
        base = float(np.ravel(models.explainer.expected_value)[-1])
        st.caption(f"SHAP values: each bar is how much that factor moves this line's risk score away from the "
                   f"model's average score of {pct(base)}. They describe the model, not cause and effect.")

# ------------------------------------------------------------------ 3. what-if
with tab_whatif:
    if board is None:
        st.write("No predictions to show yet.")
    else:
        team = st.selectbox("Team", board.team.tolist(), key="wi_team")
        r0 = rows[rows.team.astype(int) == team].copy()
        x = r0.iloc[0]
        c1, c2, c3 = st.columns(3)
        tgt = c1.slider("Daily target", 0.05, 1.0, float(x.targeted_productivity), 0.05)
        workers = c2.number_input("Team size", 1.0, 200.0, float(x.no_of_workers), 0.5)
        styles = c3.number_input("Style changes", 0, 5, int(x.no_of_style_change))
        c4, c5 = st.columns(2)
        wip = c4.number_input("Work in progress (items)", 0.0, 100000.0, float(x.wip), 50.0)
        smv = c5.number_input("Style SMV (minutes)", 0.1, 200.0, float(x.smv), 0.5)
        r1 = r0.copy()
        r1[["targeted_productivity", "no_of_workers", "no_of_style_change", "wip", "smv"]] = [tgt, workers, styles, wip, smv]
        before, after = predict(models, r0, threshold=thr).iloc[0], predict(models, r1, threshold=thr).iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Risk score", pct(after.p_miss), f"{(after.p_miss - before.p_miss) * 100:+.0f} pts", delta_color="inverse")
        m2.metric("Predicted efficiency", f"{after.predicted:.2f}", f"{after.predicted - before.predicted:+.2f}")
        m3.metric("Flag", risk_level(after.p_miss, thr), f"was {before.flag}", delta_color="off")
        st.caption("What-if shows how the model's prediction responds to a changed plan. It is not a causal "
                   "estimate: changing a target in the model does not mean the line would perform that way.")

# ------------------------------------------------------------------ 4. data
with tab_data:
    st.subheader("Data format")
    st.write("One row per sewing team per day. Past days need the achieved efficiency; the day being planned can "
             "leave `actual_productivity` blank. Each team needs at least one earlier day for its history features.")
    st.dataframe(pd.DataFrame({
        "Column": REQUIRED_COLUMNS,
        "Meaning": ["Date of the shift", "Team / line number", "Daily efficiency target (0–1)", "Standard minute value of the style",
                    "Items waiting at the line", "Style changeovers that day", "Workers in the team",
                    "Achieved efficiency (blank for the planned day)"],
    }), hide_index=True, use_container_width=True)
    template = pd.DataFrame([
        {"date": "2026-01-05", "department": "sewing", "team": 1, "targeted_productivity": 0.8, "smv": 26.16, "wip": 1100,
         "no_of_style_change": 0, "no_of_workers": 59, "actual_productivity": 0.82},
        {"date": "2026-01-06", "department": "sewing", "team": 1, "targeted_productivity": 0.8, "smv": 26.16, "wip": 1050,
         "no_of_style_change": 0, "no_of_workers": 59, "actual_productivity": None},
    ])
    st.download_button("Download a CSV template", template.to_csv(index=False), "line_risk_template.csv", "text/csv")
    if raw is not None:
        st.subheader("Loaded data")
        if problems:
            st.error("Problems found: " + "; ".join(problems))
        elif data is not None:
            st.success(f"{len(data)} sewing team-days, {data.team.nunique()} teams, "
                       f"{data.date.min():%d %b %Y} to {data.date.max():%d %b %Y}. No problems found.")
            st.dataframe(data[REQUIRED_COLUMNS].tail(20), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 5. model card
with tab_card:
    st.subheader("Model card")
    p = meta["periods"]
    st.markdown(
        f"""
**Purpose.** Help planners and supervisors spot sewing lines likely to miss today's efficiency target before the
shift starts, so they can rebalance operators, adjust WIP or plan support. **Not** for judging individual workers.

**Data.** UCI *Productivity Prediction of Garment Employees* (DOI 10.24432/C51S6D, CC BY 4.0): one Bangladeshi
factory, sewing department, 2015. Time-ordered split by date:

- Training: {p['train'][0]} to {p['train'][1]} ({p['train'][2]} team-days)
- Calibration (threshold and intervals): {p['calibration'][0]} to {p['calibration'][1]} ({p['calibration'][2]})
- Test (never seen in training): {p['test'][0]} to {p['test'][1]} ({p['test'][2]})

**Inputs.** Only what is known before the shift: {", ".join(FEATURE_LABELS[f] for f in FEATURES)}.
Idle time, idle workers, incentive and overtime are excluded because they are recorded during or after the shift.

**Models.** Class-weighted Random Forest giving a risk score for missing target (default threshold
{pct(meta['threshold'])}, chosen on the calibration weeks; the score ranks lines and is not a calibrated probability); Random Forest regressor for efficiency; split conformal intervals ({meta['interval_method']} width).
"""
    )
    st.markdown("**Early-warning results on the test weeks**")
    ew = (pd.DataFrame(meta["early_warning"]).T.reset_index()
          .rename(columns={"index": "Approach", "precision": "Precision", "recall": "Recall", "f1": "F1", "pr_auc": "PR-AUC"}))
    ew["PR-AUC"] = ew["PR-AUC"].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}")
    st.dataframe(ew, hide_index=True, use_container_width=True)
    st.markdown("**Efficiency prediction and intervals on the test weeks**")
    reg = pd.DataFrame(meta["regression"]).T.reset_index().rename(columns={"index": "Approach", "mae": "MAE", "r2": "R²"})
    st.dataframe(reg, hide_index=True, use_container_width=True)
    cov = meta["interval_coverage"]
    st.write(f"Interval coverage: {pct(cov['global']['coverage'])} with a global half-width of ±{cov['global']['mean_halfwidth']:.2f} "
             f"(nominal {int((1 - meta['alpha']) * 100)}%). Per-team widths reached {pct(cov['team']['coverage'])} but rest on "
             "only 8–9 calibration days per team, so they are not used.")
    st.markdown(
        f"""
**Known limitations.**

- The share of lines missing target changed sharply over time: {pct(meta['train_base_rate'])} in training,
  {pct(meta['calibration_base_rate'])} in calibration and {pct(meta['test_base_rate'])} in test. A threshold tuned on
  the calibration weeks therefore flags too many lines later on, and the model does not yet beat the simple
  "missed yesterday" signal on the test weeks. Both are shown on the board.
- About 58% of team-days are recorded almost exactly at target, which suggests output is booked to the plan.
  This limits what any model can learn from the data.
- One factory, about ten weeks of data. Retrain and re-check before using elsewhere.
"""
    )

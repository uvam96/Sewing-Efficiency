# Line Risk Board

Early warning of sewing lines likely to miss their daily efficiency target, using only
information known **before the shift starts**. Software product for the MSc Data Science
individual research project (COMP1885, University of Greenwich):
*Early Warning of Sewing Line Efficiency Shortfalls Using Start-of-Shift Data and Conformal Prediction.*

![Risk board](docs/02_risk_board_actual.png)

## What it does

| Tab | Purpose |
| --- | --- |
| **Risk board** | Every sewing line for the chosen day: flag (At risk / Watch / OK), risk score, predicted efficiency with a 90% conformal range, and whether the line missed target yesterday. For past dates, a toggle reveals what actually happened. |
| **Why this flag** | SHAP explanation of one line's risk score: which factors raise or lower it. |
| **What-if** | Change the target, team size, WIP, SMV or style changes and see how the model's prediction responds (not a causal estimate). |
| **Data** | CSV format, a downloadable template, and validation of uploaded files. |
| **Model card** | Training, calibration and test periods, test-week results against baselines, and known limitations. |

The flag threshold can be adjusted in the sidebar (default tuned on the calibration weeks).

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. If the saved models were made with a different
scikit-learn version, the app retrains them from the bundled data on first start.

Retrain manually and print the test results:

```bash
cd src
python -m lrb.train
```

Run the tests (feature leakage checks, validation, predictions and app smoke tests):

```bash
python -m pytest
```

## Method in brief

- **Data:** UCI *Productivity Prediction of Garment Employees* (DOI [10.24432/C51S6D](https://doi.org/10.24432/C51S6D), CC BY 4.0).
  Sewing department only: 691 team-days, 12 teams, 1 Jan to 11 Mar 2015.
- **Features known before the shift:** team, day of week, daily target, SMV, WIP, style changes, team size,
  plus each team's previous-day efficiency, previous-day gap to target and 3-day average (all lagged by one day).
  Idle time, idle workers, incentive and overtime are excluded because they are recorded during or after the shift.
- **Time-ordered split by date:** 60% training, 15% calibration, 25% test. The test weeks are never used for
  training, threshold tuning or interval calibration.
- **Models:** class-weighted Random Forest for the risk score; Random Forest regressor for efficiency;
  split conformal intervals (90% nominal); TreeSHAP explanations.

## Results on the test weeks (23 Feb to 11 Mar 2015, 174 team-days)

| Approach | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| Line Risk Board classifier (threshold 0.13) | 0.134 | 0.857 | 0.232 | 0.246 |
| Baseline: flag if missed yesterday | 0.296 | 0.381 | 0.333 | – |
| Baseline: flag every line | 0.121 | 1.000 | 0.215 | – |
| Baseline: never flag | 0.000 | 0.000 | 0.000 | – |

Conformal intervals reached 97.7% coverage against a nominal 90%, with a half-width of ±0.26.

**Honest reading:** the classifier catches most misses but flags too many lines, and it does not yet beat
the simple "missed yesterday" signal. The main reason is drift: 14% of team-days missed target in training,
35% in calibration and 12% in test, so a threshold tuned on the calibration weeks over-flags later.
About 58% of team-days are recorded almost exactly at target, which limits what any model can learn.
These findings are part of the research results; see `models/metadata.json` for the full numbers.

## Project structure

```
app.py                  Streamlit app
src/lrb/features.py     cleaning, validation, start-of-shift features
src/lrb/model.py        loading, predictions, intervals, flags, SHAP
src/lrb/train.py        time-ordered training and evaluation
models/                 trained models and metadata.json (metrics, threshold, periods)
data/                   UCI dataset (CC BY 4.0)
tests/                  pytest suite
docs/                   screenshots
```

## Intended use and limitations

For planning support only: rebalancing lines, adjusting WIP or planning support for at-risk lines.
It must not be used to judge or penalise individual workers. Trained on one factory over about ten
weeks in 2015; retrain and re-check before use elsewhere.

## Data licence and citation

Imran, A.A., Amin, M.N., Rifat, M.R.I. and Mehreen, S. (2019) 'Deep neural network approach for predicting
the productivity of garment employees', *CoDIT 2019*, pp. 1402–1407.
Dataset: UCI Machine Learning Repository (2020), DOI 10.24432/C51S6D, licensed CC BY 4.0.

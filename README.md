# DE Power Forecast

Intraday forecasts for German solar, onshore wind and offshore wind generation, scored against
the forecasts of the transmission system operators (TSOs). Data, backtests and reports run
fully automatically in GitHub Actions.

## Backtest rule

Every value carries the time from which it was available. A forecast made at T may only use
values with `seen_at` or `available_at` ≤ T. `dpf/vintage.py` implements this (`as_of`,
`asof_join`). For intraday this holds without gaps from 1 Oct 2026, since the recorder writes
down every version; before that only archived final values exist.

## What runs where

```mermaid
flowchart LR
  E[ENTSO-E<br/>A75 actuals, A69 TSO forecasts] --> R
  O[Open-Meteo<br/>ECMWF IFS, ICON-D2, ICON-EU] --> R
  O --> W
  E --> D
  C[Energy-Charts<br/>installed capacity] --> D
  R[Record<br/>every 15 min] --> H[(Hugging Face dataset<br/>public, Parquet)]
  D[Daily<br/>03:41 UTC] --> H
  W[Weather backfill<br/>hourly until complete] --> H
```

| Workflow | Schedule | Job |
|---|---|---|
| `record.yml` | every 15 min | ENTSO-E actuals (last 6 h) and TSO forecasts (day-ahead, intraday, current) for DE and the four control areas; only new or changed values go into the vintage log, with a timestamp. Every new weather model run is saved once. If Open-Meteo does not announce a run that is due, the recorder asks for it directly; if a model goes too long without a new run, the job fails (GitHub sends an email). |
| `daily.yml` | daily | ENTSO-E monthly files: last 35 days refreshed (metered values replace provisional ones), history from 2024-01. Installed capacity as a dated snapshot. Health check. Every 30 days the dataset's version history is squashed. |
| `weather-backfill.yml` | hourly | Weather history: first the previous-runs vintages from 2024-01, then every archived model run. Own daily limit (8,000 of 10,000 Open-Meteo calls); after a stop it picks up where it left off. |
| `model.yml` | weekly | Backtest and point-in-time check of the intraday model. |
| `keepalive.yml` | weekly | GitHub disables workflows after 60 days without a commit. The jobs only write to Hugging Face, so this job re-enables them via the API and makes an empty commit after 45 days without one. |

Secrets: `ENTSOE_API_KEY`, `HF_TOKEN` (repository → Settings → Secrets and variables → Actions).

## Intraday model

Output every quarter hour, 15 min to 8 h ahead. The model predicts the error of the latest
published TSO forecast (A40 from 08:00, otherwise A01) and corrects it. Inputs: last known
actuals (the quarter hour that ended ≥ 1 h before the output), the TSO forecast's errors in the
hours before, sun position, calendar. No weather yet.

`python -m dpf backtest-pit` gives the model only what was published at output time: actuals,
A01/A40 and installed capacity as they stood then in the vintage log. Training uses only data
from before the first test output. The benchmark is the continuously updated TSO forecast (A18)
as it stood at output time.

1 Oct – 2 Dec 2026, mean absolute error in % of installed capacity, model / A18, only quarter
hours for which an A18 had been published at output time:

| Lead | Solar | Wind onshore | Wind offshore |
|---|---|---|---|
| 15 min | **0.26** / 0.32 | 0.83 / 0.92 | **3.31** / 4.73 |
| 30 min | **0.27** / 0.32 | 0.88 / 0.95 | **3.48** / 4.81 |
| 1 h | 0.27 / 0.31 | 0.99 / 0.99 | **3.84** / 4.97 |
| 2 h | 0.26 / 0.28 | 1.17 / 1.06 | **4.41** / 5.35 |
| 4 h | 0.14 / 0.15 | 1.29 / **1.12** | **5.06** / 5.89 |

Bold: difference significant (test on daily values, |t| > 2).

- Wind offshore: in the winter half-year the TSO forecasts are on average about 300 MW too low.
  Subtract the A18's mean error over the last four weeks and the model is still 20 % better at
  15 min instead of 30 %. Against "TSO forecast plus last known error" it is not better up to 4 h.
- Wind onshore: level up to 1 h, from 2 h the A18 is better.
- The recorder polls every 15 min, so a new A18 lands in the log up to 15 min after it was
  published. Giving the A18 15 min of slack, what remains at 15 min lead is: solar −15 %,
  wind offshore −29 %, wind onshore −7 % (not significant).
- If the last actual is missing at output time (1–10 % of outputs), the model is worse than the
  A18. There is no fallback for that yet.
- Solar "actuals" in Germany are a TSO extrapolation, not a measurement.
- From 30 Nov to 2 Dec 2026 Open-Meteo announced no new ICON-EU or ICON-D2 run for 45 h. The
  recorder did not treat that as an error; the runs only came in through the backfill, each a
  good 12 h after the run. Since then the recorder asks for overdue runs directly and raises an
  alarm. Backfilled runs from 30 Sep 2026 on count as available only from the time they arrived
  here; before, "run + delay" applied, which was too early in an outage like this one.
- Two autumn months. For solar and for the whole year that is still thin.

`python -m dpf backtest-id` runs the same model over the last twelve months, but on archived
final values (today's metered values, last version of the A40). That makes the model look 3–12 %
better at 15 min than point-in-time. Good for comparing model versions, not as a result.
Reports: `reports/model_id_pit.json`, `reports/model_id.json`.

## Data

Public on Hugging Face: [akderekaan/de-power-forecast-data](https://huggingface.co/datasets/akderekaan/de-power-forecast-data).
Layout, columns and licences are in the dataset card (`dpf/dataset_card.md`).
Job status: `status.json` and `state/*.json` in the dataset.

**Versions.** Every job run is a commit in the dataset; with the commit hash (`revision=`) a
state can be loaded again later. Every 30 days the daily job squashes the history and first sets
the tag `snapshot-YYYY-MM-DD`, so every hash since the previous squash stays loadable. No tag, no
squash. List of tags: `state/daily.json`, field `snapshots`.

| Source | Content | Available from |
|---|---|---|
| ENTSO-E A75 | Actual generation solar, wind onshore, wind offshore, 15 min | about 30 min after the quarter hour, later corrected by metered values |
| ENTSO-E A69 | TSO forecasts day-ahead (A01), intraday (A40), current (A18) | A01 18:00 D-1, A40 08:00 D (revised around 09:45), A18 continuously |
| Open-Meteo | 16 points (13 onshore regions, 3 offshore sites), 10 variables per model | run + 1.5 h (ICON-D2) to + 7.5 h (ECMWF) |
| Energy-Charts | Installed capacity per month | monthly, revised retroactively |

## Local

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
python -m pytest -q
```

A job against a local folder instead of Hugging Face:

```powershell
$env:DPF_STORE = "local:./local-store"; $env:ENTSOE_API_KEY = "..."
python -m dpf record
```

## Licence

Code: MIT. Data: CC BY 4.0 with attribution (ENTSO-E Transparency Platform, Open-Meteo, Energy-Charts).

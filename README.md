# German Electricity Demand — A Comparative Forecasting Study

Forecasting **German national electricity load** (Open Power System Data) with a ladder of
models — classical benchmarks, SARIMA, SARIMAX, a **Gradient Boosting** regressor, and an
hourly LSTM — all compared on the same **two-year (104-week) weekly hold-out**.

---

## Repository contents

| File | Description |
|------|-------------|
| [`Final Code.ipynb`](Final%20Code.ipynb) | **Main analysis notebook** — the full pipeline end to end: EDA → stationarity → benchmarks → SARIMA/SARIMAX → Gradient Boosting → LSTM → consolidated comparison. It also contains the written discussion, the Part 7 analysis answers (Section 9), and the final model comparison (Section 10). All 15 figures are embedded in the notebook outputs. |
| `requirements.txt` | Pinned Python dependencies. |

---

## 1. Data

- **Source:** [Open Power System Data — time series](https://data.open-power-system-data.org/time_series/) (60-minute file, `2020-10-06` release).
- **Series:** `DE_load_actual_entsoe_transparency` (German actual load, MW).
- **Window:** 1 Jan 2015 → 30 Sep 2020, aggregated to **daily** and **weekly** means (50,400 hourly → 301 weekly points, no gaps).
- **Exogenous data:** Berlin 2 m temperature from the [Open-Meteo archive API](https://archive-api.open-meteo.com/v1/archive) and German public holidays (`holidays` package).

> **Reproducibility:** the notebook reads the OPSD CSV from a local/Kaggle path (see `CSV_CANDIDATES`).
> Internet is needed on first run (Open-Meteo call), and the LSTM benefits from a GPU.

---

## 2. Pipeline (assignment Parts 1–8)

| Part | Content |
|------|---------|
| 1 | Data prep + EDA: daily/weekly aggregation, seasonal decomposition (period 52), ADF/KPSS, ACF/PACF |
| 2 | Benchmarks: Mean, Naive, **Seasonal Naive**, Drift |
| 3 | **SARIMA**: full grid `p∈[0,6]`, `d∈[0,2]`, `q∈[0,6]`; within-`d` AIC + parsimony; seasonal `(P,Q)` search with `D=1` at `s=52`; residual diagnostics |
| 4 | **SARIMAX**: temperature, temperature², 1-week temperature lag, holiday flag (conditional forecast) |
| 5 | **Gradient Boosting**: recursive multi-step forecast (comparable to SARIMA) **and** a 1-step reference |
| 6 | **LSTM** (hourly, 168-hour lookback): 5-config architecture search, rolling vs open-loop evaluation |
| 7 | Analytical answers to the six assignment questions (notebook Section 9) |
| 8 | Consolidated RMSE / MAE / MAPE table + comparison figures (notebook Section 10) |

### Methodological notes
- **AIC is compared only within a fixed differencing order** — comparing across `d` is invalid because the likelihood is computed on the differenced series. `d=1` is justified from the stationarity tests; `d=2` over-differences.
- **Fair comparison:** one-step forecasts (which consume the actual previous week) are labelled separately and never compared with multi-step forecasts.
- Every model reports **RMSE, MAE and MAPE** with an explicit forecast-type tag.

---

## 3. Results (weekly hold-out, 104 weeks)

**Multi-step forecasts** (single forecast origin — the fair comparison):

| Model | RMSE (MW) | MAE (MW) | MAPE (%) | Type |
|-------|----------:|---------:|---------:|------|
| Gradient Boosting (recursive) | 2983.6 | 2289.0 | 4.38 | multi-step (conditional) |
| **Seasonal Naive** | **3006.8** | 2318.5 | 4.41 | multi-step (baseline) |
| SARIMAX (Temp + Holiday) | 3418.0 | 2682.5 | 5.12 | multi-step (conditional) |
| SARIMA (1,1,6)(0,1,1)₅₂ | 3835.7 | 3113.6 | 5.91 | multi-step |
| Mean | 4397.3 | 3788.8 | 6.97 | multi-step |
| Naive | 4459.1 | 3783.2 | 6.79 | multi-step |
| Drift | 5118.0 | 4339.9 | 8.05 | multi-step |
| LSTM (open-loop) | 7661.6 | 6433.4 | 12.33 | multi-step |

**One-step / rolling** (reference only — these see the actual previous value, so **not** comparable to the above):

| Model | RMSE (MW) | MAE (MW) | MAPE (%) | Type |
|-------|----------:|---------:|---------:|------|
| LSTM (rolling) | 225.8 | 177.9 | 0.32 | one-step (actual lag-1) |
| Gradient Boosting (one-step) | 2320.5 | 1651.7 | 3.16 | one-step (actual lag-1) |

Selected SARIMA model: **SARIMA(1,1,6)×(0,1,1)₅₂** (AIC = 1489.648712 / BIC = 1511.632573).

### Key findings
- On multi-step accuracy, **only recursive Gradient Boosting edges the Seasonal Naive**, and only by **23.2 MW (≈1%)** — a tie, not a meaningful improvement. German weekly demand is dominated by a stable annual cycle, so "repeat last year" is a very strong two-year baseline.
- The **2020 COVID-19 demand dip** falls inside the test window — an exogenous shock none of the models anticipate.
- **One-step** rolling LSTM / GB have low RMSE only because they consume the actual previous value; they are not comparable to multi-step forecasts.
- **Recommended for operational use: SARIMAX** — not for top accuracy, but for native confidence intervals, interpretable temperature/holiday coefficients, exogenous-driver support, and low maintenance.
- SARIMA/SARIMAX residuals are **not perfect white noise** (significant Ljung-Box; non-normal per Shapiro-Wilk), so the Gaussian confidence intervals are approximate.

---

## 4. How to run

**Environment:** Python 3.12 (see `requirements.txt`).

```bash
# 1. create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. launch Jupyter and run the notebook top to bottom
jupyter notebook   # open "Final Code.ipynb"

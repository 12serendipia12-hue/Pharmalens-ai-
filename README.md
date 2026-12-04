# 💊 PharmaLens AI

**Medicine demand forecasting, stockout-risk estimation, explainable predictions and supply-disruption simulation, in one Streamlit dashboard.**

> ⚠️ **Educational portfolio project.** The default dataset is **synthetic** (computer-generated with realistic
> seasonal patterns) and does not represent any real pharmacy or company. Not for clinical or purchasing decisions.

---

## The problem
Pharmacies and distributors must decide **how much of each medicine to stock**. Too little leads to stockouts, and patients
miss treatment. Too much ties up cash and risks expiry. Demand moves with seasons (monsoon fevers, winter coughs,
spring allergies), outbreaks, promotions and long-term growth in chronic diseases such as diabetes and hypertension.
Supply can also be disrupted.

## What PharmaLens AI does
| Module | Question it answers | Method |
|---|---|---|
| **Demand forecast** | How many units will we sell in each of the next 12 weeks? | Ridge / Random forest / Gradient boosting on lag, seasonal and external features; best chosen by rolling cross-validation |
| **Stockout risk** | What is the chance we run out before a new order can arrive? | Monte Carlo simulation (2,000 futures) using the model's real past errors |
| **Explainability** | Why is the forecast high or low? | Grouped permutation importance (global) + "reset-to-typical" sensitivity (local) |
| **Disruption simulator** | What if the supplier is late, ships only part of an order, or demand surges? | Week-by-week inventory simulation with a reorder-point policy |

## Results (synthetic data, unseen 26-week test period)
| Method | 1-week-ahead WAPE | 4-week-ahead WAPE |
|---|---|---|
| **Ridge regression (selected)** | **10.9%** | **9.4%** |
| Random forest | 12.7% | n/a |
| Gradient boosting | 12.5% | n/a |
| Baseline: 4-week moving average | 15.5% | n/a |
| Baseline: last week | 15.8% | 18.5% |
| Baseline: same week last year | 16.4% | 11.1% |

- 80% prediction interval covered **78.7%** of test weeks (target 80%).
- The simplest model won. Tree models scored about the same in cross-validation but did worse on the test period.
- Full report: [`evaluation_report.md`](evaluation_report.md) · details and limitations: [`MODEL_CARD.md`](MODEL_CARD.md)

*WAPE = total absolute error ÷ total actual sales. Lower is better. Results show the method works on simulated data;
they are not a claim of real-world accuracy.*

## Quick start (Windows / macOS / Linux)
Requires **Python 3.10-3.13**.
```bash
git clone https://github.com/<your-username>/pharmalens-ai.git
cd pharmalens-ai
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
The browser opens at http://localhost:8501. The first load trains the models (about 20 seconds).

Other commands:
```bash
python -m pytest -q        # run 17 automated tests
python pipeline.py     # print evaluation and regenerate reports/
```

## Project structure
All files sit in one folder (phone-friendly layout):
```
app.py              # Streamlit dashboard (7 tabs)
config.py           # all settings in one place
data_generator.py   # synthetic sales + inventory data
public_data.py      # optional loader for Kaggle pharma sales data
features.py         # leakage-safe feature engineering
model.py            # models, baselines, rolling CV, recursive forecast
inventory.py        # stockout risk + disruption simulation
explain.py          # permutation importance + local explanations
charts.py           # Plotly charts
pipeline.py         # runs everything end to end
test_pharmalens.py  # pytest suite
MODEL_CARD.md · INTERVIEW_GUIDE.md · evaluation_report.md · DATA_README.md
```

## How it works
1. **Data:** weekly sales for 10 medicines over about 4 years, plus flu index, temperature, price, promotions and stockout flags.
2. **Features:** sales in recent weeks, the same season last year, year-on-year growth, time of year, last week's flu and temperature, promotion and price. Every feature uses only information available **before** the week being forecast.
3. **Training:** the target is log(1 + sales), so one model handles both high- and low-volume medicines. Weeks with a stockout are removed from training because sales understate true demand.
4. **Model selection:** 4-fold rolling time-series cross-validation. If two models score within 2%, the simpler one wins.
5. **Forecast:** recursive. Each week's prediction becomes the input for the following week. An 80% interval comes from out-of-fold errors.
6. **Risk:** simulated demand paths are compared with stock on hand plus stock on order, giving a stockout probability, a reorder point (95% service level) and a suggested order.
7. **Simulation:** baseline and disruption scenarios use the **same random demand paths**, so differences come from the disruption alone.

## Dashboard tabs
Overview · Demand forecast · Stockout risk (editable stock table) · Explain · Disruption simulator · Model evaluation · About & data

## Limitations
Synthetic data · unrecorded stockouts can bias demand downward · future flu and temperature are assumed equal to last year ·
the uncertainty band does not widen with horizon · single supplier, lost-sales policy, no expiry or budget limits ·
explanations describe model behaviour, not causation. See [`MODEL_CARD.md`](MODEL_CARD.md).

## Possible extensions
Validate on real pharmacy or distributor data · add expiry/FEFO and shelf-life constraints · horizon-dependent intervals ·
multiple suppliers · hierarchical forecasts (store → region).

## Tech stack
Python · Pandas · NumPy · Scikit-learn · Plotly · Streamlit · Pytest. All free and open source.

## Acknowledgements
Built with AI-assisted coding. I designed the problem, reviewed the code, ran and verified the results, and can explain every component.
Optional public data: Kaggle "Pharma sales data" (M. Zdravković).

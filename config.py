"""Central settings for PharmaLens AI.

Keeping every "magic number" here makes the project easy to explain and change.
"""

RANDOM_SEED = 42

# ---- Synthetic data period (weekly, weeks start on Monday) ----
START_DATE = "2023-01-02"
END_DATE = "2026-11-30"

# ---- Evaluation split (time-based, never random for time series) ----
TEST_WEEKS = 26        # last ~6 months: final, untouched test set
VALIDATION_WEEKS = 13  # size of each validation fold (~3 months)
CV_FOLDS = 4           # 4 rolling folds = the full year before the test set

# ---- Forecast + risk settings ----
FORECAST_HORIZON_WEEKS = 12
REVIEW_PERIOD_WEEKS = 1      # stock is reviewed once a week
SERVICE_LEVEL = 0.95         # target: no stockout in 95% of lead-time windows
ORDER_CYCLE_WEEKS = 2        # an order covers about 2 extra weeks of demand
N_SIMULATIONS = 2000

RISK_HIGH = 0.50   # >= 50% chance of stockout  -> High
RISK_MEDIUM = 0.20 # 20-50%                      -> Medium

# ---- Synthetic medicine catalogue (all numbers are invented) ----
# base: typical weekly units at one regional distributor
# season: which part of the year drives demand
# flu: sensitivity to flu-like-illness activity; heat: sensitivity to temperature
# trend: yearly growth rate; lead: supplier lead time in weeks
MEDICINES = [
    dict(medicine="Paracetamol 500mg", category="Analgesic/Antipyretic", base=900, price=20,
         season="fever", flu=0.55, heat=0.00, trend=0.03, lead=1),
    dict(medicine="Azithromycin 500mg", category="Antibiotic", base=220, price=120,
         season="fever", flu=0.45, heat=0.00, trend=0.02, lead=2),
    dict(medicine="Amoxicillin 500mg", category="Antibiotic", base=300, price=85,
         season="fever", flu=0.35, heat=0.00, trend=0.01, lead=2),
    dict(medicine="Cetirizine 10mg", category="Antihistamine", base=350, price=25,
         season="allergy", flu=0.10, heat=0.00, trend=0.04, lead=1),
    dict(medicine="ORS Sachet", category="Electrolyte", base=400, price=22,
         season="summer", flu=0.05, heat=0.35, trend=0.02, lead=1),
    dict(medicine="Cough Syrup (Dextromethorphan)", category="Cough & Cold", base=260, price=95,
         season="winter", flu=0.40, heat=0.00, trend=0.00, lead=2),
    dict(medicine="Metformin 500mg", category="Antidiabetic", base=600, price=35,
         season="none", flu=0.00, heat=0.00, trend=0.08, lead=2),
    dict(medicine="Amlodipine 5mg", category="Antihypertensive", base=500, price=30,
         season="none", flu=0.00, heat=0.00, trend=0.06, lead=2),
    dict(medicine="Pantoprazole 40mg", category="Antacid/PPI", base=450, price=60,
         season="none", flu=0.00, heat=0.00, trend=0.03, lead=1),
    dict(medicine="Insulin Glargine", category="Antidiabetic (cold chain)", base=60, price=650,
         season="none", flu=0.00, heat=0.00, trend=0.10, lead=3),
]

# Chart colours (validated colour-blind-safe categorical order + status colours)
COLORS = {
    "actual": "#257de0",
    "forecast": "#f47230",
    "scenario": "#00b894",
    "band": "rgba(244,114,48,0.18)",
    "band_scenario": "rgba(0,184,148,0.18)",
    "high": "#dc3c3d",
    "medium": "#fbb315",
    "low": "#0aac23",
    "muted": "#666666",
}

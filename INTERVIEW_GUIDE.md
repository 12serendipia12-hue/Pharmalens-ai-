# PharmaLens AI: interview guide

Read this guide end to end once, then rehearse the pitches out loud. All numbers below match `evaluation_report.md`.
If you change the data or the code, re-run `python pipeline.py` and update the numbers.

---

## 1. Pitches

### 30-second version
> "PharmaLens AI is a dashboard I built to help a pharmacy or distributor avoid running out of medicines.
> It forecasts weekly demand for each medicine, turns that forecast into a stockout probability, explains
> what is driving each forecast, and lets you simulate supply problems such as a late supplier or a demand surge.
> On a clearly labelled synthetic dataset, the model cut forecast error to about 11%, compared with 15.5-16% for simple
> rules of thumb. I combined my pharmacy background with Python, scikit-learn and Streamlit."

### 2-minute version (Situation → Task → Action → Result → Learning)
- **Situation:** Medicine stockouts hurt patients, especially those on chronic therapy such as metformin or insulin.
  Overstock wastes money and leads to expiry. Demand is seasonal: fevers in the monsoon, coughs in winter, allergies in spring.
- **Task:** Build a tool that answers four questions: how much will we sell, what is the chance we run out, why, and what if supply breaks?
- **Action:**
  - Real pharmacy data is confidential, so I generated a **synthetic** dataset with realistic patterns and labelled it clearly. I also wrote an optional loader for a public Kaggle pharmacy dataset.
  - I engineered features such as last weeks' sales, the same season last year, flu activity and promotions, making sure each one uses **only past information** (no data leakage).
  - I compared three models against three simple baselines, using **time-based** cross-validation and a final untouched test set.
  - I turned the forecasts into **stockout probabilities with Monte Carlo simulation**, and built a **disruption simulator**.
  - I added explainability and wrote 17 automated tests.
- **Result:** The selected model (Ridge regression) had **10.9% error vs 15.5-16.4% for the baselines** on the test period,
  and 9.4% vs 11.1% for 4-week totals. The 80% uncertainty band covered 78.7% of actual values.
- **Learning:** The simplest model won, because complex models looked equally good in validation but generalised worse. I also learned
  that in the simulator, **delivery delays hurt availability much more than partial deliveries** when you can re-order every week.

---

## 2. Five-minute live demo script
1. **Overview tab:** "Three medicines are high risk. For example, Paracetamol has less than 1 week of cover with a 1-week lead time."
2. **Demand forecast tab:** pick *Cough Syrup*. "You can see the winter peaks. The dotted line is what the model predicted on weeks it had never seen. The orange band is the 80% range."
3. **Stockout risk tab:** change Pantoprazole's stock in the table. "Risk updates instantly. The reorder point is the stock level that covers lead-time demand in 95% of simulated futures."
4. **Explain tab:** "Globally, recent sales and last year's season matter most. For next week's forecast, here is what pushes it up or down compared with a typical week."
5. **Disruption simulator:** pick *Metformin* → "Supplier delay (+2 weeks)". "Chance of a stockout jumps from 0% to about 99%. The tool suggests how much buffer stock would bring the risk back down."
6. **Model evaluation:** "Every model is compared with simple baselines on an untouched test period. And here are the limitations."

---

## 3. Concepts in plain language

| Concept | Simple explanation | Why it matters here |
|---|---|---|
| **Time-series forecasting** | Predicting future values from past values ordered in time. | Weekly medicine sales are a time series. |
| **Feature** | An input the model uses to predict. | Example: last week's sales, flu activity. |
| **Lag feature** | A value from N weeks ago. `lag_52` means "same week last year". | Captures momentum and seasonality. |
| **Data leakage** | Accidentally giving the model information it would not have in real life, such as the future. Scores look great but are fake. | All lags are shifted, and flu and temperature come from last week. A test proves it. |
| **Time-based split** | Train on the past, test on the future. Never shuffle randomly. | A random split would let the model "see the future". |
| **Rolling cross-validation** | Several mini-tests: train up to month X, test the next 3 months, move forward, repeat. | Gives a fairer model choice than one lucky split. |
| **Baseline** | A simple rule such as "same as last week". | If ML can't beat it, ML isn't worth it. |
| **MAE** | Average size of the error in units. | Easy to understand: "off by 54 units per week". |
| **RMSE** | Like MAE, but big errors count extra. | Shows whether there are occasional large misses. |
| **WAPE** | Total error ÷ total sales, as a %. | Comparable across medicines. Used to choose the model. |
| **Why not MAPE?** | MAPE divides by each week's sales, so a low-volume week explodes the %. | Insulin sells about 60 a week, so MAPE would be unstable. |
| **Bias** | Do we over- or under-forecast on average? | Under-forecasting is what causes stockouts. Ours is −2.5%. |
| **Log transform** | We predict log(1 + sales) instead of sales. | Puts paracetamol (900/week) and insulin (60/week) on a similar scale, so one model fits all. |
| **Ridge regression** | Linear regression with a penalty that stops coefficients from getting extreme. | Simple, fast, stable, and it won. |
| **Random forest** | Many decision trees on random samples, averaged. | Captures non-linear patterns but can't extrapolate growth trends. |
| **Gradient boosting** | Trees built one after another, each fixing the previous errors. | Often strong, but here it overfit slightly. |
| **Overfitting** | Memorising training data instead of learning general patterns. | Why the complex models did worse on the test set. |
| **Recursive forecasting** | Predict week 1, use it as "last week" to predict week 2, and so on. | How we forecast 12 weeks ahead. Errors can accumulate, so we test 4-week accuracy too. |
| **Prediction interval** | A range likely to contain the true value (80% here). | A single number hides uncertainty, and stock decisions need the range. |
| **Coverage** | How often reality fell inside the interval. | 78.7% vs 80% target, so the band is honest. |
| **Monte Carlo simulation** | Run thousands of random "what could happen" scenarios and count outcomes. | Turns a forecast into a probability of stockout. |
| **Lead time** | Time between placing an order and receiving it. | Stock must last until the next delivery arrives. |
| **Reorder point** | When stock falls below this level, order. | Set to cover lead-time demand in 95% of simulations. |
| **Service level** | Target chance of *not* stocking out in a cycle (95%). | Higher means safer but more stock. |
| **Safety stock** | Extra stock above expected demand, to absorb uncertainty. | Built into the reorder point. |
| **Fill rate** | % of demand actually served from stock. | The main simulator outcome. |
| **Censored demand** | When the shelf is empty, sales < true demand. | We drop known stockout weeks from training. |
| **Permutation importance** | Shuffle one input. If the error jumps, the model relied on it. | Global explanation, model-agnostic, no extra library. |
| **Local explanation** | Why *this* forecast? We reset one factor at a time to its typical value and see how the forecast changes. | Lets a pharmacist question a specific number. |
| **Common random numbers** | Baseline and scenario use the same random demand paths. | The difference comes from the disruption, not luck. |

---

## 4. Likely interview questions and strong answers

**Q: Why synthetic data? Isn't that a weakness?**
A: Real pharmacy sales are commercially confidential, so I simulated data with known patterns and labelled it everywhere.
The upside is that I know the true patterns, so I can check whether the model found them, for example that promotions matter.
The pipeline also accepts a public Kaggle pharmacy dataset. The next step would be validating on real data.

**Q: How do you know the model is good?**
A: Three checks. It beats three simple baselines on a 26-week period it never saw. It stays better at 4 weeks ahead.
And its uncertainty band covers about 79% of actual values against an 80% target.

**Q: Why did Ridge regression beat random forest?**
A: In cross-validation they tied (11.8% each). I chose the simpler one, and on the test set Ridge was better (10.9% vs 12.7%).
A likely reason: trees can't predict beyond the range of values they were trained on, so with steadily growing chronic-disease demand they lag behind, while a linear model on logs follows growth naturally. Their bias on test was more negative (−4.4% vs −2.5%), which fits that explanation.

**Q: What is data leakage and how did you prevent it?**
A: Leakage is using information you wouldn't have at prediction time. I shifted all sales and external features by at least
one week, split data by time, and wrote a test that changes the last week's sales and checks that no earlier features change.

**Q: Why WAPE instead of accuracy?**
A: "Accuracy" applies to classification. For quantities, WAPE tells you the share of volume you got wrong, and it doesn't
blow up for low-volume products the way MAPE does.

**Q: How is stockout risk calculated?**
A: I take the forecast for the lead-time window, add randomly re-used past errors to create 2,000 plausible futures,
and count how often cumulative demand exceeds stock plus incoming orders.

**Q: Your stockout risk is 100% for some items. Is that realistic?**
A: Yes, when stock covers less time than the supplier needs to deliver. Paracetamol has under one week of cover and a one-week lead time plus review, so
it will run out unless something changes. The tool flags it and suggests an order quantity.

**Q: What did the disruption simulator teach you?**
A: With weekly re-ordering and short lead times, partial deliveries are absorbed by the next order, but **delays** cause
stockouts because nothing arrives at all. So supplier reliability on timing matters more than order size.

**Q: How would you deploy this in a real pharmacy?**
A: Connect it to the pharmacy's sales and inventory system, retrain weekly, monitor error and bias, add expiry dates and
minimum order quantities, and keep the pharmacist as the final decision-maker.

**Q: What are the limitations?**
A: Synthetic data. Future flu activity is assumed equal to last year. Intervals don't widen with horizon. Single supplier. No expiry.
Explanations show correlation, not causation. (See the model card.)

**Q: What would you improve with more time?**
A: Validate on real data, add expiry and FEFO logic, horizon-specific intervals, and prioritise essential medicines in the risk ranking.

**Q: Why is this relevant to a pharmacist?**
A: Availability of essential medicines is a patient-safety issue. Pharmacists know the seasonality, cold-chain constraints
(insulin) and substitution options, which is the domain knowledge that makes a data model useful. One caution: forecasting antibiotic
demand is about availability, never about pushing sales.

**Q: Did you use AI tools?**
A: Yes. I used an AI coding assistant to speed up writing code, which is normal practice now. I defined the problem and the requirements, checked
the logic, ran the tests, fixed issues (for example, the simulator originally ignored partial deliveries), and I can explain every part.
*(Only say this once it's true: work through Section 6 first.)*

**Q: Is this novel?**
A: No, and I wouldn't claim that. These are standard, well-established methods: lag-feature regression, cross-validation, Monte Carlo
and reorder-point inventory policy. The value is in combining them carefully, testing them honestly and applying them to a pharmacy problem.

---

## 5. Do NOT claim
- That it works on real data or has been used by a real pharmacy.
- That it is "AI that predicts outbreaks". It only uses last week's flu index and last year's pattern.
- That explanations show *causes*.
- Accuracy numbers other than those in the report.
- That you wrote every line by hand.

---

## 6. Your 5-day plan to own this project
| Day | Do | Goal |
|---|---|---|
| 1 | Install, run the app and tests, push to GitHub, deploy free on Streamlit Community Cloud | It works on your laptop and has a public link |
| 2 | Read `data_generator.py` and `features.py`. Change one medicine's base demand and watch the charts change | Explain data and features |
| 3 | Read `model.py` and the Evaluation tab. Explain WAPE, CV and baselines aloud | Defend the model |
| 4 | Read `inventory.py` and `explain.py`. Run each simulator preset | Explain risk and simulation |
| 5 | Rehearse both pitches and Section 4 out loud, ideally with a friend asking questions | Interview-ready |

**Free deployment:** push to a public GitHub repo → go to share.streamlit.io → "Create app" → choose the repo, branch `main`
and file `app.py` → Deploy. Put the link at the top of your resume and README.

**Make it yours (pick one, about 1 hour):** add a medicine you know well to `MEDICINES` in `config.py` (e.g. an
antihistamine or vitamin), or change `SERVICE_LEVEL` to 0.99 and explain the trade-off.

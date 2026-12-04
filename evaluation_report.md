# PharmaLens AI - evaluation report
Data: SYNTHETIC demo data (all numbers invented)
Rows - first CV training set: 627, CV: 510, test: 253
Cross-validation starts 2025-06-09, test starts 2026-06-08
Selected model (lowest cross-validated WAPE): **Ridge regression**

## One-week-ahead accuracy
| Model                           | Type     |   CV MAE |   CV RMSE |   CV WAPE % |   CV Bias % |   Test MAE |   Test RMSE |   Test WAPE % |   Test Bias % |
|:--------------------------------|:---------|---------:|----------:|------------:|------------:|-----------:|------------:|--------------:|--------------:|
| Ridge regression                | ML model |    55.57 |     83.57 |       11.78 |       -0.06 |      54.49 |       90.14 |         10.86 |         -2.51 |
| Random forest                   | ML model |    55.5  |     85.39 |       11.77 |       -0.59 |      63.75 |      101.44 |         12.71 |         -4.42 |
| Gradient boosting               | ML model |    60.97 |     90.89 |       12.93 |        0.05 |      62.58 |       99.8  |         12.47 |         -2.94 |
| Baseline: last week (naive)     | Baseline |    70.48 |    106.16 |       14.95 |       -0.64 |      79.37 |      126.25 |         15.82 |         -1.61 |
| Baseline: same week last year   | Baseline |    76.33 |    116.04 |       16.19 |       -1.14 |      82.17 |      131.88 |         16.38 |         -4.36 |
| Baseline: 4-week moving average | Baseline |    62.03 |     93.26 |       13.16 |       -0.77 |      77.78 |      130.78 |         15.5  |         -1.65 |

## 4-week-ahead totals (recursive backtest on test period)
| Method                         |   4-week WAPE % |   4-week Bias % |   n forecasts |
|:-------------------------------|----------------:|----------------:|--------------:|
| ML model (recursive)           |            9.41 |           -2.5  |            60 |
| Baseline: same weeks last year |           11.08 |           -3.83 |            60 |
| Baseline: last week x 4        |           18.54 |           -4.54 |            60 |

80% prediction-interval coverage on test: 78.7% (target 80%)

## Feature-group importance (MAE increase when shuffled)
| feature_group                   |   mae_increase |   share_% |
|:--------------------------------|---------------:|----------:|
| Recent sales (last 1-4 weeks)   |          79.3  |     34.65 |
| Same season last year           |          60.37 |     26.38 |
| Medicine identity               |          37.34 |     16.32 |
| Longer-term level (12-week avg) |          33.48 |     14.63 |
| Promotion this week             |          10.73 |      4.69 |
| Growth vs last year             |           3.3  |      1.44 |
| Temperature (last week)         |           2.45 |      1.07 |
| Flu activity (last week)        |           1.87 |      0.82 |
| Price vs usual                  |           0.03 |      0.01 |
| Time of year (season)           |           0.02 |      0.01 |
# Data notes

The app works **without any file here**. By default it generates a clearly labelled
**synthetic** dataset in code (`data_generator.py`).

## Optional: real public data
1. Download `salesweekly.csv` from Kaggle: "Pharma sales data" by Milan Zdravković
   https://www.kaggle.com/datasets/milanzdravkovic/pharma-sales-data
2. Save it here as `salesweekly.csv`.
3. Restart the app. A "Public Kaggle pharma sales" option appears in the sidebar.

That dataset has weekly sales for 8 drug groups (ATC codes) from one pharmacy (2014-2019).
It has no stock, price, promotion or flu columns, so stock levels are synthetic and those
inputs are set to neutral constants. Check the dataset's licence on Kaggle before redistributing it;
do not upload it to a public repo unless the licence allows.

# Data

The project uses the IBM Telco Customer Churn dataset.

## Full dataset

The commonly used version has 7,043 customer rows and 21 columns. The target column is `Churn`.

Download source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

An IBM-hosted GitHub copy is also available:
https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv

The repository includes `telco_churn_sample.csv`, a small real-data sample for learning and testing the code.

For a realistic model, download the full CSV and save it as:
`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

The training script automatically prefers the full dataset when it exists and otherwise uses the included sample.

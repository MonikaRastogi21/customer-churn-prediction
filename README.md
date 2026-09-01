# Customer Churn Prediction

A complete beginner-friendly machine learning project for predicting whether a telecom customer is likely to churn.

## Business problem

A telecom company wants to identify customers who are likely to leave so that the retention team can contact high-risk customers before they churn.

**Target:** `Churn` (`Yes` / `No`)

## Dataset

This project uses the public IBM Telco Customer Churn dataset. The full dataset contains 7,043 customer records and 21 columns in the commonly used version.

Source:
- Kaggle: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- IBM GitHub copy: https://github.com/IBM/telco-customer-churn-on-icp4d

A small **real-data sample** is included in `data/telco_churn_sample.csv` so the repository has a working dataset immediately.

For meaningful model evaluation, download the full CSV and save it as:

`data/WA_Fn-UseC_-Telco-Customer-Churn.csv`

You can also run:

`python src/download_data.py`

## Project structure

```text
customer-churn-prediction/
│
├── data/
│   ├── telco_churn_sample.csv
│   └── README.md
│
├── models/
│   └── .gitkeep
│
├── notebooks/
│   └── README.md
│
├── reports/
│   └── .gitkeep
│
├── src/
│   ├── download_data.py
│   ├── train.py
│   └── predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Machine learning workflow

1. Load customer data
2. Clean `TotalCharges`
3. Separate features and target
4. Split into train and test sets
5. One-hot encode categorical variables
6. Impute missing values
7. Train Logistic Regression
8. Train Random Forest
9. Compare accuracy, precision, recall, F1 and ROC-AUC
10. Save the best model
11. Use the saved model for a new customer prediction

## Why Logistic Regression and Random Forest?

**Logistic Regression** is a strong baseline for a binary classification problem and is easy to explain.

**Random Forest** can capture non-linear relationships and interactions between customer attributes.

## Run the project

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows Git Bash:

```bash
source .venv/Scripts/activate
```

Install packages:

```bash
pip install -r requirements.txt
```

Download the full dataset:

```bash
python src/download_data.py
```

Train the models:

```bash
python src/train.py
```

Make a prediction:

```bash
python src/predict.py
```

## Example business interpretation

A customer with:
- short tenure,
- month-to-month contract,
- high monthly charges,
- electronic-check payment,
- and limited support services

may have a higher predicted churn probability.

The model probability should be used as a **decision-support score**, not as a guarantee that a customer will leave.

## GitHub learning purpose

This repository is also designed as a Git/GitHub practice project.

Suggested branch workflow:

```text
main
  │
  └── feature-model
         │
         ├── update train.py
         ├── commit changes
         ├── push branch
         └── create Pull Request

## Model Development

Current models:
- Logistic Regression
- Random Forest

Future improvements:
- Hyperparameter tuning
- XGBoost
- Feature importance analysis
```

## Important data note

Do not commit confidential company/customer data, passwords, API keys, tokens, or private datasets to a public repository.

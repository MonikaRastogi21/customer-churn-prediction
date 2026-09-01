from pathlib import Path
from urllib.request import urlretrieve

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
OUTPUT = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"

# Public GitHub copy of the IBM dataset.
URL = (
    "https://raw.githubusercontent.com/"
    "IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
)

DATA_DIR.mkdir(exist_ok=True)

print("Downloading the IBM Telco Customer Churn dataset...")
urlretrieve(URL, OUTPUT)
print(f"Saved to: {OUTPUT}")

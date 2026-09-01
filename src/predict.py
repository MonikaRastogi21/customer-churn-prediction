from pathlib import Path
import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "best_model.joblib"


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run `python src/train.py` first."
        )

    model = joblib.load(MODEL_PATH)

    # Example customer. Change these values to test different scenarios.
    customer = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 4,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 95.0,
                "TotalCharges": 380.0,
            }
        ]
    )

    prediction = model.predict(customer)[0]
    probability = model.predict_proba(customer)[0, 1]

    label = "Yes" if prediction == 1 else "No"

    print(f"Predicted churn: {label}")
    print(f"Churn probability: {probability:.2%}")


if __name__ == "__main__":
    main()

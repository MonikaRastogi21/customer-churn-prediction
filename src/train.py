from pathlib import Path
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

FULL_DATA = DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SAMPLE_DATA = DATA_DIR / "telco_churn_sample.csv"
MODEL_DIR.mkdir(exist_ok=True)


def load_data():
    path = FULL_DATA if FULL_DATA.exists() else SAMPLE_DATA
    print(f"Loading: {path}")
    df = pd.read_csv(path)

    # TotalCharges contains blank strings in the original dataset.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def build_preprocessor(X):
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["int64", "float64"]).columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ]
    )


def main():
    df = load_data()

    # CustomerID is an identifier, not a predictive feature.
    X = df.drop(columns=["Churn", "customerID"])
    y = df["Churn"].map({"No": 0, "Yes": 1})

    # Stratification is useful when churn classes are imbalanced.
    stratify = y if y.nunique() == 2 and y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=stratify,
    )

    preprocessor = build_preprocessor(X_train)

    models = {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            class_weight="balanced",
        ),
    }

    results = {}

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities)
            if y_test.nunique() == 2
            else None,
        }

        results[name] = metrics

        print("\n" + "=" * 70)
        print(name)
        print("=" * 70)
        print(json.dumps(metrics, indent=2))
        print("\nClassification report:")
        print(classification_report(y_test, predictions, zero_division=0))

        joblib.dump(pipeline, MODEL_DIR / f"{name}.joblib")

    # Select the model with the best F1 score.
    best_name = max(results, key=lambda name: results[name]["f1"])
    best_model_path = MODEL_DIR / f"{best_name}.joblib"

    joblib.dump(joblib.load(best_model_path), MODEL_DIR / "best_model.joblib")

    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(
            {"best_model": best_name, "results": results},
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\nBest model: {best_name}")
    print("Saved: models/best_model.joblib")
    print("Saved: models/metrics.json")


if __name__ == "__main__":
    main()

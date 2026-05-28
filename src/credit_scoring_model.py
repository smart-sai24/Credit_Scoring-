from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
USER_DATASET_PATH = DATA_DIR / "credit_data.csv"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_credit_data.csv"
MODEL_PATH = ARTIFACTS_DIR / "best_credit_scoring_model.joblib"
TARGET_COLUMN = "creditworthy"


BASE_FEATURES = [
    "age",
    "income",
    "total_debt",
    "credit_limit",
    "credit_used",
    "num_open_accounts",
    "missed_payments",
    "last_12_months_on_time_payments",
    "employment_years",
    "bankruptcies",
]


@dataclass(frozen=True)
class ModelResult:
    name: str
    pipeline: Pipeline
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: np.ndarray
    report: str


def generate_synthetic_credit_data(rows: int = 2_500) -> pd.DataFrame:
    """Create a realistic local dataset when the user has not supplied one."""
    rng = np.random.default_rng(RANDOM_STATE)

    age = rng.integers(21, 70, rows)
    income = rng.lognormal(mean=10.9, sigma=0.45, size=rows).clip(18_000, 220_000)
    total_debt = (income * rng.beta(2.2, 5.0, rows) * rng.uniform(0.4, 2.0, rows)).clip(0, 260_000)
    credit_limit = (income * rng.uniform(0.15, 1.2, rows)).clip(1_000, 120_000)
    credit_used = (credit_limit * rng.beta(2.4, 3.2, rows)).clip(0, credit_limit)
    num_open_accounts = rng.poisson(5, rows).clip(1, 18)
    missed_payments = rng.poisson(1.1, rows).clip(0, 9)
    on_time_payments = (12 - missed_payments + rng.integers(-1, 2, rows)).clip(0, 12)
    employment_years = rng.gamma(shape=3.0, scale=2.5, size=rows).clip(0, 35)
    bankruptcies = rng.binomial(2, 0.035, rows).clip(0, 2)

    debt_to_income = total_debt / np.maximum(income, 1)
    utilization = credit_used / np.maximum(credit_limit, 1)
    payment_reliability = on_time_payments / 12

    score = (
        1.8
        + 1.7 * payment_reliability
        + 0.02 * employment_years
        + 0.000007 * income
        - 2.2 * debt_to_income
        - 1.8 * utilization
        - 0.45 * missed_payments
        - 1.5 * bankruptcies
        - 0.025 * np.maximum(num_open_accounts - 8, 0)
    )
    probability = 1 / (1 + np.exp(-score))
    creditworthy = rng.binomial(1, probability)

    return pd.DataFrame(
        {
            "age": age,
            "income": income.round(2),
            "total_debt": total_debt.round(2),
            "credit_limit": credit_limit.round(2),
            "credit_used": credit_used.round(2),
            "num_open_accounts": num_open_accounts,
            "missed_payments": missed_payments,
            "last_12_months_on_time_payments": on_time_payments,
            "employment_years": employment_years.round(1),
            "bankruptcies": bankruptcies,
            TARGET_COLUMN: creditworthy,
        }
    )


def load_dataset() -> pd.DataFrame:
    DATA_DIR.mkdir(exist_ok=True)

    if USER_DATASET_PATH.exists():
        print(f"Loading dataset: {USER_DATASET_PATH}")
        return pd.read_csv(USER_DATASET_PATH)

    data = generate_synthetic_credit_data()
    data.to_csv(SAMPLE_DATASET_PATH, index=False)
    print(f"No user dataset found. Generated sample dataset: {SAMPLE_DATASET_PATH}")
    return data


def validate_dataset(data: pd.DataFrame) -> None:
    missing_columns = sorted(set(BASE_FEATURES + [TARGET_COLUMN]) - set(data.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    invalid_targets = set(data[TARGET_COLUMN].dropna().unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(f"Target column must contain only 0 and 1. Found: {invalid_targets}")


def engineer_features(data: pd.DataFrame) -> pd.DataFrame:
    engineered = data.copy()

    engineered["debt_to_income_ratio"] = engineered["total_debt"] / engineered["income"].clip(lower=1)
    engineered["credit_utilization_ratio"] = engineered["credit_used"] / engineered["credit_limit"].clip(lower=1)
    engineered["payment_reliability"] = engineered["last_12_months_on_time_payments"] / 12
    engineered["delinquency_pressure"] = (
        engineered["missed_payments"] + (2 * engineered["bankruptcies"])
    ) / engineered["num_open_accounts"].clip(lower=1)
    engineered["available_credit"] = engineered["credit_limit"] - engineered["credit_used"]

    return engineered


def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, feature_columns),
        ],
        remainder="drop",
    )


def build_models(feature_columns: list[str]) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_columns)),
                (
                    "classifier",
                    LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=RANDOM_STATE),
                ),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_columns)),
                (
                    "classifier",
                    DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=RANDOM_STATE),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_columns)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=4,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def evaluate_model(name: str, pipeline: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> ModelResult:
    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]

    return ModelResult(
        name=name,
        pipeline=pipeline,
        accuracy=accuracy_score(y_test, predictions),
        precision=precision_score(y_test, predictions, zero_division=0),
        recall=recall_score(y_test, predictions, zero_division=0),
        f1=f1_score(y_test, predictions, zero_division=0),
        roc_auc=roc_auc_score(y_test, probabilities),
        confusion=confusion_matrix(y_test, predictions),
        report=classification_report(y_test, predictions, target_names=["not creditworthy", "creditworthy"]),
    )


def train_and_evaluate(data: pd.DataFrame) -> ModelResult:
    validate_dataset(data)
    engineered = engineer_features(data)

    feature_columns = [column for column in engineered.columns if column != TARGET_COLUMN]
    x = engineered[feature_columns]
    y = engineered[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    print("\nEngineered features:")
    print(", ".join(feature_columns))

    model_results: list[ModelResult] = []
    for name, pipeline in build_models(feature_columns).items():
        pipeline.fit(x_train, y_train)
        result = evaluate_model(name, pipeline, x_test, y_test)
        model_results.append(result)
        print_model_result(result)

    return max(model_results, key=lambda result: result.roc_auc)


def print_model_result(result: ModelResult) -> None:
    print(f"\n=== {result.name} ===")
    print(f"Accuracy : {result.accuracy:.3f}")
    print(f"Precision: {result.precision:.3f}")
    print(f"Recall   : {result.recall:.3f}")
    print(f"F1-Score : {result.f1:.3f}")
    print(f"ROC-AUC  : {result.roc_auc:.3f}")
    print("Confusion Matrix:")
    print(result.confusion)
    print("Classification Report:")
    print(result.report)


def save_model(result: ModelResult) -> None:
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    joblib.dump(result.pipeline, MODEL_PATH)
    print(f"\nBest model: {result.name} (ROC-AUC: {result.roc_auc:.3f})")
    print(f"Saved model to: {MODEL_PATH}")


def main() -> None:
    data = load_dataset()
    best_result = train_and_evaluate(data)
    save_model(best_result)


if __name__ == "__main__":
    main()

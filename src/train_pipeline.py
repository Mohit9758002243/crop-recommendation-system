"""End-to-end training, Stratified 5-Fold CV benchmarking, and Joblib serialization."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURE_COLUMNS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
TARGET_COLUMN = "label"


def generate_synthetic_demo_data(n_classes: int = 22, samples_per_class: int = 40) -> pd.DataFrame:
    """Generates a deterministic synthetic dataset when an external CSV is not provided."""
    rng = np.random.default_rng(42)
    rows = []
    for c in range(n_classes):
        crop_name = f"crop_{c + 1:02d}"
        centers = np.array([
            20 + (c * 5) % 100,
            15 + (c * 7) % 85,
            20 + (c * 9) % 120,
            18 + (c * 1.1) % 20,
            40 + (c * 3) % 55,
            5.2 + (c * 0.15) % 2.8,
            50 + (c * 11) % 220,
        ])
        noise = rng.normal(0, [8, 6, 8, 2.0, 5.0, 0.35, 18.0], size=(samples_per_class, 7))
        for sample in centers + noise:
            rows.append([*np.clip(sample, 0.1, None), crop_name])
    return pd.DataFrame(rows, columns=[*FEATURE_COLUMNS, TARGET_COLUMN])


def build_candidate_models() -> dict[str, Pipeline]:
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "Decision Tree": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", DecisionTreeClassifier(random_state=42)),
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", GradientBoostingClassifier(random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=200, random_state=42)),
        ]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Crop Recommendation ML pipeline.")
    parser.add_argument("--data", type=Path, default=None, help="Path to agricultural CSV dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"), help="Output directory.")
    args = parser.parse_args()

    if args.data and args.data.exists():
        df = pd.read_csv(args.data)
        print(f"Loaded dataset: {args.data} ({len(df)} rows)")
    else:
        df = generate_synthetic_demo_data()
        print("No CSV provided — running with deterministic synthetic demo dataset.")

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_candidate_models()

    best_name = ""
    best_score = -1.0
    best_pipeline: Pipeline | None = None

    for name, pipeline in models.items():
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")
        pipeline.fit(X_train, y_train)
        test_acc = accuracy_score(y_test, pipeline.predict(X_test))
        print(f"{name:20s} | CV Mean: {cv_scores.mean():.4f} | Test Acc: {test_acc:.4f}")
        if test_acc > best_score:
            best_score = test_acc
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "crop_pipeline.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"\nSaved best model ({best_name}) to {model_path}")
    print("\nClassification Report:\n", classification_report(y_test, best_pipeline.predict(X_test)))

    clf = best_pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=True)
        plt.figure(figsize=(8, 4.5))
        sns.barplot(x=imp.values * 100, y=imp.index, color="#22d3ee")
        plt.xlabel("Feature Importance (%)")
        plt.title(f"Feature Importance — {best_name}")
        plt.tight_layout()
        plt.savefig(args.out_dir / "feature_importance.png", dpi=150)
        plt.close()


if __name__ == "__main__":
    main()

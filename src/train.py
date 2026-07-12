from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import ARTIFACT_DIR, MODEL_DIR, MODEL_PATH, RANDOM_STATE, TARGET_COLUMN
from src.data import build_preprocessor, prepare_dataset, split_features_target


def save_eda_plots(df: pd.DataFrame, artifact_dir: Path = ARTIFACT_DIR) -> list[Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    class_path = artifact_dir / "class_balance.png"
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=TARGET_COLUMN)
    plt.title("Heart Disease Class Balance")
    plt.xlabel("Target: 0 = no disease, 1 = disease")
    plt.tight_layout()
    plt.savefig(class_path, dpi=160)
    plt.close()
    paths.append(class_path)

    hist_path = artifact_dir / "feature_histograms.png"
    df.hist(figsize=(12, 10), bins=20)
    plt.suptitle("Feature Histograms")
    plt.tight_layout()
    plt.savefig(hist_path, dpi=160)
    plt.close()
    paths.append(hist_path)

    corr_path = artifact_dir / "correlation_heatmap.png"
    plt.figure(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(corr_path, dpi=160)
    plt.close()
    paths.append(corr_path)

    return paths


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(x_test)
    probabilities = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }


def log_evaluation_plots(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series, artifact_dir: Path) -> list[Path]:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    cm_path = artifact_dir / "confusion_matrix.png"
    ConfusionMatrixDisplay(confusion_matrix(y_test, model.predict(x_test))).plot()
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=160)
    plt.close()
    paths.append(cm_path)

    roc_path = artifact_dir / "roc_curve.png"
    RocCurveDisplay.from_estimator(model, x_test, y_test)
    plt.title("ROC Curve")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=160)
    plt.close()
    paths.append(roc_path)

    return paths


def candidate_models() -> dict[str, tuple[Pipeline, dict[str, list[object]]]]:
    preprocessor = build_preprocessor()
    return {
        "logistic_regression": (
            Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
            {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor()),
                    ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [None, 4, 8],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
    }


def train() -> dict[str, object]:
    mlflow.set_experiment("heart-disease-risk-classification")
    df = prepare_dataset()
    eda_paths = save_eda_plots(df)
    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    best_name = ""
    best_model: Pipeline | None = None
    best_metrics: dict[str, float] = {}
    best_score = -1.0
    run_summaries: list[dict[str, object]] = []

    for model_name, (pipeline, params) in candidate_models().items():
        with mlflow.start_run(run_name=model_name):
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=params,
                scoring="roc_auc",
                cv=cv,
                n_jobs=-1,
                refit=True,
            )
            search.fit(x_train, y_train)
            tuned_model = search.best_estimator_
            metrics = evaluate_model(tuned_model, x_test, y_test)
            cv_scores = cross_validate(
                tuned_model,
                x_train,
                y_train,
                scoring=["accuracy", "precision", "recall", "roc_auc"],
                cv=cv,
            )

            mlflow.log_params(search.best_params_)
            mlflow.log_metric("best_cv_roc_auc", search.best_score_)
            for metric_name, metric_value in metrics.items():
                mlflow.log_metric(f"test_{metric_name}", metric_value)
            for metric_name in ["accuracy", "precision", "recall", "roc_auc"]:
                mlflow.log_metric(f"cv_{metric_name}_mean", cv_scores[f"test_{metric_name}"].mean())

            for artifact_path in eda_paths:
                mlflow.log_artifact(str(artifact_path), artifact_path="eda")
            for artifact_path in log_evaluation_plots(tuned_model, x_test, y_test, ARTIFACT_DIR / model_name):
                mlflow.log_artifact(str(artifact_path), artifact_path="evaluation")
            mlflow.sklearn.log_model(tuned_model, artifact_path="model")

            summary = {
                "model": model_name,
                "best_params": search.best_params_,
                "best_cv_roc_auc": search.best_score_,
                "test_metrics": metrics,
            }
            run_summaries.append(summary)

            if metrics["roc_auc"] > best_score:
                best_score = metrics["roc_auc"]
                best_name = model_name
                best_model = tuned_model
                best_metrics = metrics

    if best_model is None:
        raise RuntimeError("No model was trained.")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)

    summary_path = ARTIFACT_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(run_summaries, indent=2), encoding="utf-8")

    return {
        "best_model": best_name,
        "model_path": str(MODEL_PATH),
        "metrics": best_metrics,
        "summary_path": str(summary_path),
    }


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))

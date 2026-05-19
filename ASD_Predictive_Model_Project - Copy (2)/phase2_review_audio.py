"""
Phase-2 review script for the audio-based ASD/depression detection model.

The script reuses the existing DAIC-WOZ pipeline to load (or re-generate)
features and then executes an extended evaluation suite that covers:
1. Final metrics/plots for the baseline RandomForest audio model.
2. Validation checks (k-fold CV, train vs. test accuracy).
3. Comparative benchmarking across several algorithms.
4. Hyperparameter tuning for the best-performing model.
5. Artifact export (plots, comparison table, textual summary strings).

Run from the project root: `python phase2_review_audio.py`
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.daic_woz_processing import DAICWOZFeatureExtractor

PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_FEATURES = PROJECT_ROOT / "data" / "processed" / "daic_woz_features.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "phase2_audio"


@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    train_accuracy: float


def ensure_feature_dataset() -> Tuple[pd.DataFrame, List[str]]:
    """
    Load the processed DAIC-WOZ feature table, generating it via the
    existing extractor if necessary.
    """
    if not PROCESSED_FEATURES.exists():
        extractor = DAICWOZFeatureExtractor(str(PROJECT_ROOT))
        extractor.process_participants()
        PROCESSED_FEATURES.parent.mkdir(parents=True, exist_ok=True)
        extractor.save_features(str(PROCESSED_FEATURES))

    df = pd.read_csv(PROCESSED_FEATURES)
    if "depression_label" not in df.columns:
        raise ValueError(
            "The processed feature file must contain a 'depression_label' column. "
            "Re-run src/daic_woz_processing.py to regenerate the dataset."
        )
    df = df[df["depression_label"].notna()].copy()
    feature_cols = [col for col in df.columns if col.startswith("feature_")]

    if not feature_cols:
        raise ValueError("No feature_* columns found in the processed dataset.")
    if df.empty:
        raise ValueError("No labeled samples available for evaluation.")

    return df, feature_cols


def get_probability_vector(model, X_test: np.ndarray) -> np.ndarray:
    """Return positive-class probabilities or scores, handling multiple APIs."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        return scores if scores.ndim == 1 else scores[:, 1]
    raise ValueError(f"Model {model.__class__.__name__} does not expose probabilities.")


def compile_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_scores: np.ndarray) -> Dict[str, float]:
    """Compute the standard suite of metrics for binary classification."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_scores) if y_scores is not None else float("nan"),
    }
    return metrics


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, path: Path) -> None:
    """Save a confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["Control/No Depression", "ASD/Depression"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title("Audio Model - Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_roc_curve(y_true: np.ndarray, y_scores: np.ndarray, path: Path) -> None:
    """Save an ROC curve figure."""
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, y_scores, ax=ax)
    ax.set_title("Audio Model - ROC Curve")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def build_model_registry(random_state: int = 42) -> Dict[str, Callable[[], Pipeline]]:
    """Factory functions for each candidate model pipeline."""
    return {
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            random_state=random_state,
        ),
        "LogisticRegression": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=2000,
                        class_weight="balanced",
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "SVM": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        probability=True,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "GradientBoosting": lambda: GradientBoostingClassifier(random_state=random_state),
        "KNeighbors": lambda: Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def get_param_grid(best_model_name: str) -> Dict[str, List]:
    """Return a tuning grid specific to the winning model."""
    grids = {
        "RandomForest": {
            "n_estimators": [200, 400, 600],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 4],
            "min_samples_leaf": [1, 2],
        },
        "LogisticRegression": {
            "clf__C": [0.1, 1.0, 10.0],
            "clf__penalty": ["l2"],
            "clf__class_weight": [None, "balanced"],
        },
        "SVM": {
            "clf__C": [0.5, 1.0, 5.0],
            "clf__gamma": ["scale", "auto"],
            "clf__kernel": ["rbf", "poly"],
        },
        "GradientBoosting": {
            "n_estimators": [100, 250],
            "learning_rate": [0.01, 0.05, 0.1],
            "max_depth": [2, 3, 4],
        },
        "KNeighbors": {
            "clf__n_neighbors": [3, 5, 7, 9],
            "clf__weights": ["uniform", "distance"],
        },
    }
    if best_model_name not in grids:
        raise KeyError(f"No hyperparameter grid defined for {best_model_name}")
    return grids[best_model_name]


def ensure_min_class_examples(
    X: np.ndarray, y: np.ndarray, min_examples: int = 2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Duplicate minority-class rows (with replacement) until each class has
    at least `min_examples` samples, ensuring downstream splits run even on
    extremely small prototype datasets.
    """
    augmented = False
    rng = np.random.default_rng(seed)
    unique, counts = np.unique(y, return_counts=True)
    rows_to_add = []
    labels_to_add = []

    for cls, count in zip(unique, counts):
        if count < min_examples:
            augmented = True
            deficit = min_examples - count
            cls_indices = np.where(y == cls)[0]
            chosen = rng.choice(cls_indices, size=deficit, replace=True)
            rows_to_add.append(X[chosen])
            labels_to_add.append(y[chosen])

    if not augmented:
        return X, y, False

    X_aug = np.vstack([X] + rows_to_add)
    y_aug = np.concatenate([y] + labels_to_add)
    return X_aug, y_aug, True


def evaluate_models(
    registry: Dict[str, Callable[[], object]],
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[List[ModelResult], Dict[str, object]]:
    """Train/evaluate each candidate model and capture metrics."""
    results: List[ModelResult] = []
    trained_models: Dict[str, object] = {}

    for name, builder in registry.items():
        model = builder()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_scores = get_probability_vector(model, X_test)
        metrics = compile_metrics(y_test, y_pred, y_scores)
        train_acc = model.score(X_train, y_train)
        results.append(
            ModelResult(
                name=name,
                accuracy=metrics["accuracy"],
                precision=metrics["precision"],
                recall=metrics["recall"],
                f1=metrics["f1_score"],
                roc_auc=metrics["roc_auc"],
                train_accuracy=train_acc,
            )
        )
        trained_models[name] = model

    return results, trained_models


def render_comparison_plot(df: pd.DataFrame, path: Path) -> None:
    """Plot a bar chart comparing model accuracy and F1 score."""
    fig, ax = plt.subplots(figsize=(8, 5))
    df_plot = df.melt(id_vars="model", value_vars=["accuracy", "f1_score"], var_name="metric", value_name="score")
    sns.barplot(data=df_plot, x="model", y="score", hue="metric", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Phase-2 Model Comparison")
    ax.set_ylabel("Score")
    ax.set_xlabel("Model")
    ax.legend(title="Metric")
    fig.autofmt_xdate(rotation=25, ha="right")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_hyperparameter_tuning(
    name: str,
    builder: Callable[[], object],
    param_grid: Dict[str, List],
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> GridSearchCV:
    """Execute GridSearchCV on the selected model."""
    model = builder()
    grid = GridSearchCV(
        estimator=model,
        param_grid=param_grid,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="f1",
        n_jobs=None,
    )
    grid.fit(X_train, y_train)
    return grid


def generate_report_sections(
    baseline_metrics: Dict[str, float],
    cv_scores: np.ndarray,
    train_accuracy: float,
    comparison_df: pd.DataFrame,
    tuned_name: str,
    tuned_accuracy: float,
    tuned_params: Dict[str, object],
) -> Dict[str, str]:
    """Build paragraph strings that summarize the findings."""
    best_row = comparison_df.iloc[0]
    worst_row = comparison_df.iloc[-1]
    validation_gap = train_accuracy - baseline_metrics["accuracy"]
    report = {
        "results": (
            f"The refreshed audio RandomForest scored an accuracy of {baseline_metrics['accuracy']:.3f}, "
            f"precision of {baseline_metrics['precision']:.3f}, recall of {baseline_metrics['recall']:.3f}, "
            f"F1-score of {baseline_metrics['f1_score']:.3f}, and ROC-AUC of {baseline_metrics['roc_auc']:.3f} "
            f"on the hold-out evaluation split."
        ),
        "validation": (
            f"Stratified 5-fold cross-validation yielded a mean accuracy of {cv_scores.mean():.3f} "
            f"(std {cv_scores.std():.3f}). The train/test accuracy comparison was "
            f"{train_accuracy:.3f} vs {baseline_metrics['accuracy']:.3f}, indicating an overfitting gap of "
            f"{validation_gap:.3f}."
        ),
        "comparative_analysis": (
            f"{best_row['model']} led the comparison table with an F1-score of {best_row['f1_score']:.3f} "
            f"and accuracy of {best_row['accuracy']:.3f}, while {worst_row['model']} trailed at "
            f"{worst_row['accuracy']:.3f} accuracy. The complete ranking (saved to CSV) "
            f"highlights how linear, kernel, and ensemble methods behave on this dataset."
        ),
        "optimization": (
            f"Hyperparameter tuning on {tuned_name} improved test accuracy to {tuned_accuracy:.3f}. "
            f"The winning configuration was {json.dumps(tuned_params)}."
        ),
    }
    return report


def main() -> None:
    sns.set_theme(style="whitegrid")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df, feature_cols = ensure_feature_dataset()
    X = df[feature_cols].values
    y = df["depression_label"].astype(int).values

    X, y, augmented = ensure_min_class_examples(X, y, min_examples=2)
    if augmented:
        print(
            "Warning: Minority class had <2 samples; duplicated rows were added for "
            "evaluation-only processing. Consider collecting more labeled data."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42,
    )

    registry = build_model_registry(random_state=42)
    results, trained_models = evaluate_models(registry, X_train, X_test, y_train, y_test)

    # Baseline is RandomForest.
    baseline = next(res for res in results if res.name == "RandomForest")
    baseline_model = trained_models["RandomForest"]
    y_pred_baseline = baseline_model.predict(X_test)
    y_scores_baseline = get_probability_vector(baseline_model, X_test)
    baseline_metrics = compile_metrics(y_test, y_pred_baseline, y_scores_baseline)

    # Plots and comparison outputs.
    plot_confusion_matrix(y_test, y_pred_baseline, OUTPUT_DIR / "phase2_confusion_matrix.png")
    plot_roc_curve(y_test, y_scores_baseline, OUTPUT_DIR / "phase2_roc_curve.png")

    comparison_df = pd.DataFrame(
        [
            {
                "model": r.name,
                "accuracy": r.accuracy,
                "precision": r.precision,
                "recall": r.recall,
                "f1_score": r.f1,
                "roc_auc": r.roc_auc,
                "train_accuracy": r.train_accuracy,
            }
            for r in results
        ]
    )
    comparison_df = comparison_df.sort_values(by=["f1_score", "accuracy"], ascending=False).reset_index(drop=True)
    comparison_df.to_csv(OUTPUT_DIR / "phase2_model_comparison.csv", index=False)
    render_comparison_plot(comparison_df, OUTPUT_DIR / "phase2_model_comparison.png")

    # Validation checks.
    min_class_count = np.bincount(y).min()
    cv_splits = 5 if min_class_count >= 5 else max(2, min_class_count)
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(registry["RandomForest"](), X, y, cv=cv, scoring="accuracy")
    train_accuracy = baseline.train_accuracy

    # Hyperparameter tuning on the best performer.
    best_model_name = comparison_df.iloc[0]["model"]
    param_grid = get_param_grid(best_model_name)
    tuning_result = run_hyperparameter_tuning(
        best_model_name,
        registry[best_model_name],
        param_grid,
        X_train,
        y_train,
    )
    tuned_model = tuning_result.best_estimator_
    tuned_accuracy = accuracy_score(y_test, tuned_model.predict(X_test))

    # Save textual report content.
    report_sections = generate_report_sections(
        baseline_metrics=baseline_metrics,
        cv_scores=cv_scores,
        train_accuracy=train_accuracy,
        comparison_df=comparison_df,
        tuned_name=best_model_name,
        tuned_accuracy=tuned_accuracy,
        tuned_params=tuning_result.best_params_,
    )
    report_path = OUTPUT_DIR / "phase2_report_sections.json"
    report_path.write_text(json.dumps(report_sections, indent=2))

    print("\nPhase-2 Review Complete")
    print("-----------------------")
    print(f"Baseline metrics: {baseline_metrics}")
    print(f"Cross-validation mean accuracy: {cv_scores.mean():.3f}")
    print(f"Comparison table saved to: {OUTPUT_DIR / 'phase2_model_comparison.csv'}")
    print(f"Tuned {best_model_name} accuracy: {tuned_accuracy:.3f}")
    print(f"Report text saved to: {report_path}")


if __name__ == "__main__":
    main()

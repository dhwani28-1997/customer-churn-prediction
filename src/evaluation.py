"""
Model Evaluation & Interpretability

- Classification reports, confusion matrices
- ROC curves with AUC comparison
- SHAP feature importance for the best model
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import shap
from pathlib import Path


def evaluate_all(results: dict, X_test, y_test, output_dir: str = "outputs") -> dict:
    """Evaluate all trained models on the held-out test set."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print("MODEL EVALUATION (Held-Out Test Set)")
    print("=" * 60)

    test_scores = {}

    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))

    for name, res in results.items():
        model = res["best_estimator"]
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_prob)
        test_scores[name] = auc

        print(f"\n--- {name} (Test ROC-AUC: {auc:.4f}) ---")
        print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm,
                    xticklabels=["No Churn", "Churn"],
                    yticklabels=["No Churn", "Churn"])
        ax_cm.set_title(f"{name} — Confusion Matrix")
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        fig_cm.tight_layout()
        fig_cm.savefig(out / f"confusion_matrix_{name.lower().replace(' ', '_')}.png", dpi=150)
        plt.close(fig_cm)

        # ROC curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    # Finalize ROC comparison plot
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax_roc.set_title("ROC Curve Comparison")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)
    fig_roc.tight_layout()
    fig_roc.savefig(out / "roc_comparison.png", dpi=150)
    plt.close(fig_roc)

    # Summary table
    print("\n" + "-" * 40)
    print("MODEL COMPARISON SUMMARY")
    print("-" * 40)
    for name in sorted(test_scores, key=test_scores.get, reverse=True):
        cv_auc = results[name]["best_score"]
        test_auc = test_scores[name]
        print(f"  {name:25s}  CV AUC: {cv_auc:.4f}  |  Test AUC: {test_auc:.4f}")

    best_name = max(test_scores, key=test_scores.get)
    print(f"\n  ** Best on test set: {best_name} (ROC-AUC = {test_scores[best_name]:.4f}) **")

    return test_scores


def shap_analysis(results: dict, X_test, best_model_name: str, output_dir: str = "outputs"):
    """Generate SHAP feature importance for the best model."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(f"SHAP ANALYSIS — {best_model_name}")
    print("=" * 60)

    model = results[best_model_name]["best_estimator"]

    # Extract the final classifier from the pipeline
    clf = model.named_steps["clf"]

    # Use a subsample for SHAP (faster)
    X_sample = X_test.sample(n=min(500, len(X_test)), random_state=42)

    # Handle scaler if present (Logistic Regression pipeline)
    if "scaler" in model.named_steps:
        scaler = model.named_steps["scaler"]
        X_shap = pd.DataFrame(
            scaler.transform(X_sample),
            columns=X_sample.columns,
            index=X_sample.index,
        )
    else:
        X_shap = X_sample

    # Create SHAP explainer
    if hasattr(clf, "feature_importances_"):
        explainer = shap.TreeExplainer(clf)
    else:
        explainer = shap.LinearExplainer(clf, X_shap)

    shap_values = explainer.shap_values(X_shap)

    # For binary classification, shap_values may be a list — take class 1
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    # 1. Summary bar plot — top 15 features
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_shap, plot_type="bar", max_display=15, show=False)
    plt.title(f"Top 15 Churn Drivers — {best_model_name}")
    plt.tight_layout()
    plt.savefig(out / "shap_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # 2. Beeswarm plot
    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_shap, max_display=15, show=False)
    plt.title(f"SHAP Beeswarm — {best_model_name}")
    plt.tight_layout()
    plt.savefig(out / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close("all")

    # Print top drivers
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    feature_importance = pd.Series(mean_abs_shap, index=X_shap.columns).sort_values(ascending=False)

    print("\nTop 10 Churn Drivers (mean |SHAP|):")
    for feat, val in feature_importance.head(10).items():
        print(f"  {feat:40s}  {val:.4f}")

    print(f"\n[SHAP] Plots saved to {out}/")
    return feature_importance

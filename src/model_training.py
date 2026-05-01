"""
Model Training Pipeline

- Train/test split
- SMOTE oversampling on training data
- Logistic Regression, Random Forest, XGBoost
- Cross-validated grid search for hyperparameter tuning
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
from pathlib import Path


def split_data(df: pd.DataFrame, target: str = "Churn", test_size: float = 0.2, seed: int = 42):
    """Split into features/target and train/test sets."""
    X = df.drop(columns=[target])
    y = df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    print(f"\n[SPLIT] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"[SPLIT] Train churn rate: {y_train.mean():.2%} | Test churn rate: {y_test.mean():.2%}")
    return X_train, X_test, y_train, y_test


def get_model_configs():
    """Define model configurations with hyperparameter grids."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    models = {
        "Logistic Regression": {
            "pipeline": ImbPipeline([
                ("smote", SMOTE(random_state=42)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]),
            "param_grid": {
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__penalty": ["l2"],
            },
            "cv": cv,
        },
        "Random Forest": {
            "pipeline": ImbPipeline([
                ("smote", SMOTE(random_state=42)),
                ("clf", RandomForestClassifier(random_state=42)),
            ]),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_split": [2, 5],
            },
            "cv": cv,
        },
        "XGBoost": {
            "pipeline": ImbPipeline([
                ("smote", SMOTE(random_state=42)),
                ("clf", XGBClassifier(
                    eval_metric="logloss",
                    random_state=42,
                    use_label_encoder=False,
                )),
            ]),
            "param_grid": {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 5, 7],
                "clf__learning_rate": [0.01, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
            "cv": cv,
        },
    }
    return models


def train_models(X_train, y_train):
    """Train all models with grid search and return fitted estimators."""
    configs = get_model_configs()
    results = {}

    print("\n" + "=" * 60)
    print("MODEL TRAINING (with SMOTE + Grid Search)")
    print("=" * 60)

    for name, config in configs.items():
        print(f"\n--- {name} ---")
        grid = GridSearchCV(
            estimator=config["pipeline"],
            param_grid=config["param_grid"],
            cv=config["cv"],
            scoring="roc_auc",
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)

        print(f"  Best CV ROC-AUC: {grid.best_score_:.4f}")
        print(f"  Best params: {grid.best_params_}")

        results[name] = {
            "grid_search": grid,
            "best_estimator": grid.best_estimator_,
            "best_score": grid.best_score_,
            "best_params": grid.best_params_,
        }

    return results


def save_best_model(results: dict, model_dir: str = "models") -> str:
    """Save the best overall model to disk."""
    best_name = max(results, key=lambda k: results[k]["best_score"])
    best_model = results[best_name]["best_estimator"]

    out = Path(model_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "best_model.joblib"
    joblib.dump(best_model, path)

    print(f"\n[MODEL] Best model: {best_name} (CV ROC-AUC: {results[best_name]['best_score']:.4f})")
    print(f"[MODEL] Saved to {path}")
    return best_name

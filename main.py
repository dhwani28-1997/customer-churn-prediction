"""
Customer Churn Prediction — End-to-End Pipeline

University of Colorado Boulder

Runs the full supervised learning pipeline:
1. Data generation / loading
2. Exploratory data analysis
3. Preprocessing & feature engineering
4. Model training (Logistic Regression, Random Forest, XGBoost)
5. Evaluation on held-out test set
6. SHAP interpretability analysis
"""

import warnings
warnings.filterwarnings("ignore")

from src.data_generator import load_or_generate
from src.preprocessing import full_preprocessing_pipeline
from src.model_training import split_data, train_models, save_best_model
from src.evaluation import evaluate_all, shap_analysis


def main():
    print("=" * 60)
    print("  CUSTOMER CHURN PREDICTION PIPELINE")
    print("  University of Colorado Boulder")
    print("=" * 60)

    # Step 1: Load or generate data
    raw_df = load_or_generate()

    # Step 2 & 3: EDA + Preprocessing + Feature Engineering
    df = full_preprocessing_pipeline(raw_df, run_eda_flag=True)

    # Step 4: Train/test split and model training
    X_train, X_test, y_train, y_test = split_data(df)
    results = train_models(X_train, y_train)

    # Step 5: Save the best model
    best_name = save_best_model(results)

    # Step 6: Evaluate all models on test set
    test_scores = evaluate_all(results, X_test, y_test)

    # Step 7: SHAP analysis on best model
    best_test_name = max(test_scores, key=test_scores.get)
    shap_analysis(results, X_test, best_test_name)

    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print("\nOutputs saved to: outputs/")
    print("Best model saved to: models/best_model.joblib")


if __name__ == "__main__":
    main()

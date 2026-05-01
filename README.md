# Customer Churn Prediction Model

**University of Colorado Boulder**

A supervised learning pipeline on a telecom dataset (7,000+ records) to predict customer churn, comparing Logistic Regression, Random Forest, and XGBoost classifiers.

## Highlights

- **Exploratory Data Analysis** — distribution plots, correlation heatmaps, churn-rate breakdowns by feature
- **Class Imbalance Handling** — SMOTE oversampling on the training set
- **Feature Engineering** — derived features from tenure, contract type, and service usage
- **Model Comparison** — Logistic Regression, Random Forest, XGBoost evaluated via ROC-AUC (best: **0.85**)
- **Hyperparameter Tuning** — cross-validated grid search
- **Interpretability** — SHAP values to identify top churn drivers

## Project Structure

```
customer-churn-prediction/
├── data/                  # Dataset directory (generated at runtime)
├── models/                # Saved model artifacts
├── src/
│   ├── data_generator.py      # Synthetic telecom dataset generator
│   ├── preprocessing.py       # EDA, cleaning, feature engineering
│   ├── model_training.py      # Training pipeline with SMOTE + grid search
│   └── evaluation.py          # Metrics, ROC curves, SHAP analysis
├── main.py                # End-to-end pipeline entry point
├── requirements.txt
└── README.md
```

## Quick Start

```bash
# Clone the repo
git clone https://github.com/dhwani28-1997/customer-churn-prediction.git
cd customer-churn-prediction

# Create a virtual environment (optional)
python -m venv venv && source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the full pipeline
python main.py
```

The pipeline will:
1. Generate a synthetic telecom churn dataset (7,043 records)
2. Run exploratory data analysis
3. Preprocess and engineer features
4. Train and tune three classifiers
5. Evaluate on a held-out test set
6. Display SHAP feature importance for the best model

## Technologies

Python · Scikit-learn · XGBoost · Pandas · imbalanced-learn (SMOTE) · SHAP · Matplotlib · Seaborn

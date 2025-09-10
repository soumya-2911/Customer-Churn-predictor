# Telecom Customer Churn Analysis

End-to-end project to predict customer churn using the Telco Customer Churn dataset.

## Structure
- `data/`: Put dataset CSV (default name `WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- `notebooks/`: EDA script
- `scripts/`: modular Python scripts (preprocessing, train, evaluate)
- `models/`: saved model files
- `results/`: saved plots and metrics

## How to run
1. Create virtualenv and install dependencies:

python -m venv venv
source venv/bin/activate # or venv\Scripts\activate on Windows
pip install -r requirements.txt

2. Put dataset in `data/Telco-Customer-Churn.csv`.
3. Run pipeline:
python main.py

4. Outputs:
- Trained models in `models/` (`logistic.joblib`, `random_forest.joblib`, `xgboost.joblib`)
- Metrics in `results/metrics_summary.csv`
- Plots (ROC, feature importance, EDA) in `results/`

## Resume-ready project line
> **Telecom Customer Churn Prediction** — Built an end-to-end ML pipeline (data cleaning, feature engineering, Logistic Regression / Random Forest / XGBoost) to predict customer churn using the Telco Customer Churn dataset; optimized preprocessing and evaluated performance using Precision, Recall, F1, and ROC-AUC. Implemented model saving and produced actionable business recommendations from feature importance.

## What you can discuss in interviews
- Data cleaning: handling `TotalCharges` as numeric, imputing missing values.
- Feature engineering: converting "No internet service" to "No", tenure grouping, one-hot encoding.
- Models: differences between Logistic Regression (linear), Random Forest (bagging, decision trees), XGBoost (gradient boosting).
- Evaluation: why use F1-score and ROC-AUC for imbalanced classes rather than only accuracy.
- Improvements: hyperparameter tuning (GridSearch/RandomizedSearch), calibration, resampling (SMOTE) for class imbalance, deployment using Flask/FastAPI.


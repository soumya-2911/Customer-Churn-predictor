# main.py
"""
Main pipeline script:
1. Preprocess dataset
2. Train models (Logistic, Random Forest, XGBoost)
3. Evaluate and save metrics and plots
4. Save models for resume/GitHub demo
"""

from scripts.preprocessing import load_data, basic_cleaning, impute_missing, feature_engineering, encode_and_scale, train_test_split_data
from scripts.train_models import train_logistic, train_random_forest, train_xgboost, save_model
from scripts.evaluate import compute_metrics, plot_roc, plot_feature_importance, save_metrics_dict
from scripts.utils import ensure_dirs, pretty_print_metrics
import joblib
import pandas as pd
import os

DATA_PATH = 'data/Telco-Customer-Churn.csv'
MODEL_DIR = 'models'
RESULTS_DIR = 'results'

def run_all(data_path=DATA_PATH):
    ensure_dirs()

    # 1. Load & preprocess
    print("Loading data...")
    df = load_data(data_path)
    df = basic_cleaning(df)
    df = impute_missing(df)
    df = feature_engineering(df)

    # 2. Encode & scale
    print("Encoding and scaling...")
    X, y, scaler = encode_and_scale(df, target_col='Churn', one_hot=True, scale=True)

    # Save scaler
    if scaler is not None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.joblib'))

    # 3. Train-test split
    X_train, X_test, y_train, y_test = train_test_split_data(X, y, test_size=0.2)

    # 4. Train models
    print("Training Logistic Regression...")
    log_model = train_logistic(X_train, y_train)
    save_model(log_model, os.path.join(MODEL_DIR, 'logistic.joblib'))

    print("Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    save_model(rf_model, os.path.join(MODEL_DIR, 'random_forest.joblib'))

    print("Training XGBoost...")
    xgb_model = train_xgboost(X_train, y_train)
    save_model(xgb_model, os.path.join(MODEL_DIR, 'xgboost.joblib'))

    # 5. Evaluate
    metrics_all = {}
    print("Evaluating models...")
    for name, model in [('Logistic', log_model), ('RandomForest', rf_model), ('XGBoost', xgb_model)]:
        metrics, y_pred, proba = compute_metrics(model, X_test, y_test)
        metrics_all[name] = metrics
        print(f"\n{name} metrics:")
        pretty_print_metrics(metrics)

        # Save ROC (if possible)
        plot_roc(model, X_test, y_test, save_path=os.path.join(RESULTS_DIR, f'roc_{name}.png'))

        # Feature importance plots (if available)
        try:
            plot_feature_importance(model, feature_names=X.columns.tolist(), top_n=20,
                                    save_path=os.path.join(RESULTS_DIR, f'fi_{name}.png'))
        except Exception as e:
            print("Feature importance plot error:", e)

    # 6. Save metrics CSV
    save_metrics_dict(metrics_all, save_path=os.path.join(RESULTS_DIR, 'metrics_summary.csv'))
    print("\nPipeline finished. Models saved to 'models/' and results in 'results/'")

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: Dataset not found at {DATA_PATH}. Please place your CSV in the 'data/' folder with this name.")
    else:
        run_all()

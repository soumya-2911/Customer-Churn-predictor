# scripts/train_models.py
"""
Train three models: Logistic Regression, RandomForestClassifier, XGBoost.
Save trained models to disk (joblib).
Return fitted models and optionally training histories/metrics.
"""

import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def train_logistic(X_train, y_train, C=1.0, max_iter=1000, random_state=42):
    model = LogisticRegression(C=C, max_iter=max_iter, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_random_forest(X_train, y_train, n_estimators=200, max_depth=None, random_state=42):
    model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, n_jobs=-1, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def train_xgboost(X_train, y_train, n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42):
    model = XGBClassifier(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                          use_label_encoder=False, eval_metric='logloss', random_state=random_state, n_jobs=-1)
    model.fit(X_train, y_train)
    return model

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)

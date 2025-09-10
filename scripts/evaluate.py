# scripts/evaluate.py
"""
Evaluation utilities:
- compute confusion matrix, precision, recall, f1, roc_auc
- plot ROC and feature importance
"""

# scripts/evaluate.py
"""
Evaluation utilities:
- compute confusion matrix, precision, recall, f1, roc_auc
- plot ROC and feature importance
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # <---- add this line
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, accuracy_score
import seaborn as sns


def compute_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    # Some models provide predict_proba
    proba = None
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X_test)[:,1]
        except:
            proba = None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc = None
    if proba is not None:
        roc = roc_auc_score(y_test, proba)

    metrics = {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'roc_auc': roc
    }
    return metrics, y_pred, proba

def plot_roc(model, X_test, y_test, save_path='results/roc.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:,1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.figure()
        plt.plot(fpr, tpr, label='ROC curve')
        plt.plot([0,1],[0,1],'k--')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.savefig(save_path, dpi=200)
        plt.close()
        return save_path
    else:
        return None

def plot_feature_importance(model, feature_names, top_n=20, save_path='results/feature_importance.png'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    # For tree-based models, check feature_importances_
    if hasattr(model, 'feature_importances_'):
        fi = model.feature_importances_
        df = pd.DataFrame({'feature': feature_names, 'importance': fi})
        df = df.sort_values('importance', ascending=False).head(top_n)
        plt.figure(figsize=(8, max(4, 0.25*len(df))))
        sns.barplot(x='importance', y='feature', data=df)
        plt.title('Feature Importance (Top {})'.format(top_n))
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        return save_path
    # For linear models, use coef_
    elif hasattr(model, 'coef_'):
        coef = model.coef_.ravel()
        df = pd.DataFrame({'feature': feature_names, 'coef': coef})
        df = df.reindex(df.coef.abs().sort_values(ascending=False).index).head(top_n)
        plt.figure(figsize=(8, max(4, 0.25*len(df))))
        sns.barplot(x='coef', y='feature', data=df)
        plt.title('Coefficient Magnitude (Top {})'.format(top_n))
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()
        return save_path
    else:
        return None

def save_metrics_dict(metrics_dict, save_path='results/metrics.csv'):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df = pd.DataFrame(metrics_dict).T
    df.to_csv(save_path)
    return save_path

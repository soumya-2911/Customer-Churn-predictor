# notebooks/eda_script.py
"""
Run exploratory data analysis and save plots to results/.
This script is runnable as a light-weight notebook replacement.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

from scripts.preprocessing import load_data, basic_cleaning, impute_missing, feature_engineering

def run_eda(path):
    os.makedirs('results', exist_ok=True)
    df = load_data(path)
    df = basic_cleaning(df)
    df = impute_missing(df)
    df = feature_engineering(df)

    # Basic class distribution
    if 'Churn' in df.columns:
        churn_counts = df['Churn'].value_counts(normalize=False)
        plt.figure()
        churn_counts.plot(kind='bar')
        plt.title('Churn Counts')
        plt.tight_layout()
        plt.savefig('results/churn_counts.png', dpi=200)
        plt.close()

    # Contract type vs churn (if available)
    if 'Contract' in df.columns:
        cross = pd.crosstab(df['Contract'], df['Churn'], normalize='index')
        cross.plot(kind='bar', stacked=True)
        plt.title('Churn rate by Contract Type')
        plt.ylabel('Proportion')
        plt.tight_layout()
        plt.savefig('results/churn_by_contract.png', dpi=200)
        plt.close()

    # Tenure distribution
    if 'tenure' in df.columns:
        plt.figure()
        sns.histplot(df['tenure'], bins=30, kde=False)
        plt.title('Tenure distribution')
        plt.tight_layout()
        plt.savefig('results/tenure_dist.png', dpi=200)
        plt.close()

    print("EDA plots saved to results/")

if __name__ == "__main__":
    # default filename - user should put dataset into data/
    run_eda('data/WA_Fn-UseC_-Telco-Customer-Churn.csv')

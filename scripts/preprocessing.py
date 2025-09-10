# scripts/preprocessing.py
"""
Preprocessing utilities:
- load_data
- clean and impute
- encode categorical variables (one-hot)
- scale numeric features
- train-test split
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    df = pd.read_csv(path)
    return df

def basic_cleaning(df):
    # Trim whitespace in column names
    df.columns = df.columns.str.strip()

    # Convert TotalCharges to numeric (it sometimes is object due to empty strings)
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

    # Replace empty strings in categorical with NaN
    df.replace(' ', np.nan, inplace=True)
    return df

def impute_missing(df):
    # In Telco dataset, missing TotalCharges are customers with tenure 0 -> set 0
    if 'TotalCharges' in df.columns:
        df['TotalCharges'].fillna(0, inplace=True)
    # For any other missing, do simple fill: mode for categorical, median for numeric
    for col in df.columns:
        if df[col].isna().sum() > 0:
            if df[col].dtype == 'object':
                df[col].fillna(df[col].mode()[0], inplace=True)
            else:
                df[col].fillna(df[col].median(), inplace=True)
    return df

def feature_engineering(df):
    # Drop customerID if present
    if 'customerID' in df.columns:
        df = df.drop(columns=['customerID'])

    # Convert binary categorical 'Yes'/'No' to 1/0 for obvious fields
    binary_map = {'Yes':1, 'No':0}
    for col in ['Partner','Dependents','PhoneService','PaperlessBilling','Churn']:
        if col in df.columns and df[col].dtype=='object':
            df[col] = df[col].map(binary_map).fillna(df[col])

    # Some features have 'No internet service' or 'No phone service' - making them 'No'
    replace_pairs = ['No internet service', 'No phone service']
    for col in df.columns:
        if df[col].dtype=='object':
            df[col] = df[col].replace(replace_pairs, 'No')

    # Create tenure groups (example)
    if 'tenure' in df.columns:
        df['tenure_group'] = pd.cut(df['tenure'],
                                    bins=[-1, 0, 12, 24, 48, 60, 1000],
                                    labels=['zero','0-12','12-24','24-48','48-60','60+'])

    return df

def encode_and_scale(df, target_col='Churn', one_hot=True, scale=True):
    # Separate X and y
    if target_col not in df.columns:
        raise ValueError(f"{target_col} not in dataframe")
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    # Identify categorical and numeric columns
    cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    if one_hot and len(cat_cols)>0:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)

    # scale numeric columns
    scaler = None
    if scale and len(num_cols)>0:
        scaler = StandardScaler()
        X[num_cols] = scaler.fit_transform(X[num_cols])

    return X, y, scaler

def train_test_split_data(X, y, test_size=0.2, random_state=42, stratify=True):
    stratify_arg = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(X, y,
                                                        test_size=test_size,
                                                        random_state=random_state,
                                                        stratify=stratify_arg)
    return X_train, X_test, y_train, y_test

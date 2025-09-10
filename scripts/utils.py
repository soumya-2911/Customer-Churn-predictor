# scripts/utils.py
"""
Utility helpers for filepaths and simple printing
"""
import os
def ensure_dirs():
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    os.makedirs('data', exist_ok=True)

def pretty_print_metrics(metrics):
    for k,v in metrics.items():
        print(f"{k:12s}: {v}")

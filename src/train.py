import os
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

DATA_PATH = "data/supply_chain.csv"
MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

CAT_COLS = ["Type", "Shipping Mode", "Category Name", "Market", "Customer Segment"]
NUM_COLS = [
    "Days for shipment (scheduled)",
    "Order Item Quantity",
    "Order Item Product Price",
    "Order Item Discount Rate",
]
TARGET = "Late_delivery_risk"

def train():
    df = pd.read_csv(DATA_PATH, encoding="latin1")
    df = df[CAT_COLS + NUM_COLS + [TARGET]].dropna().copy()

    # Convert categoricals to pandas category dtype for LightGBM
    categories = {}
    for col in CAT_COLS:
        df[col] = df[col].astype("category")
        categories[col] = df[col].cat.categories.tolist()

    X = df[CAT_COLS + NUM_COLS]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        categorical_feature=CAT_COLS,
    )

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    print(f"ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
    print(f"PR-AUC:  {average_precision_score(y_test, probs):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    artifact = {
        "model": model,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "categories": categories,
    }
    joblib.dump(artifact, os.path.join(MODELS_DIR, "routepulse_lgbm.joblib"))
    print("Saved model artifact to models/routepulse_lgbm.joblib")

if __name__ == "__main__":
    train()
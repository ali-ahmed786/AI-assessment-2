

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    average_precision_score,
    roc_auc_score,
    f1_score,
    accuracy_score,
)


def load_and_preprocess_data(filepath: str):
    """
    Load the dataset and perform basic feature engineering.

    - Parses TransactionDate
    - Extracts Hour, DayOfWeek, Month
    - Label-encodes TransactionType and Location
    """
    print("=" * 70)
    print("STEP 1: LOADING AND PREPROCESSING DATA")
    print("=" * 70)

    df = pd.read_csv(filepath)

    print(f"\nDataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Columns: {list(df.columns)}")

    # Parse timestamp
    df["TransactionDate"] = pd.to_datetime(df["TransactionDate"])
    df["Hour"] = df["TransactionDate"].dt.hour
    df["DayOfWeek"] = df["TransactionDate"].dt.dayofweek
    df["Month"] = df["TransactionDate"].dt.month

    # Encode categorical columns
    le_type = LabelEncoder()
    df["TransactionType_encoded"] = le_type.fit_transform(df["TransactionType"])

    le_loc = LabelEncoder()
    df["Location_encoded"] = le_loc.fit_transform(df["Location"])

    print("\nTemporal and categorical features created:")
    print("  - Hour, DayOfWeek, Month")
    print("  - TransactionType_encoded, Location_encoded")

    feature_cols = [
        "Amount",
        "MerchantID",
        "TransactionType_encoded",
        "Location_encoded",
        "Hour",
        "DayOfWeek",
        "Month",
    ]

    X = df[feature_cols]
    y = df["IsFraud"]

    print("\nClass distribution:")
    print(y.value_counts())
    print(f"Fraud rate: {y.mean() * 100:.2f}%")

    return X, y, feature_cols


def split_and_scale(X, y):
    """
    Train/test split (stratified) and feature scaling.
    """
    print("\n" + "=" * 70)
    print("STEP 2: TRAIN/TEST SPLIT + SCALING")
    print("=" * 70)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
    print(f"Train fraud rate: {y_train.mean() * 100:.2f}%")
    print(f"Test fraud rate: {y_test.mean() * 100:.2f}%")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


def train_models(X_train_scaled, y_train):
    """
    Train Logistic Regression and Decision Tree classifiers.
    Both use class_weight='balanced' to deal with 1% fraud.
    """
    print("\n" + "=" * 70)
    print("STEP 3: TRAINING MODELS")
    print("=" * 70)

    # Logistic Regression
    print("\nTraining Logistic Regression...")
    lr = LogisticRegression(
        class_weight="balanced",
        solver="liblinear",
        max_iter=1000,
        random_state=42,
    )
    lr.fit(X_train_scaled, y_train)
    print("  ✓ Logistic Regression trained")

    # Decision Tree
    print("\nTraining Decision Tree...")
    dt = DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=8,
        min_samples_split=100,
        min_samples_leaf=50,
        random_state=42,
    )
    dt.fit(X_train_scaled, y_train)
    print("  ✓ Decision Tree trained")

    return lr, dt


def evaluate_model(name, model, X_test_scaled, y_test):
    """
    Compute metrics and print a clear summary.
    Returns a dict with results for later comparison.
    """
    print("\n" + "-" * 70)
    print(f"{name.upper()} – EVALUATION")
    print("-" * 70)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    ap = average_precision_score(y_test, y_prob)  # AUPRC
    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Confusion matrix print
    tn, fp, fn, tp = cm.ravel()
    print("\nConfusion matrix:")
    print(cm)
    print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    print("\nOverall metrics:")
    print(f"  Accuracy: {acc:.4f}")
    print(f"  AUPRC :   {ap:.4f}")
    print(f"  ROC AUC:  {auc:.4f}")
    print(f"  F1-score: {f1:.4f}")

    print("\nFraud class (1) metrics:")
    print(f"  Precision: {report['1']['precision']:.4f}")
    print(f"  Recall:    {report['1']['recall']:.4f}")
    print(f"  F1-score:  {report['1']['f1-score']:.4f}")

    return {
        "name": name,
        "cm": cm,
        "accuracy": acc,
        "auprc": ap,
        "roc_auc": auc,
        "f1": f1,
        "fraud_precision": report["1"]["precision"],
        "fraud_recall": report["1"]["recall"],
    }


def main():
    # 1. Load & preprocess
    X, y, feature_cols = load_and_preprocess_data("credit_card_fraud_dataset.csv")

    # 2. Split & scale
    X_train_scaled, X_test_scaled, y_train, y_test = split_and_scale(X, y)

    # 3. Train models
    lr, dt = train_models(X_train_scaled, y_train)

    # 4. Evaluate
    lr_results = evaluate_model("Logistic Regression", lr, X_test_scaled, y_test)
    dt_results = evaluate_model("Decision Tree", dt, X_test_scaled, y_test)

    # 5. Compare
    print("\n" + "=" * 70)
    print("FINAL COMPARISON SUMMARY")
    print("=" * 70)

    summary = pd.DataFrame(
        {
            "Metric": [
                "Accuracy",
                "AUPRC",
                "ROC AUC",
                "F1-score",
                "Fraud Recall",
                "Fraud Precision",
            ],
            "Logistic Regression": [
                f"{lr_results['accuracy']:.4f}",
                f"{lr_results['auprc']:.4f}",
                f"{lr_results['roc_auc']:.4f}",
                f"{lr_results['f1']:.4f}",
                f"{lr_results['fraud_recall']:.4f}",
                f"{lr_results['fraud_precision']:.4f}",
            ],
            "Decision Tree": [
                f"{dt_results['accuracy']:.4f}",
                f"{dt_results['auprc']:.4f}",
                f"{dt_results['roc_auc']:.4f}",
                f"{dt_results['f1']:.4f}",
                f"{dt_results['fraud_recall']:.4f}",
                f"{dt_results['fraud_precision']:.4f}",
            ],
        }
    )

    print("\n" + summary.to_string(index=False))

    print("\nINTERPRETATION HINTS (for your report):")
    print("  • Fraud recall is the most important metric for fraud detection.")
    print("  • Accuracy is less meaningful because the data is highly imbalanced.")
    print("  • Use this table plus confusion matrices in your Results & Discussion sections.")


if __name__ == "__main__":
    main()

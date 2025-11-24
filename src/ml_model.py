import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

from ml_features import build_ml_dataset


# =====================================================================
# 1) Fonction : entraîner tous les modèles ML
# =====================================================================

def train_all_models(
    results_path="../data/results.csv",
    models_dir="../models"
):
    print("📊 Construction du dataset ML...")
    X, y, full_df = build_ml_dataset(results_path)

    os.makedirs(models_dir, exist_ok=True)

    print("✂️ Split train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=True, random_state=42
    )

    # =====================================================
    #  Logistic Regression (baseline)
    # =====================================================
    print("\n🔵 Entraînement Logistic Regression...")
    logreg = LogisticRegression(max_iter=2000)
    logreg.fit(X_train, y_train)

    preds_lr = logreg.predict(X_test)
    acc_lr = accuracy_score(y_test, preds_lr)
    f1_lr = f1_score(y_test, preds_lr, average="macro")

    print(f"   ➤ Accuracy LR : {acc_lr:.4f}")
    print(f"   ➤ F1 macro    : {f1_lr:.4f}")

    joblib.dump(logreg, os.path.join(models_dir, "model_logreg.pkl"))

    # =====================================================
    #  Random Forest
    # =====================================================
    print("\n🟢 Entraînement Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)

    preds_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, preds_rf)
    f1_rf = f1_score(y_test, preds_rf, average="macro")

    print(f"   ➤ Accuracy RF : {acc_rf:.4f}")
    print(f"   ➤ F1 macro    : {f1_rf:.4f}")

    joblib.dump(rf, os.path.join(models_dir, "model_rf.pkl"))

    # =====================================================
    #  XGBoost Classifier (modèle final)
    # =====================================================
    print("\n🔥 Entraînement XGBoost (BEST MODEL)...")
    xgb = XGBClassifier(
        n_estimators=600,
        learning_rate=0.04,
        max_depth=7,
        subsample=0.8,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        n_jobs=-1,
        tree_method="hist"  # rapide
    )
    xgb.fit(X_train, y_train)

    preds_xgb = xgb.predict(X_test)
    acc_xgb = accuracy_score(y_test, preds_xgb)
    f1_xgb = f1_score(y_test, preds_xgb, average="macro")

    print(f"   ➤ Accuracy XGB : {acc_xgb:.4f}")
    print(f"   ➤ F1 macro     : {f1_xgb:.4f}")

    joblib.dump(xgb, os.path.join(models_dir, "model_xgb.pkl"))

    # =====================================================
    # Résumé global
    # =====================================================
    results_summary = pd.DataFrame({
        "Model": ["Logistic Regression", "Random Forest", "XGBoost"],
        "Accuracy": [acc_lr, acc_rf, acc_xgb],
        "F1_macro": [f1_lr, f1_rf, f1_xgb]
    })

    print("\n📊 Résumé des performances :")
    print(results_summary)

    summary_path = os.path.join(models_dir, "model_performance_summary.csv")
    results_summary.to_csv(summary_path, index=False)
    print(f"\n📄 Résumé sauvegardé dans : {summary_path}")

    return {
        "logreg": logreg,
        "rf": rf,
        "xgb": xgb,
        "summary": results_summary,
        "test_data": (X_test, y_test)
    }


# =====================================================================
# 2) Script exécutable
# =====================================================================

if __name__ == "__main__":
    train_all_models()

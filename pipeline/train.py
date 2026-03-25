"""Train the fraud detection model with SMOTE + XGBoost."""

import json
import os
import datetime
import numpy as np
import joblib
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTETomek
from xgboost import XGBClassifier

from config import MODEL_DIR, SCALE_POS_WEIGHT, SMOTE_TARGET_FRAUD
from pipeline.db import load_training_data, ensure_customer_index
from pipeline.features import (
    engineer_features_batch,
    save_artifacts,
    FEATURE_COLUMNS,
)
from pipeline.evaluate import full_evaluation, find_best_threshold


def train():
    print("=" * 60)
    print("FRAUD DETECTION MODEL TRAINING")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load and engineer features
    # ------------------------------------------------------------------
    print("\n[1/5] Loading data...")
    df = load_training_data()
    print(f"  Loaded {len(df)} rows  |  fraud={df['is_fraud'].sum()}")

    print("\n[2/5] Engineering features...")
    X, artifacts = engineer_features_batch(df)
    y = df["is_fraud"].astype(int).values
    save_artifacts(artifacts)
    print(f"  Features: {list(X.columns)}")
    print(f"  X shape: {X.shape}")

    # ------------------------------------------------------------------
    # 2. Cross-validation
    # ------------------------------------------------------------------
    print("\n[3/5] Cross-validation (5-fold stratified)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_proba = np.zeros(len(y))

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_val = X.iloc[train_idx].values, X.iloc[val_idx].values
        y_tr, y_val = y[train_idx], y[val_idx]

        # SMOTE oversample — only if we have enough fraud in the fold
        n_fraud_train = y_tr.sum()
        if n_fraud_train >= 2:
            target_count = min(SMOTE_TARGET_FRAUD, len(y_tr) // 2)
            smote = SMOTETomek(
                smote=SMOTE(
                    sampling_strategy={1: target_count},
                    k_neighbors=min(n_fraud_train - 1, 5),
                    random_state=42,
                ),
                random_state=42,
            )
            X_tr, y_tr = smote.fit_resample(X_tr, y_tr)

        model = XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=SCALE_POS_WEIGHT,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="aucpr",
            random_state=42,
        )
        model.fit(X_tr, y_tr, verbose=False)

        proba = model.predict_proba(X_val)[:, 1]
        oof_proba[val_idx] = proba

        fraud_in_val = y_val.sum()
        fraud_caught = (proba[y_val == 1] >= 0.3).sum()
        print(f"  Fold {fold}: val_fraud={fraud_in_val}, caught={fraud_caught}, "
              f"max_proba_fraud={proba[y_val==1].max():.3f}")

    # ------------------------------------------------------------------
    # 3. Evaluate OOF predictions
    # ------------------------------------------------------------------
    print("\n[4/5] Out-of-fold evaluation...")
    threshold = full_evaluation(y, oof_proba)

    # ------------------------------------------------------------------
    # 4. Retrain on full data and save
    # ------------------------------------------------------------------
    print("\n[5/5] Retraining on full dataset...")
    X_full = X.values
    y_full = y

    # Final model: use scale_pos_weight only (no SMOTE) to avoid
    # double-compensating for imbalance which compresses probabilities.
    final_model = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        scale_pos_weight=SCALE_POS_WEIGHT,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        random_state=42,
    )
    final_model.fit(X_full, y_full, verbose=False)

    # Verify on training data
    train_proba = final_model.predict_proba(X_full)[:, 1]
    fraud_mask = y_full == 1
    print(f"  Final model fraud probas: {train_proba[fraud_mask].tolist()}")
    print(f"  Max legit proba:          {train_proba[~fraud_mask].max():.4f}")

    # Save artifacts
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(final_model, os.path.join(MODEL_DIR, "model.joblib"))

    # Feature importance
    importances = {k: float(v) for k, v in zip(FEATURE_COLUMNS, final_model.feature_importances_)}
    sorted_imp = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    print("\n  Feature importances:")
    for name, imp in sorted_imp:
        print(f"    {name:<30} {imp:.4f}")

    # Use a practical threshold: pick from OOF analysis, but cap at 0.5
    # since the final model (no SMOTE) may have different calibration.
    practical_threshold = min(threshold, 0.5)

    metadata = {
        "trained_at": datetime.datetime.now().isoformat(),
        "n_samples": len(df),
        "n_fraud": int(y_full.sum()),
        "threshold": practical_threshold,
        "oof_threshold": threshold,
        "features": FEATURE_COLUMNS,
        "feature_importances": importances,
    }
    with open(os.path.join(MODEL_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    # Ensure DB index for fast customer lookups
    ensure_customer_index()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print(f"  Model saved to:     {MODEL_DIR}model.joblib")
    print(f"  Artifacts saved to: {MODEL_DIR}feature_artifacts.joblib")
    print(f"  Metadata saved to:  {MODEL_DIR}metadata.json")
    print(f"  Decision threshold: {practical_threshold:.3f} (OOF: {threshold:.3f})")
    print("=" * 60)


if __name__ == "__main__":
    train()

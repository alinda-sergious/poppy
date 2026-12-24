"""
Train Gradient Boosting Model for Trade Entry Prediction

Usage:
    python train_ml_model.py

Minimum recommended dataset: 500 completed trades.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix
import xgboost as xgb
import os

# Feature columns — must match trade_logger.py HEADERS and ml_predictor.py extract_features()
FEATURE_COLS = [
    # Core momentum
    'velocity', 'acceleration', 'strength', 'ema_slope',
    # Impulse candle quality
    'body_ratio', 'close_pct',
    # Boolean gates
    'volume_surge', 'volatility_expanding', 'acceptance_valid',
    # Liquidity / order flow
    'buy_pressure', 'sell_pressure', 'liq_delta', 'liq_imbalance',
    # Market structure
    'distance_to_swing', 'atr',
    # Signal grade (A=2, B=1, C=0)
    'grade',
    # Time
    'hour_norm',
    # Symbol one-hot
    'is_eur', 'is_xau', 'is_btc', 'is_gbp',
]


def load_training_data(csv_path: str):
    df = pd.read_csv(csv_path)

    # Drop pending rows
    df = df[df['outcome'] != -1].copy()

    print(f"\n=== Dataset Overview ===")
    print(f"Total completed trades : {len(df)}")
    print(f"Wins                   : {(df['outcome'] == 1).sum()}  ({(df['outcome'] == 1).mean()*100:.1f}%)")
    print(f"Losses                 : {(df['outcome'] == 0).sum()}")
    print(f"Bulk exits             : {(df['is_bulk_exit'] == 1).sum()}")
    print(f"Individual exits       : {(df['is_bulk_exit'] == 0).sum()}")

    if len(df) < 50:
        raise ValueError(f"Only {len(df)} completed trades — need at least 50 to train meaningfully.")

    # Derived features
    df['hour_norm'] = df['hour_of_day'] / 24.0
    df['is_eur']    = df['symbol'].str.contains('EUR', na=False).astype(float)
    df['is_xau']    = df['symbol'].str.contains('XAU|GOLD', na=False).astype(float)
    df['is_btc']    = df['symbol'].str.contains('BTC', na=False).astype(float)
    df['is_gbp']    = df['symbol'].str.contains('GBP', na=False).astype(float)

    # Fill any missing new columns with neutral defaults (backward compat with old CSV rows)
    for col in ['buy_pressure', 'sell_pressure', 'liq_imbalance']:
        df[col] = df[col].fillna(0.5) if col in df.columns else 0.5
    for col in ['liq_delta', 'distance_to_swing', 'atr', 'grade']:
        df[col] = df[col].fillna(0.0) if col in df.columns else 0.0

    # Sample weights: individual exits are more reliable labels
    sample_weights = np.where(df['is_bulk_exit'] == 1, 0.5, 1.0)
    print(f"Using weighted training (bulk=0.5x, individual=1.0x)")

    X = df[FEATURE_COLS].values
    y = df['outcome'].values

    return X, y, sample_weights


def train_model(X_train, y_train, X_val, y_val, w_train=None, w_val=None):
    dtrain = xgb.DMatrix(X_train, label=y_train, weight=w_train)
    dval   = xgb.DMatrix(X_val,   label=y_val,   weight=w_val)

    params = {
        'objective':        'binary:logistic',
        'eval_metric':      'auc',
        'max_depth':        5,
        'learning_rate':    0.05,
        'subsample':        0.8,
        'colsample_bytree': 0.8,
        'min_child_weight': 3,
        'seed':             42,
    }

    model = xgb.train(
        params, dtrain,
        num_boost_round=300,
        evals=[(dtrain, 'train'), (dval, 'val')],
        early_stopping_rounds=25,
        verbose_eval=25,
    )
    return model


def evaluate_model(model, X_test, y_test):
    dtest      = xgb.DMatrix(X_test)
    y_prob     = model.predict(dtest)
    y_pred     = (y_prob >= 0.5).astype(int)

    print("\n=== Model Performance ===")
    print(f"Accuracy  : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision : {precision_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"Recall    : {recall_score(y_test, y_pred, zero_division=0):.3f}")
    print(f"ROC AUC   : {roc_auc_score(y_test, y_prob):.3f}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"\nConfusion Matrix:")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")


def main():
    data_path    = "../../logs/training_data.csv"
    model_output = "../../models/entry_predictor.xgb"

    if not os.path.exists(data_path):
        print(f"ERROR: No training data at {data_path}")
        print("Let the bot run until trades close — the CSV is populated automatically.")
        return

    print("Loading training data...")
    X, y, sample_weights = load_training_data(data_path)

    print(f"\nDataset : {len(X)} samples, {X.shape[1]} features")
    print(f"Win rate: {y.mean()*100:.1f}%")

    if len(X) < 100:
        print("\nWARNING: fewer than 100 trades. Model will overfit — keep collecting data.")

    X_train, X_tmp, y_train, y_tmp, w_train, w_tmp = train_test_split(
        X, y, sample_weights, test_size=0.3, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test, w_val, _ = train_test_split(
        X_tmp, y_tmp, w_tmp, test_size=0.5, random_state=42, stratify=y_tmp
    )

    print(f"\nSplit — Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print("\nTraining XGBoost model...")
    model = train_model(X_train, y_train, X_val, y_val, w_train, w_val)

    evaluate_model(model, X_test, y_test)

    os.makedirs(os.path.dirname(os.path.abspath(model_output)), exist_ok=True)
    model.save_model(model_output)
    print(f"\n✓ Model saved → {os.path.abspath(model_output)}")

    print("\n=== Feature Importance (top 10 by gain) ===")
    importance = model.get_score(importance_type='gain')
    ranked = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
    for feat_key, score in ranked:
        idx = int(feat_key.replace('f', ''))
        name = FEATURE_COLS[idx] if idx < len(FEATURE_COLS) else feat_key
        print(f"  {name:25s}: {score:.2f}")


if __name__ == "__main__":
    main()

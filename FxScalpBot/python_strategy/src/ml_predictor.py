"""
ML Predictor for Trade Entry Quality

Loads the trained XGBoost model and scores incoming signals.
Feature order must match train_ml_model.py FEATURE_COLS exactly.
"""

import numpy as np
import logging
import os
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# Must stay in sync with train_ml_model.py FEATURE_COLS
FEATURE_COLS = [
    'velocity', 'acceleration', 'strength', 'ema_slope',
    'body_ratio', 'close_pct',
    'volume_surge', 'volatility_expanding', 'acceptance_valid',
    'buy_pressure', 'sell_pressure', 'liq_delta', 'liq_imbalance',
    'distance_to_swing', 'atr',
    'grade',
    'hour_norm',
    'is_eur', 'is_xau', 'is_btc', 'is_gbp',
]


class MLPredictor:
    def __init__(self, model_path: Optional[str] = None):
        self.model = None
        self.enabled = False
        self.confidence_threshold = 0.65  # Only trade if model is 65%+ confident

        if model_path and os.path.exists(model_path):
            self._load_model(model_path)
        else:
            logger.warning("ML model not found — predictor disabled. Train the model first.")

    def _load_model(self, path: str):
        try:
            import xgboost as xgb
            self.model = xgb.Booster()
            self.model.load_model(path)
            self.enabled = True
            logger.info(f"ML model loaded from {path}")
        except ImportError:
            logger.error("XGBoost not installed.")
        except Exception as e:
            logger.error(f"Failed to load model: {e}")

    def extract_features(self, signal: Dict[str, Any], symbol: str, current_time_ms: int) -> np.ndarray:
        """
        Extract the full feature vector from a detect_momentum() signal dict.
        Order must exactly match FEATURE_COLS.
        """
        quality   = signal.get('quality')   or {}
        liquidity = signal.get('liquidity') or {}
        swing     = signal.get('swing_levels') or {}
        direction = signal.get('direction', 0)

        hour_norm = ((current_time_ms // 3600000) % 24) / 24.0

        sym = symbol.upper()
        grade_map = {'A': 2, 'B': 1, 'C': 0}

        # Distance to structurally relevant swing level
        if direction == 1:
            distance_to_swing = swing.get('distance_to_low', 0.0)
        else:
            distance_to_swing = swing.get('distance_to_high', 0.0)

        features = [
            signal.get('velocity', 0.0),
            signal.get('acceleration', 0.0),
            signal.get('strength', 0.0),
            signal.get('ema_slope', 0.0),
            quality.get('body_ratio', 0.0),
            quality.get('close_pct', 0.5),
            1.0 if signal.get('volume_surge', False)        else 0.0,
            1.0 if signal.get('volatility_expanding', False) else 0.0,
            1.0 if signal.get('acceptance_valid', False)    else 0.0,
            liquidity.get('buy_pressure',  0.5),
            liquidity.get('sell_pressure', 0.5),
            liquidity.get('delta',         0.0),
            liquidity.get('imbalance',     0.5),
            float(distance_to_swing),
            signal.get('atr', 0.0),
            float(grade_map.get(signal.get('grade', ''), 0)),
            hour_norm,
            1.0 if 'EUR'  in sym else 0.0,
            1.0 if any(k in sym for k in ('XAU', 'GOLD')) else 0.0,
            1.0 if 'BTC'  in sym else 0.0,
            1.0 if 'GBP'  in sym else 0.0,
        ]

        return np.array(features, dtype=np.float32)

    def predict_entry_quality(self, signal: Dict[str, Any], symbol: str, current_time_ms: int) -> Dict[str, Any]:
        """
        Returns whether to trade this signal and the model's confidence.
        Falls back to allowing all trades if the model isn't loaded yet.
        """
        if not self.enabled:
            return {
                "should_trade": True,
                "confidence":   1.0,
                "reason":       "ML disabled — using rule-based only",
            }

        try:
            import xgboost as xgb
            features = self.extract_features(signal, symbol, current_time_ms)
            prob     = float(self.model.predict(xgb.DMatrix(features.reshape(1, -1)))[0])
            ok       = prob >= self.confidence_threshold
            reason   = f"ML confidence: {prob:.1%}"
            if not ok:
                reason += f" (below {self.confidence_threshold:.0%} threshold)"
            return {"should_trade": ok, "confidence": prob, "reason": reason}

        except Exception as e:
            logger.error(f"ML prediction failed: {e} — falling back to rule-based.")
            return {"should_trade": True, "confidence": 1.0, "reason": f"ML error: {e}"}


_predictor: Optional[MLPredictor] = None

def get_predictor() -> MLPredictor:
    global _predictor
    if _predictor is None:
        model_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "models", "entry_predictor.xgb"
        )
        _predictor = MLPredictor(model_path)
    return _predictor

def reload_predictor() -> MLPredictor:
    """Force reload the model from disk — call this after retraining without restarting the service."""
    global _predictor
    _predictor = None
    return get_predictor()

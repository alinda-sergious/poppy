# ML-Enhanced Entry System Implementation Guide

## Overview
Gradient boosting (XGBoost) model that predicts trade success probability before entry, filtering out low-quality signals.

## Architecture

```
Tick Data → Momentum Detector → ML Predictor → Trade Entry
                 ↓                    ↓
            Rule-based gates    Confidence score
            (6 filters)         (70%+ to trade)
```

## Implementation Steps

### Phase 1: Data Collection (2-4 weeks)

1. **Run bot in paper trading mode** to collect signals
2. **Log every signal** with features and outcome
3. **Label outcomes**:
   - 1 = Trade closed profitable (P&L > 0)
   - 0 = Trade closed at loss or breakeven

Create `logs/training_data.csv` with columns:
```csv
timestamp,symbol,velocity,acceleration,strength,ema_slope,body_ratio,close_pct,volume_surge,volatility_expanding,acceptance_valid,hour_of_day,outcome
1234567890,EURUSDm,2.5,0.3,0.8,0.0005,0.6,0.2,1,1,1,14,1
...
```

**Minimum data needed**: 500+ trades (mix of wins/losses)

### Phase 2: Model Training

1. **Install dependencies**:
```bash
pip install xgboost scikit-learn pandas
```

2. **Train model**:
```bash
cd python_strategy/src
python train_ml_model.py
```

3. **Review metrics**:
   - Target accuracy: >60%
   - Target precision: >65% (avoid false positives)
   - ROC AUC: >0.65

4. **Model saved to**: `models/entry_predictor.xgb`

### Phase 3: Integration (Already Done!)

The ML predictor is integrated into `momentum_detector.py`:
- Loads model automatically if found
- Runs after rule-based gates pass
- Rejects signals with confidence < 70%
- Falls back to rule-based if model fails

### Phase 4: Live Testing

1. **Start with high threshold** (80%) to be conservative
2. **Monitor rejection rate** - should reject 20-40% of signals
3. **Track performance** - compare ML-filtered vs unfiltered
4. **Adjust threshold** based on results

## Configuration

Edit `ml_predictor.py` to adjust:

```python
self.confidence_threshold = 0.70  # Lower = more trades, higher = more selective
```

## Features Used

The model uses 14 features:

**Signal metrics**:
- velocity, acceleration, strength
- EMA slope, body ratio, close %

**Market conditions**:
- Volume surge, volatility expanding, breakout acceptance

**Context**:
- Hour of day (normalized)
- Symbol type (EUR, XAU, BTC, GBP)

## Expected Results

With good training data:
- **Rejection rate**: 30-50% of rule-based signals
- **Win rate improvement**: +5-15%
- **Drawdown reduction**: -10-20%

## Monitoring

Watch logs for:
```
[EURUSDm] ML APPROVED signal: ML confidence: 85% (confidence=0.85)
[XAUUSDm] ML REJECTED signal: ML confidence: 45% (below 70% threshold)
```

## Troubleshooting

**Model not loading?**
- Check path: `models/entry_predictor.xgb` exists
- Install XGBoost: `pip install xgboost`

**Low accuracy?**
- Collect more data (aim for 1000+ samples)
- Balance dataset (50/50 wins/losses)
- Check feature quality (no NaN values)

**Too many rejections?**
- Lower threshold to 0.60
- Retrain with more diverse data

**Too few rejections?**
- Raise threshold to 0.80
- Check if model is overfitting

## Advanced: Hyperparameter Tuning

Edit `train_ml_model.py` params:

```python
params = {
    'max_depth': 5,           # Tree depth (3-7)
    'learning_rate': 0.05,    # Learning rate (0.01-0.1)
    'subsample': 0.8,         # Row sampling (0.6-1.0)
    'colsample_bytree': 0.8,  # Feature sampling (0.6-1.0)
}
```

Use grid search for optimal values.

## Maintenance

- **Retrain monthly** with new data
- **Monitor drift** - if win rate drops, retrain
- **Update features** as market conditions change

## Disable ML

To disable and use only rule-based:
1. Remove/rename `models/entry_predictor.xgb`
2. Bot will log "ML disabled, using rule-based only"

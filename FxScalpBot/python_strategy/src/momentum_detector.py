"""
Momentum Detector with Liquidity Analysis

Detects genuine momentum bursts using:
- Tick velocity & acceleration
- Liquidity imbalance (bid vs ask volume pressure)
- Order flow delta (buying vs selling pressure)
- EMA trend alignment
- ATR volatility filter
- Breakout acceptance

Direction is determined by combining:
  1. Price velocity direction
  2. Liquidity pressure (which side has more volume)
  3. Order flow delta (net buying/selling)

CRITICAL: This module only DETECTS momentum.
All trading decisions and risk management are in Rust.
"""

import logging
import numpy as np
from typing import List, Dict, Any

_log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────
WINDOW_TICKS          = 30     # Ticks to use for momentum window
VELOCITY_THRESHOLD    = 1.5    # Min points/sec to consider momentum
IMPULSE_BODY_RATIO    = 0.25   # Min body/range ratio
IMPULSE_CLOSE_PERCENT = 0.60   # Max pullback from edge
EMA_PERIOD            = 50     # EMA smoothing period (increased for stability on Gold/Crypto)
EMA_SLOPE_THRESHOLD   = 0.3    # Points threshold for EMA slope
ATR_PERIOD            = 20
LIQUIDITY_THRESHOLD   = 0.55   # Min imbalance ratio to confirm direction (55%)
SWING_LOOKBACK_TICKS  = 200    # Ticks to look back for swing high/low detection
SWING_PROXIMITY_ATR   = 1.2    # Max distance from swing level (as multiple of ATR)

# ── Asset Profiles ────────────────────────────────────────────────────
# volume_required: False on Gold/Crypto because brokers rarely report real tick volume
# swing_gate: False on momentum profiles — swing proximity is a reversion concept,
#             not a momentum one. Requiring price to be near a swing low to buy
#             contradicts momentum (price moving away from lows = momentum, not support bounce)
ASSET_PROFILES = {
    "FOREX":  {"volume_required": True,  "breakout_tolerance_points": 2,  "swing_gate": True},
    "CRYPTO": {"volume_required": False, "breakout_tolerance_points": 5,  "swing_gate": False},
    "METALS": {"volume_required": False, "breakout_tolerance_points": 3,  "swing_gate": False},
}

CRYPTO_KEYWORDS = ["BTC", "ETH", "XRP", "LTC", "SOL", "DOGE", "ADA", "BNB"]
METALS_KEYWORDS = ["XAU", "XAG", "GOLD", "SILVER"]


def get_asset_profile(symbol: str) -> dict:
    sym = symbol.upper()
    if any(k in sym for k in CRYPTO_KEYWORDS):
        return ASSET_PROFILES["CRYPTO"]
    if any(k in sym for k in METALS_KEYWORDS):
        return ASSET_PROFILES["METALS"]
    return ASSET_PROFILES["FOREX"]


# ── Core Calculations ─────────────────────────────────────────────────

def calculate_tick_velocity(mid_prices: np.ndarray, timestamps: np.ndarray) -> float:
    """Price velocity in points per second."""
    if len(mid_prices) < 2:
        return 0.0
    time_diff = (timestamps[-1] - timestamps[0]) / 1000.0
    if time_diff <= 0:
        return 0.0
    return (mid_prices[-1] - mid_prices[0]) / time_diff


def calculate_acceleration(mid_prices: np.ndarray, timestamps: np.ndarray) -> float:
    """Change in velocity between first and second half of window."""
    if len(mid_prices) < 10:
        return 0.0
    mid = len(mid_prices) // 2
    v1 = calculate_tick_velocity(mid_prices[:mid], timestamps[:mid])
    v2 = calculate_tick_velocity(mid_prices[mid:], timestamps[mid:])
    return v2 - v1


def calculate_ema(data: np.ndarray, period: int) -> np.ndarray:
    alpha = 2 / (period + 1)
    ema = np.zeros_like(data)
    ema[0] = data[0]
    for i in range(1, len(data)):
        ema[i] = data[i] * alpha + ema[i - 1] * (1 - alpha)
    return ema


def calculate_atr(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int) -> float:
    if len(closes) < period + 1:
        return 0.0
    tr = np.maximum(
        highs[1:] - lows[1:],
        np.maximum(abs(highs[1:] - closes[:-1]), abs(lows[1:] - closes[:-1]))
    )
    return float(np.mean(tr[-period:]))


def analyze_impulse_quality(mid_prices: np.ndarray) -> Dict[str, float]:
    """Body ratio and close location within the move."""
    high = np.max(mid_prices)
    low  = np.min(mid_prices)
    rng  = high - low
    if rng == 0:
        return {"body_ratio": 0.0, "close_pct": 0.5, "range": 0.0}
    body = abs(mid_prices[-1] - mid_prices[0])
    body_ratio = body / rng
    if mid_prices[-1] > mid_prices[0]:
        close_pct = (high - mid_prices[-1]) / rng  # 0 = at high (best for buy)
    else:
        close_pct = (mid_prices[-1] - low) / rng   # 0 = at low (best for sell)
    return {"body_ratio": body_ratio, "close_pct": close_pct, "range": rng}


def calculate_strength(velocity: float, acceleration: float) -> float:
    """Momentum strength 0.0-1.0."""
    vel_component = min(abs(velocity) / 10.0, 1.0)
    same_dir = (acceleration * velocity) > 0
    acc_component = min(abs(acceleration) / 5.0, 0.5) if same_dir else 0.0
    return min(vel_component + acc_component, 1.0)


# ── Liquidity Analysis ────────────────────────────────────────────────

def analyze_liquidity(ticks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Analyze liquidity imbalance from tick bid/ask volumes.

    Liquidity pressure:
    - High ask volume = buyers absorbing offers = bullish pressure
    - High bid volume = sellers absorbing bids = bearish pressure

    Order flow delta:
    - Each tick where ask > bid volume = buy tick
    - Each tick where bid > ask volume = sell tick
    - Delta = buy_ticks - sell_ticks (positive = net buying)

    Returns:
        {
            "buy_pressure":  float 0-1  (ask vol / total vol)
            "sell_pressure": float 0-1  (bid vol / total vol)
            "delta":         float      (net order flow, positive = buying)
            "imbalance":     float 0-1  (dominant side ratio)
            "direction":     int        (1=buy, -1=sell, 0=neutral)
            "supporting":    bool       (True if liquidity confirms momentum)
        }
    """
    bid_vols = np.array([float(t.get("bid_volume", 0.0) or 0.0) for t in ticks])
    ask_vols = np.array([float(t.get("ask_volume", 0.0) or 0.0) for t in ticks])

    total_bid = float(np.sum(bid_vols))
    total_ask = float(np.sum(ask_vols))
    total_vol = total_bid + total_ask

    # If broker reports no directional bid/ask volume, use price-action proxy
    # (never fall back both sides to scalar `volume`, which forces a 50/50 split)
    if total_vol < 1e-9:
        return _liquidity_from_price_action(ticks)

    buy_pressure  = total_ask / total_vol  # Ask volume = buyers lifting offers
    sell_pressure = total_bid / total_vol  # Bid volume = sellers hitting bids

    # Order flow delta: count buy vs sell ticks
    buy_ticks  = int(np.sum(ask_vols > bid_vols))
    sell_ticks = int(np.sum(bid_vols > ask_vols))
    total_ticks = len(ticks)
    delta = (buy_ticks - sell_ticks) / max(total_ticks, 1)

    # Dominant direction
    if buy_pressure >= LIQUIDITY_THRESHOLD:
        direction = 1
        imbalance = buy_pressure
    elif sell_pressure >= LIQUIDITY_THRESHOLD:
        direction = -1
        imbalance = sell_pressure
    else:
        direction = 0
        imbalance = max(buy_pressure, sell_pressure)

    return {
        "buy_pressure":  round(buy_pressure, 4),
        "sell_pressure": round(sell_pressure, 4),
        "delta":         round(delta, 4),
        "imbalance":     round(imbalance, 4),
        "direction":     direction,
        "total_volume":  round(total_vol, 2),
    }


def _liquidity_from_price_action(ticks: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Fallback liquidity proxy when broker reports no directional bid/ask volume.
    Uses tick-rule price direction, weighted by scalar tick volume when available.
    """
    buy_ticks = 0
    sell_ticks = 0
    buy_weight = 0.0
    sell_weight = 0.0

    for i in range(1, len(ticks)):
        prev_mid = (ticks[i-1].get("bid", 0) + ticks[i-1].get("ask", 0)) / 2
        curr_mid = (ticks[i].get("bid", 0)   + ticks[i].get("ask", 0))   / 2
        weight = float(ticks[i].get("volume", 0.0) or 0.0)
        if curr_mid > prev_mid:
            buy_ticks += 1
            buy_weight += weight
        elif curr_mid < prev_mid:
            sell_ticks += 1
            sell_weight += weight

    total_ticks = buy_ticks + sell_ticks
    if total_ticks == 0:
        return {"buy_pressure": 0.5, "sell_pressure": 0.5, "delta": 0.0,
                "imbalance": 0.5, "direction": 0, "total_volume": 0.0}

    total_weight = buy_weight + sell_weight
    if total_weight > 0.0:
        buy_pressure = buy_weight / total_weight
        sell_pressure = sell_weight / total_weight
        delta = (buy_weight - sell_weight) / total_weight
    else:
        buy_pressure = buy_ticks / total_ticks
        sell_pressure = sell_ticks / total_ticks
        delta = (buy_ticks - sell_ticks) / total_ticks

    if buy_pressure >= LIQUIDITY_THRESHOLD:
        direction = 1
    elif sell_pressure >= LIQUIDITY_THRESHOLD:
        direction = -1
    else:
        direction = 0

    return {
        "buy_pressure":  round(buy_pressure, 4),
        "sell_pressure": round(sell_pressure, 4),
        "delta":         round(delta, 4),
        "imbalance":     round(max(buy_pressure, sell_pressure), 4),
        "direction":     direction,
        "total_volume":  0.0,
    }


# ── Swing Level Analysis ──────────────────────────────────────────────

def analyze_swing_levels(ticks: List[Dict[str, Any]], atr: float) -> Dict[str, Any]:
    """
    Identify recent swing high and swing low from a larger tick window.

    A swing low  = local minimum (price dipped then recovered) → support → BUY zone
    A swing high = local maximum (price spiked then pulled back) → resistance → SELL zone

    Uses a simple pivot detection: a point is a swing low if it's lower than
    the N ticks on either side (and vice versa for swing high).

    Returns:
        {
            "swing_low":        float  (most recent swing low price)
            "swing_high":       float  (most recent swing high price)
            "near_swing_low":   bool   (current price within SWING_PROXIMITY_ATR of swing low)
            "near_swing_high":  bool   (current price within SWING_PROXIMITY_ATR of swing high)
            "distance_to_low":  float  (points away from swing low)
            "distance_to_high": float  (points away from swing high)
        }
    """
    if len(ticks) < 10 or atr <= 0:
        return {
            "swing_low": 0.0, "swing_high": 0.0,
            "near_swing_low": True, "near_swing_high": True,
            "distance_to_low": 0.0, "distance_to_high": 0.0,
        }

    mids = np.array([(t.get("bid", 0.0) + t.get("ask", 0.0)) / 2 for t in ticks])
    current_price = mids[-1]
    proximity = SWING_PROXIMITY_ATR * atr

    # Pivot window: each side must have at least this many ticks lower/higher
    pivot_n = max(3, len(mids) // 20)

    swing_lows  = []
    swing_highs = []

    for i in range(pivot_n, len(mids) - pivot_n):
        left  = mids[i - pivot_n:i]
        right = mids[i + 1:i + pivot_n + 1]
        val   = mids[i]

        if val <= np.min(left) and val <= np.min(right):
            swing_lows.append(val)
        if val >= np.max(left) and val >= np.max(right):
            swing_highs.append(val)

    # Use the most recent swing levels (last found)
    swing_low  = swing_lows[-1]  if swing_lows  else float(np.min(mids))
    swing_high = swing_highs[-1] if swing_highs else float(np.max(mids))

    dist_to_low  = abs(current_price - swing_low)
    dist_to_high = abs(current_price - swing_high)

    near_low  = dist_to_low  <= proximity
    near_high = dist_to_high <= proximity

    return {
        "swing_low":        float(round(swing_low,  6)),
        "swing_high":       float(round(swing_high, 6)),
        "near_swing_low":   bool(near_low),
        "near_swing_high":  bool(near_high),
        "distance_to_low":  float(round(dist_to_low,  6)),
        "distance_to_high": float(round(dist_to_high, 6)),
    }


# ── Main Detection ────────────────────────────────────────────────────

def detect_momentum(ticks: List[Dict[str, Any]], symbol: str = "") -> Dict[str, Any]:
    """
    Detect momentum with liquidity confirmation.

    Entry logic:
    - BUY:  velocity > 0  AND  liquidity direction = 1  (buy pressure dominant)
    - SELL: velocity < 0  AND  liquidity direction = -1 (sell pressure dominant)

    All 3 must agree: price direction, liquidity, EMA slope.
    """
    _empty = {
        "detected": False, "direction": 0, "strength": 0.0,
        "velocity": 0.0, "acceleration": 0.0, "volume_surge": False,
        "rejection_reasons": ["Not enough ticks"],
    }

    if len(ticks) < WINDOW_TICKS:
        return _empty

    profile = get_asset_profile(symbol)
    recent  = ticks[-WINDOW_TICKS:]

    bids       = np.array([t.get("bid", 0.0) for t in recent])
    asks       = np.array([t.get("ask", 0.0) for t in recent])
    timestamps = np.array([t.get("time_msc", t.get("timestamp", 0)) for t in recent])
    mid_prices = (bids + asks) / 2
    point      = ticks[0].get("point", 0.00001)

    # ── 1. Velocity & Direction ───────────────────────────────────────
    velocity     = calculate_tick_velocity(mid_prices, timestamps)
    acceleration = calculate_acceleration(mid_prices, timestamps)
    vel_threshold = VELOCITY_THRESHOLD * point
    velocity_ok  = abs(velocity) > vel_threshold
    price_dir    = 1 if velocity > 0 else -1 if velocity < 0 else 0

    # ── 2. Liquidity Analysis ─────────────────────────────────────────
    liquidity    = analyze_liquidity(recent)
    liq_dir      = liquidity["direction"]
    buy_pressure = liquidity["buy_pressure"]
    sell_pressure= liquidity["sell_pressure"]

    # Liquidity confirms direction when it agrees with price velocity
    # If broker has no volume, use price-action proxy (always passes)
    has_volume   = liquidity["total_volume"] > 0
    if has_volume:
        liq_confirms = (price_dir == 1  and liq_dir == 1) or \
                       (price_dir == -1 and liq_dir == -1)
    else:
        # No volume data: use delta as soft confirmation
        delta = liquidity["delta"]
        liq_confirms = (price_dir == 1  and delta >= 0) or \
                       (price_dir == -1 and delta <= 0)

    # ── 3. Impulse Quality ────────────────────────────────────────────
    quality      = analyze_impulse_quality(mid_prices)
    impulse_ok   = (quality["body_ratio"] >= IMPULSE_BODY_RATIO and
                    quality["close_pct"]  <= IMPULSE_CLOSE_PERCENT)

    # ── 4. EMA Slope ──────────────────────────────────────────────────
    ema          = calculate_ema(mid_prices, EMA_PERIOD)
    ema_slope    = ema[-1] - ema[-4] if len(ema) >= 4 else 0.0
    slope_thresh = EMA_SLOPE_THRESHOLD * point
    trend_ok     = (ema_slope >  slope_thresh and price_dir ==  1) or \
                   (ema_slope < -slope_thresh and price_dir == -1)

    # ── 5. ATR Volatility ─────────────────────────────────────────────
    atr_now  = calculate_atr(asks, bids, mid_prices, ATR_PERIOD)
    atr_prev = calculate_atr(asks[:-5], bids[:-5], mid_prices[:-5], ATR_PERIOD)
    vol_ok   = atr_now >= (atr_prev * 0.8) if atr_prev > 0 else True

    # ── 6. Swing Level Gate (Buy Low / Sell High) ─────────────────────
    # Only applied to FOREX — on metals/crypto momentum means price is already
    # moving away from swing levels, so requiring proximity contradicts the signal.
    swing_lookback = ticks[-SWING_LOOKBACK_TICKS:] if len(ticks) >= SWING_LOOKBACK_TICKS else ticks
    swing_levels   = analyze_swing_levels(swing_lookback, atr_now if atr_now > 0 else 1e-5)

    if not profile.get("swing_gate", True):
        swing_ok = True  # Swing gate disabled for this asset class
    elif price_dir == 1:
        swing_ok = swing_levels["near_swing_low"]    # Buying near support
    elif price_dir == -1:
        swing_ok = swing_levels["near_swing_high"]   # Selling near resistance
    else:
        swing_ok = False

    # ── 7. Breakout Acceptance ────────────────────────────────────────
    # ── 8. Breakout Acceptance ────────────────────────────────────────
    tol = profile["breakout_tolerance_points"] * point
    breakout_ok = False
    if len(mid_prices) > 2:
        last  = mid_prices[-1]
        level = mid_prices[-2]
        if price_dir ==  1: breakout_ok = last >= level - tol
        if price_dir == -1: breakout_ok = last <= level + tol

    # ── 9. Volume Gate ────────────────────────────────────────────────
    total_vols = np.array([
        float(t.get("volume", 0.0) or 0.0) or (
            float(t.get("bid_volume", 0.0) or 0.0) + float(t.get("ask_volume", 0.0) or 0.0)
        )
        for t in recent
    ])
    vol_mean_prev = np.mean(total_vols[:-5]) if len(total_vols) > 10 else 0.0
    vol_ratio    = np.mean(total_vols[-5:]) / vol_mean_prev if vol_mean_prev > 0 else 1.0
    if not profile["volume_required"] or np.sum(total_vols) == 0:
        volume_ok = True
    else:
        volume_ok = vol_ratio >= 1.0
    # ── Final Decision ────────────────────────────────────────────────
    # All gates must pass INCLUDING liquidity confirmation and swing level
    detected = (
        velocity_ok  and
        liq_confirms and
        impulse_ok   and
        trend_ok     and
        vol_ok       and
        swing_ok     and
        breakout_ok  and
        volume_ok
    )

    # Build rejection reasons
    reasons = []
    if not velocity_ok:
        reasons.append(f"Velocity too low ({abs(velocity):.6f} <= {vel_threshold:.6f})")
    if not liq_confirms:
        reasons.append(
            f"Liquidity mismatch (price_dir={price_dir}, liq_dir={liq_dir}, "
            f"buy={buy_pressure:.2f}, sell={sell_pressure:.2f})"
        )
    if not impulse_ok:
        reasons.append(f"Impulse quality failed (body={quality['body_ratio']:.2f}, close={quality['close_pct']:.2f})")
    if not trend_ok:
        reasons.append(f"EMA slope not aligned (slope={ema_slope:.6f})")
    if not swing_ok:
        level_str = f"low={swing_levels['swing_low']:.5f} dist={swing_levels['distance_to_low']:.5f}" \
                    if price_dir == 1 else \
                    f"high={swing_levels['swing_high']:.5f} dist={swing_levels['distance_to_high']:.5f}"
        reasons.append(f"Not near swing level ({level_str})")
    if not volume_ok:
        reasons.append(f"Volume insufficient (ratio={vol_ratio:.2f})")
    if not vol_ok:
        reasons.append("Volatility contracting")
    if not breakout_ok:
        reasons.append("Breakout acceptance failed")

    strength = calculate_strength(velocity, acceleration)

    signal_result = {
        "detected":            bool(detected),
        "direction":           int(price_dir),
        "strength":            float(strength),
        "velocity":            float(velocity),
        "acceleration":        float(acceleration),
        "quality":             quality,
        "ema_slope":           float(ema_slope),
        "volatility_expanding": bool(vol_ok),
        "acceptance_valid":    bool(breakout_ok),
        "volume_surge":        bool(volume_ok),
        "liquidity":           liquidity,
        "swing_levels":        swing_levels,
        "atr":                 float(atr_now),
        "rejection_reasons":   reasons,
    }

    # Grade the signal if detected
    if detected:
        signal_result["grade"] = grade_signal(signal_result)
    else:
        signal_result["grade"] = ""

    # ── Logging ───────────────────────────────────────────────────────
    if signal_result["detected"]:
        swing_ref = swing_levels['swing_low'] if price_dir == 1 else swing_levels['swing_high']
        swing_dist = swing_levels['distance_to_low'] if price_dir == 1 else swing_levels['distance_to_high']
        _log.info(
            f"[{symbol}] *** MOMENTUM DETECTED *** "
            f"dir={'BUY' if price_dir==1 else 'SELL'} "
            f"grade={signal_result['grade']} "
            f"strength={strength:.2f} "
            f"liq_buy={buy_pressure:.2f} liq_sell={sell_pressure:.2f} "
            f"delta={liquidity['delta']:+.2f} "
            f"swing_ref={swing_ref:.5f} dist={swing_dist:.5f}"
        )
    else:
        import random
        if random.random() < 0.02:
            _log.info(f"[{symbol}] REJECTED: {', '.join(reasons)}")

    return signal_result


def grade_signal(signal: Dict[str, Any]) -> str:
    """
    Grades a detected signal as A, B, or C based on conviction strength.

    A — high conviction: strong velocity, clean impulse, dominant liquidity,
        accelerating. Most likely to reach TP.
    B — moderate conviction: most factors agree but one is weak.
    C — marginal: just cleared detection thresholds. Treat with caution.

    Score breakdown (0.0 – 1.0):
      40% strength       (velocity + acceleration combined)
      25% liq imbalance  (how dominant the pressure side is)
      20% body_ratio     (impulse candle quality)
      15% acceleration   (same direction as velocity = bonus)
    """
    strength    = float(signal.get("strength", 0.0))
    liquidity   = signal.get("liquidity", {})
    imbalance   = float(liquidity.get("imbalance", 0.5))
    quality     = signal.get("quality", {})
    body_ratio  = float(quality.get("body_ratio", 0.0))
    velocity    = float(signal.get("velocity", 0.0))
    acceleration= float(signal.get("acceleration", 0.0))

    # Acceleration bonus: same direction as velocity
    acc_bonus = 1.0 if (acceleration * velocity) > 0 else 0.0

    score = (
        strength   * 0.40 +
        imbalance  * 0.25 +
        body_ratio * 0.20 +
        acc_bonus  * 0.15
    )

    if score >= 0.70:
        return "A"
    elif score >= 0.45:
        return "B"
    else:
        return "C"
    """Returns True if velocity is consistently decreasing."""
    if len(velocities) < window:
        return False
    recent = velocities[-window:]
    return all(abs(recent[i]) < abs(recent[i-1]) for i in range(1, len(recent)))


if __name__ == "__main__":
    # Test: upward momentum with buy liquidity
    ticks = [
        {
            "bid": 1.08500 + i * 0.0001,
            "ask": 1.08510 + i * 0.0001,
            "bid_volume": 10.0,
            "ask_volume": 25.0,  # More ask volume = buy pressure
            "time_msc": i * 100
        }
        for i in range(60)
    ]
    result = detect_momentum(ticks, "EURUSDm")
    print(f"BUY test: detected={result['detected']} dir={result['direction']} "
          f"liq={result['liquidity']['direction']} strength={result['strength']:.2f}")

    # Test: downward momentum with sell liquidity
    ticks_sell = [
        {
            "bid": 1.08500 - i * 0.0001,
            "ask": 1.08510 - i * 0.0001,
            "bid_volume": 25.0,  # More bid volume = sell pressure
            "ask_volume": 10.0,
            "time_msc": i * 100
        }
        for i in range(60)
    ]
    result_sell = detect_momentum(ticks_sell, "EURUSDm")
    print(f"SELL test: detected={result_sell['detected']} dir={result_sell['direction']} "
          f"liq={result_sell['liquidity']['direction']} strength={result_sell['strength']:.2f}")

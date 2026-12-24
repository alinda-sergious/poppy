"""
Vectorized Volume-Indicator Backtest matching `rust_core/src/volume_indicators.rs`
bar-for-bar.

Formulas (identical to Rust):
  - Time bars:  bucket = timestamp_ms // bar_duration_ms
  - MFM:        ((close - low) - (high - close)) / (high - low)   (0.0 if high == low)
  - A/D Line:   cumsum(mfm * volume)
  - OBV:        obv[0] = 0.0; cumsum(sign(close - prev_close) * volume)
  - EMA:        alpha = 2.0 / (period + 1.0), ema[0] = x[0],
                ema[i] = x[i] * alpha + ema[i - 1] * (1.0 - alpha)
  - Oscillator: value - ema(value, period)

No look-ahead bias: signal computed at bar `i` close governs bar `i + 1` return.

Usage:
  python backtest_volume_indicators.py --verify-rust
  python backtest_volume_indicators.py --binance BTCUSDT --interval 1m --limit 1000 --fee-bps 4
  python backtest_volume_indicators.py --csv path/to/ohlcv.csv --ema-period 20 --fee-bps 4
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import urllib.request
from typing import Dict, List, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional fallback for parity verification
    np = None  # type: ignore[assignment]


def build_time_bars(
    ticks: Sequence[Dict[str, float]],
    bar_duration_ms: int,
) -> List[Dict[str, float]]:
    """Aggregate ticks into OHLCV time bars matching Rust `BarBuilder`."""
    if bar_duration_ms <= 0:
        raise ValueError("bar_duration_ms must be > 0")

    bars: List[Dict[str, float]] = []
    active_bucket: int | None = None
    current: Dict[str, float] | None = None

    for tick in ticks:
        ts = int(tick.get("time_msc", tick.get("timestamp_ms", 0)))
        if "price" in tick:
            price = float(tick["price"])
        else:
            price = (float(tick["bid"]) + float(tick["ask"])) / 2.0
        vol = float(tick.get("volume", 0.0))

        bucket = ts // bar_duration_ms
        open_time_ms = bucket * bar_duration_ms

        if active_bucket is None:
            active_bucket = bucket
            current = {
                "open_time_ms": open_time_ms,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": vol,
            }
        elif bucket > active_bucket:
            assert current is not None
            bars.append(current)
            active_bucket = bucket
            current = {
                "open_time_ms": open_time_ms,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume": vol,
            }
        elif bucket == active_bucket:
            assert current is not None
            if price > current["high"]:
                current["high"] = price
            if price < current["low"]:
                current["low"] = price
            current["close"] = price
            current["volume"] += vol
        # Out-of-order ticks from earlier buckets are ignored (matches Rust)

    if current is not None:
        bars.append(current)
    return bars


def _ema_list(values: Sequence[float], period: int) -> List[float]:
    if not values:
        return []
    p = max(int(period), 1)
    alpha = 2.0 / (p + 1.0)
    one_minus = 1.0 - alpha
    out = [values[0]]
    prev = values[0]
    for v in values[1:]:
        prev = v * alpha + prev * one_minus
        out.append(prev)
    return out


def compute_indicators(
    bars: Sequence[Dict[str, float]],
    ema_period: int = 20,
) -> Dict[str, "np.ndarray"]:
    """
    Compute bar-for-bar A/D Line, OBV, EMAs, and oscillators.
    Uses vectorized NumPy operations for MFM, A/D, OBV, and oscillators.
    """
    if np is None:
        raise RuntimeError("numpy is required for vectorized computation. Install with: pip install numpy")

    if not bars:
        empty = np.array([], dtype=np.float64)
        return {
            k: empty
            for k in (
                "open_time_ms",
                "close",
                "volume",
                "mfm",
                "ad",
                "ad_ema",
                "ad_osc",
                "obv",
                "obv_ema",
                "obv_osc",
            )
        }

    open_time_ms = np.array([b["open_time_ms"] for b in bars], dtype=np.float64)
    high = np.array([b["high"] for b in bars], dtype=np.float64)
    low = np.array([b["low"] for b in bars], dtype=np.float64)
    close = np.array([b["close"] for b in bars], dtype=np.float64)
    volume = np.array([b["volume"] for b in bars], dtype=np.float64)

    # MFM: ((close - low) - (high - close)) / (high - low), 0.0 where high == low
    rng = high - low
    mfm = np.where(
        rng > 0.0,
        ((close - low) - (high - close)) / np.where(rng > 0.0, rng, 1.0),
        0.0,
    )
    ad = np.cumsum(mfm * volume)

    # OBV: obv[0] = 0.0, then cumsum(sign(close[i] - close[i-1]) * volume[i])
    delta_close = np.diff(close, prepend=close[0])
    obv_step = np.sign(delta_close) * volume
    obv_step[0] = 0.0
    obv = np.cumsum(obv_step)

    ad_ema = np.array(_ema_list(ad.tolist(), ema_period), dtype=np.float64)
    obv_ema = np.array(_ema_list(obv.tolist(), ema_period), dtype=np.float64)

    return {
        "open_time_ms": open_time_ms,
        "close": close,
        "volume": volume,
        "mfm": mfm,
        "ad": ad,
        "ad_ema": ad_ema,
        "ad_osc": ad - ad_ema,
        "obv": obv,
        "obv_ema": obv_ema,
        "obv_osc": obv - obv_ema,
    }


def run_vectorized_backtest(
    ind: Dict[str, "np.ndarray"],
    mode: str = "ad",
    fee_bps: float = 4.0,
    bars_per_year: float = 525_600.0,
) -> Dict[str, float]:
    """
    Vectorized close-to-close backtest comparing A/D oscillator vs. OBV oscillator.

    `fee_bps` is charged per unit of position turnover (e.g. half-spread + slippage).
    For 1m crypto bars, `bars_per_year` defaults to 365 * 24 * 60 = 525,600.
    """
    if np is None:
        raise RuntimeError("numpy is required for backtesting.")

    close = ind["close"]
    n = len(close)
    if n < 2:
        return {
            "trades": 0.0,
            "win_rate_pct": 0.0,
            "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "sharpe": 0.0,
            "profit_factor": 0.0,
            "final_equity": 1.0,
        }

    if mode == "ad":
        raw_signal = np.sign(ind["ad_osc"])
    elif mode == "obv":
        raw_signal = np.sign(ind["obv_osc"])
    elif mode == "both":
        s_ad = np.sign(ind["ad_osc"])
        s_obv = np.sign(ind["obv_osc"])
        raw_signal = np.where(s_ad == s_obv, s_ad, 0.0)
    else:
        raise ValueError(f"Unknown mode: {mode!r} (expected 'ad', 'obv', or 'both')")

    # Shift signal forward by 1 bar -> no look-ahead bias
    pos = np.zeros(n, dtype=np.float64)
    pos[1:] = raw_signal[:-1]

    bar_ret = np.zeros(n, dtype=np.float64)
    bar_ret[1:] = (close[1:] - close[:-1]) / np.where(close[:-1] != 0.0, close[:-1], 1.0)

    turnover = np.abs(np.diff(pos, prepend=0.0))
    cost = turnover * (fee_bps / 10_000.0)
    strat_ret = pos * bar_ret - cost

    equity = np.cumprod(1.0 + strat_ret)
    running_peak = np.maximum.accumulate(equity)
    drawdown = (equity - running_peak) / np.where(running_peak > 0.0, running_peak, 1.0)

    active = pos != 0.0
    active_rets = strat_ret[active]
    wins = float(np.sum(active_rets > 0.0))
    losses = float(np.sum(active_rets < 0.0))
    gross_profit = float(np.sum(active_rets[active_rets > 0.0]))
    gross_loss = float(np.abs(np.sum(active_rets[active_rets < 0.0])))

    std = float(np.std(strat_ret))
    sharpe = (float(np.mean(strat_ret)) / std) * math.sqrt(bars_per_year) if std > 1e-12 else 0.0
    trades = float(np.sum(turnover > 0.0))

    return {
        "trades": trades,
        "win_rate_pct": (wins / (wins + losses) * 100.0) if (wins + losses) > 0 else 0.0,
        "total_return_pct": (float(equity[-1]) - 1.0) * 100.0,
        "max_drawdown_pct": float(np.min(drawdown)) * 100.0,
        "sharpe": sharpe,
        "profit_factor": (gross_profit / gross_loss) if gross_loss > 0 else float("inf") if gross_profit > 0 else 0.0,
        "final_equity": float(equity[-1]),
    }


def fetch_binance_klines(
    symbol: str = "BTCUSDT",
    interval: str = "1m",
    limit: int = 1000,
) -> List[Dict[str, float]]:
    """Fetch public Binance spot OHLCV klines (no API key required)."""
    url = f"https://api.binance.com/api/v3/klines?symbol={symbol.upper()}&interval={interval}&limit={limit}"
    with urllib.request.urlopen(url, timeout=15) as resp:
        rows = json.loads(resp.read().decode("utf-8"))

    return [
        {
            "open_time_ms": int(r[0]),
            "open": float(r[1]),
            "high": float(r[2]),
            "low": float(r[3]),
            "close": float(r[4]),
            "volume": float(r[5]),
            "taker_buy_volume": float(r[9]),
        }
        for r in rows
    ]


def load_bars_csv(path: str) -> List[Dict[str, float]]:
    """Load OHLCV bars from CSV (columns: open_time_ms,open,high,low,close,volume)."""
    bars: List[Dict[str, float]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            bars.append(
                {
                    "open_time_ms": float(row.get("open_time_ms", row.get("timestamp", 0))),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                    "volume": float(row["volume"]),
                }
            )
    return bars


def verify_rust_parity() -> Tuple[bool, float]:
    """
    Compare pure-Python bar-for-bar indicator outputs against the exact
    reference series asserted in `rust_core/src/volume_indicators.rs`.
    """
    bars = [
        {"open_time_ms": 0, "open": 100.0, "high": 110.0, "low": 90.0, "close": 105.0, "volume": 10.0},
        {"open_time_ms": 60_000, "open": 105.0, "high": 108.0, "low": 100.0, "close": 100.0, "volume": 20.0},
        {"open_time_ms": 120_000, "open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0, "volume": 5.0},
        {"open_time_ms": 180_000, "open": 100.0, "high": 120.0, "low": 100.0, "close": 120.0, "volume": 15.0},
    ]
    expected = [
        {"mfm": 0.5, "ad": 5.0, "obv": 0.0, "ad_ema": 5.0, "ad_osc": 0.0, "obv_ema": 0.0, "obv_osc": 0.0},
        {"mfm": -1.0, "ad": -15.0, "obv": -20.0, "ad_ema": -5.0, "ad_osc": -10.0, "obv_ema": -10.0, "obv_osc": -10.0},
        {"mfm": 0.0, "ad": -15.0, "obv": -20.0, "ad_ema": -10.0, "ad_osc": -5.0, "obv_ema": -15.0, "obv_osc": -5.0},
        {"mfm": 1.0, "ad": 0.0, "obv": -5.0, "ad_ema": -5.0, "ad_osc": 5.0, "obv_ema": -10.0, "obv_osc": 5.0},
    ]

    if np is not None:
        ind = compute_indicators(bars, ema_period=3)
        rows = [
            {k: float(ind[k][i]) for k in expected[0].keys()}
            for i in range(len(bars))
        ]
    else:
        # Pure-Python parity fallback if numpy isn't installed
        mfm_list: List[float] = []
        ad_list: List[float] = []
        obv_list: List[float] = []
        ad = 0.0
        obv = 0.0
        prev_close = bars[0]["close"]
        for i, b in enumerate(bars):
            r = b["high"] - b["low"]
            mfm = ((b["close"] - b["low"]) - (b["high"] - b["close"])) / r if r > 0.0 else 0.0
            ad += mfm * b["volume"]
            if i > 0:
                if b["close"] > prev_close:
                    obv += b["volume"]
                elif b["close"] < prev_close:
                    obv -= b["volume"]
                prev_close = b["close"]
            mfm_list.append(mfm)
            ad_list.append(ad)
            obv_list.append(obv)
        ad_ema = _ema_list(ad_list, 3)
        obv_ema = _ema_list(obv_list, 3)
        rows = [
            {
                "mfm": mfm_list[i],
                "ad": ad_list[i],
                "obv": obv_list[i],
                "ad_ema": ad_ema[i],
                "ad_osc": ad_list[i] - ad_ema[i],
                "obv_ema": obv_ema[i],
                "obv_osc": obv_list[i] - obv_ema[i],
            }
            for i in range(len(bars))
        ]

    max_diff = 0.0
    for i, exp in enumerate(expected):
        for k, exp_v in exp.items():
            max_diff = max(max_diff, abs(rows[i][k] - exp_v))
    return max_diff < 1e-12, max_diff


def _print_comparison(results: Dict[str, Dict[str, float]]) -> None:
    print(f"\n{'Mode':<8} {'Trades':>8} {'Win%':>8} {'Ret%':>9} {'MaxDD%':>9} {'Sharpe':>8} {'PF':>7}")
    print("-" * 64)
    for mode, r in results.items():
        pf = "inf" if math.isinf(r["profit_factor"]) else f"{r['profit_factor']:.2f}"
        print(
            f"{mode:<8} {int(r['trades']):>8} {r['win_rate_pct']:>7.2f}% "
            f"{r['total_return_pct']:>8.3f}% {r['max_drawdown_pct']:>8.3f}% "
            f"{r['sharpe']:>8.2f} {pf:>7}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Vectorized A/D vs OBV backtest matching Rust bar-for-bar")
    parser.add_argument("--verify-rust", action="store_true", help="Verify parity with Rust reference values")
    parser.add_argument("--binance", type=str, default=None, help="Fetch klines from Binance (e.g. BTCUSDT)")
    parser.add_argument("--interval", type=str, default="1m", help="Binance kline interval (default: 1m)")
    parser.add_argument("--limit", type=int, default=1000, help="Binance kline limit (max 1000)")
    parser.add_argument("--csv", type=str, default=None, help="Load OHLCV bars from CSV")
    parser.add_argument("--ema-period", type=int, default=20, help="EMA period for A/D & OBV oscillators")
    parser.add_argument("--fee-bps", type=float, default=4.0, help="Fee/slippage in bps per unit turnover")
    args = parser.parse_args()

    if args.verify_rust:
        ok, max_diff = verify_rust_parity()
        print(f"Rust parity check: {'PASS' if ok else 'FAIL'} (max_abs_diff={max_diff:.3e})")
        if not ok:
            raise SystemExit(1)

    bars: List[Dict[str, float]] = []
    if args.binance:
        print(f"Fetching {args.limit} {args.interval} bars for {args.binance.upper()} from Binance...")
        bars = fetch_binance_klines(args.binance, args.interval, args.limit)
    elif args.csv:
        bars = load_bars_csv(args.csv)

    if bars:
        ind = compute_indicators(bars, ema_period=args.ema_period)
        results = {
            mode: run_vectorized_backtest(ind, mode=mode, fee_bps=args.fee_bps)
            for mode in ("ad", "obv", "both")
        }
        _print_comparison(results)
    elif not args.verify_rust:
        parser.print_help()


if __name__ == "__main__":
    main()

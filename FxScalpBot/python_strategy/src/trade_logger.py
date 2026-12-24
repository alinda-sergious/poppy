"""
Trade Logger for ML Training Data Collection

Logs every signal and its outcome to CSV for model training.
"""

import csv
import os
from datetime import datetime
from typing import Dict, Any, Optional, List
import logging

logger = logging.getLogger(__name__)

HEADERS = [
    # Identity
    'timestamp', 'symbol', 'direction',
    # Core momentum
    'velocity', 'acceleration', 'strength', 'ema_slope',
    # Impulse candle quality
    'body_ratio', 'close_pct',
    # Boolean gates (all already passed when signal fires)
    'volume_surge', 'volatility_expanding', 'acceptance_valid',
    # Liquidity / order flow
    'buy_pressure', 'sell_pressure', 'liq_delta', 'liq_imbalance',
    # Market structure
    'distance_to_swing',   # Points to nearest relevant swing level (low for buys, high for sells)
    'atr',                 # ATR at entry — volatility context
    # Signal grade
    'grade',               # A/B/C encoded as 2/1/0
    # Time
    'hour_of_day',
    # Outcome
    'individual_pnl', 'session_pnl', 'is_bulk_exit', 'outcome'
]


class TradeLogger:
    """
    Logs trade signals and outcomes for ML training.

    Session-aware: tracks if trades closed individually or as part of a bulk exit.
    """

    def __init__(self, log_path: str = "../../logs/training_data.csv"):
        self.log_path = log_path
        self.pending_trades: Dict[int, Dict] = {}
        self.session_trades: List[int] = []

        os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

        if not os.path.exists(log_path):
            self._create_csv()
            logger.info(f"Created training data log: {log_path}")

    def _create_csv(self):
        with open(self.log_path, 'w', newline='') as f:
            csv.writer(f).writerow(HEADERS)

    def log_signal(self, trade_id: int, signal: Dict[str, Any], symbol: str, timestamp_ms: int):
        """
        Log a signal when a trade opens. Outcome is filled in when it closes.

        Expects the full signal dict returned by detect_momentum(), which includes
        the nested 'liquidity', 'swing_levels', and 'quality' sub-dicts.
        """
        hour_of_day = (timestamp_ms // 3600000) % 24

        quality    = signal.get('quality') or {}
        liquidity  = signal.get('liquidity') or {}
        swing      = signal.get('swing_levels') or {}
        direction  = signal.get('direction', 0)

        # Distance to the structurally relevant swing level:
        #   buying → distance to swing LOW (support below)
        #   selling → distance to swing HIGH (resistance above)
        if direction == 1:
            distance_to_swing = swing.get('distance_to_low', 0.0)
        else:
            distance_to_swing = swing.get('distance_to_high', 0.0)

        # Grade: A=2, B=1, C=0, missing=0
        grade_map = {'A': 2, 'B': 1, 'C': 0}
        grade_num = grade_map.get(signal.get('grade', ''), 0)

        self.pending_trades[trade_id] = {
            'timestamp':           datetime.fromtimestamp(timestamp_ms / 1000).isoformat(),
            'symbol':              symbol,
            'direction':           direction,
            'velocity':            signal.get('velocity', 0.0),
            'acceleration':        signal.get('acceleration', 0.0),
            'strength':            signal.get('strength', 0.0),
            'ema_slope':           signal.get('ema_slope', 0.0),
            'body_ratio':          quality.get('body_ratio', 0.0),
            'close_pct':           quality.get('close_pct', 0.5),
            'volume_surge':        1 if signal.get('volume_surge', False) else 0,
            'volatility_expanding':1 if signal.get('volatility_expanding', False) else 0,
            'acceptance_valid':    1 if signal.get('acceptance_valid', False) else 0,
            'buy_pressure':        liquidity.get('buy_pressure', 0.5),
            'sell_pressure':       liquidity.get('sell_pressure', 0.5),
            'liq_delta':           liquidity.get('delta', 0.0),
            'liq_imbalance':       liquidity.get('imbalance', 0.5),
            'distance_to_swing':   distance_to_swing,
            'atr':                 signal.get('atr', 0.0),
            'grade':               grade_num,
            'hour_of_day':         hour_of_day,
            'individual_pnl':      0.0,
            'session_pnl':         0.0,
            'is_bulk_exit':        0,
            'outcome':             -1,  # Pending
        }

        self.session_trades.append(trade_id)
        logger.debug(f"Logged signal for trade {trade_id}: {symbol}")

    def update_outcome(self, trade_id: int, pnl: float, is_bulk_exit: bool = False):
        """
        Label a trade row once it closes at TP or SL.
        """
        if trade_id not in self.pending_trades:
            logger.warning(f"Trade {trade_id} not found in pending trades")
            return

        trade_data = self.pending_trades.pop(trade_id)
        trade_data['individual_pnl'] = pnl
        trade_data['is_bulk_exit']   = 1 if is_bulk_exit else 0

        if is_bulk_exit:
            session_pnl = sum(
                self.pending_trades[tid].get('individual_pnl', 0.0)
                for tid in self.session_trades if tid in self.pending_trades
            ) + pnl
            trade_data['session_pnl'] = session_pnl
        else:
            trade_data['session_pnl'] = pnl

        trade_data['outcome'] = 1 if pnl > 0 else 0

        try:
            with open(self.log_path, 'a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=HEADERS)
                writer.writerow(trade_data)
            label = "WIN" if pnl > 0 else "LOSS"
            suffix = " (BULK)" if is_bulk_exit else ""
            logger.info(f"Logged trade {trade_id}: {label}{suffix} P&L=${pnl:.2f}")
        except Exception as e:
            logger.error(f"Failed to log trade outcome: {e}")

    def start_new_session(self):
        self.session_trades = []
        logger.debug("Started new trading session")

    def get_stats(self) -> Dict[str, Any]:
        if not os.path.exists(self.log_path):
            return {"total": 0, "wins": 0, "losses": 0}

        try:
            import pandas as pd
            df = pd.read_csv(self.log_path)
            completed = df[df['outcome'] != -1]
            bulk       = completed[completed['is_bulk_exit'] == 1]
            individual = completed[completed['is_bulk_exit'] == 0]

            return {
                "total":            len(completed),
                "wins":             int((completed['outcome'] == 1).sum()),
                "losses":           int((completed['outcome'] == 0).sum()),
                "win_rate":         float((completed['outcome'] == 1).mean()) if len(completed) > 0 else 0.0,
                "bulk_exits":       len(bulk),
                "individual_exits": len(individual),
                "pending":          len(df[df['outcome'] == -1]),
                "avg_individual_pnl": float(completed['individual_pnl'].mean()) if len(completed) > 0 else 0.0,
            }
        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {"error": str(e)}


_logger: Optional[TradeLogger] = None

def get_trade_logger() -> TradeLogger:
    global _logger
    if _logger is None:
        _logger = TradeLogger()
    return _logger


if __name__ == "__main__":
    import os
    tl = TradeLogger("_test_trade_logger.csv")
    sig = {
        'direction': 1, 'velocity': 2.5, 'acceleration': 0.3,
        'strength': 0.8, 'ema_slope': 0.0005, 'grade': 'A', 'atr': 0.0012,
        'quality':   {'body_ratio': 0.6, 'close_pct': 0.2},
        'liquidity': {'buy_pressure': 0.65, 'sell_pressure': 0.35, 'delta': 0.3, 'imbalance': 0.65},
        'swing_levels': {'distance_to_low': 0.0005, 'distance_to_high': 0.002,
                         'swing_low': 1.0800, 'swing_high': 1.0850},
        'volume_surge': True, 'volatility_expanding': True, 'acceptance_valid': True,
    }
    tl.log_signal(1, sig, "EURUSDm", 1700000000000)
    tl.update_outcome(1, 15.50)
    print(tl.get_stats())
    os.remove("_test_trade_logger.csv")

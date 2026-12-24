"""
Populate ML Training Data from MT5 Deal History

Pulls all closed deals from MT5 history and writes them to the training CSV.
Run this standalone — no Rust needed.

Usage:
    python populate_training_data.py
    python populate_training_data.py --days 7   # Last 7 days (default: 30)
"""

import os
import sys
import csv
import argparse
from datetime import datetime, timedelta

import MetaTrader5 as mt5
from mt5_connector import MT5Connector

CSV_PATH = "../../logs/training_data.csv"

HEADERS = [
    'timestamp', 'symbol', 'direction',
    'velocity', 'acceleration', 'strength', 'ema_slope',
    'body_ratio', 'close_pct',
    'volume_surge', 'volatility_expanding', 'acceptance_valid',
    'buy_pressure', 'sell_pressure', 'liq_delta', 'liq_imbalance',
    'distance_to_swing', 'atr', 'grade',
    'hour_of_day', 'individual_pnl', 'session_pnl', 'is_bulk_exit', 'outcome'
]


def ensure_csv(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not os.path.exists(path):
        with open(path, 'w', newline='') as f:
            csv.writer(f).writerow(HEADERS)
        print(f"Created: {path}")


def load_existing_timestamps(path: str) -> set:
    """Avoid duplicates by collecting already-logged timestamps."""
    existing = set()
    if not os.path.exists(path):
        return existing
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            existing.add(row.get('timestamp', ''))
    return existing


def fetch_closed_deals(days: int):
    """
    Fetch all closed position deals from MT5 history.
    Returns list of dicts with symbol, direction, open_time, close_time, pnl.
    """
    date_from = datetime.now() - timedelta(days=days)
    date_to   = datetime.now()

    deals = mt5.history_deals_get(date_from, date_to)
    if deals is None or len(deals) == 0:
        print(f"No deals found in last {days} days.")
        return []

    # Group deals by position_id to reconstruct open+close pairs
    positions = {}
    for d in deals:
        pid = d.position_id
        if pid not in positions:
            positions[pid] = []
        positions[pid].append(d)

    results = []
    for pid, deal_list in positions.items():
        # Entry deal: type IN (0=buy, 1=sell entry)
        # Exit deal:  type OUT
        entries = [d for d in deal_list if d.entry == mt5.DEAL_ENTRY_IN]
        exits   = [d for d in deal_list if d.entry == mt5.DEAL_ENTRY_OUT]

        if not entries or not exits:
            continue  # Skip incomplete pairs (still open)

        entry = entries[0]
        exit_ = exits[-1]  # Last exit (handles partial closes)

        # Total realized P&L for this position
        total_pnl = sum(d.profit for d in exits)

        direction = 1 if entry.type == mt5.ORDER_TYPE_BUY else -1

        results.append({
            'position_id': pid,
            'symbol':      entry.symbol,
            'direction':   direction,
            'open_time':   datetime.fromtimestamp(entry.time),
            'close_time':  datetime.fromtimestamp(exit_.time),
            'pnl':         total_pnl,
            'volume':      entry.volume,
        })

    return results


def build_row(trade: dict) -> dict:
    """
    Build a CSV row from a closed MT5 trade.
    Signal features are unknown (trade was manual), so we use neutral defaults.
    The important fields are: symbol, direction, pnl, outcome, timestamp.
    """
    ts  = trade['open_time']
    pnl = trade['pnl']

    return {
        'timestamp':            ts.isoformat(),
        'symbol':               trade['symbol'],
        'direction':            trade['direction'],
        # Signal features unknown — neutral defaults
        'velocity':             0.0,
        'acceleration':         0.0,
        'strength':             0.0,
        'ema_slope':            0.0,
        'body_ratio':           0.0,
        'close_pct':            0.5,
        'volume_surge':         0,
        'volatility_expanding': 0,
        'acceptance_valid':     0,
        # Liquidity — neutral defaults
        'buy_pressure':         0.5,
        'sell_pressure':        0.5,
        'liq_delta':            0.0,
        'liq_imbalance':        0.5,
        # Market structure — unknown
        'distance_to_swing':    0.0,
        'atr':                  0.0,
        'grade':                0,
        'hour_of_day':          ts.hour,
        'individual_pnl':       round(pnl, 4),
        'session_pnl':          round(pnl, 4),
        'is_bulk_exit':         0,
        'outcome':              1 if pnl > 0 else 0,
    }


def main():
    parser = argparse.ArgumentParser(description="Populate ML training data from MT5 history")
    parser.add_argument('--days', type=int, default=30, help='How many days back to fetch (default: 30)')
    args = parser.parse_args()

    # Connect to MT5
    connector = MT5Connector()
    if not connector.connect():
        print("ERROR: Could not connect to MT5.")
        sys.exit(1)

    ensure_csv(CSV_PATH)
    existing = load_existing_timestamps(CSV_PATH)

    print(f"Fetching closed deals from last {args.days} days...")
    trades = fetch_closed_deals(args.days)
    print(f"Found {len(trades)} closed positions.")

    new_rows = 0
    skipped  = 0

    with open(CSV_PATH, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        for trade in trades:
            row = build_row(trade)
            if row['timestamp'] in existing:
                skipped += 1
                continue
            writer.writerow(row)
            new_rows += 1

    connector.disconnect()

    print(f"\nDone.")
    print(f"  Added:   {new_rows} new rows")
    print(f"  Skipped: {skipped} duplicates")
    print(f"  CSV:     {os.path.abspath(CSV_PATH)}")

    if new_rows > 0:
        print(f"\nRun check_training_data.py to see updated stats.")


if __name__ == "__main__":
    main()

"""
Quick diagnostic to check available symbols on your MT5 broker
"""
import MetaTrader5 as mt5
from mt5_connector import MT5Connector

connector = MT5Connector()
if not connector.connect():
    print("Failed to connect to MT5")
    exit(1)

print("\n=== Checking configured symbols ===")
configured_symbols = ["EURUSDm", "XAUUSDm", "XAGUSDm", "BTCUSDm", "GBPUSDm", "ETHUSDm"]

for symbol in configured_symbols:
    tick = connector.get_last_tick(symbol)
    if tick:
        print(f"✓ {symbol}: bid={tick['bid']}, ask={tick['ask']}")
    else:
        print(f"✗ {symbol}: NOT FOUND")

print("\n=== Searching for similar symbols ===")
all_symbols = mt5.symbols_get()
if all_symbols:
    # Look for EUR, XAU, BTC, ETH, GBP, XAG
    keywords = ["EUR", "XAU", "BTC", "ETH", "GBP", "XAG"]
    for keyword in keywords:
        matches = [s.name for s in all_symbols if keyword in s.name.upper()]
        if matches:
            print(f"\n{keyword} symbols found: {', '.join(matches[:10])}")  # Show first 10

connector.disconnect()

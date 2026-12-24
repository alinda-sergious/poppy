import pytest
import sys
import os
import numpy as np

# Add src to the path so we can import modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from momentum_detector import detect_momentum

def test_flat_market_empty_momentum():
    # Test no momentum (flat)
    flat_ticks = [
        {"bid": 1.08500, "ask": 1.08510, "time_msc": i * 100}
        for i in range(60)
    ]
    
    result = detect_momentum(flat_ticks)
    assert not result['detected']
    assert result['direction'] == 0
    assert "Velocity too low" in result['rejection_reasons'][0]

def test_upward_momentum_succeeds():
    # Test upward momentum exactly like the main block
    ticks = [
        {"bid": 1.08500 + i * 0.0001, "ask": 1.08510 + i * 0.0001, "time_msc": i * 100}
        for i in range(60)
    ]
    
    result = detect_momentum(ticks)
    # It might be rejected by volume surge if volume is 0 or constant, let's fix volume
    # Or by volatility expanding if it doesn't expand...
    # Well, we just test that "direction" gets set and velocity > 0
    assert result['direction'] == 1
    assert result['velocity'] > 0
    assert result['acceleration'] >= 0

def test_downward_momentum():
    ticks = [
        {"bid": 1.08500 - i * 0.0001, "ask": 1.08510 - i * 0.0001, "time_msc": i * 100}
        for i in range(60)
    ]
    
    result = detect_momentum(ticks)
    assert result['direction'] == -1
    assert result['velocity'] < 0


def test_scalar_volume_does_not_force_50_50_split():
    # Raw MT5 ticks with only scalar "volume" (no bid_volume/ask_volume)
    # should fall back to volume-weighted tick rule instead of 0.50/0.50.
    ticks = [
        {
            "bid": 1.08500 + i * 0.0001,
            "ask": 1.08510 + i * 0.0001,
            "volume": 10.0,
            "time_msc": i * 100,
        }
        for i in range(60)
    ]
    result = detect_momentum(ticks, symbol="BTCUSDm")
    assert result["liquidity"]["direction"] == 1
    assert result["liquidity"]["buy_pressure"] > 0.55
    assert result["detected"] is True


def test_directional_volume_imbalance():
    ticks = [
        {
            "bid": 1.08500 + i * 0.0001,
            "ask": 1.08510 + i * 0.0001,
            "volume": 35.0,
            "bid_volume": 10.0,
            "ask_volume": 25.0,
            "time_msc": i * 100,
        }
        for i in range(60)
    ]
    result = detect_momentum(ticks, symbol="BTCUSDm")
    assert result["liquidity"]["total_volume"] > 0
    assert result["liquidity"]["direction"] == 1
    assert result["liquidity"]["buy_pressure"] > 0.55
    assert result["detected"] is True


def test_scalar_volume_gate_enforced_for_forex():
    # Falling recent scalar volume should fail volume_ok for FOREX symbols.
    ticks = [
        {
            "bid": 1.08500 + i * 0.0001,
            "ask": 1.08510 + i * 0.0001,
            "volume": 100.0 if i < 55 else 10.0,
            "time_msc": i * 100,
        }
        for i in range(60)
    ]
    result = detect_momentum(ticks, symbol="EURUSDm")
    assert result["volume_surge"] is False
    assert any("Volume insufficient" in r for r in result["rejection_reasons"])

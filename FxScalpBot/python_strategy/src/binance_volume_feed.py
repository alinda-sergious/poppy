"""
Real-time Binance @aggTrade volume feed for crypto CFDs (e.g., BTCUSDm, ETHUSDm).

Attaches real executed trade volume and aggressor direction (buyer vs. seller)
to MT5 ticks without overriding MT5's execution bid/ask prices.

Binance aggTrade field mapping:
  - m == False (taker BUY / buyer lifted ask)  -> ask_volume += q
  - m == True  (taker SELL / seller hit bid)   -> bid_volume += q
  - volume += q
"""

import asyncio
import json
import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

# Default MT5 -> Binance lowercase symbol map
DEFAULT_SYMBOL_MAP: Dict[str, str] = {
    "BTCUSDm": "btcusdt",
    "BTCUSD": "btcusdt",
    "BTCUSDT": "btcusdt",
    "ETHUSDm": "ethusdt",
    "ETHUSD": "ethusdt",
    "ETHUSDT": "ethusdt",
    "SOLUSDm": "solusdt",
    "XRPUSDm": "xrpusdt",
}

SPOT_WS_ENDPOINTS = [
    "wss://stream.binance.com:9443/stream?streams=",
    "wss://data-stream.binance.vision/stream?streams=",
]
FUTURES_WS_ENDPOINT = "wss://fstream.binance.com/stream?streams="


@dataclass
class _SymbolAccumulator:
    volume: float = 0.0
    bid_volume: float = 0.0
    ask_volume: float = 0.0
    trade_count: int = 0
    cvd: float = 0.0
    last_price: float = 0.0
    last_trade_msc: int = 0
    last_recv_mono: float = 0.0


def map_mt5_to_binance(symbol: str, symbol_map: Optional[Dict[str, str]] = None) -> Optional[str]:
    """Return lowercase Binance symbol (e.g. 'btcusdt') for an MT5 symbol, or None."""
    mapping = symbol_map if symbol_map is not None else DEFAULT_SYMBOL_MAP
    if symbol in mapping:
        return mapping[symbol].lower()
    upper = symbol.upper()
    for k, v in mapping.items():
        if k.upper() == upper:
            return v.lower()
    return None


class BinanceVolumeFeed:
    """
    Background WebSocket client that accumulates real Binance @aggTrade volume
    between MT5 tick polls.

    Call `drain_volume(mt5_symbol)` whenever a new MT5 tick is published to get
    the executed volume since the previous tick and reset the delta bucket.
    """

    def __init__(
        self,
        mt5_symbols: Iterable[str],
        *,
        market: str = "spot",
        symbol_map: Optional[Dict[str, str]] = None,
        stale_after_ms: int = 5000,
    ):
        self._stale_after_ms = stale_after_ms
        self._market = market.lower()
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        # Build bidirectional lookup: binance_lower -> list of mt5 symbols
        self._binance_to_mt5: Dict[str, List[str]] = {}
        self._accumulators: Dict[str, _SymbolAccumulator] = {}

        for mt5_sym in mt5_symbols:
            bn_sym = map_mt5_to_binance(mt5_sym, symbol_map)
            if bn_sym:
                self._binance_to_mt5.setdefault(bn_sym, []).append(mt5_sym)
                self._accumulators[mt5_sym] = _SymbolAccumulator()

        self.tracked_symbols: List[str] = list(self._accumulators.keys())

    @property
    def endpoints(self) -> List[str]:
        streams = "/".join(f"{bn}@aggTrade" for bn in sorted(self._binance_to_mt5.keys()))
        if self._market == "futures":
            return [FUTURES_WS_ENDPOINT + streams]
        return [base + streams for base in SPOT_WS_ENDPOINTS]

    def start(self) -> bool:
        """Start the background WebSocket listener. Returns False if disabled/unavailable."""
        if not self._binance_to_mt5:
            logger.info("BinanceVolumeFeed: no mapped crypto symbols to stream.")
            return False

        try:
            import websockets  # noqa: F401
        except ImportError:
            logger.warning(
                "BinanceVolumeFeed disabled: 'websockets' package not installed. "
                "Install with: pip install websockets"
            )
            return False

        if self._running:
            return True

        self._stop_event.clear()
        self._running = True
        self._thread = threading.Thread(
            target=self._run_thread,
            name="BinanceVolumeFeed",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "BinanceVolumeFeed started for %s (market=%s)",
            self.tracked_symbols,
            self._market,
        )
        return True

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def ingest_agg_trade(self, msg: Dict) -> bool:
        """
        Process a single Binance aggTrade payload (unwrapped `data` dict or
        combined stream dict `{"stream": ..., "data": ...}`).

        Returns True if the message matched a tracked symbol and was ingested.
        """
        data = msg.get("data", msg) if isinstance(msg, dict) else None
        if not isinstance(data, dict):
            return False
        bn_sym = str(data.get("s", "")).lower()
        mt5_syms = self._binance_to_mt5.get(bn_sym)
        if not mt5_syms:
            return False

        try:
            qty = float(data["q"])
            price = float(data["p"])
            trade_msc = int(data["T"])
            is_buyer_maker = bool(data["m"])
        except (KeyError, TypeError, ValueError):
            return False

        if qty <= 0.0:
            return False

        now_mono = time.monotonic()
        with self._lock:
            for mt5_sym in mt5_syms:
                acc = self._accumulators[mt5_sym]
                acc.volume += qty
                if is_buyer_maker:
                    # Seller hit the resting bid -> sell aggressor
                    acc.bid_volume += qty
                    acc.cvd -= qty
                else:
                    # Buyer lifted the resting ask -> buy aggressor
                    acc.ask_volume += qty
                    acc.cvd += qty
                acc.trade_count += 1
                acc.last_price = price
                acc.last_trade_msc = trade_msc
                acc.last_recv_mono = now_mono
        return True

    def drain_volume(self, mt5_symbol: str) -> Optional[Dict[str, float]]:
        """
        Atomically return and reset accumulated volume for `mt5_symbol`.

        Returns None if the symbol is not tracked or has not received any Binance
        trades yet.
        """
        with self._lock:
            acc = self._accumulators.get(mt5_symbol)
            if acc is None or acc.last_recv_mono == 0.0:
                return None

            age_ms = (time.monotonic() - acc.last_recv_mono) * 1000.0
            snapshot = {
                "volume": acc.volume,
                "bid_volume": acc.bid_volume,
                "ask_volume": acc.ask_volume,
                "trade_count": acc.trade_count,
                "cvd": acc.cvd,
                "binance_price": acc.last_price,
                "binance_time_msc": acc.last_trade_msc,
                "stale": age_ms > self._stale_after_ms,
            }
            # Reset bucket counters (keep cumulative cvd and last_* metadata)
            acc.volume = 0.0
            acc.bid_volume = 0.0
            acc.ask_volume = 0.0
            acc.trade_count = 0
            return snapshot

    def _run_thread(self) -> None:
        try:
            asyncio.run(self._ws_loop())
        except Exception as exc:
            logger.error("BinanceVolumeFeed thread exited: %s", exc)

    async def _ws_loop(self) -> None:
        import websockets

        endpoints = self.endpoints
        ep_idx = 0
        backoff = 1.0

        while self._running and not self._stop_event.is_set():
            url = endpoints[ep_idx % len(endpoints)]
            try:
                logger.info("BinanceVolumeFeed connecting to %s", url)
                async with websockets.connect(url, ping_interval=20, ping_timeout=20) as ws:
                    logger.info("BinanceVolumeFeed connected.")
                    backoff = 1.0
                    while self._running and not self._stop_event.is_set():
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                        except asyncio.TimeoutError:
                            continue
                        try:
                            msg = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        self.ingest_agg_trade(msg)
            except Exception as exc:
                logger.warning(
                    "BinanceVolumeFeed disconnected from %s: %s (retrying in %.1fs)",
                    url,
                    exc,
                    backoff,
                )
                ep_idx += 1
                # Wait with early exit on stop()
                end_time = time.monotonic() + backoff
                while time.monotonic() < end_time and self._running and not self._stop_event.is_set():
                    await asyncio.sleep(0.2)
                backoff = min(backoff * 2.0, 30.0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    feed = BinanceVolumeFeed(["BTCUSDm"])
    if feed.start():
        try:
            while True:
                time.sleep(1.0)
                vol = feed.drain_volume("BTCUSDm")
                if vol:
                    print(vol)
        except KeyboardInterrupt:
            feed.stop()

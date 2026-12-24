//! Bar-level Volume Indicators (A/D Line & OBV)
//!
//! Designed to match `python_strategy/src/backtest_volume_indicators.py` bar-for-bar:
//! - Time bars: bucket = `timestamp_ms / bar_duration_ms`, price = mid `(bid + ask) / 2.0`.
//! - A/D Line:  `mfm = ((close - low) - (high - close)) / (high - low)` (0.0 if `high == low`),
//!              `ad[i] = ad[i - 1] + mfm * volume`.
//! - OBV:       `obv[0] = 0.0`, then `+= volume` if `close > prev_close`,
//!              `-= volume` if `close < prev_close`, else unchanged.
//! - EMA:       `alpha = 2.0 / (period + 1.0)`, `ema[0] = x[0]`,
//!              `ema[i] = x[i] * alpha + ema[i - 1] * (1.0 - alpha)`.
//! - Oscillator:`osc[i] = value[i] - ema[i]`.

use serde::{Deserialize, Serialize};

/// Indicator selection for confirmation / comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VolumeIndicatorKind {
    AdLine,
    Obv,
}

/// Completed OHLCV time bar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Bar {
    pub open_time_ms: u64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    pub volume: f64,
}

/// Indicator snapshot emitted when a bar closes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VolumeSnapshot {
    pub open_time_ms: u64,
    pub close: f64,
    pub volume: f64,
    pub mfm: f64,
    pub ad: f64,
    pub ad_ema: f64,
    pub ad_osc: f64,
    pub obv: f64,
    pub obv_ema: f64,
    pub obv_osc: f64,
}

/// Aggregates streaming ticks into fixed-duration OHLCV time bars.
#[derive(Debug, Clone)]
pub struct BarBuilder {
    bar_duration_ms: u64,
    current_bucket: Option<u64>,
    current: Option<Bar>,
}

impl BarBuilder {
    pub fn new(bar_duration_ms: u64) -> Self {
        assert!(bar_duration_ms > 0, "bar_duration_ms must be > 0");
        Self {
            bar_duration_ms,
            current_bucket: None,
            current: None,
        }
    }

    /// Push a tick (`timestamp_ms`, `price`, `volume`).
    /// Returns `Some(closed_bar)` when the tick opens a new time bucket.
    pub fn push(&mut self, timestamp_ms: u64, price: f64, volume: f64) -> Option<Bar> {
        let bucket = timestamp_ms / self.bar_duration_ms;
        let open_time_ms = bucket * self.bar_duration_ms;

        match self.current_bucket {
            None => {
                self.current_bucket = Some(bucket);
                self.current = Some(Bar {
                    open_time_ms,
                    open: price,
                    high: price,
                    low: price,
                    close: price,
                    volume,
                });
                None
            }
            Some(active_bucket) if bucket > active_bucket => {
                let closed = self.current.take();
                self.current_bucket = Some(bucket);
                self.current = Some(Bar {
                    open_time_ms,
                    open: price,
                    high: price,
                    low: price,
                    close: price,
                    volume,
                });
                closed
            }
            Some(active_bucket) if bucket == active_bucket => {
                if let Some(bar) = &mut self.current {
                    if price > bar.high {
                        bar.high = price;
                    }
                    if price < bar.low {
                        bar.low = price;
                    }
                    bar.close = price;
                    bar.volume += volume;
                }
                None
            }
            // Out-of-order tick from an earlier bucket — ignore to preserve bar determinism
            Some(_) => None,
        }
    }

    /// Flush the in-progress bar (e.g., at shutdown or end of replay).
    pub fn flush(&mut self) -> Option<Bar> {
        self.current_bucket = None;
        self.current.take()
    }
}

/// Money Flow Multiplier in `[-1.0, 1.0]`. Returns `0.0` when `high == low`.
#[inline]
pub fn money_flow_multiplier(high: f64, low: f64, close: f64) -> f64 {
    let range = high - low;
    if range > 0.0 {
        ((close - low) - (high - close)) / range
    } else {
        0.0
    }
}

/// Streaming calculator for A/D Line, OBV, and their EMA oscillators.
#[derive(Debug, Clone)]
pub struct VolumeIndicators {
    ema_period: usize,
    alpha: f64,
    initialized: bool,
    prev_close: f64,
    ad: f64,
    ad_ema: f64,
    obv: f64,
    obv_ema: f64,
    last: Option<VolumeSnapshot>,
}

impl VolumeIndicators {
    pub fn new(ema_period: usize) -> Self {
        let period = ema_period.max(1);
        Self {
            ema_period: period,
            alpha: 2.0 / (period as f64 + 1.0),
            initialized: false,
            prev_close: 0.0,
            ad: 0.0,
            ad_ema: 0.0,
            obv: 0.0,
            obv_ema: 0.0,
            last: None,
        }
    }

    pub fn ema_period(&self) -> usize {
        self.ema_period
    }

    pub fn last_snapshot(&self) -> Option<VolumeSnapshot> {
        self.last
    }

    /// Update indicators with one completed bar and return its snapshot.
    pub fn update_bar(&mut self, bar: &Bar) -> VolumeSnapshot {
        let mfm = money_flow_multiplier(bar.high, bar.low, bar.close);
        let mfv = mfm * bar.volume;

        if !self.initialized {
            self.ad = mfv;
            self.ad_ema = self.ad;
            self.obv = 0.0;
            self.obv_ema = 0.0;
            self.prev_close = bar.close;
            self.initialized = true;
        } else {
            self.ad += mfv;
            self.ad_ema = self.ad * self.alpha + self.ad_ema * (1.0 - self.alpha);

            if bar.close > self.prev_close {
                self.obv += bar.volume;
            } else if bar.close < self.prev_close {
                self.obv -= bar.volume;
            }
            self.obv_ema = self.obv * self.alpha + self.obv_ema * (1.0 - self.alpha);
            self.prev_close = bar.close;
        }

        let snapshot = VolumeSnapshot {
            open_time_ms: bar.open_time_ms,
            close: bar.close,
            volume: bar.volume,
            mfm,
            ad: self.ad,
            ad_ema: self.ad_ema,
            ad_osc: self.ad - self.ad_ema,
            obv: self.obv,
            obv_ema: self.obv_ema,
            obv_osc: self.obv - self.obv_ema,
        };
        self.last = Some(snapshot);
        snapshot
    }

    /// Returns true if the selected indicator oscillator agrees with `direction`
    /// (`1` = long, `-1` = short).
    pub fn confirms_direction(&self, direction: i8, kind: VolumeIndicatorKind) -> bool {
        let Some(snap) = self.last else {
            return false;
        };
        let osc = match kind {
            VolumeIndicatorKind::AdLine => snap.ad_osc,
            VolumeIndicatorKind::Obv => snap.obv_osc,
        };
        (direction > 0 && osc > 0.0) || (direction < 0 && osc < 0.0)
    }

    /// Batch helper: compute full snapshot series for a slice of bars.
    pub fn compute_series(bars: &[Bar], ema_period: usize) -> Vec<VolumeSnapshot> {
        let mut calc = Self::new(ema_period);
        bars.iter().map(|b| calc.update_bar(b)).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bar(open_time_ms: u64, open: f64, high: f64, low: f64, close: f64, volume: f64) -> Bar {
        Bar {
            open_time_ms,
            open,
            high,
            low,
            close,
            volume,
        }
    }

    #[test]
    fn test_ad_and_obv_match_reference_values() {
        let bars = vec![
            bar(0, 100.0, 110.0, 90.0, 105.0, 10.0),      // mfm = 0.5, ad = 5.0, obv = 0.0
            bar(60_000, 105.0, 108.0, 100.0, 100.0, 20.0), // mfm = -1.0, ad = -15.0, obv = -20.0
            bar(120_000, 100.0, 100.0, 100.0, 100.0, 5.0), // flat range: mfm = 0.0, ad = -15.0, obv = -20.0
            bar(180_000, 100.0, 120.0, 100.0, 120.0, 15.0),// mfm = 1.0, ad = 0.0, obv = -5.0
        ];

        let snaps = VolumeIndicators::compute_series(&bars, 3);
        assert_eq!(snaps.len(), 4);

        assert!((snaps[0].mfm - 0.5).abs() < 1e-12);
        assert!((snaps[0].ad - 5.0).abs() < 1e-12);
        assert!((snaps[0].obv - 0.0).abs() < 1e-12);

        assert!((snaps[1].mfm - (-1.0)).abs() < 1e-12);
        assert!((snaps[1].ad - (-15.0)).abs() < 1e-12);
        assert!((snaps[1].obv - (-20.0)).abs() < 1e-12);
        assert!((snaps[1].ad_ema - (-5.0)).abs() < 1e-12);
        assert!((snaps[1].ad_osc - (-10.0)).abs() < 1e-12);
        assert!((snaps[1].obv_ema - (-10.0)).abs() < 1e-12);
        assert!((snaps[1].obv_osc - (-10.0)).abs() < 1e-12);

        assert!((snaps[2].mfm - 0.0).abs() < 1e-12);
        assert!((snaps[2].ad - (-15.0)).abs() < 1e-12);
        assert!((snaps[2].obv - (-20.0)).abs() < 1e-12);

        assert!((snaps[3].mfm - 1.0).abs() < 1e-12);
        assert!((snaps[3].ad - 0.0).abs() < 1e-12);
        assert!((snaps[3].obv - (-5.0)).abs() < 1e-12);
        assert!((snaps[3].ad_osc - 5.0).abs() < 1e-12);
        assert!((snaps[3].obv_osc - 5.0).abs() < 1e-12);
    }

    #[test]
    fn test_bar_builder_aggregates_time_buckets() {
        let mut builder = BarBuilder::new(60_000);
        assert!(builder.push(10_000, 100.0, 1.5).is_none());
        assert!(builder.push(25_000, 104.0, 2.0).is_none());
        assert!(builder.push(59_999, 98.0, 0.5).is_none());

        let closed = builder.push(60_000, 101.0, 3.0).expect("should close first bar");
        assert_eq!(closed.open_time_ms, 0);
        assert!((closed.open - 100.0).abs() < 1e-12);
        assert!((closed.high - 104.0).abs() < 1e-12);
        assert!((closed.low - 98.0).abs() < 1e-12);
        assert!((closed.close - 98.0).abs() < 1e-12);
        assert!((closed.volume - 4.0).abs() < 1e-12);

        let last = builder.flush().expect("flush second bar");
        assert_eq!(last.open_time_ms, 60_000);
        assert!((last.volume - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_confirms_direction() {
        let bars = vec![
            bar(0, 100.0, 110.0, 90.0, 100.0, 10.0),
            bar(60_000, 100.0, 115.0, 99.0, 114.0, 25.0),
        ];
        let mut vi = VolumeIndicators::new(3);
        for b in &bars {
            vi.update_bar(b);
        }
        assert!(vi.confirms_direction(1, VolumeIndicatorKind::AdLine));
        assert!(!vi.confirms_direction(-1, VolumeIndicatorKind::AdLine));
        assert!(vi.confirms_direction(1, VolumeIndicatorKind::Obv));
        assert!(!vi.confirms_direction(-1, VolumeIndicatorKind::Obv));
    }
}

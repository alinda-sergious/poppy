use std::sync::{Arc, RwLock};
use tracing::{info, warn, error};

use fx_scalp_core::{
    AppState, TradingState, Direction, StateEvent, Account, TradingRun,
    bridge_client::BridgeClient
};

/// Iterates over all active trades and updates their state machine based on market conditions,
/// risk parameters, and bridge actions (order execution, position closure).
/// When `trading_paused` is true, trades already in Qualifying or EntryReady are rejected
/// immediately — only open positions are managed to their TP/SL.
pub fn update_active_trades(app_state: &Arc<RwLock<AppState>>, bridge: &mut BridgeClient, trading_paused: bool) {
    let (trade_count, risk_enforcer) = {
        if let Ok(state) = app_state.read() {
            (state.active_trades.len(), state.risk_enforcer.clone())
        } else {
            error!("Poisoned RwLock on app_state during management start");
            (0, app_state.read().unwrap().risk_enforcer.clone())
        }
    };
    
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64;
    
    // Check for externally closed positions (manual closes on MT5)
    // Collect tickets to check first, then query bridge outside the lock
    let open_tickets: Vec<(usize, u64, String)> = {
        if let Ok(state) = app_state.read() {
            state.active_trades.iter().enumerate()
                .filter_map(|(i, t)| {
                    if let TradingState::PositionOpen { ticket, .. } = t.state_machine.current_state() {
                        // Only check every ~5s: use trade id as a simple stagger
                        let check_due = (now / 5000) % 10 == (t.id % 10);
                        if check_due && ticket > 0 {
                            Some((i, ticket, t.symbol.clone()))
                        } else { None }
                    } else { None }
                })
                .collect()
        } else { vec![] }
    };

    for (i, ticket, symbol) in open_tickets {
        let params = serde_json::json!({ "ticket": ticket });
        if let Ok(resp) = bridge.request("check_position", Some(params)) {
            if let Some(data) = resp.get("data") {
                let still_open = data.get("open").and_then(|v| v.as_bool()).unwrap_or(true);
                if !still_open {
                    let realized_pnl = data.get("pnl").and_then(|v| v.as_f64()).unwrap_or(0.0);
                    info!(symbol = %symbol, ticket = ticket, pnl = realized_pnl, "Position closed by MT5 (TP/SL hit)");

                    // Capture trade_id before the write lock so we can log outside it
                    let trade_id_for_log = {
                        if let Ok(s) = app_state.read() {
                            s.active_trades.get(i).map(|t| t.id)
                        } else { None }
                    };

                    if let Ok(mut state) = app_state.write() {
                        if let Some(trade) = state.active_trades.get_mut(i) {
                            if let Some(run) = &mut trade.active_run {
                                run.update_price(run.entry_price, realized_pnl, now);
                            }
                            let _ = trade.state_machine.process_event(StateEvent::PositionClosed);
                        }
                        // Accumulate into daily P&L immediately
                        state.daily_pnl += realized_pnl;
                    }

                    // Log outcome to Python for ML dataset — this is the TP/SL path
                    if let Some(tid) = trade_id_for_log {
                        let log_params = serde_json::json!({ "trade_id": tid, "pnl": realized_pnl });
                        if let Err(e) = bridge.request("log_trade_outcome", Some(log_params)) {
                            warn!(trade_id = tid, pnl = realized_pnl, error = %e, "Failed to log TP/SL outcome to Python");
                        }
                    }
                }
            }
        }
    }
    
    for i in 0..trade_count {
         // Extract Trade State & Market Data
         let (current_trade_state, tick_info, account_snapshot, trade_symbol, trade_id) = {
            if let Ok(state) = app_state.read() {
                if i >= state.active_trades.len() { break; } 
            
                // Copy account params first to avoid borrow conflicts
                let balance = state.account_balance;
                let equity = state.account_equity;
                let daily_pnl = state.daily_pnl;
                let open_positions = state.open_positions_count;

                let trade = &state.active_trades[i];
                let symbol = trade.symbol.clone();
                let t_id = trade.id;
                let tm = trade.state_machine.current_state().clone();
                
                let (tick, spread, avg_spread, latency) = if let Some(buf) = state.tick_ingestion.get_buffer(&symbol) {
                     (
                        buf.latest(1).first().map(|t| (*t).clone()), 
                        buf.current_spread().unwrap_or(0.0), 
                        buf.average_spread(), 
                        buf.current_latency_ms().unwrap_or(0)
                    )
                } else { (None, 0.0, 0.0, 0) };
                
                // Build Account snapshot for RiskEnforcer
                let acc = Account {
                    balance,
                    equity,
                    daily_pnl,
                    open_positions,
                    current_spread: spread,
                    avg_spread,
                    current_latency_ms: latency as u64,
                };
                
                (tm, tick, acc, symbol, t_id)
            } else {
                error!("Poisoned RwLock on app_state during trade processing");
                break;
            }
         };

         // Process State Logic and accumulate events
         let next_event: Option<StateEvent> = match current_trade_state {
             TradingState::Qualifying { signal_type, .. } => {
                 // If trading is paused (daily loss limit hit), reject all pending entries immediately
                 if trading_paused {
                     warn!(symbol = %trade_symbol, "Trading paused — rejecting queued entry");
                     Some(StateEvent::FiltersReject)
                 } else {
                 // Check Risk Enforcer
                 if tick_info.is_some() {
                    let state = app_state.read().unwrap();
                    // FIX: Exclude self from symbol count to prevent off-by-one veto loop.
                    // Also only count trades that are actually in PositionOpen state.
                    let sym_count = state.active_trades.iter().filter(|t| {
                        t.symbol == trade_symbol 
                        && t.id != trade_id
                        && matches!(t.state_machine.current_state(), TradingState::PositionOpen { .. } | TradingState::Exiting { .. } | TradingState::EntryReady { .. })
                    }).count() as u32;
                    
                    // Pyramiding P&L check
                    let symbol_unrealized_pnl: f64 = state.active_trades.iter()
                        .filter(|t| t.symbol == trade_symbol && t.id != trade_id)
                        .filter_map(|t| t.active_run.as_ref())
                        .map(|r| r.total_pnl())
                        .sum();
                    
                    // LOSS GUARD: If existing trades on this symbol are underwater, block new entries
                    if sym_count > 0 && symbol_unrealized_pnl < 0.0 {
                        warn!(symbol = %trade_symbol, pnl = symbol_unrealized_pnl, "Entry blocked: existing trades are in loss");
                        Some(StateEvent::FiltersReject)
                    } else {
                    let is_pyramiding_profitable = symbol_unrealized_pnl > 5.0; // $5 profit threshold
                    
                    match risk_enforcer.can_enter(&trade_symbol, &account_snapshot, sym_count, is_pyramiding_profitable) {
                        Ok(_) => {
                            // Use symbol-specific fixed SL if configured (e.g. Gold = 600 points),
                            // otherwise derive from spread/latency as before.
                            let sl_pips = if let Some(fixed_sl) = risk_enforcer.get_sl_pips(&trade_symbol) {
                                fixed_sl
                            } else {
                                let avg_spread = account_snapshot.avg_spread;
                                let base_min_sl = if account_snapshot.current_spread > 0.0 { avg_spread * 8.0 } else { 20.0 };
                                let mut sl = match account_snapshot.current_latency_ms {
                                    l if l > 100 => base_min_sl * 2.0,
                                    _ => base_min_sl,
                                };
                                sl = sl.max(if avg_spread > 5.0 { 100.0 } else { 30.0 });
                                if signal_type == fx_scalp_core::state_machine::SignalType::Reversion {
                                    sl *= 1.2;
                                }
                                sl
                            };

                            let lots = risk_enforcer.calculate_initial_lots(account_snapshot.equity);
                            Some(StateEvent::FiltersPass { lots, sl_pips })
                        }
                        Err(veto) => {
                            warn!(symbol = %trade_symbol, reason = ?veto, "Entry vetoed");
                            Some(StateEvent::FiltersReject)
                        }
                    }
                    } // End of LOSS GUARD else block
                 } else {
                    Some(StateEvent::FiltersReject)
                 }
                 } // End of trading_paused else block
             },
             TradingState::EntryReady { direction, calculated_lots, sl_pips, .. } => {
                 // If trading is paused, cancel any queued entry orders immediately
                 if trading_paused {
                     warn!(symbol = %trade_symbol, "Trading paused — cancelling queued order");
                     Some(StateEvent::OrderTimeout)
                 } else {
                 // GUARD: If an async order is already in flight, do NOT re-send
                 {
                     if let Ok(state) = app_state.read() {
                         if let Some(trade) = state.active_trades.get(i) {
                             if trade.pending_req_id.is_some() {
                                 // Async execution in progress — skip until result arrives via PULL
                                 continue;
                             }
                         }
                     }
                 }

                 // Trade in signal direction: Long signal → buy, Short signal → sell
                 let side = if direction == Direction::Long { "buy" } else { "sell" };
                 let (multiplier, bid, ask) = if let Some(t) = tick_info {
                     (t.pip_multiplier(), t.bid, t.ask)
                 } else { (1.0, 0.0, 0.0) };

                 // Use symbol-specific TP if configured, otherwise default to 2x SL
                 let tp_pips = risk_enforcer.get_tp_pips(&trade_symbol).unwrap_or(sl_pips * 2.0);

                 // Normal SL/TP placement:
                 // Long: entry at ask, SL below (sl_pips), TP above (tp_pips)
                 // Short: entry at bid, SL above (sl_pips), TP below (tp_pips)
                 let (sl, tp) = if direction == Direction::Long {
                     (ask - (sl_pips / multiplier), ask + (tp_pips / multiplier))
                 } else {
                     (bid + (sl_pips / multiplier), bid - (tp_pips / multiplier))
                 };
                 
                 let params = serde_json::json!({
                     "symbol": trade_symbol, "type": side, "volume": calculated_lots, 
                     "slippage": 10, "sl": sl, "tp": tp
                 });
                 
                 info!(symbol = %trade_symbol, "Executing Order...");
                 match bridge.request("execute_order", Some(params)) {
                      Ok(resp) => {
                          let status = resp.get("status").and_then(|s| s.as_str()).unwrap_or("");
                          
                          if status == "pending" {
                              // ASYNC: Python accepted, execution happening in background.
                              // Store the req_id so we can match the async result later.
                              let req_id = resp.get("req_id").and_then(|r| r.as_str()).map(|s| s.to_string());
                              if let Ok(mut state) = app_state.write() {
                                  if let Some(trade) = state.active_trades.get_mut(i) {
                                      trade.pending_req_id = req_id;
                                  }
                              }
                              info!(symbol = %trade_symbol, "Order submitted async — waiting for fill via PULL");
                              // Stay in EntryReady — the async result processor in main.rs will fire OrderFilled
                              None
                          } else if status == "ok" {
                              // Synchronous fill (fallback / direct response)
                              if let Some(data) = resp.get("data") {
                                  let price = data.get("price").and_then(|p| p.as_f64());
                                  let ticket = data.get("ticket").and_then(|t| t.as_u64());
                                  if let (Some(price), Some(ticket)) = (price, ticket) {
                                      // Read grade from the active trade
                                      let grade = if let Ok(s) = app_state.read() {
                                          s.active_trades.get(i).map(|t| t.signal_grade.clone()).unwrap_or_default()
                                      } else { String::new() };
                                      info!(symbol = %trade_symbol, ticket = ticket, price = price, grade = %grade, "Order executed");
                                      Some(StateEvent::OrderFilled { price, ticket })
                                  } else {
                                      error!(symbol = %trade_symbol, "execute_order returned ok but missing price/ticket in data");
                                      Some(StateEvent::OrderTimeout)
                                  }
                              } else {
                                  error!(symbol = %trade_symbol, "execute_order returned ok but no data object");
                                  Some(StateEvent::OrderTimeout)
                              }
                          } else {
                              let msg = resp.get("message").and_then(|m| m.as_str()).unwrap_or("unknown");
                              let code = resp.get("code").and_then(|c| c.as_i64()).unwrap_or(-1);
                              error!(symbol = %trade_symbol, code = code, message = msg, "Order rejected by MT5");
                              // Record cooldown to prevent infinite retry loop
                              if let Ok(mut state) = app_state.write() {
                                  let cooldown_until = now + 30_000; // 30 second cooldown
                                  state.execution_cooldowns.insert(trade_symbol.clone(), cooldown_until);
                                  warn!(symbol = %trade_symbol, cooldown_secs = 30, "Execution cooldown activated after rejection");
                              }
                              Some(StateEvent::OrderTimeout)
                          }
                     }
                     Err(e) => {
                         error!(symbol = %trade_symbol, error = %e, "Bridge request failed for execute_order");
                         // Record cooldown to prevent infinite retry loop
                         if let Ok(mut state) = app_state.write() {
                             let cooldown_until = now + 30_000; // 30 second cooldown
                             state.execution_cooldowns.insert(trade_symbol.clone(), cooldown_until);
                             warn!(symbol = %trade_symbol, cooldown_secs = 30, "Execution cooldown activated after bridge error");
                         }
                         Some(StateEvent::OrderTimeout)
                     }
                 }
                 } // End of trading_paused else block
             },
             TradingState::PositionOpen { .. } => None,
             TradingState::Exiting { direction, lots, ticket, .. } => {
                  // GUARD: If an async close is already in flight, do NOT re-send
                  {
                      if let Ok(state) = app_state.read() {
                          if let Some(trade) = state.active_trades.get(i) {
                              if trade.pending_req_id.is_some() {
                                  continue;
                              }
                          }
                      }
                  }

                  // Close in the opposite direction of the entry:
                  // Long (opened with buy) → close by selling
                  // Short (opened with sell) → close by buying
                  let side = if direction == Direction::Long { "sell" } else { "buy" };
                  let params = serde_json::json!({ 
                      "symbol": trade_symbol, 
                      "type": side, 
                      "volume": lots, 
                      "ticket": ticket 
                  }); 
                  
                  match bridge.request("close_position", Some(params)) {
                     Ok(resp) => {
                         let status = resp.get("status").and_then(|s| s.as_str()).unwrap_or("");
                         if status == "pending" {
                             // ASYNC: Close submitted to background thread
                             let req_id = resp.get("req_id").and_then(|r| r.as_str()).map(|s| s.to_string());
                             if let Ok(mut state) = app_state.write() {
                                 if let Some(trade) = state.active_trades.get_mut(i) {
                                     trade.pending_req_id = req_id;
                                 }
                             }
                             info!(symbol = %trade_symbol, "Close submitted async — waiting for confirmation");
                             None // Stay in Exiting, async result processor will fire PositionClosed
                         } else if status == "ok" {
                             info!(symbol = %trade_symbol, "Position closed successfully");
                             Some(StateEvent::PositionClosed)
                         } else {
                             let msg = resp.get("message").and_then(|m| m.as_str()).unwrap_or("unknown");
                             error!(symbol = %trade_symbol, message = msg, "Close position rejected by MT5, forcing Idle");
                             Some(StateEvent::PositionClosed)
                         }
                     }
                     Err(e) => {
                         error!(symbol = %trade_symbol, error = %e, "Bridge request failed for close_position");
                         Some(StateEvent::PositionClosed)
                     }
                 }
             },
             TradingState::Cooldown { until_ms } => {
                 if now >= until_ms { Some(StateEvent::CooldownComplete) } else { None }
             },
             _ => None
         };

         // APPLY EVENTS TO STATE MACHINE
         if let Some(event) = next_event {
             if let Ok(mut state) = app_state.write() {
                 if let Some(trade) = state.active_trades.get_mut(i) {
                     let _ = trade.state_machine.process_event(event);
                 }
             } else {
                 error!("Poisoned RwLock on app_state during event application");
             }
         }
         
         // Special Handling for PositionOpen Updates (Runs every loop for active positions)
         if let Ok(mut state_guard) = app_state.write() {
             let state = &mut *state_guard;
             let tick_ingestion = &state.tick_ingestion;
             let active_trades = &mut state.active_trades;
             
             if let Some(trade) = active_trades.get_mut(i) {
                 if let TradingState::PositionOpen { direction, entry_price, current_lots, sl_pips, tp_pips, entry_time_ms, .. } = trade.state_machine.current_state() {
                    // Ensure Run Exists
                    if trade.active_run.is_none() {
                        trade.active_run = Some(TradingRun::new(trade.symbol.clone(), entry_price, current_lots, entry_time_ms, sl_pips, tp_pips));
                    }
                    
                    // Update Run with latest price and check exits
                    if let Some(run) = &mut trade.active_run {
                         if let Some(buf) = tick_ingestion.get_buffer(&trade.symbol) {
                            if let Some(tick) = buf.latest(1).first() {
                                let current_price = if direction == Direction::Long { tick.bid } else { tick.ask };
                                let multiplier = tick.pip_multiplier();
                                let pips = if direction == Direction::Long { (current_price - entry_price) * multiplier } else { (entry_price - current_price) * multiplier };
                                let pnl = if tick.point > 0.0 {
                                    ((current_price - entry_price) / tick.point).abs() * tick.tick_value * current_lots * pips.signum()
                                } else { pips * current_lots * 10.0 };
                                
                                run.update_price(current_price, pnl, now);
                                
                                // CHECK EXITS
                                let fixed_tp = {
                                    if let Ok(s) = app_state.read() {
                                        s.config.exit.take_profit_pips
                                    } else { 15.0 }
                                };
                                if pips >= fixed_tp {
                                    info!(
                                        symbol = %trade.symbol, pips = pips, tp = fixed_tp, pnl = pnl,
                                        "*** TAKE PROFIT HIT (+{:.1} pips) *** Closing position", pips
                                    );
                                    let _ = trade.state_machine.process_event(StateEvent::TakeProfitHit);
                                } else if pips <= -(sl_pips * 3.0) {
                                    // EMERGENCY HARD STOP: 3x normal SL — account protection override
                                    warn!(
                                        symbol = %trade.symbol, pips = pips, emergency_sl = -(sl_pips * 3.0), pnl = pnl,
                                        "*** EMERGENCY STOP *** Drawdown too deep, force-closing to protect account"
                                    );
                                    let _ = trade.state_machine.process_event(StateEvent::StopLossHit);
                                } else if pips > 0.0 {
                                    // Only consider early exits if trade is currently profitable
                                    if risk_enforcer.check_reversal(run, multiplier) {
                                        info!(
                                            symbol = %trade.symbol, pips = pips, pnl = pnl,
                                            "Reversal detected while profitable — locking in gains"
                                        );
                                        let _ = trade.state_machine.process_event(StateEvent::ReversalDetected);
                                    } else if risk_enforcer.check_stall(run, now) {
                                        info!(
                                            symbol = %trade.symbol, pips = pips, pnl = pnl,
                                            "Stall detected while profitable — locking in gains"
                                        );
                                        let _ = trade.state_machine.process_event(StateEvent::StallTimeout);
                                    }
                                }
                                // If pips <= 0 but above emergency: hold the trade, wait for recovery
                            }
                         }
                    }
                 }
             }
         }
    }
}

/// Cleans up completed trades (Idle state) and accumulates their realized P&L.
/// Also notifies Python via bridge so ML training data gets outcome labels.
pub fn cleanup_completed_trades(app_state: &Arc<RwLock<AppState>>, bridge: &mut BridgeClient) {
    if let Ok(mut state) = app_state.write() {
        let mut realized_pnl = 0.0;
        for t in &state.active_trades {
            if let TradingState::Idle = t.state_machine.current_state() {
                if let Some(run) = &t.active_run {
                    let realized = run.total_pnl();
                    realized_pnl += realized;
                    
                    // Log to the trade journal
                    state.trade_journal.log_trade(t, fx_scalp_core::state_machine::ExitReason::TakeProfitHit);

                    info!(id = t.id, symbol = %t.symbol, realized_pnl = realized, "Trade cycle complete. Realized P&L calculated.");
                } else {
                    info!(id = t.id, symbol = %t.symbol, "Trade cycle complete without filling.");
                }
            }
        }
        state.daily_pnl += realized_pnl;
        
        // Collect outcomes to send AFTER releasing the write lock
        let outcomes: Vec<(u64, f64)> = state.active_trades.iter()
            .filter(|t| matches!(t.state_machine.current_state(), TradingState::Idle))
            .filter_map(|t| t.active_run.as_ref().map(|run| (t.id, run.total_pnl())))
            .collect();

        state.active_trades.retain(|t| !matches!(t.state_machine.current_state(), TradingState::Idle));
        
        // Drop write lock before calling bridge
        drop(state);
        
        // Notify Python of each outcome so ML training CSV gets populated
        for (trade_id, pnl) in outcomes {
            let params = serde_json::json!({ "trade_id": trade_id, "pnl": pnl });
            if let Err(e) = bridge.request("log_trade_outcome", Some(params)) {
                warn!(trade_id = trade_id, pnl = pnl, error = %e, "Failed to log trade outcome to Python");
            }
        }
    } else {
        error!("Poisoned RwLock during cleanup phase");
    }
}

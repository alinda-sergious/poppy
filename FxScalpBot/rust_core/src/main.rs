mod scanner;
mod trade_manager;

use std::sync::{Arc, RwLock};
use std::thread;
use std::time::Duration;
use tracing::{info, warn, error};

use fx_scalp_core::{
    AppConfig, AppState, bridge_client::{BridgeClient, BridgeMessage}
};

fn load_config() -> AppConfig {
    // Try multiple possible config paths
    let possible_paths = [
        "../config/risk_limits.toml",
        "config/risk_limits.toml",
        "./config/risk_limits.toml",
        "../../config/risk_limits.toml",
    ];
    
    for config_path in &possible_paths {
        match std::fs::read_to_string(config_path) {
            Ok(content) => {
                match toml::from_str(&content) {
                    Ok(config) => {
                        info!("Successfully loaded config from {}", config_path);
                        return config;
                    }
                    Err(e) => {
                        error!("Failed to parse config file at {}: {}. Trying next path.", config_path, e);
                    }
                }
            }
            Err(_) => {
                // File not found at this path, try next
                continue;
            }
        }
    }
    
    info!("Config file not found at any expected location. Using defaults.");
    AppConfig::default()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt::init();
    
    info!("FxScalpBot starting...");
    info!("Design: Conservative momentum scalping");
    info!("Mode: Capital preservation first");
    
    let config = load_config();
    info!(?config, "Configuration loaded");
    
    let initial_balance = 10000.0; 
    let app_state = Arc::new(RwLock::new(AppState::new(config, initial_balance)));
    
    // Connect to Python Bridge via ZeroMQ
    let bridge_addr = "127.0.0.1";
    let (mut bridge, bridge_rx) = match BridgeClient::connect(bridge_addr) {
        Ok(b) => b,
        Err(e) => {
            error!("Failed to connect to TradingService at {}: {}", bridge_addr, e);
            error!("Ensure python_strategy/src/trading_service.py is running.");
            return Ok(());
        }
    };

    // Give ZMQ sockets time to connect
    thread::sleep(Duration::from_millis(500));

    // Initial Account Sync
    if let Ok(data) = bridge.request("get_account", None) {
        let mut state = app_state.write().unwrap();
        if let Some(balance) = data.get("balance").and_then(|v| v.as_f64()) {
            state.account_balance = balance;
        }
        if let Some(equity) = data.get("equity").and_then(|v| v.as_f64()) {
            state.account_equity = equity;
        }
    }

    {
        let state = app_state.read().unwrap();
        info!(
            daily_limit_pct = state.config.account.daily_loss_limit_pct,
            max_scales = state.config.scaling.max_scales,
            symbols = ?state.config.market.symbols,
            "System initialized and listening for ticks"
        );
    }
    
    let mut last_heartbeat = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    // When true: no new trades are opened, but open trades run to TP/SL and
    // their outcomes are still sent to Python for dataset accumulation.
    let mut trading_paused = false;
    
    loop {
        // 0. Heartbeat
        let current_secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
        if current_secs - last_heartbeat >= 30 {
            last_heartbeat = current_secs;
            let state = app_state.read().unwrap();
            info!(
                balance = state.account_balance,
                equity = state.account_equity,
                daily_pnl = state.daily_pnl,
                open_positions = state.open_positions_count,
                active_trades = state.active_trades.len(),
                paused = trading_paused,
                "Heartbeat Status"
            );
        }

        // 1. Check Global Kill Switch (manual stop / broker disconnect / etc.)
        //    Daily loss limit no longer triggers a hard exit — it sets trading_paused instead.
        let kill_active = {
            let state = app_state.read().unwrap();

            if state.kill_switch.is_active() {
                error!(
                    reason = ?state.kill_switch.get_reason(),
                    "Kill switch active - trading halted"
                );
                return Ok(());
            }

            // Check daily loss limit and pause (not kill) if breached.
            if !trading_paused {
                let daily_limit = state.account_balance * state.config.account.daily_loss_limit_pct;
                if state.daily_pnl < -daily_limit {
                    warn!(
                        daily_pnl = state.daily_pnl,
                        limit = -daily_limit,
                        "Daily loss limit reached — pausing new trades. \
                         Open positions will run to TP/SL and report outcomes to Python."
                    );
                    // We set trading_paused outside the read lock to avoid a borrow clash.
                    drop(state);
                    trading_paused = true;
                }
            }

            app_state.read().unwrap().kill_switch.is_active()
        };

        if kill_active { break; }
        
        // 2. Process Bridge Messages (Ticks & Account)
        while let Ok(msg) = bridge_rx.try_recv() {
            let mut state = app_state.write().unwrap();
            match msg {
                BridgeMessage::Tick { data } => {
                    if let Ok(mut tick_data) = serde_json::from_value::<fx_scalp_core::Tick>(data) {
                        tick_data.received_at_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64;
                        let _ = state.tick_ingestion.process_tick(tick_data);
                    }
                }
                BridgeMessage::Account { data } => {
                    if let Some(balance) = data.get("balance").and_then(|v| v.as_f64()) { state.account_balance = balance; }
                    if let Some(equity) = data.get("equity").and_then(|v| v.as_f64()) { state.account_equity = equity; }
                    if let Some(count) = data.get("positions_count").and_then(|v| v.as_u64()) { state.open_positions_count = count as u32; }
                    // Sync daily_pnl from real MT5 profit so kill switch uses accurate numbers
                    if let Some(profit) = data.get("profit").and_then(|v| v.as_f64()) { state.daily_pnl = profit; }
                    let balance = state.account_balance;
                    state.risk_enforcer.update_daily_limit(balance);
                }
            }
        }

        let _now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_millis() as u64;

        // 2b. Process Async Execution Results (from ZMQ PULL socket)
        while let Ok(result) = bridge.async_result_rx.try_recv() {
            let req_id = result.req_id.clone();
            let mut state = app_state.write().unwrap();
            
            // Deferred cooldown insertion (to avoid double mutable borrow)
            let mut cooldown_symbol: Option<String> = None;
            
            // Find the trade that owns this req_id
            if let Some(trade) = state.active_trades.iter_mut().find(|t| {
                t.pending_req_id.as_deref() == Some(&req_id)
            }) {
                trade.pending_req_id = None; // Clear pending marker
                let is_closing = matches!(trade.state_machine.current_state(), fx_scalp_core::TradingState::Exiting { .. });
                
                if result.status == "ok" {
                    if is_closing {
                        // This was an async close_position result
                        info!(symbol = %trade.symbol, "Async position close confirmed");
                        let _ = trade.state_machine.process_event(fx_scalp_core::StateEvent::PositionClosed);
                    } else if let Some(data) = &result.data {
                        // This was an async execute_order result (OrderFilled)
                        let price = data.get("price").and_then(|p| p.as_f64());
                        let ticket = data.get("ticket").and_then(|t| t.as_u64());
                        if let (Some(price), Some(ticket)) = (price, ticket) {
                            let grade = trade.signal_grade.clone();
                            info!(
                                symbol = %trade.symbol, ticket = ticket, price = price, grade = %grade,
                                "Order executed (async)"
                            );
                            let _ = trade.state_machine.process_event(
                                fx_scalp_core::StateEvent::OrderFilled { price, ticket }
                            );
                        } else {
                            error!(symbol = %trade.symbol, "Async fill missing price/ticket");
                            let _ = trade.state_machine.process_event(fx_scalp_core::StateEvent::OrderTimeout);
                        }
                    }
                } else {
                    let msg = result.message.as_deref().unwrap_or("unknown");
                    if is_closing {
                        error!(symbol = %trade.symbol, message = msg, "Async close failed — forcing closed");
                        let _ = trade.state_machine.process_event(fx_scalp_core::StateEvent::PositionClosed);
                    } else {
                        error!(symbol = %trade.symbol, message = msg, "Async execution failed");
                        let _ = trade.state_machine.process_event(fx_scalp_core::StateEvent::OrderTimeout);
                        cooldown_symbol = Some(trade.symbol.clone());
                    }
                }
            } else {
                warn!(req_id = %req_id, "Received async result for unknown trade");
            }
            
            // Apply deferred cooldown (borrow on active_trades is now released)
            if let Some(sym) = cooldown_symbol {
                let cooldown_until = _now + 30_000;
                state.execution_cooldowns.insert(sym, cooldown_until);
            }
        }

        // 3. SCANNING PHASE — skipped while paused (daily loss limit reached)
        if !trading_paused {
            scanner::scan_for_opportunities(&app_state, &mut bridge);
        }

        // 4. MANAGEMENT PHASE — always runs: open trades must reach TP/SL
        trade_manager::update_active_trades(&app_state, &mut bridge, trading_paused);

        // 5. CLEANUP PHASE — always runs: closed trade outcomes flow to Python
        trade_manager::cleanup_completed_trades(&app_state, &mut bridge);
        
        thread::sleep(Duration::from_millis(20));
    }
    
    info!("FxScalpBot shutdown complete");
    Ok(())
}

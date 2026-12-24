# Bulk Profit Target Feature

## Overview
Automatically closes ALL open positions when total daily profit reaches a specified percentage of account balance.

## Configuration

Edit `config/risk_limits.toml`:

```toml
[account]
bulk_profit_target_pct = 0.35  # Close all trades at 35% profit
```

## How It Works

1. **Continuous Monitoring**: Every loop iteration checks if `daily_pnl >= (balance * bulk_profit_target_pct)`

2. **Bulk Close Trigger**: When target is reached:
   - Logs: "🎯 BULK PROFIT TARGET REACHED - Closing all positions"
   - Forces all open trades to `Exiting` state with reason `BulkProfitTarget`
   - Positions close on next management cycle

3. **Example**:
   - Balance: $3,805.90
   - Target: 35%
   - Trigger at: $1,332.07 profit
   - All positions close automatically

## Benefits

- **Capital Protection**: Lock in large gains before market reversal
- **Psychological**: Removes emotion from profit-taking decisions
- **Risk Management**: Prevents giving back accumulated profits

## Disable Feature

Set to `None` or remove the line:

```toml
[account]
# bulk_profit_target_pct = 0.35  # Commented out = disabled
```

## Logs

When triggered, you'll see:
```
INFO 🎯 BULK PROFIT TARGET REACHED - Closing all positions daily_pnl=1350.0 target=1332.07 target_pct=35.0
INFO Forcing exit for bulk profit target symbol=EURUSDm
INFO Forcing exit for bulk profit target symbol=XAUUSDm
```

## Notes

- Does NOT shut down the bot (unlike daily loss limit)
- Bot continues scanning for new opportunities after closes complete
- Works independently of individual trade TP/SL levels
- Calculated on `daily_pnl`, not unrealized P&L

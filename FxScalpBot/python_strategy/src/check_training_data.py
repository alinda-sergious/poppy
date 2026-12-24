"""
Check ML Training Data Status

Shows how many trades have been collected and if ready to train.
"""

import os
from trade_logger import TradeLogger

def main():
    logger = TradeLogger()
    stats = logger.get_stats()
    
    print("\n" + "="*50)
    print("ML TRAINING DATA STATUS")
    print("="*50)
    
    if "error" in stats:
        print(f"\n❌ Error: {stats['error']}")
        return
    
    total = stats.get("total", 0)
    wins = stats.get("wins", 0)
    losses = stats.get("losses", 0)
    win_rate = stats.get("win_rate", 0.0)
    bulk = stats.get("bulk_exits", 0)
    individual = stats.get("individual_exits", 0)
    pending = stats.get("pending", 0)
    avg_pnl = stats.get("avg_individual_pnl", 0.0)
    
    print(f"\nCompleted Trades: {total}")
    print(f"  ├─ Wins:   {wins} ({win_rate*100:.1f}%)")
    print(f"  └─ Losses: {losses}")
    
    print(f"\nExit Types:")
    print(f"  ├─ Bulk exits:       {bulk}")
    print(f"  └─ Individual exits: {individual}")
    
    print(f"\nPending Trades: {pending}")
    print(f"Avg Individual P&L: ${avg_pnl:.2f}")
    
    # Training readiness
    print("\n" + "-"*50)
    print("TRAINING READINESS")
    print("-"*50)
    
    min_required = 500
    if total >= min_required:
        print(f"✅ Ready to train! ({total} >= {min_required} trades)")
        print("\nRun: python train_ml_model.py")
    else:
        remaining = min_required - total
        print(f"⏳ Need {remaining} more trades ({total}/{min_required})")
        print(f"   Progress: [{'█' * (total // 10)}{'░' * ((min_required - total) // 10)}] {total/min_required*100:.1f}%")
    
    # Data quality checks
    print("\n" + "-"*50)
    print("DATA QUALITY")
    print("-"*50)
    
    if total > 0:
        # Check balance
        if 0.3 <= win_rate <= 0.7:
            print(f"✅ Win rate balanced: {win_rate*100:.1f}%")
        else:
            print(f"⚠️  Win rate imbalanced: {win_rate*100:.1f}% (aim for 30-70%)")
        
        # Check diversity
        if individual >= 50:
            print(f"✅ Good individual exit diversity: {individual} trades")
        elif individual > 0:
            print(f"⚠️  Low individual exits: {individual} (aim for 50+)")
        else:
            print(f"❌ No individual exits yet (all bulk)")
    
    print("\n" + "="*50 + "\n")

if __name__ == "__main__":
    main()

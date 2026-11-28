import backtester
import scanner
import pandas as pd
import numpy as np
from dataclasses import replace

CONFIGS = [
    {
        "name": "Config 1 (Rank 1: min_sl 5%, tp1 3R, tp2 8R, condBE True)",
        "min_sl_pct": 5.0,
        "tp1_r_mult": 3.0,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": True,
    },
    {
        "name": "Config 2 (Rank 2: min_sl 5%, tp1 3R, tp2 8R, condBE False)",
        "min_sl_pct": 5.0,
        "tp1_r_mult": 3.0,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": False,
    },
    {
        "name": "Config 3 (Rank 3: min_sl 5%, tp1 2R, tp2 8R, condBE True)",
        "min_sl_pct": 5.0,
        "tp1_r_mult": 2.0,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": True,
    },
    {
        "name": "Config 4 (Rank 4: min_sl 5%, tp1 1.5R, tp2 8R, condBE True)",
        "min_sl_pct": 5.0,
        "tp1_r_mult": 1.5,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": True,
    },
    {
        "name": "Config 5 (Rank 5: min_sl 3%, tp1 3R, tp2 8R, condBE True)",
        "min_sl_pct": 3.0,
        "tp1_r_mult": 3.0,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": True,
    },
    {
        "name": "Config 6 (Rank 6: min_sl 5%, tp1 2R, tp2 8R, condBE False)",
        "min_sl_pct": 5.0,
        "tp1_r_mult": 2.0,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": False,
    },
    {
        "name": "Config 7 (Rank 7: min_sl 3%, tp1 2R, tp2 8R, condBE True)",
        "min_sl_pct": 3.0,
        "tp1_r_mult": 2.0,
        "tp2_r_mult": 8.0,
        "partial_take_pct": 0.5,
        "trade_timeout": 60,
        "require_sma_trend": True,
        "min_volume_20d": 0,
        "conditional_BE": True,
    },
]

datasets = []
for p in sorted(scanner.CSV_DIR.glob("*.csv")):
    sym = scanner.get_symbol(p)
    df = scanner.load_csv(p)
    if df is not None:
        df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
        datasets.append((sym, df))

print(f"Loaded {len(datasets)} symbols.")

# Unique dates
all_dates = set()
for _, df in datasets:
    all_dates.update(df["Date"].tolist())
sorted_dates = sorted(list(all_dates))

# Last 2 weeks: calendar (>= Nov 6) and last 10 trading days (>= Nov 2)
cutoff_calendar_2w = "2026/11/06"
cutoff_10_sessions = sorted_dates[-10]
print(f"Latest date in dataset: {sorted_dates[-1]}")
print(f"Cutoff calendar 2 weeks: {cutoff_calendar_2w} (sessions: {sorted_dates[-5:]})")
print(f"Cutoff 10 trading sessions: {cutoff_10_sessions} (sessions: {sorted_dates[-10:]})")

results_summary = []

for cfg in CONFIGS:
    cfg_name = cfg["name"]
    params_dict = {k: v for k, v in cfg.items() if k != "name"}
    p = replace(backtester.BacktestParams(), include_fees_and_tax=True, **params_dict)

    all_trades = []
    for sym, df in datasets:
        all_trades.extend(backtester.run_backtest_single(df, sym, ["OB_Part"], params=p))

    # All filled trades
    filled_trades = [t for t in all_trades if t.filled]

    # Category 1: Trades CLOSED in the last 2 weeks (excluding artificial END_OF_DATA if desired, or inspecting both)
    closed_2w_all = [t for t in filled_trades if t.closed and t.exit_date >= cutoff_calendar_2w and t.exit_reason != "NOT_FILLED"]
    closed_2w_organic = [t for t in closed_2w_all if t.exit_reason != "END_OF_DATA"]
    end_of_data_2w = [t for t in closed_2w_all if t.exit_reason == "END_OF_DATA"]

    # Category 2: Trades ENTERED in the last 2 weeks
    entered_2w = [t for t in filled_trades if t.entry_date >= cutoff_calendar_2w]

    # Calculate metrics
    tot_r_organic = sum(t.pnl_r for t in closed_2w_organic)
    tot_npr_organic = sum(t.net_pnl_npr for t in closed_2w_organic)
    tot_r_all = sum(t.pnl_r for t in closed_2w_all)
    tot_npr_all = sum(t.net_pnl_npr for t in closed_2w_all)

    tot_r_entered = sum(t.pnl_r for t in entered_2w)
    tot_npr_entered = sum(t.net_pnl_npr for t in entered_2w)

    results_summary.append({
        "Config": cfg_name,
        "Organic_Closed_Trades": len(closed_2w_organic),
        "Organic_Net_R": tot_r_organic,
        "Organic_Net_NPR": tot_npr_organic,
        "All_Closed_Trades": len(closed_2w_all),
        "All_Net_R": tot_r_all,
        "All_Net_NPR": tot_npr_all,
        "Entered_Trades_2w": len(entered_2w),
        "Entered_Net_R": tot_r_entered,
        "Entered_Net_NPR": tot_npr_entered,
        "closed_trades_list": closed_2w_all,
        "entered_trades_list": entered_2w
    })

    print(f"\n=======================================================")
    print(f"{cfg_name}")
    print(f"=======================================================")
    print(f"1. Closed organically in last 2w (SL/TP/Timeout, not END_OF_DATA): {len(closed_2w_organic)} trades")
    print(f"   Net R: {tot_r_organic:+.2f}R | Net NPR: Rs {tot_npr_organic:+,.2f}")
    for t in closed_2w_organic:
        print(f"     [{t.symbol}] In: {t.entry_date} @ {t.fill_price:.1f} -> Out: {t.exit_date} @ {t.exit_price:.1f} ({t.exit_reason}) | PnL: {t.pnl_r:+.2f}R (Rs {t.net_pnl_npr:+,.2f})")

    print(f"\n2. Open trades marked-to-market at last bar (END_OF_DATA Nov 20): {len(end_of_data_2w)} trades")
    print(f"   Unrealized/Closed Net R: {sum(t.pnl_r for t in end_of_data_2w):+.2f}R | Net NPR: Rs {sum(t.net_pnl_npr for t in end_of_data_2w):+,.2f}")
    for t in end_of_data_2w:
        print(f"     [{t.symbol}] In: {t.entry_date} @ {t.fill_price:.1f} -> MTM: {t.exit_date} @ {t.exit_price:.1f} | PnL: {t.pnl_r:+.2f}R (Rs {t.net_pnl_npr:+,.2f})")

    print(f"\n3. Total across all positions active/closed in last 2 weeks:")
    print(f"   Total Net R: {tot_r_all:+.2f}R | Net NPR: Rs {tot_npr_all:+,.2f}")

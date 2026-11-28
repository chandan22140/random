# Hyperparameter Grid Search for NEPSE OB Strategy
# =================================================
# Parallel Multiprocessing Grid Search across all symbols.

import itertools
import multiprocessing as mp
import os
import sys
import time
from dataclasses import replace, asdict
from pathlib import Path
from typing import List, Dict, Any, Tuple

import pandas as pd
import numpy as np

import backtester
from scanner import load_csv, get_symbol

CSV_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\csvs")
OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["OB_Part", "OB_TP1"]

GRID = {
    "min_sl_pct":        [0.0, 3.0, 5.0, 7.0],      # % distance — 0 = no filter
    "tp1_r_mult":        [1.5, 2.0, 3.0],           # TP1 in R
    "tp2_r_mult":        [3.0, 5.0, 8.0],           # TP2 in R
    "partial_take_pct":  [0.5, 0.75],               # Fraction booked at TP1
    "trade_timeout":     [20, 40, 60],              # Max holding period
    "require_sma_trend": [False, True],             # SMA filter
    "min_volume_20d":    [0, 10000],                 # Volume filter
    "conditional_BE":    [True, False],              # BE move conditions
}

# Global worker datasets
G_DATASETS = []


def init_worker():
    global G_DATASETS
    csv_files = sorted(CSV_DIR.glob("*.csv"))
    datasets = []
    for fp in csv_files:
        sym = get_symbol(fp)
        df = load_csv(fp)
        if df is None:
            continue
        df = df.drop_duplicates(subset=["Date"], keep="last")
        df.reset_index(drop=True, inplace=True)
        # Precompute indicators once on load so they are cached in memory
        if "RSI" not in df.columns:
            df["RSI"] = backtester.calculate_rsi(df["Close"], period=14)
        if "ATR" not in df.columns:
            df["ATR"] = backtester.calculate_atr(df, period=14)
        if "SMA50" not in df.columns:
            df["SMA50"] = df["Close"].rolling(window=50, min_periods=1).mean()
        if "SMA200" not in df.columns:
            df["SMA200"] = df["Close"].rolling(window=200, min_periods=1).mean()
        datasets.append((sym, df))
    G_DATASETS = datasets


def summarize_trades(trades: List[backtester.BTTrade]) -> Dict[str, Any]:
    if not trades:
        return {
            "total_trades": 0, "filled": 0, "closed": 0, "win_rate": 0.0,
            "total_r": 0.0, "avg_r": 0.0, "max_dd_r": 0.0, "profit_factor": 0.0
        }
    filled = [t for t in trades if t.filled]
    closed = [t for t in filled if t.closed and t.exit_reason != "NOT_FILLED"]
    if not closed:
        return {
            "total_trades": len(trades), "filled": len(filled), "closed": 0,
            "win_rate": 0.0, "total_r": 0.0, "avg_r": 0.0, "max_dd_r": 0.0, "profit_factor": 0.0
        }
    wins = [t for t in closed if t.pnl_r > 0]
    total_r = sum(t.pnl_r for t in closed)
    avg_r = total_r / len(closed)
    gross_profit = sum(t.pnl_r for t in wins) if wins else 0
    gross_loss = abs(sum(t.pnl_r for t in closed if t.pnl_r <= 0))
    pf = (gross_profit / gross_loss) if gross_loss > 0 else 999.0

    # Max drawdown
    cum_r, peak, max_dd = 0.0, 0.0, 0.0
    for t in sorted(closed, key=lambda x: x.exit_bar):
        cum_r += t.pnl_r
        if cum_r > peak:
            peak = cum_r
        dd = peak - cum_r
        if dd > max_dd:
            max_dd = dd

    return {
        "total_trades": len(trades), "filled": len(filled), "closed": len(closed),
        "win_rate": len(wins) / len(closed), "total_r": total_r, "avg_r": avg_r,
        "max_dd_r": max_dd, "profit_factor": pf
    }


def evaluate_combo_task(item: Tuple[int, Dict[str, Any]]) -> Tuple[int, Dict[str, Any], List[Dict[str, Any]]]:
    idx, combo = item
    global G_DATASETS
    params = replace(
        backtester.BacktestParams(),
        include_fees_and_tax=True,
        **combo
    )

    all_trades = []
    for sym, df in G_DATASETS:
        all_trades.extend(backtester.run_backtest_single(df, sym, STRATEGIES, params=params))

    rows = []
    for strat in STRATEGIES:
        strat_trades = [t for t in all_trades if t.strategy == strat]
        metrics = summarize_trades(strat_trades)
        rows.append({**combo, "strategy": strat, **metrics})

    return idx, combo, rows


def valid_combo(combo):
    return combo["tp2_r_mult"] > combo["tp1_r_mult"]


def generate_combos():
    keys = list(GRID.keys())
    values = list(GRID.values())
    combos = []
    for vals in itertools.product(*values):
        combo = dict(zip(keys, vals))
        if valid_combo(combo):
            combos.append(combo)
    return combos


def main():
    csv_files = sorted(CSV_DIR.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV files in {CSV_DIR}")
    combos = generate_combos()
    print(f"Total grid combinations to test: {len(combos)}")
    print(f"Strategies evaluated: {STRATEGIES}")

    # Determine worker process count (leave 1 core free for OS responsiveness)
    num_workers = max(1, min(7, (os.cpu_count() or 4) - 1))
    print(f"Starting worker pool with {num_workers} parallel processes...")

    tasks = list(enumerate(combos))
    results = []

    print("\n" + "="*125)
    print(f"{'#':>4} | {'min_sl%':>7} | {'tp1R':>4} | {'tp2R':>4} | {'part%':>5} | {'timeout':>7} | {'SMA':>5} | {'vol':>6} | {'condBE':>6} | "
          f"{'strat':>8} | {'trades':>6} | {'WR%':>5} | {'totalR':>8} | {'avgR':>7} | {'PF':>5} | {'maxDD':>7}")
    print("-"*125)

    t0 = time.time()
    completed = 0
    profitable_count = 0

    with mp.Pool(processes=num_workers, initializer=init_worker) as pool:
        for idx, combo, rows in pool.imap_unordered(evaluate_combo_task, tasks, chunksize=2):
            completed += 1
            for row in rows:
                results.append(row)
                if row["total_r"] > 0:
                    profitable_count += 1
                # Print highlights: profitable or very close
                if row["total_r"] > -30 or row["avg_r"] > -0.05:
                    print(
                        f"{idx+1:>4} | {combo['min_sl_pct']:>7.1f} | {combo['tp1_r_mult']:>4.1f} | "
                        f"{combo['tp2_r_mult']:>4.1f} | {combo['partial_take_pct']:>5.2f} | "
                        f"{combo['trade_timeout']:>7} | {str(combo['require_sma_trend']):>5} | "
                        f"{combo['min_volume_20d']:>6} | {str(combo['conditional_BE']):>6} | "
                        f"{row['strategy']:>8} | {row['closed']:>6} | {row['win_rate']:>5.1%} | "
                        f"{row['total_r']:>8.2f} | {row['avg_r']:>7.3f} | "
                        f"{row['profit_factor']:>5.2f} | {row['max_dd_r']:>7.2f}"
                    )

            elapsed = time.time() - t0
            rate = completed / elapsed if elapsed > 0 else 0
            eta = (len(combos) - completed) / rate if rate > 0 else 0
            sys.stdout.write(f"\r  [Progress: {completed}/{len(combos)} ({completed/len(combos):.1%}) | Elapsed: {elapsed:.0f}s | ETA: {eta:.0f}s | Profitable: {profitable_count}]")
            sys.stdout.flush()

    total_time = time.time() - t0
    print(f"\n\nGrid search finished in {total_time:.1f} seconds ({total_time/60:.1f} minutes).")

    results_df = pd.DataFrame(results)
    out_csv = OUTPUT_DIR / "grid_search_results.csv"
    results_df.to_csv(out_csv, index=False)
    print(f"Saved all {len(results_df)} evaluations to {out_csv}")

    # Top 20 by Total R
    print("\n" + "="*85)
    print("TOP 20 CONFIGS BY TOTAL R (NET AFTER ALL NEPSE FEES & TAXES)")
    print("="*85)
    top_total = results_df.sort_values("total_r", ascending=False).head(20)
    for _, r in top_total.iterrows():
        print(
            f"  {r['strategy']:>8} | min_sl={r['min_sl_pct']:.0f}% | "
            f"tp1={r['tp1_r_mult']:.1f}R tp2={r['tp2_r_mult']:.1f}R | "
            f"part={r['partial_take_pct']:.0%} | timeout={r['trade_timeout']} | "
            f"SMA={r['require_sma_trend']} | vol={r['min_volume_20d']} | condBE={r['conditional_BE']} | "
            f"trades={r['closed']:.0f} WR={r['win_rate']:.1%} totalR={r['total_r']:.2f} "
            f"avgR={r['avg_r']:.3f} PF={r['profit_factor']:.2f} maxDD={r['max_dd_r']:.2f}"
        )

    # Top 20 by Avg R (minimum 25 trades)
    print("\n" + "="*85)
    print("TOP 20 CONFIGS BY AVG R PER TRADE (min 25 closed trades)")
    print("="*85)
    top_avg = results_df[results_df["closed"] >= 25].sort_values("avg_r", ascending=False).head(20)
    for _, r in top_avg.iterrows():
        print(
            f"  {r['strategy']:>8} | min_sl={r['min_sl_pct']:.0f}% | "
            f"tp1={r['tp1_r_mult']:.1f}R tp2={r['tp2_r_mult']:.1f}R | "
            f"part={r['partial_take_pct']:.0%} | timeout={r['trade_timeout']} | "
            f"SMA={r['require_sma_trend']} | vol={r['min_volume_20d']} | condBE={r['conditional_BE']} | "
            f"trades={r['closed']:.0f} WR={r['win_rate']:.1%} totalR={r['total_r']:.2f} "
            f"avgR={r['avg_r']:.3f} PF={r['profit_factor']:.2f} maxDD={r['max_dd_r']:.2f}"
        )

    # Check strictly profitable configs
    profitable = results_df[results_df["total_r"] > 0]
    print("\n" + "="*85)
    print(f"STRICTLY PROFITABLE CONFIGURATIONS (total_r > 0): {len(profitable)} found")
    print("="*85)
    if len(profitable) > 0:
        for _, r in profitable.sort_values("total_r", ascending=False).head(30).iterrows():
            print(
                f"  ★ {r['strategy']:>8} | min_sl={r['min_sl_pct']:.0f}% | "
                f"tp1={r['tp1_r_mult']:.1f}R tp2={r['tp2_r_mult']:.1f}R | "
                f"part={r['partial_take_pct']:.0%} | timeout={r['trade_timeout']} | "
                f"SMA={r['require_sma_trend']} | vol={r['min_volume_20d']} | condBE={r['conditional_BE']} | "
                f"trades={r['closed']:.0f} WR={r['win_rate']:.1%} totalR={r['total_r']:.2f} "
                f"avgR={r['avg_r']:.3f} PF={r['profit_factor']:.2f} maxDD={r['max_dd_r']:.2f}"
            )
    else:
        print("  No configuration achieved positive total R after fees/tax across the dataset.")


if __name__ == "__main__":
    main()

"""
Walk-Forward Crash-Resilient Hyperparameter Grid Search for NEPSE
==================================================================
Searches across active 270 NEPSE equities (`symbol_names.json`) with market-wide
regime shields & overhead Bearish PD Array clearance, ranking configurations by
multi-regime robustness (all regimes positive: 2022-23, <=2024 IS, 2025 VAL,
and last-1Y Bear OOS) plus Rs 10L 5-slot portfolio ROI / MaxDD.
"""

import itertools
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

import backtester
from daily_saptarishi_pipeline import load_equity_datasets
from simulate_10lac_5slots import simulate_portfolio_window, START_4YR, START_1YR, END_DATE

OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["OB_BE", "OB_Part", "OB_TP1"]

GRID = {
    "min_sl_pct":               [4.5, 5.0],
    "max_sl_pct":               [7.0, 8.0],
    "sl_buffer_atr_multiplier": [0.0, 0.25],
    "tp1_r_mult":               [1.5, 3.0],
    "tp2_r_mult":               [3.5, 4.0, 5.0],
    "partial_take_pct":         [0.35, 0.5],
    "trade_timeout":            [45, 60],
    "be_offset_r":              [0.0, 0.2],
    "ob_polarity":              ["all", "up"],
    "min_bear_pd_room_r":       [2.5, 3.0],
    "max_stock_60d_gain_pct":   [50.0, 60.0],
    "mkt_max_dd20_pct":         [-3.5, -4.5],
    "mkt_min_breadth50":        [20.0],
    "mkt_max_breadth50":        [80.0, 85.0],
}

G_DATASETS: List[Tuple[str, pd.DataFrame]] = []
G_REGIME: pd.DataFrame = pd.DataFrame()


def init_worker():
    global G_DATASETS, G_REGIME
    G_DATASETS, G_REGIME = load_equity_datasets()


def valid_combo(strat: str, combo: Dict[str, Any]) -> bool:
    if combo["tp2_r_mult"] <= combo["tp1_r_mult"] + 0.4:
        return False
    if strat == "OB_TP1":
        return (
            combo["partial_take_pct"] == 0.5
            and combo["be_offset_r"] == 0.0
            and combo["tp2_r_mult"] == 4.0
        )
    if strat == "OB_BE" and combo["partial_take_pct"] != 0.5:
        return False
    return combo["tp1_r_mult"] == 1.5


def generate_tasks() -> List[Tuple[int, str, Dict[str, Any]]]:
    keys = list(GRID.keys())
    values = list(GRID.values())
    tasks = []
    idx = 0
    for strat in STRATEGIES:
        for vals in itertools.product(*values):
            combo = dict(zip(keys, vals))
            if valid_combo(strat, combo):
                tasks.append((idx, strat, combo))
                idx += 1
    return tasks


def evaluate_task(item: Tuple[int, str, Dict[str, Any]]) -> Dict[str, Any]:
    _, strat, combo = item
    params = replace(
        backtester.BacktestParams(),
        include_fees_and_tax=True,
        require_sma_trend=True,
        conditional_BE=False,
        **combo,
    )
    all_trades = []
    for sym, df in G_DATASETS:
        for t in backtester.run_backtest_single(df, sym, [strat], params=params, market_regime=G_REGIME):
            if t.filled and t.closed and t.exit_reason != "NOT_FILLED":
                all_trades.append(t)

    if not all_trades:
        return {"strategy": strat, **combo, "closed": 0, "win_rate": 0.0, "total_r": 0.0,
                "r_22_23": 0.0, "r_is_24": 0.0, "r_val_25": 0.0, "r_oos_1y": 0.0,
                "roi_4y": 0.0, "dd_4y": 0.0, "roi_1y": 0.0, "dd_1y": 0.0}

    wins = [t for t in all_trades if t.pnl_r > 0]
    p4 = simulate_portfolio_window(all_trades, START_4YR, END_DATE)
    p1 = simulate_portfolio_window(all_trades, START_1YR, END_DATE)

    def r_win(lo: str, hi: str) -> float:
        return round(sum(t.pnl_r for t in all_trades if lo <= t.entry_date <= hi), 2)

    return {
        "strategy": strat,
        **combo,
        "closed": len(all_trades),
        "win_rate": round(len(wins) / len(all_trades) * 100.0, 1),
        "total_r": round(sum(t.pnl_r for t in all_trades), 2),
        "r_22_23": r_win("2022/01/01", "2023/12/31"),
        "r_is_24": r_win("2011/01/01", "2024/12/31"),
        "r_val_25": r_win("2025/01/01", "2025/11/27"),
        "r_oos_1y": r_win(START_1YR, END_DATE),
        "roi_4y": p4["roi_pct"],
        "dd_4y": p4["max_dd_pct"],
        "roi_1y": p1["roi_pct"],
        "dd_1y": p1["max_dd_pct"],
    }


def main():
    tasks = generate_tasks()
    num_workers = max(1, min(7, (os.cpu_count() or 4) - 1))
    print(f"Running {len(tasks)} walk-forward crash-resilient grid combinations across {num_workers} workers...")
    t0 = time.time()

    with mp.Pool(processes=num_workers, initializer=init_worker) as pool:
        results = list(pool.map(evaluate_task, tasks, chunksize=8))

    df = pd.DataFrame(results)
    df["all_regimes_pos"] = (
        (df["r_22_23"] > 0) & (df["r_is_24"] > 0) & (df["r_val_25"] > 0) & (df["r_oos_1y"] > 0) & (df["roi_1y"] > 0)
    )
    out_csv = OUTPUT_DIR / "grid_search_results.csv"
    df.sort_values(["all_regimes_pos", "roi_4y"], ascending=[False, False]).to_csv(out_csv, index=False)
    print(f"Finished {len(df)} configs in {time.time() - t0:.1f}s -> {out_csv}")

    winners = df[df["all_regimes_pos"]].sort_values("roi_4y", ascending=False)
    print(f"All-regime winners: {len(winners)} / {len(df)}")
    if not winners.empty:
        print(winners.head(20).to_string(index=False))


if __name__ == "__main__":
    main()

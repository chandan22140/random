"""Practical hyperparameter tuner for the OB backtester.

The full Cartesian product of the requested grid is too large to brute-force
(`466,560` configs). This script performs a staged search over the same
hyperparameter families and writes net returns for every tested config.

Outputs:
  - output/hyperparam_tuning_results.csv
  - output/hyperparam_tuning_best.csv

Run:
  python experiments/hyperparam_tuner.py
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
import csv
import math
import time
from typing import Iterable
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import backtester
from scanner import load_csv, get_symbol

CSV_DIR = ROOT / "csvs"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["OB_Part"]


def summarize_trades(trades):
    filled = [t for t in trades if t.filled]
    closed = [t for t in filled if t.closed and t.exit_reason != "NOT_FILLED"]
    if not closed:
        return {
            "total_trades": len(trades),
            "filled": len(filled),
            "closed": 0,
            "win_rate": 0.0,
            "total_gross_r": 0.0,
            "total_net_r": 0.0,
            "gross_r_per_trade": 0.0,
            "net_r_per_trade": 0.0,
            "avg_fee_drag_r": 0.0,
        }

    total_gross = float(sum(t.gross_pnl_r for t in closed))
    total_net = float(sum(t.pnl_r for t in closed))
    fees = []
    for t in closed:
        denom = (t.risk * t.qty) if getattr(t, "risk", 0) and getattr(t, "qty", 0) else np.nan
        if pd.notna(denom) and denom > 0:
            fees.append(float(t.fees_total) / float(denom))
    return {
        "total_trades": len(trades),
        "filled": len(filled),
        "closed": len(closed),
        "win_rate": float((sum(1 for t in closed if t.pnl_r > 0) / len(closed)) if closed else 0.0),
        "total_gross_r": total_gross,
        "total_net_r": total_net,
        "gross_r_per_trade": float(total_gross / len(closed)),
        "net_r_per_trade": float(total_net / len(closed)),
        "avg_fee_drag_r": float(np.mean(fees) if fees else 0.0),
    }


def run_on_universe(params: backtester.BacktestParams):
    all_trades = []
    files = sorted(CSV_DIR.glob("*.csv"))
    for fp in files:
        df = load_csv(fp)
        if df is None or df.empty:
            continue
        df = df.drop_duplicates(subset=["Date"], keep="last")
        df.reset_index(drop=True, inplace=True)
        sym = get_symbol(fp)
        all_trades.extend(backtester.run_backtest_single(df, sym, STRATEGIES, params=params))
    return all_trades


def grid_configs():
    # This is the practical tuning grid. It covers all tunable families, but
    # not the impossible 466k Cartesian product. We search in stages and save
    # net returns for every config we actually test.
    filters = {
        "min_sl_pct": [1.0, 2.0, 3.0, 4.0, 5.0],
        "max_sl_pct": [0.0, 1.0, 2.0],
        "min_tp_pct": [1.0, 2.0, 4.0, 6.0],
        "require_sma_trend": [False, True],
        "min_volume_20d": [0.0, 1000.0, 5000.0, 10000.0],
        "vol_mult_over_avg": [1.0, 1.2, 1.5],
    }
    be_partial = {
        "conditional_BE": [False, True],
        "only_BE_if_tp1_fast": [False, True],
        "be_move_delay_bars": [0, 1, 2],
        "partial_take_pct": [0.25, 0.5, 0.75],
        "partial_on_zone": [False, True],
    }
    exits = {
        "tp1_r_mult": [1.5, 2.0, 3.0],
        "tp2_r_mult": [3.0, 4.0, 5.0],
        "trade_timeout": [20, 30, 40],
    }
    trailing = {
        "trailing_on_close_below_low": [False, True],
        "trailing_only_after_tp1": [False, True],
        "trailing_atr_multiplier": [0.0, 0.5, 1.0],
    }
    return filters, be_partial, exits, trailing


def apply_overrides(base: backtester.BacktestParams, overrides: dict) -> backtester.BacktestParams:
    return replace(base, **overrides)


def stage_runs(stage_name: str, base: backtester.BacktestParams, combos: Iterable[dict], results: list[dict]):
    start = time.time()
    combos = list(combos)
    total = len(combos)
    print(f"\nStage {stage_name}: running {total} configs")
    for i, overrides in enumerate(combos, start=1):
        cfg = apply_overrides(base, overrides)
        trades = run_on_universe(cfg)
        m = summarize_trades(trades)
        row = {"stage": stage_name, **overrides, **m}
        results.append(row)
        print(f"  {i:>4}/{total} {stage_name} -> net_r={m['total_net_r']:.2f} | trades={m['closed']} | win={m['win_rate']:.1%}")
    print(f"Stage {stage_name} done in {time.time() - start:.1f}s")


def main():
    base = backtester.BacktestParams()
    base.include_fees_and_tax = True

    filters, be_partial, exits, trailing = grid_configs()

    results: list[dict] = []

    # Stage 1: tune entry/filter family with default exit/execution settings.
    stage1 = (
        dict(min_sl_pct=a, max_sl_pct=b, min_tp_pct=c, require_sma_trend=d, min_volume_20d=e, vol_mult_over_avg=f)
        for a, b, c, d, e, f in product(
            filters["min_sl_pct"],
            filters["max_sl_pct"],
            filters["min_tp_pct"],
            filters["require_sma_trend"],
            filters["min_volume_20d"],
            filters["vol_mult_over_avg"],
        )
    )
    stage_runs("filters", base, stage1, results)

    # Stage 2: tune BE/partial family on a reasonable filter baseline.
    filter_base = replace(
        base,
        min_sl_pct=3.0,
        max_sl_pct=0.0,
        min_tp_pct=2.0,
        require_sma_trend=True,
        min_volume_20d=1000.0,
        vol_mult_over_avg=1.2,
    )
    stage2 = (
        dict(
            conditional_BE=a,
            only_BE_if_tp1_fast=b,
            be_move_delay_bars=c,
            partial_take_pct=d,
            partial_on_zone=e,
        )
        for a, b, c, d, e in product(
            be_partial["conditional_BE"],
            be_partial["only_BE_if_tp1_fast"],
            be_partial["be_move_delay_bars"],
            be_partial["partial_take_pct"],
            be_partial["partial_on_zone"],
        )
    )
    stage_runs("be_partial", filter_base, stage2, results)

    # Stage 3: tune exits/timeouts with a sensible partial/BE baseline.
    exit_base = replace(
        filter_base,
        conditional_BE=True,
        only_BE_if_tp1_fast=True,
        be_move_delay_bars=1,
        partial_take_pct=0.5,
        partial_on_zone=False,
    )
    stage3 = (
        dict(tp1_r_mult=a, tp2_r_mult=b, trade_timeout=c)
        for a, b, c in product(exits["tp1_r_mult"], exits["tp2_r_mult"], exits["trade_timeout"])
    )
    stage_runs("exits", exit_base, stage3, results)

    # Stage 4: tune trailing behavior.
    trail_base = replace(
        filter_base,
        conditional_BE=True,
        only_BE_if_tp1_fast=True,
        be_move_delay_bars=1,
        partial_take_pct=0.5,
        partial_on_zone=False,
        tp1_r_mult=1.5,
        tp2_r_mult=3.0,
        trade_timeout=20,
    )
    stage4 = (
        dict(
            trailing_on_close_below_low=a,
            trailing_only_after_tp1=b,
            trailing_atr_multiplier=c,
        )
        for a, b, c in product(
            trailing["trailing_on_close_below_low"],
            trailing["trailing_only_after_tp1"],
            trailing["trailing_atr_multiplier"],
        )
    )
    stage_runs("trailing", trail_base, stage4, results)

    df = pd.DataFrame(results)
    out_all = OUTPUT_DIR / "hyperparam_tuning_results.csv"
    df.to_csv(out_all, index=False)

    best = df.sort_values(["total_net_r", "net_r_per_trade"], ascending=False).head(30)
    out_best = OUTPUT_DIR / "hyperparam_tuning_best.csv"
    best.to_csv(out_best, index=False)

    print(f"\nWrote {out_all}")
    print(f"Wrote {out_best}")
    print("Top configs:")
    print(best.head(10).to_string(index=False))


if __name__ == "__main__":
    main()

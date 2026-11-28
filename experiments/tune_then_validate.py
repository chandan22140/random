"""
Hyperparameter tuning on subset → validate best on full universe.
Runs a staged search (same as hyperparam_tuner.py) on ~20 liquid symbols,
then takes the top-5 configs and backtests them on all 382 symbols.
"""
from __future__ import annotations

from dataclasses import replace, dataclass, field
from itertools import product
from pathlib import Path
import csv, math, time, sys
from typing import Iterable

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

# Representative liquid symbols (high trade count from prior full runs)
LIQUID_SYMBOLS = [
    "NIBLGF", "NMBD2085", "CORBL", "KBLD90", "HURJA", "NCCD86",
    "GBBL", "NMB50", "H8020", "C30MF", "BOKD86", "CIZBD86",
    "GMLI", "GHL", "HATHY", "PBLD86", "EBLD86", "PMHPL", "RHPL",
    "ALICL", "MLBS", "NIBLSTF", "GLH", "MANDU", "SIGS2",
]

# Also include symbols with zero/negative total_R for balance
NEG_SYMBOLS = [
    "EHPL", "ULBSL", "SMB", "NIMBD90", "SALICO",
    "SHEL", "JFL", "PRVU", "NIFRA", "ANLB",
]


def load_subset(symbols: list[str]) -> list[tuple[pd.DataFrame, str]]:
    """Load only the requested symbols from CSVs."""
    results = []
    for fp in sorted(CSV_DIR.glob("*.csv")):
        sym = get_symbol(fp)
        if sym.upper() in [s.upper() for s in symbols]:
            df = load_csv(fp)
            if df is not None and not df.empty and len(df) >= 30:
                df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
                results.append((df, sym))
    return results


def run_on_subset(params: backtester.BacktestParams, symbol_set: list[tuple[pd.DataFrame, str]]):
    all_trades = []
    for df, sym in symbol_set:
        all_trades.extend(backtester.run_backtest_single(df, sym, STRATEGIES, params=params))
    return all_trades


def summarize_trades(trades):
    filled = [t for t in trades if t.filled]
    closed = [t for t in filled if t.closed and t.exit_reason != "NOT_FILLED"]
    if not closed:
        return {"trades": len(trades), "filled": len(filled), "closed": 0,
                "win_rate": 0.0, "total_net_r": 0.0, "net_r_per_trade": 0.0}
    total_net = float(sum(t.pnl_r for t in closed))
    wins = sum(1 for t in closed if t.pnl_r > 0)
    return {"trades": len(trades), "filled": len(filled), "closed": len(closed),
            "win_rate": float(wins / len(closed)),
            "total_net_r": total_net,
            "net_r_per_trade": float(total_net / len(closed))}


def apply_overrides(base: backtester.BacktestParams, overrides: dict) -> backtester.BacktestParams:
    return replace(base, **overrides)


def stage_runs(stage_name: str, base: backtester.BacktestParams,
               combos: Iterable[dict], symbol_set: list, results: list):
    start = time.time()
    combos = list(combos)
    print(f"\nStage {stage_name}: {len(combos)} configs on {len(symbol_set)} symbols")
    for i, overrides in enumerate(combos, start=1):
        cfg = apply_overrides(base, overrides)
        trades = run_on_subset(cfg, symbol_set)
        m = summarize_trades(trades)
        row = {"stage": stage_name, **overrides, **m}
        results.append(row)
        if i % 10 == 0 or i == len(combos):
            print(f"  {i:>4}/{len(combos)} net_r={m['total_net_r']:.2f} wr={m['win_rate']:.1%}")
    print(f"  Done in {time.time()-start:.1f}s")


def grid_configs():
    filters = {"min_sl_pct": [1.0, 2.0, 3.0, 4.0, 5.0],
               "max_sl_pct": [0.0, 1.0, 2.0],
               "min_tp_pct": [1.0, 2.0, 4.0, 6.0],
               "require_sma_trend": [False, True],
               "min_volume_20d": [0.0, 1000.0, 5000.0, 10000.0],
               "vol_mult_over_avg": [1.0, 1.2, 1.5]}
    be_partial = {"conditional_BE": [False, True],
                  "only_BE_if_tp1_fast": [False, True],
                  "be_move_delay_bars": [0, 1, 2],
                  "partial_take_pct": [0.25, 0.5, 0.75],
                  "partial_on_zone": [False, True]}
    exits = {"tp1_r_mult": [1.5, 2.0, 3.0],
             "tp2_r_mult": [3.0, 4.0, 5.0],
             "trade_timeout": [20, 30, 40]}
    trailing = {"trailing_on_close_below_low": [False, True],
                "trailing_only_after_tp1": [False, True],
                "trailing_atr_multiplier": [0.0, 0.5, 1.0]}
    return filters, be_partial, exits, trailing


def main():
    symbol_set = load_subset(LIQUID_SYMBOLS + NEG_SYMBOLS)
    print(f"Loaded {len(symbol_set)} symbols")

    base = backtester.BacktestParams()
    base.include_fees_and_tax = True

    filters, be_partial, exits, trailing = grid_configs()
    all_results = []

    # Stage 1: filter family
    stage1 = (dict(min_sl_pct=a, max_sl_pct=b, min_tp_pct=c,
                   require_sma_trend=d, min_volume_20d=e, vol_mult_over_avg=f)
              for a,b,c,d,e,f in product(filters["min_sl_pct"], filters["max_sl_pct"],
                                         filters["min_tp_pct"], filters["require_sma_trend"],
                                         filters["min_volume_20d"], filters["vol_mult_over_avg"]))
    stage_runs("filters", base, stage1, symbol_set, all_results)

    # Stage 2: BE/partial on a reasonable filter baseline
    filter_base = replace(base, min_sl_pct=3.0, max_sl_pct=0.0, min_tp_pct=2.0,
                          require_sma_trend=True, min_volume_20d=1000.0, vol_mult_over_avg=1.2)
    stage2 = (dict(conditional_BE=a, only_BE_if_tp1_fast=b, be_move_delay_bars=c,
                   partial_take_pct=d, partial_on_zone=e)
              for a,b,c,d,e in product(be_partial["conditional_BE"], be_partial["only_BE_if_tp1_fast"],
                                       be_partial["be_move_delay_bars"], be_partial["partial_take_pct"],
                                       be_partial["partial_on_zone"]))
    stage_runs("be_partial", filter_base, stage2, symbol_set, all_results)

    # Stage 3: exits
    exit_base = replace(filter_base, conditional_BE=True, only_BE_if_tp1_fast=True,
                        be_move_delay_bars=1, partial_take_pct=0.5, partial_on_zone=False)
    stage3 = (dict(tp1_r_mult=a, tp2_r_mult=b, trade_timeout=c)
              for a,b,c in product(exits["tp1_r_mult"], exits["tp2_r_mult"], exits["trade_timeout"]))
    stage_runs("exits", exit_base, stage3, symbol_set, all_results)

    # Stage 4: trailing
    trail_base = replace(exit_base, tp1_r_mult=1.5, tp2_r_mult=3.0, trade_timeout=20)
    stage4 = (dict(trailing_on_close_below_low=a, trailing_only_after_tp1=b, trailing_atr_multiplier=c)
              for a,b,c in product(trailing["trailing_on_close_below_low"],
                                   trailing["trailing_only_after_tp1"],
                                   trailing["trailing_atr_multiplier"]))
    stage_runs("trailing", trail_base, stage4, symbol_set, all_results)

    # Save all results
    df = pd.DataFrame(all_results)
    df.to_csv(OUTPUT_DIR / "tuning_subset_results.csv", index=False)
    best = df.sort_values(["total_net_r", "net_r_per_trade"], ascending=False).head(10)
    best.to_csv(OUTPUT_DIR / "tuning_subset_best.csv", index=False)
    print(f"\n=== Top 10 configs (on subset) ===")
    print(best.to_string(index=False))

    # Now validate top 5 on FULL universe
    print(f"\n{'='*60}")
    print(f"Validating top 5 configs on ALL {len(list(CSV_DIR.glob('*.csv')))} symbols...")
    print(f"{'='*60}")

    validation_rows = []
    top5 = best.head(5)
    for idx, row in top5.iterrows():
        # Reconstruct config from the best row
        cfg_params = {}
        for col in ["min_sl_pct","max_sl_pct","min_tp_pct","require_sma_trend",
                     "min_volume_20d","vol_mult_over_avg","conditional_BE",
                     "only_BE_if_tp1_fast","be_move_delay_bars","partial_take_pct",
                     "partial_on_zone","tp1_r_mult","tp2_r_mult","trade_timeout",
                     "trailing_on_close_below_low","trailing_only_after_tp1",
                     "trailing_atr_multiplier"]:
            if col in row and not (isinstance(row[col], float) and math.isnan(row[col])):
                cfg_params[col] = row[col]

        cfg = apply_overrides(backtester.BacktestParams(), cfg_params)
        cfg.include_fees_and_tax = True

        # Run full universe
        all_trades = []
        all_rs = []
        for fp in sorted(CSV_DIR.glob("*.csv")):
            try:
                df = load_csv(fp)
                if df is None or df.empty:
                    continue
                df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
                sym = get_symbol(fp)
                trades = backtester.run_backtest_single(df, sym, STRATEGIES, params=cfg)
                all_trades.extend(trades)
                for t in trades:
                    r = getattr(t, 'pnl_r', None)
                    if r is not None:
                        try: all_rs.append(float(r))
                        except: pass
            except:
                continue

        m = summarize_trades(all_trades)
        total_r = float(np.sum(all_rs)) if all_rs else 0.0
        mean_r = float(np.mean(all_rs)) if all_rs else 0.0
        std_r = float(np.std(all_rs, ddof=1)) if len(all_rs) > 1 else 0.0
        sharpe = float((mean_r / std_r) * math.sqrt(252)) if std_r > 0 else 0.0
        equity = np.cumsum(all_rs) if all_rs else np.array([])
        max_dd = float(np.max(np.maximum.accumulate(equity) - equity)) if len(equity) > 0 else 0.0

        label = f"cfg_{idx}_{row['stage']}"
        print(f"\n{label}:")
        print(f"  Config: { {k:v for k,v in cfg_params.items()} }")
        print(f"  Trades: {m['closed']} | WinRate: {m['win_rate']:.1%}")
        print(f"  Total R: {total_r:.2f} | R/Trade: {mean_r:.4f}")
        print(f"  Sharpe: {sharpe:.3f} | MaxDD: {max_dd:.2f}R")

        validation_rows.append({
            "config": label,
            "params": str(cfg_params),
            "trades": m["closed"],
            "win_rate": round(m["win_rate"], 4),
            "total_r": round(total_r, 3),
            "r_per_trade": round(mean_r, 5),
            "sharpe": round(sharpe, 3),
            "max_dd": round(max_dd, 3),
        })

    # Save validation results
    val_df = pd.DataFrame(validation_rows)
    val_df.to_csv(OUTPUT_DIR / "tuning_validation_full_universe.csv", index=False)
    print(f"\nValidation results saved to output/tuning_validation_full_universe.csv")
    print(f"\n{'='*60}")
    print(f"SUMMARY: Are optimal hyperparams still profitable on full dataset?")
    print(f"{'='*60}")
    for vr in validation_rows:
        status = "PROFITABLE" if vr["total_r"] > 0 else "LOSS-MAKING"
        print(f"  {vr['config']}: total_r={vr['total_r']:+.2f} → {status}")


if __name__ == "__main__":
    main()

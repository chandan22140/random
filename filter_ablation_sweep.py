"""
Crash-Resilient Walk-Forward Ablation Sweep
===========================================
Runs leave-one-out and single-knob hyperparameter ablations across all 270
active NEPSE equities (`symbol_names.json`) with market-wide regime filters,
evaluating both raw Net R across 4 market regimes (Bear 2022-23, Bull <=2024,
Chop 2025, Bear Crash 1Y OOS) and Rs 10L 5-slot fixed-risk portfolio ROI / MaxDD.
"""

from pathlib import Path
from dataclasses import replace
import argparse
import pandas as pd

import backtester
from daily_saptarishi_pipeline import load_equity_datasets
from simulate_10lac_5slots import simulate_portfolio_window, START_4YR, START_1YR, END_DATE

OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANCHOR_PARAMS = {
    "min_sl_pct": 4.5,
    "max_sl_pct": 7.0,
    "sl_buffer_atr_multiplier": 0.25,
    "tp1_r_mult": 1.5,
    "tp2_r_mult": 4.0,
    "partial_take_pct": 0.5,
    "trade_timeout": 60,
    "require_sma_trend": True,
    "conditional_BE": False,
    "be_offset_r": 0.0,
    "min_bear_pd_room_r": 3.0,
    "max_stock_60d_gain_pct": 60.0,
    "mkt_max_dd20_pct": -3.5,
    "mkt_min_breadth50": 20.0,
    "mkt_max_breadth50": 80.0,
}


def make_params(**overrides):
    merged = {**ANCHOR_PARAMS, **overrides}
    return replace(backtester.BacktestParams(), **merged)


CONFIGS = [
    {"name": "anchor_vashistha_OB_BE", "strategy": "OB_BE", "params": make_params()},
    {"name": "leave_out_mkt_dd20", "strategy": "OB_BE", "params": make_params(mkt_max_dd20_pct=0.0)},
    {"name": "leave_out_breadth50", "strategy": "OB_BE", "params": make_params(mkt_min_breadth50=0.0, mkt_max_breadth50=100.0)},
    {"name": "leave_out_bear_pd_room", "strategy": "OB_BE", "params": make_params(min_bear_pd_room_r=0.0)},
    {"name": "leave_out_60d_gain_cap", "strategy": "OB_BE", "params": make_params(max_stock_60d_gain_pct=0.0)},
    {"name": "leave_out_max_sl_cap", "strategy": "OB_BE", "params": make_params(max_sl_pct=0.0)},
    {"name": "leave_out_sma_trend", "strategy": "OB_BE", "params": make_params(require_sma_trend=False)},
    {"name": "leave_out_atr_sl_buf", "strategy": "OB_BE", "params": make_params(sl_buffer_atr_multiplier=0.0)},
    {"name": "enable_conditional_BE", "strategy": "OB_BE", "params": make_params(conditional_BE=True)},
    {"name": "enable_be_offset_0.2R", "strategy": "OB_BE", "params": make_params(be_offset_r=0.2)},
    {"name": "enable_rej_block_up", "strategy": "OB_BE", "params": make_params(ob_polarity="up", be_offset_r=0.2)},
    {"name": "enable_true_hh_hl", "strategy": "OB_BE", "params": make_params(require_true_hh_hl=True, be_offset_r=0.2)},
    {"name": "strategy_OB_Part_0.35", "strategy": "OB_Part", "params": make_params(partial_take_pct=0.35)},
    {"name": "strategy_OB_TP1_3.0R", "strategy": "OB_TP1", "params": make_params(tp1_r_mult=3.0, sl_buffer_atr_multiplier=0.0, trade_timeout=45, mkt_max_breadth50=85.0)},
    {"name": "tp2_3.5R_room_2.5R", "strategy": "OB_BE", "params": make_params(tp2_r_mult=3.5, sl_buffer_atr_multiplier=0.0, min_bear_pd_room_r=2.5, mkt_max_breadth50=85.0)},
    {"name": "tp2_5.0R_anti_chase_50", "strategy": "OB_BE", "params": make_params(max_sl_pct=8.0, tp2_r_mult=5.0, sl_buffer_atr_multiplier=0.0, max_stock_60d_gain_pct=50.0)},
    {"name": "min_sl_3.0_fee_drag_test", "strategy": "OB_BE", "params": make_params(min_sl_pct=3.0)},
]


def summarize_trades(trades):
    filled = [t for t in trades if t.filled]
    closed = [t for t in filled if t.closed and t.exit_reason != "NOT_FILLED"]
    if not closed:
        return {
            "closed": 0, "win_rate": 0.0, "total_r": 0.0,
            "r_22_23": 0.0, "r_is_24": 0.0, "r_val_25": 0.0, "r_oos_1y": 0.0,
            "roi_4y": 0.0, "dd_4y": 0.0, "roi_1y": 0.0, "dd_1y": 0.0,
        }

    wins = [t for t in closed if t.pnl_r > 0]
    p4 = simulate_portfolio_window(closed, START_4YR, END_DATE)
    p1 = simulate_portfolio_window(closed, START_1YR, END_DATE)

    def r_win(lo, hi):
        return round(sum(t.pnl_r for t in closed if lo <= t.entry_date <= hi), 2)

    return {
        "closed": len(closed),
        "win_rate": round(len(wins) / len(closed) * 100.0, 1),
        "total_r": round(sum(t.pnl_r for t in closed), 2),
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
    parser = argparse.ArgumentParser(description="Run Crash-Resilient Walk-Forward Ablation Sweep")
    parser.add_argument("--no-fees-tax", action="store_true", help="Disable NEPSE fees/CGT deductions.")
    args = parser.parse_args()
    include_fees_tax = not args.no_fees_tax

    datasets, market_regime = load_equity_datasets()
    print(f"Loaded {len(datasets)} active NEPSE equities + market regime ({len(market_regime)} days). Fees={include_fees_tax}")

    rows = []
    for cfg in CONFIGS:
        strat = cfg["strategy"]
        params = replace(cfg["params"], include_fees_and_tax=include_fees_tax)
        all_trades = []
        for sym, df in datasets:
            all_trades.extend(
                backtester.run_backtest_single(df, sym, [strat], params=params, market_regime=market_regime)
            )
        metrics = summarize_trades(all_trades)
        row = {"ablation": cfg["name"], "strategy": strat, **metrics}
        rows.append(row)
        print(
            f"{cfg['name']:<26} [{strat:<7}] | N={metrics['closed']:3d} WR={metrics['win_rate']:4.1f}% "
            f"AllR={metrics['total_r']:+6.1f} | 22-23:{metrics['r_22_23']:+5.1f} IS:{metrics['r_is_24']:+6.1f} "
            f"VAL25:{metrics['r_val_25']:+5.1f} OOS1Y:{metrics['r_oos_1y']:+5.1f} | "
            f"4Y:{metrics['roi_4y']:+6.1f}% (DD {metrics['dd_4y']:4.1f}%) | 1Y:{metrics['roi_1y']:+5.1f}% (DD {metrics['dd_1y']:4.1f}%)"
        )

    summary = pd.DataFrame(rows)
    out_path = OUTPUT_DIR / "filter_ablation_summary.csv"
    summary.to_csv(out_path, index=False)
    print(f"\nSaved ablation summary to {out_path}")


if __name__ == "__main__":
    main()

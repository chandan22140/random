from pathlib import Path
from dataclasses import replace
import argparse
import pandas as pd

import backtester
from scanner import load_csv, get_symbol

CSV_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\csvs")
OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

STRATEGIES = ["OB_BE", "OB_Part", "OB_Part_NoBE", "OB_TP1", "OB_Trail"]

STRATEGY_DEFINITIONS = {
    "OB_Base": "Standard OB rules (1% SL buffer, exit at TP2).",
    "OB_BE": "OB_Base + move SL to breakeven after TP1 (approximately 1.5R).",
    "OB_Part": "OB_BE + book 50% at TP1, remaining 50% to TP2.",
    "OB_Part_NoBE": "OB_Base + book 50% at TP1, remaining 50% to TP2 (without moving SL).",
    "OB_TP1": "OB_Base + book 100% at TP1.",
    "OB_Trail": "OB_Part behavior but with trailing stop instead of fixed TP2 exit.",
}


def make_params(**overrides):
    return replace(backtester.BacktestParams(), **overrides)


CONFIGS = [
    {"name": "baseline", "params": make_params(), "exclude_dates": False},
    {"name": "filter_min_sl_tp", "params": make_params(min_sl_pct=4.0, min_tp_pct=6.0), "exclude_dates": False},
    {"name": "filter_sma_trend", "params": make_params(require_sma_trend=True), "exclude_dates": False},
    {"name": "filter_volume", "params": make_params(min_volume_20d=10000), "exclude_dates": False},
    {"name": "filter_all", "params": make_params(min_sl_pct=4.0, min_tp_pct=6.0, require_sma_trend=True, min_volume_20d=10000), "exclude_dates": False},
    {"name": "tp1_2r", "params": make_params(tp1_r_mult=2.0, tp2_r_mult=4.0), "exclude_dates": False},
    {"name": "tp1_3r", "params": make_params(tp1_r_mult=3.0, tp2_r_mult=6.0), "exclude_dates": False},
    {"name": "tp2_5r", "params": make_params(tp1_r_mult=1.5, tp2_r_mult=5.0), "exclude_dates": False},
    {"name": "filter_0_1_sl", "params": make_params(max_sl_pct=1.0), "exclude_dates": False},
    {"name": "timeout_30", "params": make_params(trade_timeout=30), "exclude_dates": False},
    {"name": "timeout_40", "params": make_params(trade_timeout=40), "exclude_dates": False},
]


def build_exclude_dates(df: pd.DataFrame, count: int = 3):
    if df is None or df.empty or "Date" not in df.columns:
        return []
    dates = [str(x).strip() for x in df["Date"].head(count).tolist()]
    normalized = [backtester.normalize_date_value(x) for x in dates]
    exclude = list(dict.fromkeys(dates + normalized))

    if "Volume" in df.columns:
        volumes = pd.to_numeric(df["Volume"], errors="coerce")
        finite = volumes.replace([float("inf"), float("-inf")], pd.NA).dropna()
        if not finite.empty:
            cutoff = finite.quantile(0.05)
            low_volume_dates = df.loc[volumes <= cutoff, "Date"].astype(str).str.strip().tolist()
            exclude.extend(low_volume_dates)
            exclude.extend(backtester.normalize_date_value(x) for x in low_volume_dates)

    return list(dict.fromkeys(exclude))


def summarize_trades(trades):
    if not trades:
        return {
            "total_trades": 0,
            "filled": 0,
            "closed": 0,
            "win_rate": 0.0,
            "total_r": 0.0,
            "sl_moved": 0,
            "sl_be": 0,
            "be_stopout_fraction_moved": 0.0,
            "be_stopout_fraction_all": 0.0,
        }

    filled = [t for t in trades if t.filled]
    closed = [t for t in filled if t.closed and t.exit_reason != "NOT_FILLED"]
    moved = [t for t in trades if t.sl_moved_to_be]
    sl_be = [t for t in trades if t.exit_reason == "SL_BE"]
    wins = [t for t in closed if t.gross_pnl_r > 0]
    total_r = sum(t.pnl_r for t in closed)
    return {
        "total_trades": len(trades),
        "filled": len(filled),
        "closed": len(closed),
        "win_rate": (len(wins) / len(closed)) if closed else 0.0,
        "total_r": total_r,
        "sl_moved": len(moved),
        "sl_be": len(sl_be),
        "be_stopout_fraction_moved": (len(sl_be) / len(moved)) if moved else 0.0,
        "be_stopout_fraction_all": (len(sl_be) / len(trades)) if trades else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(description="Run OB_Part ablation sweep")
    parser.add_argument(
        "--no-fees-tax",
        action="store_true",
        help="Disable fees and tax deductions (use gross pnl_r).",
    )
    args = parser.parse_args()
    include_fees_tax = not args.no_fees_tax

    rows = []
    csv_files = sorted(CSV_DIR.glob("*.csv"))
    print(f"Found {len(csv_files)} CSV files")
    print("\nFinal ablation strategy context:")
    for key, text in STRATEGY_DEFINITIONS.items():
        print(f"  - {key}: {text}")
    print("Execution scope: OB_BE, OB_Part, OB_Part_NoBE, OB_TP1, OB_Trail.")
    print(f"Fees/tax included: {include_fees_tax}")

    for config in CONFIGS:
        config_name = config["name"]
        params = replace(config["params"], include_fees_and_tax=include_fees_tax)
        print(f"\nRunning config: {config_name}")
        all_trades = []
        scanned = 0
        for fp in csv_files:
            scanned += 1
            sym = get_symbol(fp)
            print(f"  {scanned:>3}/{len(csv_files)} {sym}", end="\r")
            df = load_csv(fp)
            if df is None:
                continue
            df = df.drop_duplicates(subset=["Date"], keep="last")
            df.reset_index(drop=True, inplace=True)
            run_params = params
            if config["exclude_dates"]:
                run_params = backtester.BacktestParams(**{**params.__dict__})
                run_params.exclude_dates = build_exclude_dates(df, count=3)
            all_trades.extend(backtester.run_backtest_single(df, sym, STRATEGIES, params=run_params))

        print("")
        trades_path = OUTPUT_DIR / f"trades_{config_name}.csv"
        backtester.export_trades_csv(all_trades, trades_path)

        overall = summarize_trades(all_trades)
        row = {"config": config_name, **overall}
        rows.append(row)
        print(
            f"  total_r={overall['total_r']:.2f} | win_rate={overall['win_rate']:.1%} | "
            f"sl_be={overall['sl_be']} | moved={overall['sl_moved']} | "
            f"be_stopout_fraction_moved={overall['be_stopout_fraction_moved']:.1%}"
        )

        per_strategy = []
        for strategy in STRATEGIES:
            strat_trades = [t for t in all_trades if t.strategy == strategy]
            metrics = summarize_trades(strat_trades)
            per_strategy.append((strategy, metrics))
            print(
                f"    {strategy:<20} total_r={metrics['total_r']:.2f} | win_rate={metrics['win_rate']:.1%} | "
                f"SL_BE={metrics['sl_be']} | moved={metrics['sl_moved']}"
            )

        for strategy, metrics in per_strategy:
            rows.append({"config": config_name, "strategy": strategy, **metrics})

    summary = pd.DataFrame(rows)
    summary_path = OUTPUT_DIR / "filter_ablation_summary.csv"
    summary.to_csv(summary_path, index=False)

    metadata_path = OUTPUT_DIR / "filter_ablation_strategy_context.txt"
    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("Final ablation strategy context\n")
        f.write("================================\n")
        for key, text in STRATEGY_DEFINITIONS.items():
            f.write(f"{key}: {text}\n")
        f.write("\nExecution scope: OB_BE, OB_Part, OB_Part_NoBE, OB_TP1, OB_Trail.\n")
        if include_fees_tax:
            f.write("Fees/tax model: Net pnl_r includes broker, NEPSE, SEBON, SEBO sell fee, DP charge, and 7.5% CGT on profitable closes.\n")
        else:
            f.write("Fees/tax model: Disabled via --no-fees-tax. pnl_r is gross return in R.\n")

    print(f"\nSaved summary to {summary_path}")
    print(f"Saved strategy context to {metadata_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

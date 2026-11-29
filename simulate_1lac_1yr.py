"""
Simulate Rs 1,00,000 (1 Lac) Capital All-In (1 Stock at a Time) Over Last 1 Year
==============================================================================
Uses all 270 equity symbols in csvs/symbol_names.json across all 7 Saptarishis,
going 100% all-in on one trade at a time when price enters the Order Block,
and plots the net P&L / equity curve over time (output/pnl_1lac_1yr.png).
"""

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import backtester
from scanner import load_csv, get_symbol
from daily_saptarishi_pipeline import SAPTARISHI, CSV_DIR, SYMBOL_NAMES_PATH, OUTPUT_DIR

INITIAL_CAPITAL = 100_000.0
START_DATE = "2025/11/28"
END_DATE = "2026/11/27"


def main():
    with SYMBOL_NAMES_PATH.open("r", encoding="utf-8") as f:
        symbol_names = json.load(f)
    allowed = {k.upper() for k in symbol_names.keys()}

    datasets = []
    for fp in sorted(CSV_DIR.glob("*.csv")):
        sym = get_symbol(fp)
        if sym.upper() not in allowed:
            continue
        df = load_csv(fp)
        if df is not None and len(df) >= 30:
            df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
            datasets.append((sym, df))

    print(f"Loaded {len(datasets)} equity datasets. Simulating {START_DATE} -> {END_DATE} with Rs {INITIAL_CAPITAL:,.0f}...\n")

    fig, ax = plt.subplots(figsize=(13, 7))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]

    summary_rows = []
    best_log = None
    best_final = -1.0

    for idx, rishi in enumerate(SAPTARISHI):
        p = replace(backtester.BacktestParams(), include_fees_and_tax=True, **rishi["params"])
        all_trades = []
        for sym, df in datasets:
            trades = backtester.run_backtest_single(df, sym, params=p, strategies=["OB_Part"])
            for t in trades:
                if t.filled and t.closed and t.direction == "LONG":
                    if START_DATE <= t.entry_date <= END_DATE:
                        all_trades.append(t)

        # Chronological sort by entry date, then symbol
        all_trades.sort(key=lambda t: (t.entry_date, t.symbol))

        capital = INITIAL_CAPITAL
        busy_until = ""
        curve_dates = [datetime.strptime(START_DATE, "%Y/%m/%d")]
        curve_pnl = [0.0]
        taken = []

        for t in all_trades:
            if t.entry_date <= busy_until:
                continue
            risk_pct = (t.risk / t.fill_price) if t.fill_price > 0 else 0.0
            pnl_rs = capital * risk_pct * t.net_pnl_r
            capital += pnl_rs
            busy_until = t.exit_date

            taken.append({
                "symbol": t.symbol,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "entry_price": round(t.fill_price, 2),
                "exit_price": round(t.exit_price, 2),
                "sl_pct": round(risk_pct * 100, 2),
                "reason": t.exit_reason,
                "net_r": round(t.net_pnl_r, 2),
                "pnl_rs": round(pnl_rs, 2),
                "capital": round(capital, 2),
            })

            exit_dt = datetime.strptime(t.exit_date, "%Y/%m/%d")
            curve_dates.append(exit_dt)
            curve_pnl.append(capital - INITIAL_CAPITAL)

        # Extend curve to END_DATE
        end_dt = datetime.strptime(END_DATE, "%Y/%m/%d")
        if curve_dates[-1] < end_dt:
            curve_dates.append(end_dt)
            curve_pnl.append(curve_pnl[-1])

        net_pnl = capital - INITIAL_CAPITAL
        roi_pct = (net_pnl / INITIAL_CAPITAL) * 100.0
        wins = sum(1 for x in taken if x["net_r"] > 0)
        wr = (wins / len(taken) * 100.0) if taken else 0.0

        summary_rows.append({
            "Saptarishi": rishi["name"].split(" (")[0],
            "Trades": len(taken),
            "Wins": wins,
            "WR%": round(wr, 1),
            "Final Capital (Rs)": round(capital, 2),
            "Net PnL (Rs)": round(net_pnl, 2),
            "ROI%": round(roi_pct, 2),
        })

        if capital > best_final:
            best_final = capital
            best_log = (rishi["name"], taken)

        short_name = rishi["name"].split(" (")[0]
        ax.step(
            curve_dates,
            curve_pnl,
            where="post",
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=f"{short_name}: Rs {net_pnl:+,.0f} ({roi_pct:+.1f}%, {len(taken)} trades)",
        )

    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.6, label="Breakeven (Rs 1,00,000)")
    ax.set_title("NEPSE Saptarishi — 1 Year All-In Simulation (Rs 1,00,000 Capital, 1 Stock at a Time)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Cumulative Net P&L (NPR)", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()

    out_png = OUTPUT_DIR / "pnl_1lac_1yr.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    df_sum = pd.DataFrame(summary_rows)
    print("=== 1-YEAR ALL-IN SIMULATION SUMMARY (Rs 1,00,000 Capital) ===")
    print(df_sum.to_string(index=False))
    print(f"\nSaved plot to: {out_png}")

    if best_log:
        print(f"\n=== TRADE LOG FOR TOP PERFORMER: {best_log[0]} ===")
        print(pd.DataFrame(best_log[1]).to_string(index=False))


if __name__ == "__main__":
    main()

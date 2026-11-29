"""
Simulate Rs 10,00,000 (10 Lac) Capital with 5 Concurrent Slots
==============================================================
Simulates the 7 Crash-Resilient ICT Saptarishi models across all 270 NEPSE equities
with market regime & PD-array protection, 1.5% fixed-risk position sizing
(halved to 0.75% when account DD >= 5%, capped at 20% slot size), max 2 new
entries per day, and plots both:
  1) Last 1 Year (2025/11/28 -> 2026/11/27): output/pnl_10lac_5slots_1yr.png
  2) Multi-Regime 4.5 Years (2022/05/01 -> 2026/11/27): output/pnl_10lac_5slots_4yr.png
"""

from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, List, Tuple
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

import backtester
from daily_saptarishi_pipeline import SAPTARISHI, OUTPUT_DIR, load_equity_datasets

INITIAL_CAPITAL = 1_000_000.0
MAX_SLOTS = 5
MAX_NEW_PER_DAY = 2
RISK_PER_TRADE_PCT = 0.015
DD_THROTTLE_PCT = 5.0
START_1YR = "2025/11/28"
START_4YR = "2022/05/01"
END_DATE = "2026/11/27"


def simulate_portfolio_window(
    all_trades: List[backtester.BTTrade],
    start_date: str,
    end_date: str,
) -> Dict[str, Any]:
    """Run chronologically ordered 5-slot fixed-risk simulation over [start_date, end_date]."""
    window_trades = [t for t in all_trades if start_date <= t.entry_date <= end_date]
    window_trades.sort(key=lambda t: (t.entry_date, t.symbol))
    all_dates = sorted({t.entry_date for t in window_trades} | {t.exit_date for t in window_trades})

    cash = INITIAL_CAPITAL
    open_positions: List[Dict[str, Any]] = []
    taken: List[Dict[str, Any]] = []
    curve_dates = [datetime.strptime(start_date, "%Y/%m/%d")]
    curve_pnl = [0.0]
    peak_equity = INITIAL_CAPITAL
    max_dd_pct = 0.0

    trades_by_entry: Dict[str, List[backtester.BTTrade]] = {}
    for t in window_trades:
        trades_by_entry.setdefault(t.entry_date, []).append(t)

    for d in all_dates:
        still_open = []
        closed_today = False
        for pos in open_positions:
            if pos["exit_date"] <= d:
                cash += pos["alloc"] + pos["pnl_rs"]
                pos["record"]["capital_after"] = round(cash + sum(x["alloc"] for x in still_open), 2)
                closed_today = True
            else:
                still_open.append(pos)
        open_positions = still_open

        realized_eq = cash + sum(p_["alloc"] for p_ in open_positions)
        if closed_today:
            peak_equity = max(peak_equity, realized_eq)
            dd = (peak_equity - realized_eq) / peak_equity * 100.0
            max_dd_pct = max(max_dd_pct, dd)
            curve_dates.append(datetime.strptime(d, "%Y/%m/%d"))
            curve_pnl.append(realized_eq - INITIAL_CAPITAL)

        cur_dd_pct = (peak_equity - realized_eq) / peak_equity * 100.0 if peak_equity > 0 else 0.0
        risk_pct_eq = RISK_PER_TRADE_PCT * (0.5 if cur_dd_pct >= DD_THROTTLE_PCT else 1.0)
        opened_today = 0

        for t in trades_by_entry.get(d, []):
            if len(open_positions) >= MAX_SLOTS or opened_today >= MAX_NEW_PER_DAY:
                break
            if any(p_["symbol"] == t.symbol for p_ in open_positions):
                continue

            total_eq = cash + sum(p_["alloc"] for p_ in open_positions)
            sl_frac = (t.risk / t.fill_price) if t.fill_price > 0 else 0.0
            if sl_frac <= 0:
                continue

            alloc = min(cash, total_eq / MAX_SLOTS, (total_eq * risk_pct_eq) / sl_frac)
            if alloc <= 0:
                continue

            pnl_rs = alloc * sl_frac * t.net_pnl_r
            cash -= alloc
            opened_today += 1

            rec = {
                "symbol": t.symbol,
                "entry_date": t.entry_date,
                "exit_date": t.exit_date,
                "alloc_rs": round(alloc, 0),
                "entry_price": round(t.fill_price, 2),
                "exit_price": round(t.exit_price, 2),
                "sl_pct": round(sl_frac * 100, 2),
                "reason": t.exit_reason,
                "net_r": round(t.net_pnl_r, 2),
                "pnl_rs": round(pnl_rs, 2),
                "capital_after": 0.0,
            }
            taken.append(rec)
            open_positions.append({
                "symbol": t.symbol,
                "alloc": alloc,
                "pnl_rs": pnl_rs,
                "exit_date": t.exit_date,
                "record": rec,
            })

    for pos in open_positions:
        cash += pos["alloc"] + pos["pnl_rs"]
        pos["record"]["capital_after"] = round(cash, 2)

    end_dt = datetime.strptime(END_DATE, "%Y/%m/%d")
    if curve_dates[-1] < end_dt:
        curve_dates.append(end_dt)
        curve_pnl.append(cash - INITIAL_CAPITAL)

    net_pnl = cash - INITIAL_CAPITAL
    roi_pct = (net_pnl / INITIAL_CAPITAL) * 100.0
    wins = sum(1 for x in taken if x["net_r"] > 0)
    wr = (wins / len(taken) * 100.0) if taken else 0.0

    return {
        "trades": len(taken),
        "wins": wins,
        "wr": round(wr, 1),
        "max_dd_pct": round(max_dd_pct, 2),
        "final_cap": round(cash, 2),
        "net_pnl": round(net_pnl, 2),
        "roi_pct": round(roi_pct, 2),
        "curve_dates": curve_dates,
        "curve_pnl": curve_pnl,
        "taken": taken,
    }


def run_and_plot_window(
    rishi_trades: List[Tuple[Dict[str, Any], List[backtester.BTTrade]]],
    start_date: str,
    title: str,
    out_filename: str,
    print_top_log: bool = False,
) -> pd.DataFrame:
    fig, ax = plt.subplots(figsize=(13, 7))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2"]
    summary_rows = []
    best_log = None
    best_final = -1.0

    for idx, (rishi, trades) in enumerate(rishi_trades):
        res = simulate_portfolio_window(trades, start_date, END_DATE)
        short_name = rishi["name"].split(" (")[0]
        strat = rishi.get("strategy", "OB_Part")
        summary_rows.append({
            "Saptarishi": short_name,
            "Strategy": strat,
            "Trades": res["trades"],
            "Wins": res["wins"],
            "WR%": res["wr"],
            "MaxDD%": res["max_dd_pct"],
            "Final Capital (Rs)": res["final_cap"],
            "Net PnL (Rs)": res["net_pnl"],
            "ROI%": res["roi_pct"],
        })
        if res["final_cap"] > best_final:
            best_final = res["final_cap"]
            best_log = (rishi["name"], res["taken"])

        ax.step(
            res["curve_dates"],
            res["curve_pnl"],
            where="post",
            linewidth=2.2,
            color=colors[idx % len(colors)],
            label=f"{short_name} [{strat}]: Rs {res['net_pnl']:+,.0f} ({res['roi_pct']:+.1f}%, {res['trades']}t, DD {res['max_dd_pct']:.1f}%)",
        )

    ax.axhline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.6, label="Breakeven (Rs 10,00,000)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Cumulative Net P&L (NPR)", fontsize=11)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()

    out_png = OUTPUT_DIR / out_filename
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    df_sum = pd.DataFrame(summary_rows)
    print(f"\n=== {title} ===")
    print(df_sum.to_string(index=False))
    print(f"Saved plot to: {out_png}")

    if print_top_log and best_log and best_log[1]:
        print(f"\n=== TRADE LOG FOR TOP PERFORMER: {best_log[0]} ===")
        print(pd.DataFrame(best_log[1]).to_string(index=False))

    return df_sum


def main():
    datasets, market_regime = load_equity_datasets()
    print(f"Loaded {len(datasets)} equity datasets + market regime ({len(market_regime)} days). Running Crash-Resilient Simulations...\n")

    rishi_trades: List[Tuple[Dict[str, Any], List[backtester.BTTrade]]] = []
    for rishi in SAPTARISHI:
        strat = rishi.get("strategy", "OB_Part")
        p = replace(backtester.BacktestParams(), include_fees_and_tax=True, **rishi["params"])
        all_trades = []
        for sym, df in datasets:
            trades = backtester.run_backtest_single(
                df, sym, strategies=[strat], params=p, market_regime=market_regime
            )
            for t in trades:
                if t.filled and t.closed and t.direction == "LONG":
                    all_trades.append(t)
        rishi_trades.append((rishi, all_trades))

    run_and_plot_window(
        rishi_trades,
        START_1YR,
        "NEPSE Crash-Resilient Saptarishi — 1 Year (Rs 10,00,000 | 5 Slots | 1.5% Risk)",
        "pnl_10lac_5slots_1yr.png",
        print_top_log=True,
    )
    run_and_plot_window(
        rishi_trades,
        START_4YR,
        "NEPSE Crash-Resilient Saptarishi — 4.5 Years Multi-Regime (Rs 10,00,000 | 5 Slots | 1.5% Risk)",
        "pnl_10lac_5slots_4yr.png",
        print_top_log=False,
    )


if __name__ == "__main__":
    main()

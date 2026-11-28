"""
Fee Impact Diagnostic — understand exactly where fees eat the edge
and what parameter changes could restore profitability.
"""
from pathlib import Path
import pandas as pd
import numpy as np

CSV_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\csvs")
OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")

# Load the baseline trades (with fees)
trades_path = OUTPUT_DIR / "trades_baseline.csv"
df = pd.read_csv(trades_path)

# Only look at filled+closed trades
df = df[df["filled"] & df["closed"] & (df["exit_reason"] != "NOT_FILLED")].copy()

print(f"Total closed trades: {len(df)}")
print(f"Strategies present: {df['strategy'].unique()}")
print()

# ── 1. Fee impact analysis per strategy ─────────────────────────────
print("=" * 80)
print("1. FEE IMPACT PER STRATEGY")
print("=" * 80)
for strat in df["strategy"].unique():
    s = df[df["strategy"] == strat]
    avg_gross = s["gross_pnl_r"].mean()
    avg_net = s["pnl_r"].mean()
    avg_fee_r = avg_gross - avg_net
    total_fee_npr = s["fees_total"].sum()
    total_cgt_npr = s["cgt_paid"].sum()
    total_gross_npr = s["gross_pnl_npr"].sum()
    total_net_npr = s["net_pnl_npr"].sum()
    
    print(f"\n  {strat}:")
    print(f"    Trades: {len(s)}")
    print(f"    Avg gross R:  {avg_gross:+.4f}")
    print(f"    Avg net R:    {avg_net:+.4f}")
    print(f"    Avg fee drag: {avg_fee_r:.4f} R per trade")
    print(f"    Total fees:   Rs {total_fee_npr:,.0f}")
    print(f"    Total CGT:    Rs {total_cgt_npr:,.0f}")
    print(f"    Total gross:  Rs {total_gross_npr:,.0f}")
    print(f"    Total net:    Rs {total_net_npr:,.0f}")

# ── 2. Exit reason breakdown ────────────────────────────────────────
print()
print("=" * 80)
print("2. EXIT REASON BREAKDOWN (OB_Part)")
print("=" * 80)
ob_part = df[df["strategy"] == "OB_Part"].copy()
for reason in ob_part["exit_reason"].value_counts().index:
    subset = ob_part[ob_part["exit_reason"] == reason]
    print(f"\n  {reason}: {len(subset)} trades ({100*len(subset)/len(ob_part):.1f}%)")
    print(f"    Avg gross R: {subset['gross_pnl_r'].mean():+.3f}")
    print(f"    Avg net R:   {subset['pnl_r'].mean():+.3f}")
    print(f"    Total net R: {subset['pnl_r'].sum():+.2f}")

# ── 3. SL% distribution and fee impact ──────────────────────────────
print()
print("=" * 80)
print("3. SL% DISTRIBUTION vs FEE IMPACT (OB_Part)")
print("=" * 80)

ob_part["sl_pct"] = abs(ob_part["fill_price"] - ob_part["sl"]) / ob_part["fill_price"] * 100
ob_part["fee_as_pct_of_R"] = ob_part["fees_total"] / (ob_part["risk"] * (ob_part["qty"].clip(lower=0.01))) * 100

# Bin by SL%
bins = [0, 1, 2, 3, 4, 5, 7, 10, 100]
labels = ["0-1%", "1-2%", "2-3%", "3-4%", "4-5%", "5-7%", "7-10%", "10%+"]
ob_part["sl_bin"] = pd.cut(ob_part["sl_pct"], bins=bins, labels=labels, right=False)

for bin_label in labels:
    subset = ob_part[ob_part["sl_bin"] == bin_label]
    if len(subset) == 0:
        continue
    wins = (subset["gross_pnl_r"] > 0).sum()
    print(f"\n  SL = {bin_label}: {len(subset)} trades, win_rate={100*wins/len(subset):.1f}%")
    print(f"    Avg gross R:    {subset['gross_pnl_r'].mean():+.3f}")
    print(f"    Avg net R:      {subset['pnl_r'].mean():+.3f}")
    print(f"    Total gross R:  {subset['gross_pnl_r'].sum():+.2f}")
    print(f"    Total net R:    {subset['pnl_r'].sum():+.2f}")
    print(f"    Avg fee as %R:  {subset['fee_as_pct_of_R'].mean():.1f}%")

# ── 4. What-if: different R-multiples for TP ────────────────────────
print()
print("=" * 80)
print("4. WHAT-IF: REQUIRED BREAKEVEN WIN RATES AT DIFFERENT SL% LEVELS")
print("=" * 80)
print("   (Position = Rs 1,000,000, Broker rate = 0.34%)")

position_val = 1_000_000
# Approximate total round-trip fee rate (buy+sell)
# broker 0.34%*2 + nepse 0.0067%*2 + sebon 0.002%*2 + sebo_sell 0.015% + DP 25/1M
fee_rate_rt = 2 * 0.0034 + 2 * 0.000067 + 2 * 0.00002 + 0.00015 + 25 / position_val
fee_npr = position_val * fee_rate_rt
print(f"\n  Round-trip fee rate: {fee_rate_rt*100:.4f}%")
print(f"  Round-trip fee NPR: Rs {fee_npr:,.0f}")

cgt_rate = 0.075

print(f"\n  {'SL%':>5} | {'1R (NPR)':>10} | {'Fee/R':>7} | {'BE WR @ 1.5R':>13} | {'BE WR @ 3.0R':>13} | {'BE WR @ 5.0R':>13}")
print(f"  {'-'*5}-+-{'-'*10}-+-{'-'*7}-+-{'-'*13}-+-{'-'*13}-+-{'-'*13}")

for sl_pct in [1, 2, 3, 4, 5, 6, 8, 10]:
    r_npr = position_val * (sl_pct / 100)
    fee_r = fee_npr / r_npr  # Fee expressed in R units
    
    # For each TP multiple, what win rate is needed to break even?
    # Win: gross_R * (1 - cgt_rate) - fee_r
    # Loss: -1.0 - fee_r (fee on losing trades too, but no CGT)
    # Actually: fee is charged on both wins and losses
    # BE: wr * (tp_r - fee_r - tp_r*cgt_rate) + (1-wr) * (-1.0 - fee_r) = 0
    # wr * (tp_r*(1-cgt_rate) - fee_r) = (1-wr) * (1.0 + fee_r)
    # wr * (tp_r*(1-cgt_rate) - fee_r + 1.0 + fee_r) = 1.0 + fee_r
    # wr = (1.0 + fee_r) / (tp_r*(1-cgt_rate) + 1.0)
    
    be_rates = []
    for tp_r in [1.5, 3.0, 5.0]:
        # Win net = tp_r - fee_r - max(0, tp_r)*cgt_rate
        win_net = tp_r - fee_r - tp_r * cgt_rate
        # Loss net = -1.0 - fee_r
        loss_net = -1.0 - fee_r
        # BE: wr * win_net + (1-wr) * loss_net = 0
        # wr = -loss_net / (win_net - loss_net)
        be_wr = -loss_net / (win_net - loss_net)
        be_rates.append(be_wr)
    
    print(f"  {sl_pct:>4}% | {r_npr:>10,.0f} | {fee_r:>6.3f}R | {be_rates[0]:>12.1%} | {be_rates[1]:>12.1%} | {be_rates[2]:>12.1%}")

# ── 5. Current strategy performance by holding period ───────────────
print()
print("=" * 80)
print("5. PERFORMANCE BY HOLDING PERIOD (OB_Part)")
print("=" * 80)

ob_part["holding_bars"] = ob_part["exit_bar"] - ob_part["fill_bar"]
hold_bins = [0, 3, 5, 8, 12, 20, 100]
hold_labels = ["1-3d", "4-5d", "6-8d", "9-12d", "13-20d", "20d+"]
ob_part["hold_bin"] = pd.cut(ob_part["holding_bars"], bins=hold_bins, labels=hold_labels, right=True)

for label in hold_labels:
    subset = ob_part[ob_part["hold_bin"] == label]
    if len(subset) == 0:
        continue
    wins = (subset["gross_pnl_r"] > 0).sum()
    print(f"\n  Hold = {label}: {len(subset)} trades, win_rate={100*wins/len(subset):.1f}%")
    print(f"    Avg gross R:   {subset['gross_pnl_r'].mean():+.3f}")
    print(f"    Avg net R:     {subset['pnl_r'].mean():+.3f}")
    print(f"    Total net R:   {subset['pnl_r'].sum():+.2f}")

# ── 6. Summary: what needs to change ────────────────────────────────
print()
print("=" * 80)
print("6. SUMMARY: PATHS TO PROFITABILITY")
print("=" * 80)

total_trades_part = len(ob_part)
total_gross_r = ob_part["gross_pnl_r"].sum()
total_fees_r = (ob_part["gross_pnl_r"] - ob_part["pnl_r"]).sum()
total_net_r = ob_part["pnl_r"].sum()
avg_sl_pct = ob_part["sl_pct"].mean()

print(f"""
  Current OB_Part baseline:
    Trades:       {total_trades_part}
    Total gross:  {total_gross_r:+.2f} R
    Total fees:   {total_fees_r:.2f} R  (this is what fees+CGT eat)
    Total net:    {total_net_r:+.2f} R
    Avg SL%:      {avg_sl_pct:.2f}%
    Fee drag/trade: {total_fees_r/total_trades_part:.3f} R
    
  To break even you need to recover {abs(total_net_r):.0f}R across {total_trades_part} trades
  = {abs(total_net_r)/total_trades_part:.3f} R per trade improvement needed.
""")

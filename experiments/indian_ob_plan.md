# NSE order-block experiment

Use the repository's existing bullish order-block signal, confirmed swing trend,
and risk geometry. Test the long side of NSE cash equities. Compare 1-hour
intraday with 1-hour, session-aligned 2-hour, and daily delivery. Data are
Upstox timestamped hourly OHLCV in `indian_data/hourly_1h`.

Use 2024 for discovery, 2025 for validation and shortlist selection, and 2026
for the final holdout. Use earlier data for warm-up and liquidity ranking.
Rank up to 80 NSE EQ stocks per year on prior-calendar-year median daily
rupee turnover, using hourly close times volume as the turnover proxy.
Require 150 complete sessions and a median daily turnover of at least
₹5 crore. Record the universe and coverage. The source
snapshot can still have survivorship bias and missing corporate actions.

Include OB_Base and the original NEPSE-style OB_BE anchor where feasible.
Run one-at-a-time ablations on an India-scaled OB_BE baseline: BE removed,
conditional BE, exit at TP1, partial TP1, close-break trailing, SMA trend,
min/max stop, bearish zone clearance, and OB polarity if feasible. Sweep
ATR stop buffer, target R, and holding timeout. Cross benchmark timeframes on
identical dates. Record every configuration and all discovery/validation
metrics. Pick candidates by validation profitability with adequate trade
count and discovery confirmation, with a cap per trading mode. Freeze the
shortlist before computing holdout returns. Report negative results too.

Keep the legacy engine intact. Reuse its signal geometry and filters.
Signal forms at candle close. Limit entry can execute in later candles only.
Use gap-aware stops, prioritize stop when sequencing is ambiguous, skip
fill-bar upside, and apply breakeven and trail logic prospectively. Intraday
orders expire the same day and no overnight exposure is allowed. Prefer a
scheduled 15:15 candle-open square-off for intraday. Build aggregate bars
within the 09:15-15:30 session. Do not forward-fill missing candles. Include
integer shares and Indian transaction charges per execution, with slippage
stress. Use a chronological ₹10 lakh, five-slot, equal cap portfolio. Entry
priority must depend only on knowable data, and same-bar exit proceeds must
not fund entries. Compare against an explicitly identified benchmark.

Transaction-cost reference: https://upstox.com/brokerage-charges/ .
Use flat ₹20 delivery brokerage and min(₹20, 0.1% turnover) intraday per
order. Delivery STT 0.1% both sides, intraday STT 0.025% on sells.
Stamp duty buy-side 0.015% delivery and 0.003% intraday. NSE cash charges
0.00297% per side through Feb 2026 and 0.00307% from Mar 2026 (use
0.00297% as documented approximation for older 2024 bars if needed).
SEBI 0.0001% of turnover. Include NSE IPFT where material, GST, and a
₹20 per symbol per sell day delivery DP fee plus GST. Model 5 bps per side
and stress 10 bps per side. Report pre personal income/capital gains tax.

Implement a reproducible CLI, keep findings separate from existing output,
and verify with small synthetic cases and a real-data smoke run. At minimum
export configuration metrics, frozen shortlist, holdout stats, ablation
deltas, and individual trade records for shortlisted portfolios. Record
peak-to-trough drawdown basis explicitly. Where feasible include MTM and
quarter breakdown. Avoid fetching new data or accessing secrets.

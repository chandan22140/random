# Six-hour NSE ICT research run

The requested window runs through 09:52 IST on December 19, 2026. Use the
supplied `indian_data` OHLCV and the local `ICT_books` collection. AGY owns the
data panel, standalone signal library, and checkpointed backtest runner. SOL
specifies the experiments, checks the implementation and evidence, and supervises
the time-bounded run. This is offline research with simulated orders.

## Coverage

- Map each PDF to standalone strategy families, supporting components, duplicated
  material, or specific data requirements. Report the missing inputs for canonical
  strategies requiring sub-hour bars, US or London venue sessions, event calendars,
  pair synchronization, or discretionary decisions.
- Build genuinely standalone signal recipes when the OHLCV permits and label any
  NSE or coarse-candle adaptation as a proxy. Include strategy controls. Measure
  intraday long, short, and combined performance and delivery long performance on
  supported 1-hour, 2-hour, daily, and weekly bars.
- Use all supplied ordinary equities with enough prior-session history for the
  specific signal and a feasible simulated fill. Report source counts,
  skipped sessions, symbols with insufficient data, and restricted security
  types. The fund cohort is separate from stocks.
- Use previous-year turnover and observed listing age to form liquidity and
  tenure cohorts. Join AMFI classification by ISIN from June of the preceding
  year. Join available current NSE Indices industry labels as a descriptive
  snapshot. Preserve unmapped stocks in an explicit cohort. No market cap or
  sector is inferred from turnover or instrument names.

## Procedure

First run every executable family and supported style on pooled ordinary equities
at 5 and 10 bps per side, under the Indian fee model and capacity constraints.
Cover the category matrix next. Retain empty and thin samples. Check baseline
fee reconciliation, causal feature availability, gaps, board lots, and daily
square-off. Cap assumed entry shares by prior completed volume where appropriate.
Keep the historically observed 2025 and 2026 data identified as retrospective
checks. Reserve 2023–2024 for ranking when refining strategy variants. Record
exact rules and settings, trade count, net return, portfolio drawdown, turnover or
cost, portfolio sizing, and data and execution limitations.

After broad coverage, run the profile and risk sweeps, the cost curve, and the
frozen historical replay. Reserve time for matched swing, ATR, breakeven, and
regime interactions and for individual-stock dispersion. Use the same deadline
across all stages. SQLite checkpoints preserve completed simulations across
restarts.

The separate book workflow tests the setups surfaced by the content audit,
including the 2022 sequence, opening gaps, two-sided liquidity raids, and
20/40/60-session ranges. Native OCR then checks the pages flagged for image
review. The content and OCR indexes record page-level cues and coverage.

The category cost stress report and weekly shortlist record complete four-year
checks after modeled fees and slippage. The supplied stock snapshot can omit
delisted securities and historical eligibility restrictions.

Public classification provenance is in
`output/indian_ict_overnight/metadata/sources.json`. The supervisor status is
`output/indian_ict_overnight/supervisor.json`. Live portfolio progress is in
`output/indian_ict_overnight/report_live.md`. The read-only review is refreshed at
the end of the overnight pipeline under `output/indian_ict_overnight/findings/`.

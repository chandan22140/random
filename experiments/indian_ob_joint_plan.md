# Joint NSE cash-equity order-block study

Keep the previous 100-run ablation reproducible. Build the joint search in new
modules. Retain the original three-candle order-block geometry, confirmed swing
trend, and limit retracement entry. The broad sweep tests all requested axes,
including both short-only and long-plus-short intraday portfolios.

## Data and splits

Use the supplied Upstox hourly CSVs, complete regular sessions only. Reuse the
previous loader, manifest, and turnover-ranking rules. Rank up to 160 names from
each preceding calendar year. Cache synchronized matrices for 1h, session 2h,
session 3h, and daily bars. The grouped intraday series retains the 15:15 stub.
Use 2022 for warm-up and ranking, 2023 and 2024 for joint discovery, and keep
2025 out of feedback until a candidate list is frozen. 2025 was examined in the
previous experiment and is a later historical check for this study. Keep 2026
outside the search. Its result from the earlier experiment is already known.
Only replay a newly frozen list when explicitly invoking that stage. Independent
forward confirmation requires data after the current snapshot.

Use complete annual portfolios with cash reset and year-end liquidation.
Holdout universes are formed from lagged turnover under the same rules. Score
on net INR and percentage returns with trading fees per leg, 5 bps per side
and a 10 bps stress scenario. NIFTYBEES is the passive price benchmark. Compare
positive returns, benchmark-relative outcomes, drawdown, and count across
windows. Keep candidate-level records even when they are unprofitable.

## Joint search

Vary hourly and daily delivery, hourly and 2-hour intraday, swing confirmation
lookback, ATR length and buffer, initial stop bounds, target distances,
TP1 handling, entry validity, holding timeout, breakeven timing and gating,
breakeven volume and cushion, partial fractions, trailing activation and ATR
threshold, SMA filter, candle polarity, opposing-zone clearance, market trend,
prior-market drawdown, breadth, portfolio slots, position cap, per-position
risk, and daily entry limit. Intraday sleeves vary long-only, short-only, and
combined directions. Cap cash-equity short exposure with reserved proceeds and
force an exit at the 15:15 open. No overnight shorting. Use a valid conditional
space so an inactive parameter is not mistaken for a tested effect.

Use seeded broad joint sampling plus matched factorial blocks. In a factorial
block vary both factors over a crossed grid on the same background and compute
the difference of differences. Replicate across backgrounds and applicable
timeframes. Cover holding period × target distance, stop buffer × swing
lookback, swing × ATR length, entry expiry × holding period, TP1 × partial
fraction, BE gating × volume, trailing × BE, SMA × market regime, polarity ×
zone clearance, ATR × stop bounds, direction × market regime, direction ×
entry expiry, risk × portfolio slots, and position cap × risk. Broad samples
also test combinations beyond these pairs. Save exact configs, coverage and
interactions with per-window effects. Keep historical results from the older
experiment separate.

## Execution

Signals and trailing decisions are available after the bar closes. Place
entry orders for later bars. Handle gap stops at the open, stop before targets
on ambiguous bars, and skip favorable targets on the fill bar. Model partial
sells and directed trade-side charges. Use whole shares, no leverage, a real
portfolio cash and slot model, and no reuse of proceeds within a candle. Use
the prior close for daily market regime and breadth on all timeframes. Rank
simultaneous fills using known prior-year turnover. Never bridge missing
candles using synthetic execution prices.

## Run and verification

Cache input features, run a real-data pilot, measure throughput, then execute a
large resumable search with deterministic candidate IDs and incremental
results. Confirm long baseline, short-side symmetry, no overnight shorts,
cash reconciliation, signal causality, and date boundaries. Expand or resume
from the same config sequence. Freeze before validation. Reports must identify
the phases each result has survived, and explain survey and selection limits.

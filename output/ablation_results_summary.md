# NEPSE SMC Strategy Ablation Results Summary

## Overview
This document summarizes the performance of 5 variations of the Order Block (OB) strategy tested on daily candle data for 382 NEPSE stocks. All backtests were run with a strict walk-forward, zero-look-ahead engine.

### Strategies Tested:
1. **OB_Base**: Standard Order Block strategy. 1% Stop Loss (SL) buffer, full exit at TP2 (3:1 R:R). No trailing stop.
2. **OB_BE (Breakeven)**: Move SL to Entry (Breakeven) after hitting 1.5R (TP1). Full exit at TP2.
3. **OB_Part (Partial Exits)**: Move SL to Entry AND secure 50% profit when hitting 1.5R. Remaining 50% exits at TP2.
4. **OB_Mom (Momentum)**: Standard OB rules but trades are filtered by RSI(14). Only takes longs if RSI > 50, and shorts if RSI < 50.
5. **OB_WideSL**: Standard OB rules but uses a 2% SL buffer to survive NEPSE volatility.

---

## Performance Metrics

| Strategy Variant | Win Rate | Total P&L (R) | Max Drawdown (R) |
| :--- | :--- | :--- | :--- |
| **OB_Part (Partial Exits)** | 🏆 **41.9%** | 🏆 **-14.54 R** | 🏆 **70.48 R** |
| **OB_Base (Original)** | 33.7% | -26.72 R | 93.04 R |
| **OB_BE (Breakeven SL)** | 28.0% | -37.93 R | 89.63 R |
| **OB_WideSL (2% Buffer)** | 31.3% | -61.35 R | 105.57 R |
| **OB_Mom (RSI Filter)** | 29.8% | -110.89 R | 165.25 R |

*(Note: "R" represents Risk. A Total P&L of -14.54 R means a loss of 14.54 times the initial risk per trade over the entire testing period).*

---

## Key Insights

1. **Active Trade Management is Crucial (`OB_Part`)**
   Taking partial profits significantly improved the strategy. Moving the SL to breakeven and taking 50% profit off the table when the price hit 1.5R was the most successful variation. It drastically increased the win rate to nearly 42% and smoothed out the equity curve (lowest Max Drawdown).

2. **Moving to Breakeven Without Partialing Fails (`OB_BE`)**
   If you move the SL to breakeven at 1.5R but don't take partial profits, performance drops below the baseline. NEPSE's volatility often causes the market to pull back, hit the breakeven stop (stopping the trade out for $0), and then continue to the target. Securing partial profits at TP1 is necessary to offset these pullbacks.

3. **Momentum Indicators Lag (`OB_Mom`)**
   Filtering trades to only take Order Blocks when RSI > 50 (for Longs) performed the worst. Because Order Block trading is inherently a mean-reversion/pullback strategy, by the time price pulls back into the Order Block, the RSI has often dipped below 50. Waiting for RSI confirmation causes late entries or filters out the best setups.

4. **Wider Stops Destroy R:R (`OB_WideSL`)**
   Using a 2% stop-loss buffer instead of a 1% buffer performed poorly. While a wider stop survives a few extra wicks, it increases the risk per trade, pushing the Take Profit targets (which are multiples of risk) further away. The market couldn't reach those distant targets frequently enough.

---

## Conclusion
The `OB_Part` variation is the strongest foundation for this strategy. However, it still yields a slight negative edge over a large sample size. To achieve profitability, further optimizations are needed, such as aggressive partial profit-taking (e.g., 75% at TP1), applying higher timeframe context filters (e.g., trading only in alignment with weekly structure), or incorporating volatility filters.

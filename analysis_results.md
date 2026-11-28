# Why Nothing Works: Fee Structure vs Strategy Edge

## The Fundamental Problem

The OB strategy has a **very thin gross edge** that gets completely destroyed by NEPSE's ~0.72% round-trip fees + 7.5% CGT.

### The Math That Kills Us

Fee drag in R-units follows a **fixed mathematical relationship**:

```
fee_drag_R = round_trip_fee_rate / SL_pct
```

This is true regardless of position sizing method. Examples:

| SL Width | Fee Drag per Trade | Gross Edge Needed to Break Even |
|----------|-------------------|-------------------------------|
| 0.5%     | **1.44R**         | Must average +1.44R per trade  |
| 1%       | **0.72R**         | Must average +0.72R per trade  |
| 2%       | **0.36R**         | Must average +0.36R per trade  |
| 3%       | **0.24R**         | Must average +0.24R per trade  |
| 5%       | **0.14R**         | Must average +0.14R per trade  |
| 10%      | **0.07R**         | Must average +0.07R per trade  |

### What Our Strategy Actually Delivers (Gross)

From earlier `--no-fees-tax` runs, **OB_Part gross** was **+26.37R across 644 trades = +0.041R per trade**.

That's a **4-cent edge** per R-unit risked. But fees cost **~0.34R per trade** on average. The fees are **8× larger than the edge**.

> [!CAUTION]
> No filter or exit tweak can fix a strategy where fees are 8× the gross edge. Filters reduce trade count but don't change the per-trade edge enough.

---

## Sweep Results Summary (OB_Part, best strategy)

| Config | Trades | Win Rate | Total R | R/Trade |
|--------|--------|----------|---------|---------|
| baseline | 644 | 42.2% | -192.74 | -0.299 |
| filter_min_sl_tp | 223 | 35.9% | -79.69 | -0.357 |
| filter_sma_trend | 243 | 33.3% | -127.52 | -0.525 |
| filter_volume | 378 | 39.4% | -105.08 | -0.278 |
| filter_all | 66 | 25.8% | -37.18 | -0.563 |
| tp1_2r | 629 | 36.9% | -212.91 | -0.339 |
| tp1_3r | 619 | 32.3% | -197.79 | -0.320 |
| tp2_5r | 622 | 43.1% | -211.97 | -0.341 |
| **filter_0_1_sl** | **55** | **50.9%** | **-23.48** | **-0.427** |
| timeout_30 | 632 | 43.0% | -176.33 | -0.279 |
| timeout_40 | 628 | 42.8% | -179.14 | -0.285 |

> [!IMPORTANT]
> `filter_0_1_sl` has the best win rate (51%) but the **worst R/trade (-0.427)** because tight SLs amplify fee drag to ~0.72R per trade. This confirms the mathematical relationship above.

---

## Realistic Paths Forward

### Path 1: Require Much Wider Stops (min 5-8% SL)

The only way to make fees manageable is **wide stops** (5%+ SL). This changes the strategy fundamentally — it's no longer tight OB swing trading, it's more like position trading on OB zones.

**Pros:** Fee drag drops to ~0.14R per trade  
**Cons:** Fewer signals, different risk profile, may not suit OB logic

### Path 2: Run Gross-Only (Paper Trading / Signal Generation)

Use the strategy as a **signal generator** only — identify OB setups with edge, but don't auto-trade them. Manually select the best setups to reduce trade count dramatically.

### Path 3: Different Market

NEPSE's fee structure (~0.72% round-trip + CGT) makes high-frequency swing trading structurally unprofitable. Markets with lower fees (e.g., 0.05-0.1% round trip) would make this strategy viable.

### Path 4: Completely Different Strategy Design

Design a strategy specifically for NEPSE's fee structure:
- **Very few, high-conviction trades** (< 50 per year)
- **Wide stops (5-10%)** to dilute fee impact
- **Large R-multiple targets (5-10R)** to overwhelm fees
- **Position/swing trading** on weekly timeframes, not daily OB scalping

> [!NOTE]
> The OB detection logic itself isn't broken — it identifies valid supply/demand zones. The issue is purely that **NEPSE charges too much per transaction** for a strategy that generates hundreds of trades with tight stops.

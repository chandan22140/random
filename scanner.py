"""
NEPSE SMC & ICT Bulk Analysis Scanner
======================================
Scans daily OHLCV CSVs from the NEPSE market and applies Smart Money Concepts
(NEPSE-specific rules + ICT 2026 principles) to generate trade setups.

Usage:
    python scanner.py                     # Scan all CSVs, print CLI report
    python scanner.py --charts            # Also generate interactive HTML charts
    python scanner.py --symbol NABIL      # Analyse a single stock
"""

import os
import sys
import argparse
import warnings
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ─── Configuration ───────────────────────────────────────────────────────────

CSV_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\csvs")
OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
SWING_LOOKBACK = 3          # candles on each side to confirm a swing
LIQ_TOLERANCE_PCT = 0.5     # % tolerance for equal highs/lows

# Mutable config (so main() can update without global declaration issues)
CONFIG = {"min_rr": 2.0}


# ─── Data Structures ─────────────────────────────────────────────────────────

@dataclass
class Swing:
    index: int
    type: str          # 'high' or 'low'
    value: float
    date: str

@dataclass
class Structure:
    index: int
    type: str          # 'BOS' or 'CHoCH'
    direction: str     # 'bullish' or 'bearish'
    value: float
    date: str

@dataclass
class FVG:
    index: int
    type: str          # 'bullish' or 'bearish'
    top: float
    bottom: float
    ce: float          # consequent encroachment (midpoint)
    date: str
    mitigated: bool = False
    first_after_sweep: bool = False   # ICT "First Presented FVG" flag

@dataclass
class OrderBlock:
    index: int
    type: str          # 'bullish' or 'bearish'
    top: float
    bottom: float
    date: str
    valid: bool = True
    mitigated: bool = False

@dataclass
class LiquidityPool:
    type: str          # 'BSL' (buy-side) or 'SSL' (sell-side)
    value: float
    date: str
    swept: bool = False
    swept_index: Optional[int] = None

@dataclass
class TradeSetup:
    symbol: str
    direction: str     # 'LONG' or 'SHORT'
    status: str        # 'Awaiting Pullback', 'In Entry Zone', etc.
    entry: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    rr: float
    poi_type: str      # 'OB', 'First FVG', etc.
    reasoning: str
    trend: str


# ─── 1. Data Ingestion ───────────────────────────────────────────────────────

def load_csv(filepath: Path) -> Optional[pd.DataFrame]:
    """Load a NEPSE CSV with quirk handling."""
    try:
        df = pd.read_csv(filepath)

        # Drop fully empty rows (the blank row after headers)
        df.dropna(how="all", inplace=True)

        # Detect and map columns (case-insensitive)
        col_map = {}
        for col in df.columns:
            cl = col.strip().lower()
            if cl in ("date",):
                col_map["Date"] = col
            elif cl in ("open",):
                col_map["Open"] = col
            elif cl in ("high",):
                col_map["High"] = col
            elif cl in ("low",):
                col_map["Low"] = col
            elif cl in ("close", "ltp"):
                col_map["Close"] = col
            elif cl in ("qty", "volume", "vol"):
                col_map["Volume"] = col

        required = ["Date", "Open", "High", "Low", "Close"]
        for r in required:
            if r not in col_map:
                return None

        rename = {v: k for k, v in col_map.items()}
        df.rename(columns=rename, inplace=True)

        # Keep only what we need
        keep = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume"] if c in df.columns]
        df = df[keep].copy()

        # Clean numeric columns
        for c in ["Open", "High", "Low", "Close", "Volume"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")

        df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)

        # Sort by date ascending (NEPSE CSVs are newest-first)
        df["Date"] = df["Date"].astype(str).str.strip()
        df.sort_values("Date", inplace=True)
        df.reset_index(drop=True, inplace=True)

        if len(df) < 20:
            return None  # Not enough data for meaningful analysis

        return df

    except Exception:
        return None


def get_symbol(filepath: Path) -> str:
    """Extract stock symbol from filename like 'NABIL_table_data.csv'."""
    name = filepath.stem
    return name.replace("_table_data", "").strip()


# ─── 2. Swing Detection ──────────────────────────────────────────────────────

def detect_swings(df: pd.DataFrame, lookback: int = SWING_LOOKBACK) -> List[Swing]:
    """Identify swing highs and lows using a lookback window."""
    swings = []
    n = len(df)
    for i in range(lookback, n - lookback):
        is_high = True
        is_low = True
        for j in range(1, lookback + 1):
            if df.at[i, "High"] <= df.at[i - j, "High"] or df.at[i, "High"] <= df.at[i + j, "High"]:
                is_high = False
            if df.at[i, "Low"] >= df.at[i - j, "Low"] or df.at[i, "Low"] >= df.at[i + j, "Low"]:
                is_low = False
        if is_high:
            swings.append(Swing(index=i, type="high", value=df.at[i, "High"], date=df.at[i, "Date"]))
        if is_low:
            swings.append(Swing(index=i, type="low", value=df.at[i, "Low"], date=df.at[i, "Date"]))
    swings.sort(key=lambda s: s.index)
    return swings


# ─── 3. Structure Mapping (BOS / CHoCH) ──────────────────────────────────────

def map_structure(swings: List[Swing]) -> tuple:
    """Track market structure shifts and determine overall trend."""
    structures = []
    trend = "neutral"

    high_swings = [s for s in swings if s.type == "high"]
    low_swings = [s for s in swings if s.type == "low"]

    if not high_swings or not low_swings:
        return structures, trend

    last_high = high_swings[0]
    last_low = low_swings[0]

    for s in swings[1:]:
        if s.type == "high":
            if s.value > last_high.value:  # Higher High
                if trend == "downtrend":
                    structures.append(Structure(s.index, "CHoCH", "bullish", s.value, s.date))
                    trend = "uptrend"
                elif trend == "uptrend":
                    structures.append(Structure(s.index, "BOS", "bullish", s.value, s.date))
                else:
                    trend = "uptrend"
            elif s.value < last_high.value:  # Lower High
                pass  # continuation in downtrend or developing
            last_high = s
        elif s.type == "low":
            if s.value < last_low.value:  # Lower Low
                if trend == "uptrend":
                    structures.append(Structure(s.index, "CHoCH", "bearish", s.value, s.date))
                    trend = "downtrend"
                elif trend == "downtrend":
                    structures.append(Structure(s.index, "BOS", "bearish", s.value, s.date))
                else:
                    trend = "downtrend"
            last_low = s

    return structures, trend


# ─── 4. Liquidity Detection ──────────────────────────────────────────────────

def detect_liquidity(df: pd.DataFrame, swings: List[Swing]) -> List[LiquidityPool]:
    """Find equal highs (BSL) and equal lows (SSL) plus sweep detection."""
    pools = []
    highs = [s for s in swings if s.type == "high"]
    lows = [s for s in swings if s.type == "low"]

    # Equal Highs → Buy-Side Liquidity (BSL)
    for i in range(len(highs) - 1):
        for j in range(i + 1, min(i + 6, len(highs))):
            pct_diff = abs(highs[i].value - highs[j].value) / highs[i].value * 100
            if pct_diff <= LIQ_TOLERANCE_PCT:
                bsl_val = max(highs[i].value, highs[j].value)
                pool = LiquidityPool("BSL", bsl_val, highs[j].date)
                # Check if swept by any subsequent candle
                for k in range(highs[j].index + 1, len(df)):
                    if df.at[k, "High"] > bsl_val:
                        pool.swept = True
                        pool.swept_index = k
                        break
                pools.append(pool)
                break

    # Equal Lows → Sell-Side Liquidity (SSL)
    for i in range(len(lows) - 1):
        for j in range(i + 1, min(i + 6, len(lows))):
            pct_diff = abs(lows[i].value - lows[j].value) / lows[i].value * 100
            if pct_diff <= LIQ_TOLERANCE_PCT:
                ssl_val = min(lows[i].value, lows[j].value)
                pool = LiquidityPool("SSL", ssl_val, lows[j].date)
                for k in range(lows[j].index + 1, len(df)):
                    if df.at[k, "Low"] < ssl_val:
                        pool.swept = True
                        pool.swept_index = k
                        break
                pools.append(pool)
                break

    return pools


def detect_turtle_soups(df: pd.DataFrame, swings: List[Swing]) -> List[dict]:
    """
    ICT Turtle Soup: price sweeps a major swing high/low, then reverses.
    On daily data this is a PDH/PDL sweep with reversal.
    """
    soups = []
    for s in swings:
        idx = s.index
        if idx + 1 >= len(df):
            continue
        nxt = idx + 1
        if s.type == "low":
            # Bullish turtle soup: candle sweeps prior swing low, next candle closes above current high
            if idx >= 1 and df.at[idx, "Low"] < s.value:
                # The sweep candle wick went below the swing low
                if df.at[nxt, "Close"] > df.at[idx, "High"]:
                    soups.append({"index": idx, "type": "bullish", "swept_value": s.value, "date": df.at[idx, "Date"]})
        elif s.type == "high":
            if idx >= 1 and df.at[idx, "High"] > s.value:
                if df.at[nxt, "Close"] < df.at[idx, "Low"]:
                    soups.append({"index": idx, "type": "bearish", "swept_value": s.value, "date": df.at[idx, "Date"]})
    return soups


# ─── 5. FVG Scanner ──────────────────────────────────────────────────────────

def detect_fvgs(df: pd.DataFrame, turtle_soups: List[dict] = None) -> List[FVG]:
    """
    Detect Fair Value Gaps (3-candle pattern).
    Also applies ICT "First Presented FVG after Turtle Soup" rule.
    """
    fvgs = []
    n = len(df)

    for i in range(2, n):
        c1_high = df.at[i - 2, "High"]
        c1_low = df.at[i - 2, "Low"]
        c3_high = df.at[i, "High"]
        c3_low = df.at[i, "Low"]

        # Bullish FVG (BISI): gap between candle 1 high and candle 3 low
        if c1_high < c3_low:
            fvg = FVG(
                index=i - 1,
                type="bullish",
                top=c3_low,
                bottom=c1_high,
                ce=(c3_low + c1_high) / 2,
                date=df.at[i - 1, "Date"],
            )
            fvgs.append(fvg)

        # Bearish FVG (SIBI): gap between candle 1 low and candle 3 high
        if c1_low > c3_high:
            fvg = FVG(
                index=i - 1,
                type="bearish",
                top=c1_low,
                bottom=c3_high,
                ce=(c1_low + c3_high) / 2,
                date=df.at[i - 1, "Date"],
            )
            fvgs.append(fvg)

    # Mitigation check
    for fvg in fvgs:
        for i in range(fvg.index + 2, n):
            if fvg.type == "bullish" and df.at[i, "Low"] <= fvg.bottom:
                fvg.mitigated = True
                break
            if fvg.type == "bearish" and df.at[i, "High"] >= fvg.top:
                fvg.mitigated = True
                break

    # ICT "First Presented FVG after Turtle Soup"
    if turtle_soups:
        for soup in turtle_soups:
            soup_idx = soup["index"]
            soup_type = soup["type"]
            fvg_type_needed = "bullish" if soup_type == "bullish" else "bearish"
            # Find the first FVG of matching type that forms at or after the soup candle
            for fvg in fvgs:
                if fvg.index >= soup_idx and fvg.type == fvg_type_needed:
                    fvg.first_after_sweep = True
                    break  # only the first one

    return fvgs


# ─── 6. Order Block Detection ────────────────────────────────────────────────

def detect_order_blocks(df: pd.DataFrame) -> List[OrderBlock]:
    """
    NEPSE Rule: A valid Order Block MUST have its wick sweep the prior
    candle's liquidity (high or low) before a displacement move follows.
    """
    obs = []
    n = len(df)

    for i in range(2, n - 1):
        prev = df.iloc[i - 1]
        curr = df.iloc[i]
        nxt = df.iloc[i + 1]

        # Bullish OB: current candle sweeps prior low, next candle is bullish displacement
        if curr["Low"] < prev["Low"] and nxt["Close"] > curr["High"] and nxt["Close"] > nxt["Open"]:
            ob = OrderBlock(
                index=i,
                type="bullish",
                top=curr["High"],
                bottom=curr["Low"],
                date=df.at[i, "Date"],
            )
            obs.append(ob)

        # Bearish OB: current candle sweeps prior high, next candle is bearish displacement
        if curr["High"] > prev["High"] and nxt["Close"] < curr["Low"] and nxt["Close"] < nxt["Open"]:
            ob = OrderBlock(
                index=i,
                type="bearish",
                top=curr["High"],
                bottom=curr["Low"],
                date=df.at[i, "Date"],
            )
            obs.append(ob)

    # Mitigation check
    for ob in obs:
        for i in range(ob.index + 2, n):
            if ob.type == "bullish" and df.at[i, "Low"] <= ob.top:
                ob.mitigated = True
                break
            if ob.type == "bearish" and df.at[i, "High"] >= ob.bottom:
                ob.mitigated = True
                break

    return obs


# ─── 7. Signal Generator ─────────────────────────────────────────────────────

def generate_signals(
    symbol: str,
    df: pd.DataFrame,
    trend: str,
    obs: List[OrderBlock],
    fvgs: List[FVG],
    liquidity: List[LiquidityPool],
) -> Optional[TradeSetup]:
    """
    Combine all SMC/ICT elements to produce a single best trade setup
    for the stock (or None if no valid setup).
    """
    last_close = df.iloc[-1]["Close"]
    last_high = df.iloc[-1]["High"]
    last_low = df.iloc[-1]["Low"]

    # ── Bullish Setup (Uptrend) ──────────────────────────────────────────
    if trend == "uptrend":
        # Priority 1: "First Presented FVG" after a Turtle Soup (ICT rule)
        first_fvgs = [f for f in fvgs if f.type == "bullish" and f.first_after_sweep and not f.mitigated]
        if first_fvgs:
            poi = first_fvgs[-1]  # most recent
            entry = poi.top
            sl = poi.bottom * 0.99
            risk = entry - sl
            if risk <= 0:
                return None
            tp1 = entry + risk * 1.5
            tp2 = entry + risk * 3.0
            tp3 = entry + risk * 5.0
            rr = (tp2 - entry) / risk

            if last_close > entry:
                status = "Awaiting Pullback to First FVG"
            elif entry >= last_close >= sl:
                status = "Price IN Entry Zone!"
            else:
                status = "Below Entry — Watching"

            if rr >= CONFIG["min_rr"]:
                return TradeSetup(
                    symbol=symbol, direction="LONG", status=status,
                    entry=round(entry, 2), sl=round(sl, 2),
                    tp1=round(tp1, 2), tp2=round(tp2, 2), tp3=round(tp3, 2),
                    rr=round(rr, 1), poi_type="First FVG (ICT)",
                    reasoning="First Presented FVG after Turtle Soup sweep in uptrend.",
                    trend=trend,
                )

        # Priority 2: Unmitigated valid Order Block
        bull_obs = [ob for ob in obs if ob.type == "bullish" and not ob.mitigated and ob.valid]
        if bull_obs:
            ob = bull_obs[-1]
            entry = ob.top
            sl = ob.bottom * 0.99
            risk = entry - sl
            if risk <= 0:
                return None
            tp1 = entry + risk * 1.5
            tp2 = entry + risk * 3.0
            tp3 = entry + risk * 5.0
            rr = (tp2 - entry) / risk

            if last_close > entry:
                status = "Awaiting Pullback to OB"
            elif entry >= last_close >= sl:
                status = "Price IN Entry Zone!"
            else:
                status = "Below Entry — Watching"

            if rr >= CONFIG["min_rr"]:
                return TradeSetup(
                    symbol=symbol, direction="LONG", status=status,
                    entry=round(entry, 2), sl=round(sl, 2),
                    tp1=round(tp1, 2), tp2=round(tp2, 2), tp3=round(tp3, 2),
                    rr=round(rr, 1), poi_type="Valid OB (NEPSE)",
                    reasoning="Unmitigated Order Block with sweep in uptrend.",
                    trend=trend,
                )

    # ── Bearish Setup (Downtrend) ────────────────────────────────────────
    elif trend == "downtrend":
        first_fvgs = [f for f in fvgs if f.type == "bearish" and f.first_after_sweep and not f.mitigated]
        if first_fvgs:
            poi = first_fvgs[-1]
            entry = poi.bottom
            sl = poi.top * 1.01
            risk = sl - entry
            if risk <= 0:
                return None
            tp1 = entry - risk * 1.5
            tp2 = entry - risk * 3.0
            tp3 = entry - risk * 5.0
            rr = (entry - tp2) / risk

            if last_close < entry:
                status = "Awaiting Pullback to First FVG"
            elif sl >= last_close >= entry:
                status = "Price IN Entry Zone!"
            else:
                status = "Above Entry — Watching"

            if rr >= CONFIG["min_rr"]:
                return TradeSetup(
                    symbol=symbol, direction="SHORT", status=status,
                    entry=round(entry, 2), sl=round(sl, 2),
                    tp1=round(tp1, 2), tp2=round(tp2, 2), tp3=round(tp3, 2),
                    rr=round(rr, 1), poi_type="First FVG (ICT)",
                    reasoning="First Presented FVG after Turtle Soup sweep in downtrend.",
                    trend=trend,
                )

        bear_obs = [ob for ob in obs if ob.type == "bearish" and not ob.mitigated and ob.valid]
        if bear_obs:
            ob = bear_obs[-1]
            entry = ob.bottom
            sl = ob.top * 1.01
            risk = sl - entry
            if risk <= 0:
                return None
            tp1 = entry - risk * 1.5
            tp2 = entry - risk * 3.0
            tp3 = entry - risk * 5.0
            rr = (entry - tp2) / risk

            if last_close < entry:
                status = "Awaiting Pullback to OB"
            elif sl >= last_close >= entry:
                status = "Price IN Entry Zone!"
            else:
                status = "Above Entry — Watching"

            if rr >= CONFIG["min_rr"]:
                return TradeSetup(
                    symbol=symbol, direction="SHORT", status=status,
                    entry=round(entry, 2), sl=round(sl, 2),
                    tp1=round(tp1, 2), tp2=round(tp2, 2), tp3=round(tp3, 2),
                    rr=round(rr, 1), poi_type="Valid OB (NEPSE)",
                    reasoning="Unmitigated Order Block with sweep in downtrend.",
                    trend=trend,
                )

    return None


# ─── 8. Full Analysis Pipeline ───────────────────────────────────────────────

def analyse_stock(filepath: Path) -> Optional[TradeSetup]:
    """Run the full SMC/ICT pipeline on a single stock CSV."""
    symbol = get_symbol(filepath)
    df = load_csv(filepath)
    if df is None:
        return None

    swings = detect_swings(df)
    if len(swings) < 4:
        return None

    structures, trend = map_structure(swings)
    liquidity = detect_liquidity(df, swings)
    turtle_soups = detect_turtle_soups(df, swings)
    fvgs = detect_fvgs(df, turtle_soups)
    obs = detect_order_blocks(df)

    setup = generate_signals(symbol, df, trend, obs, fvgs, liquidity)
    return setup


# ─── 9. CLI Output ───────────────────────────────────────────────────────────

CYAN = "\033[96m"
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"

def print_header():
    print()
    print(f"{BOLD}{CYAN}+--------------------------------------------------------------------------+{RESET}")
    print(f"{BOLD}{CYAN}|              NEPSE  SMC / ICT  DAILY  SCANNER  v1.0                    |{RESET}")
    print(f"{BOLD}{CYAN}+--------------------------------------------------------------------------+{RESET}")
    print()


def print_setup(s: TradeSetup):
    dir_color = GREEN if s.direction == "LONG" else RED
    dir_icon = "▲" if s.direction == "LONG" else "▼"

    print(f"  {BOLD}{dir_color}{dir_icon} {s.symbol}{RESET}  {DIM}({s.trend}){RESET}")
    print(f"    Direction : {dir_color}{s.direction}{RESET}  │  POI: {YELLOW}{s.poi_type}{RESET}")
    print(f"    Status    : {BOLD}{s.status}{RESET}")
    print(f"    Entry     : {s.entry:<10}  SL : {RED}{s.sl}{RESET}")
    print(f"    TP1       : {GREEN}{s.tp1:<10}{RESET}  TP2: {GREEN}{s.tp2}{RESET}  TP3: {GREEN}{s.tp3}{RESET}")
    print(f"    R:R       : 1:{s.rr}")
    print(f"    {DIM}{s.reasoning}{RESET}")
    print(f"  {'─' * 70}")


def print_summary(total: int, setups: List[TradeSetup]):
    longs = [s for s in setups if s.direction == "LONG"]
    shorts = [s for s in setups if s.direction == "SHORT"]
    in_zone = [s for s in setups if "IN Entry Zone" in s.status]

    print()
    print(f"  {BOLD}Summary{RESET}")
    print(f"    Stocks scanned  : {total}")
    print(f"    Setups found    : {BOLD}{len(setups)}{RESET}")
    print(f"    Bullish (LONG)  : {GREEN}{len(longs)}{RESET}")
    print(f"    Bearish (SHORT) : {RED}{len(shorts)}{RESET}")
    print(f"    IN Entry Zone   : {YELLOW}{BOLD}{len(in_zone)}{RESET}")
    print()


# ─── 10. Chart Generator ─────────────────────────────────────────────────────

def generate_chart(setup: TradeSetup, filepath: Path):
    """Generate an interactive HTML chart for a flagged stock."""
    symbol = setup.symbol
    df = load_csv(filepath)
    if df is None:
        return

    # Ensure strictly unique dates for lightweight charts (required by the charting library)
    df = df.drop_duplicates(subset=["Date"], keep="last")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{symbol}_chart.html"

    # Build the data as JSON for Lightweight Charts
    candles_json = []
    volumes_json = []
    for _, row in df.iterrows():
        date_str = str(row["Date"]).strip()
        # Convert YYYY/MM/DD to YYYY-MM-DD for lightweight charts
        date_str = date_str.replace("/", "-")
        candles_json.append(
            f'{{time:"{date_str}",open:{row["Open"]},high:{row["High"]},low:{row["Low"]},close:{row["Close"]}}}'
        )
        vol = row.get("Volume", 0)
        if pd.notna(vol):
            color = "rgba(16,185,129,0.4)" if row["Close"] >= row["Open"] else "rgba(239,68,68,0.4)"
            volumes_json.append(f'{{time:"{date_str}",value:{vol},color:"{color}"}}')

    candles_str = ",".join(candles_json)
    volumes_str = ",".join(volumes_json)

    # Entry/SL/TP lines
    lines_js = ""
    if setup.direction == "LONG":
        lines_js = f"""
        addLine(chart, candleSeries, {setup.entry}, 'Entry ({setup.entry})', '#3b82f6');
        addLine(chart, candleSeries, {setup.sl}, 'SL ({setup.sl})', '#ef4444');
        addLine(chart, candleSeries, {setup.tp1}, 'TP1 ({setup.tp1})', '#10b981');
        addLine(chart, candleSeries, {setup.tp2}, 'TP2 ({setup.tp2})', '#10b981');
        addLine(chart, candleSeries, {setup.tp3}, 'TP3 ({setup.tp3})', '#10b981');
        """
    else:
        lines_js = f"""
        addLine(chart, candleSeries, {setup.entry}, 'Entry ({setup.entry})', '#3b82f6');
        addLine(chart, candleSeries, {setup.sl}, 'SL ({setup.sl})', '#ef4444');
        addLine(chart, candleSeries, {setup.tp1}, 'TP1 ({setup.tp1})', '#10b981');
        addLine(chart, candleSeries, {setup.tp2}, 'TP2 ({setup.tp2})', '#10b981');
        addLine(chart, candleSeries, {setup.tp3}, 'TP3 ({setup.tp3})', '#10b981');
        """

    dir_label = "BULLISH" if setup.direction == "LONG" else "BEARISH"
    dir_color = "#10b981" if setup.direction == "LONG" else "#ef4444"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{symbol} — SMC Analysis</title>
<script src="https://unpkg.com/lightweight-charts@4.1.1/dist/lightweight-charts.standalone.production.js"></script>
<style>
*{{box-sizing:border-box;margin:0;padding:0;font-family:'Segoe UI',sans-serif}}
body{{background:#0f111a;color:#e2e8f0;height:100vh;display:flex;flex-direction:column}}
header{{padding:1rem 2rem;background:rgba(25,28,41,.7);border-bottom:1px solid rgba(255,255,255,.1);display:flex;justify-content:space-between;align-items:center}}
header h1{{font-size:1.2rem;font-weight:700;background:linear-gradient(to right,#60a5fa,#34d399);-webkit-background-clip:text;-webkit-text-fill-color:transparent}}
.badge{{padding:4px 10px;border-radius:4px;font-size:.8rem;font-weight:700;background:{dir_color}22;color:{dir_color}}}
#chart{{flex:1}}
.info{{padding:10px 2rem;background:rgba(25,28,41,.5);font-size:.85rem;color:#94a3b8;border-top:1px solid rgba(255,255,255,.1)}}
.info span{{color:#e2e8f0;font-weight:600}}
</style>
</head>
<body>
<header>
  <h1>{symbol} — Daily SMC/ICT Analysis</h1>
  <span class="badge">{dir_label} — {setup.poi_type}</span>
</header>
<div id="chart" style="flex:1; position: relative;"></div>
<div class="info">
  Entry: <span>{setup.entry}</span> &nbsp;│&nbsp;
  SL: <span style="color:#ef4444">{setup.sl}</span> &nbsp;│&nbsp;
  TP1: <span style="color:#10b981">{setup.tp1}</span> &nbsp;│&nbsp;
  TP2: <span style="color:#10b981">{setup.tp2}</span> &nbsp;│&nbsp;
  TP3: <span style="color:#10b981">{setup.tp3}</span> &nbsp;│&nbsp;
  R:R: <span>1:{setup.rr}</span> &nbsp;│&nbsp;
  {setup.reasoning}
</div>
<script>
function addLine(chart, series, price, title, color) {{
  const line = series.createPriceLine({{
    price: price,
    color: color,
    lineWidth: 1,
    lineStyle: LightweightCharts.LineStyle.Dashed,
    axisLabelVisible: true,
    title: title,
  }});
}}
const chartContainer = document.getElementById('chart');
const chart = LightweightCharts.createChart(chartContainer, {{
  autoSize: true,
  layout:{{background:{{type:'solid',color:'#0f111a'}},textColor:'#94a3b8'}},
  grid:{{vertLines:{{color:'rgba(255,255,255,.05)'}},horzLines:{{color:'rgba(255,255,255,.05)'}}}},
  crosshair:{{mode:LightweightCharts.CrosshairMode.Normal}},
  rightPriceScale:{{borderColor:'rgba(255,255,255,.1)'}},
  timeScale:{{borderColor:'rgba(255,255,255,.1)',timeVisible:false}},
}});
const candleSeries = chart.addCandlestickSeries({{
  upColor:'#10b981',downColor:'#ef4444',borderDownColor:'#ef4444',borderUpColor:'#10b981',wickDownColor:'#ef4444',wickUpColor:'#10b981'
}});
candleSeries.setData([{candles_str}]);
const volSeries = chart.addHistogramSeries({{
  color:'#26a69a',priceFormat:{{type:'volume'}},priceScaleId:'',scaleMargins:{{top:0.8,bottom:0}}
}});
volSeries.setData([{volumes_str}]);
{lines_js}
chart.timeScale().fitContent();
</script>
</body>
</html>"""

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def generate_master_html(setups: List[TradeSetup]):
    """Generate an index.html with a sidebar linking to all generated charts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "index.html"
    
    buttons = ""
    for s in setups:
        buttons += f'<a href="{s.symbol}_chart.html" target="chart_frame" class="btn {s.direction.lower()}">{s.symbol}<br><span style="font-size: 0.75rem; opacity: 0.8; font-weight: normal;">{s.direction} — {s.poi_type}</span></a>\n'

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NEPSE SMC Scanner Master</title>
<style>
body {{ margin: 0; display: flex; height: 100vh; font-family: 'Segoe UI', sans-serif; background: #0f111a; color: #e2e8f0; }}
.sidebar {{ width: 250px; background: #191c29; overflow-y: auto; padding: 1rem; border-right: 1px solid rgba(255,255,255,0.1); }}
.sidebar h2 {{ margin-top: 0; font-size: 1.2rem; color: #34d399; text-align: center; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 10px; margin-bottom: 15px; }}
.btn {{ display: block; padding: 10px; margin-bottom: 8px; text-decoration: none; border-radius: 4px; text-align: center; font-weight: bold; transition: all 0.2s; }}
.btn.long {{ background: rgba(16,185,129,0.15); color: #10b981; border: 1px solid rgba(16,185,129,0.3); }}
.btn.long:hover {{ background: rgba(16,185,129,0.3); transform: translateX(3px); }}
.btn.short {{ background: rgba(239,68,68,0.15); color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }}
.btn.short:hover {{ background: rgba(239,68,68,0.3); transform: translateX(3px); }}
iframe {{ flex: 1; border: none; background: #0f111a; }}
.empty-state {{ position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); color: #64748b; font-size: 1.2rem; pointer-events: none; }}
</style>
</head>
<body>
<div class="sidebar">
  <h2>Setups ({len(setups)})</h2>
  {buttons}
</div>
<div style="flex:1; position:relative; display:flex;">
  <div class="empty-state">Select a symbol from the sidebar to view its chart</div>
  <iframe name="chart_frame" src="" style="position:relative; z-index:10; width:100%; height:100%;"></iframe>
</div>
</body>
</html>
"""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="NEPSE SMC/ICT Daily Scanner")
    parser.add_argument("--charts", action="store_true", help="Generate interactive HTML charts for setups")
    parser.add_argument("--symbol", type=str, default=None, help="Analyse a single stock symbol (e.g. NABIL)")
    parser.add_argument("--min-rr", type=float, default=CONFIG["min_rr"], help="Minimum Risk:Reward ratio (default 2.0)")
    args = parser.parse_args()

    CONFIG["min_rr"] = args.min_rr

    print_header()

    csv_files = sorted(CSV_DIR.glob("*.csv"))
    if args.symbol:
        csv_files = [f for f in csv_files if args.symbol.upper() in get_symbol(f).upper()]
        if not csv_files:
            print(f"  {RED}No CSV found for symbol: {args.symbol}{RESET}")
            return

    setups: List[TradeSetup] = []
    scanned = 0

    for fp in csv_files:
        scanned += 1
        sym = get_symbol(fp)
        sys.stdout.write(f"\r  Scanning {scanned}/{len(csv_files)}: {sym:<20}")
        sys.stdout.flush()
        setup = analyse_stock(fp)
        if setup:
            setups.append(setup)
            if args.charts:
                generate_chart(setup, fp)

    # Clear progress line
    sys.stdout.write("\r" + " " * 60 + "\r")
    sys.stdout.flush()

    if not setups:
        print(f"  {YELLOW}No setups found with R:R >= 1:{args.min_rr}. Try lowering --min-rr.{RESET}")
        print_summary(scanned, setups)
        return

    # Sort: "IN Entry Zone" first, then by R:R descending
    setups.sort(key=lambda s: (0 if "IN Entry Zone" in s.status else 1, -s.rr))

    print(f"  {BOLD}{'─' * 70}{RESET}")
    for s in setups:
        print_setup(s)

    print_summary(scanned, setups)

    if args.charts:
        generate_master_html(setups)
        print(f"  {GREEN}Charts saved to: {OUTPUT_DIR}{RESET}")
        print(f"  {BOLD}{CYAN}Open {OUTPUT_DIR}\\index.html to view all charts!{RESET}")
        print()


if __name__ == "__main__":
    main()

"""
NEPSE SMC Backtester — Walk-Forward, Zero Look-Ahead
=====================================================
Ablation Study: Tests 5 variations of the OB strategy.
1. OB_Base: Original (1% SL buffer, exit at TP2)
2. OB_BE: Move SL to breakeven after TP1 (1.5R)
3. OB_Part: Move SL to breakeven + book 50% profit at TP1
4. OB_Mom: OB_Base + RSI(14) > 50 (long) / < 50 (short) filter
5. OB_WideSL: OB_Base with 2% SL buffer
"""

import sys
import argparse
import warnings
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Dict, Tuple
from pathlib import Path

import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")

# ── Import data helpers from scanner ──────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
from scanner import load_csv, get_symbol

# ── Configuration ─────────────────────────────────────────────────────────────
CSV_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\csvs")
OUTPUT_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
SWING_LOOKBACK = 3
MIN_RR = 2.0
WARMUP_BARS = 20
TRADE_TIMEOUT = 20


@dataclass
class BacktestParams:
    tp1_within_bars: int = 7
    require_close_above_tp1: bool = True
    vol_mult_over_avg: float = 1.2
    sl_buffer_atr_multiplier: float = 0.0
    require_institutional_candle: bool = True
    be_move_delay_bars: int = 1
    min_rsi_tp1: float = 0.0
    conditional_BE: bool = True
    only_BE_if_tp1_fast: bool = True
    partial_take_pct: float = 0.5
    partial_on_zone: bool = False
    weekly_bias: bool = False
    exclude_dates: Optional[List[str]] = None
    trailing_on_close_below_low: bool = False
    # Only move trailing SL after TP1 reached
    trailing_only_after_tp1: bool = True
    # Require previous low to exceed current SL by ATR*mult before moving
    trailing_atr_multiplier: float = 0.0
    # Fee/tax and position sizing model
    position_value_npr: float = 1000000.0
    broker_rate_upto_50k: float = 0.0040
    broker_rate_50k_500k: float = 0.0037
    broker_rate_500k_2m: float = 0.0034
    broker_rate_2m_10m: float = 0.0030
    broker_rate_above_10m: float = 0.0027
    nepse_fee_rate: float = 0.000067
    sebon_reg_fee_rate: float = 0.00002
    sebo_sell_fee_rate: float = 0.00015
    dp_charge_npr: float = 25.0
    cgt_rate: float = 0.075
    include_fees_and_tax: bool = True
    
    # Filters
    min_sl_pct: float = 0.0
    max_sl_pct: float = 0.0
    min_tp_pct: float = 0.0
    require_sma_trend: bool = False
    min_volume_20d: float = 0.0

    # ICT Crash-Resilience Filters (0 / 100 / False / "all" defaults keep legacy runs unchanged)
    min_bear_pd_room_r: float = 0.0
    max_stock_60d_gain_pct: float = 0.0
    mkt_max_dd20_pct: float = 0.0
    mkt_min_breadth50: float = 0.0
    mkt_max_breadth50: float = 100.0
    be_offset_r: float = 0.0
    ob_polarity: str = "all"
    require_true_hh_hl: bool = False

    # R-Multiples
    tp1_r_mult: float = 1.5
    tp2_r_mult: float = 3.0
    tp3_r_mult: float = 5.0

    # Timeout
    trade_timeout: int = 20

# ── RSI Helper ────────────────────────────────────────────────────────────────
def calculate_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    up, down = delta.copy(), delta.copy()
    up[up < 0] = 0
    down[down > 0] = 0
    
    # Calculate the SMA for the first average
    roll_up = up.rolling(window=period).mean()
    roll_down = down.abs().rolling(window=period).mean()
    
    # Calculate the EWMA
    rs = roll_up / roll_down
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def calculate_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - prev_close).abs(),
        (df["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=period, min_periods=1).mean()


def average_volume_before(df: pd.DataFrame, bar_idx: int, lookback: int = 20) -> float:
    if "Volume" not in df.columns:
        return float("nan")
    start = max(0, bar_idx - lookback)
    window = df["Volume"].iloc[start:bar_idx]
    if len(window) == 0:
        return float("nan")
    return float(window.mean())


def is_institutional_candle(row, direction: str) -> bool:
    if isinstance(row, (dict, pd.Series)):
        candle_range = float(row["High"] - row["Low"])
        if candle_range <= 0:
            return False
        body = abs(float(row["Close"] - row["Open"]))
        body_ratio = body / candle_range
        if direction == "LONG":
            return float(row["Close"]) > float(row["Open"]) and body_ratio >= 0.6
        return float(row["Close"]) < float(row["Open"]) and body_ratio >= 0.6
    else:
        op, hi, lo, cl = row
        candle_range = float(hi - lo)
        if candle_range <= 0:
            return False
        body = abs(float(cl - op))
        body_ratio = body / candle_range
        if direction == "LONG":
            return float(cl) > float(op) and body_ratio >= 0.6
        return float(cl) < float(op) and body_ratio >= 0.6


def normalize_date_value(value) -> str:
    text = str(value).strip()
    return text.replace("-", "/")


def compute_weekly_bias_series(df: pd.DataFrame) -> pd.Series:
    if "Date" not in df.columns or len(df) < 10:
        return pd.Series(["neutral"] * len(df), index=df.index)

    frame = df.copy()
    frame["Date"] = pd.to_datetime(frame["Date"], errors="coerce")
    frame = frame.dropna(subset=["Date"]).sort_values("Date")
    if len(frame) < 10:
        return pd.Series(["neutral"] * len(df), index=df.index)

    weekly = frame.set_index("Date").resample("W-FRI").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
    }).dropna()
    if len(weekly) < 2:
        return pd.Series(["neutral"] * len(df), index=df.index)

    weekly_bias = []
    for idx in range(len(weekly)):
        if idx == 0:
            weekly_bias.append("neutral")
            continue
        prev = weekly.iloc[idx - 1]
        curr = weekly.iloc[idx]
        up = curr["Close"] > curr["Open"] and curr["Close"] > prev["Close"] and curr["High"] >= prev["High"]
        down = curr["Close"] < curr["Open"] and curr["Close"] < prev["Close"] and curr["Low"] <= prev["Low"]
        if up:
            weekly_bias.append("uptrend")
        elif down:
            weekly_bias.append("downtrend")
        else:
            weekly_bias.append("neutral")

    weekly_frame = weekly.copy()
    weekly_frame["bias"] = weekly_bias
    weekly_frame = weekly_frame.reset_index().rename(columns={"Date": "week_end"})

    daily_dates = frame[["Date"]].copy().reset_index()
    daily_dates = daily_dates.rename(columns={"Date": "date"})
    weekly_bias_map = pd.merge_asof(
        daily_dates.sort_values("date"),
        weekly_frame[["week_end", "bias"]].sort_values("week_end"),
        left_on="date",
        right_on="week_end",
        direction="backward",
    )
    weekly_bias_map["bias"] = weekly_bias_map["bias"].fillna("neutral")
    weekly_bias_map = weekly_bias_map.set_index("index").reindex(df.index)
    return weekly_bias_map["bias"].fillna("neutral")


def should_skip_date(bar_date: str, excluded_dates: Optional[set]) -> bool:
    if not excluded_dates:
        return False
    normalized = normalize_date_value(bar_date)
    return bar_date in excluded_dates or normalized in excluded_dates


def compute_market_regime(datasets: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Compute zero-lookahead NEPSE equal-weighted index drawdown and market breadth.

    Returns a DataFrame indexed by normalized date string (YYYY/MM/DD) with columns:
    mkt_idx, mkt_dd20, breadth20, breadth50.
    """
    closes_dict: Dict[str, pd.Series] = {}
    for sym, df in datasets.items():
        if df is None or len(df) < 30 or "Date" not in df.columns or "Close" not in df.columns:
            continue
        norm_dates = df["Date"].astype(str).map(normalize_date_value)
        series = pd.Series(df["Close"].to_numpy(dtype=float), index=norm_dates)
        series = series[~series.index.duplicated(keep="last")]
        closes_dict[sym] = series

    if not closes_dict:
        return pd.DataFrame(columns=["mkt_idx", "mkt_dd20", "breadth20", "breadth50"])

    panel = pd.DataFrame(closes_dict).sort_index()
    mkt_ret = panel.pct_change(fill_method=None).mean(axis=1).fillna(0.0)
    mkt_idx = (1.0 + mkt_ret).cumprod() * 1000.0
    mkt_dd20 = (mkt_idx / mkt_idx.rolling(20, min_periods=1).max() - 1.0) * 100.0

    active = panel.notna().sum(axis=1).replace(0, np.nan)
    st_sma20 = panel.rolling(20, min_periods=15).mean()
    st_sma50 = panel.rolling(50, min_periods=30).mean()
    breadth20 = ((panel > st_sma20).sum(axis=1) / active * 100.0).fillna(0.0)
    breadth50 = ((panel > st_sma50).sum(axis=1) / active * 100.0).fillna(0.0)

    return pd.DataFrame({
        "mkt_idx": mkt_idx,
        "mkt_dd20": mkt_dd20,
        "breadth20": breadth20,
        "breadth50": breadth50,
    })


def broker_commission_rate(transaction_value: float, params: BacktestParams) -> float:
    if transaction_value <= 50000:
        return params.broker_rate_upto_50k
    if transaction_value <= 500000:
        return params.broker_rate_50k_500k
    if transaction_value <= 2000000:
        return params.broker_rate_500k_2m
    if transaction_value <= 10000000:
        return params.broker_rate_2m_10m
    return params.broker_rate_above_10m


def compute_trade_fees_and_tax(
    entry_price: float,
    exit_price: float,
    qty: float,
    gross_pnl_npr: float,
    params: BacktestParams,
) -> Tuple[float, float]:
    buy_value = float(entry_price) * float(qty)
    sell_value = float(exit_price) * float(qty)

    broker_buy = buy_value * broker_commission_rate(buy_value, params)
    broker_sell = sell_value * broker_commission_rate(sell_value, params)
    nepse_buy = buy_value * params.nepse_fee_rate
    nepse_sell = sell_value * params.nepse_fee_rate
    sebon_buy = buy_value * params.sebon_reg_fee_rate
    sebon_sell = sell_value * params.sebon_reg_fee_rate
    sebo_sell = sell_value * params.sebo_sell_fee_rate

    fees_total = (
        broker_buy
        + broker_sell
        + nepse_buy
        + nepse_sell
        + sebon_buy
        + sebon_sell
        + sebo_sell
        + params.dp_charge_npr
    )
    cgt_paid = max(0.0, gross_pnl_npr) * params.cgt_rate
    return float(fees_total), float(cgt_paid)


def apply_trade_costs(trade: "BTTrade", gross_r: float, exit_price: float, params: BacktestParams) -> None:
    qty = trade.qty if trade.qty > 0 else 0.0
    gross_pnl_npr = gross_r * trade.risk * qty
    if not params.include_fees_and_tax:
        trade.gross_pnl_r = float(gross_r)
        trade.net_pnl_r = float(gross_r)
        trade.pnl_r = float(gross_r)
        trade.fees_total = 0.0
        trade.cgt_paid = 0.0
        trade.gross_pnl_npr = float(gross_pnl_npr)
        trade.net_pnl_npr = float(gross_pnl_npr)
        return

    fees_total, cgt_paid = compute_trade_fees_and_tax(
        entry_price=trade.fill_price,
        exit_price=exit_price,
        qty=qty,
        gross_pnl_npr=gross_pnl_npr,
        params=params,
    )
    net_pnl_npr = gross_pnl_npr - fees_total - cgt_paid
    denom = trade.risk * qty
    net_r = (net_pnl_npr / denom) if denom > 0 else gross_r

    trade.gross_pnl_r = float(gross_r)
    trade.net_pnl_r = float(net_r)
    trade.pnl_r = float(net_r)
    trade.fees_total = float(fees_total)
    trade.cgt_paid = float(cgt_paid)
    trade.gross_pnl_npr = float(gross_pnl_npr)
    trade.net_pnl_npr = float(net_pnl_npr)

# ── Data Structures ───────────────────────────────────────────────────────────
@dataclass
class BTSwing:
    index: int
    type: str
    value: float
    confirmed_at: int

@dataclass
class BTOrderBlock:
    index: int
    type: str
    top: float
    bottom: float
    signal_bar: int
    mitigated: bool = False
    mitigated_at: int = -1
    is_down_candle: bool = False


@dataclass
class BTFVG:
    index: int
    type: str
    top: float
    bottom: float
    signal_bar: int
    mitigated: bool = False
    mitigated_at: int = -1

@dataclass
class BTTrade:
    strategy: str
    symbol: str
    direction: str
    signal_bar: int
    entry_bar: int
    entry_price: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    risk: float
    fill_bar: int = -1
    fill_price: float = 0.0
    exit_bar: int = -1
    exit_price: float = 0.0
    exit_reason: str = ""
    pnl_r: float = 0.0
    gross_pnl_r: float = 0.0
    net_pnl_r: float = 0.0
    qty: float = 0.0
    fees_total: float = 0.0
    cgt_paid: float = 0.0
    gross_pnl_npr: float = 0.0
    net_pnl_npr: float = 0.0
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    filled: bool = False
    closed: bool = False
    entry_date: str = ""
    exit_date: str = ""
    # Ablation-specific fields
    sl_moved_to_be: bool = False
    partial_exited: bool = False
    # New instrumentation: record SL before and after any move
    sl_before_move: float = 0.0
    sl_after_move: float = 0.0
    # Instrumentation fields (added)
    sl_moved_bar: int = -1
    tp1_reached_at: int = -1
    be_stopout_reason: str = ""
    timeout_reached: bool = False
    partial_take_pct: float = 0.5
    partial_exit_bar: int = -1
    partial_exit_price: float = 0.0
    partial_exit_reason: str = ""
    partial_zone_kind: str = ""
    trailing_moved: bool = False
    trailing_bar: int = -1

# ── Incremental Detection Engine ─────────────────────────────────────────────
class IncrementalDetector:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        if "RSI" not in self.df.columns:
            self.df["RSI"] = calculate_rsi(self.df["Close"], period=14)
        if "ATR" not in self.df.columns:
            self.df["ATR"] = calculate_atr(self.df, period=14)
            
        if "SMA50" not in self.df.columns:
            self.df["SMA50"] = self.df["Close"].rolling(window=50, min_periods=1).mean()
        if "SMA200" not in self.df.columns:
            self.df["SMA200"] = self.df["Close"].rolling(window=200, min_periods=1).mean()

        self.highs = self.df["High"].to_numpy(dtype=float)
        self.lows = self.df["Low"].to_numpy(dtype=float)
        self.opens = self.df["Open"].to_numpy(dtype=float)
        self.closes = self.df["Close"].to_numpy(dtype=float)
        self.rsis = self.df["RSI"].to_numpy(dtype=float) if "RSI" in self.df.columns else None
        self.atrs = self.df["ATR"].to_numpy(dtype=float) if "ATR" in self.df.columns else None
            
        self.swings: List[BTSwing] = []
        self.trend: str = "neutral"
        self.obs: List[BTOrderBlock] = []
        self.active_obs: List[BTOrderBlock] = []
        self.fvgs: List[BTFVG] = []
        self.active_fvgs: List[BTFVG] = []
        self._processed_swing_up_to = -1
        self._processed_ob_up_to = -1
        self._processed_fvg_up_to = -1

    def update(self, bar_idx: int):
        self._update_swings(bar_idx)
        self._update_trend()
        self._update_order_blocks(bar_idx)
        self._update_fvgs(bar_idx)
        self._update_mitigations(bar_idx)

    def _update_swings(self, bar_idx: int):
        candidate = bar_idx - SWING_LOOKBACK
        if candidate <= self._processed_swing_up_to or candidate < SWING_LOOKBACK:
            return
        start = max(self._processed_swing_up_to + 1, SWING_LOOKBACK)
        highs, lows = self.highs, self.lows
        for i in range(start, candidate + 1):
            is_high, is_low = True, True
            hi, lo = highs[i], lows[i]
            for j in range(1, SWING_LOOKBACK + 1):
                if i - j < 0 or i + j > bar_idx:
                    is_high, is_low = False, False
                    break
                if hi <= highs[i - j] or hi <= highs[i + j]:
                    is_high = False
                if lo >= lows[i - j] or lo >= lows[i + j]:
                    is_low = False
            if is_high:
                self.swings.append(BTSwing(index=i, type="high", value=hi, confirmed_at=i + SWING_LOOKBACK))
            if is_low:
                self.swings.append(BTSwing(index=i, type="low", value=lo, confirmed_at=i + SWING_LOOKBACK))
        self._processed_swing_up_to = candidate

    def _update_trend(self):
        if len(self.swings) < 2: return
        trend = "neutral"
        last_high, last_low = None, None
        for s in self.swings:
            if s.type == "high":
                if last_high is not None and s.value > last_high.value:
                    trend = "uptrend"
                last_high = s
            elif s.type == "low":
                if last_low is not None and s.value < last_low.value:
                    trend = "downtrend"
                last_low = s
        self.trend = trend

    def _update_order_blocks(self, bar_idx: int):
        if bar_idx < 2 or bar_idx <= self._processed_ob_up_to: return
        start = max(self._processed_ob_up_to + 1, 2)
        lows, highs, opens, closes = self.lows, self.highs, self.opens, self.closes
        for nxt_idx in range(start, bar_idx + 1):
            i = nxt_idx - 1
            if i < 1: continue
            prev_low, prev_high = lows[i - 1], highs[i - 1]
            curr_low, curr_high = lows[i], highs[i]
            nxt_close, nxt_open = closes[nxt_idx], opens[nxt_idx]
            
            if curr_low < prev_low and nxt_close > curr_high and nxt_close > nxt_open:
                ob = BTOrderBlock(
                    index=i, type="bullish", top=curr_high, bottom=curr_low,
                    signal_bar=nxt_idx, is_down_candle=bool(closes[i] < opens[i]),
                )
                self.obs.append(ob)
                self.active_obs.append(ob)
            if curr_high > prev_high and nxt_close < curr_low and nxt_close < nxt_open:
                ob = BTOrderBlock(
                    index=i, type="bearish", top=curr_high, bottom=curr_low,
                    signal_bar=nxt_idx, is_down_candle=bool(closes[i] < opens[i]),
                )
                self.obs.append(ob)
                self.active_obs.append(ob)
        self._processed_ob_up_to = bar_idx

    def _update_fvgs(self, bar_idx: int):
        if bar_idx < 2 or bar_idx <= self._processed_fvg_up_to:
            return
        start = max(self._processed_fvg_up_to + 1, 2)
        highs, lows = self.highs, self.lows
        for nxt_idx in range(start, bar_idx + 1):
            i = nxt_idx - 1
            c1_high, c1_low = highs[i - 2], lows[i - 2]
            c3_high, c3_low = highs[i], lows[i]
            if c1_high < c3_low:
                fvg = BTFVG(index=i - 1, type="bullish", top=c3_low, bottom=c1_high, signal_bar=nxt_idx)
                self.fvgs.append(fvg)
                self.active_fvgs.append(fvg)
            if c1_low > c3_high:
                fvg = BTFVG(index=i - 1, type="bearish", top=c1_low, bottom=c3_high, signal_bar=nxt_idx)
                self.fvgs.append(fvg)
                self.active_fvgs.append(fvg)
        self._processed_fvg_up_to = bar_idx

    def _update_mitigations(self, bar_idx: int):
        bar_high, bar_low = self.highs[bar_idx], self.lows[bar_idx]
        new_active_obs = []
        for ob in self.active_obs:
            if bar_idx <= ob.signal_bar:
                new_active_obs.append(ob)
                continue
            if ob.type == "bullish" and bar_low <= ob.top:
                ob.mitigated, ob.mitigated_at = True, bar_idx
            elif ob.type == "bearish" and bar_high >= ob.bottom:
                ob.mitigated, ob.mitigated_at = True, bar_idx
            else:
                new_active_obs.append(ob)
        self.active_obs = new_active_obs

        new_active_fvgs = []
        for fvg in self.active_fvgs:
            if bar_idx <= fvg.signal_bar:
                new_active_fvgs.append(fvg)
                continue
            if fvg.type == "bullish" and bar_low <= fvg.bottom:
                fvg.mitigated, fvg.mitigated_at = True, bar_idx
            elif fvg.type == "bearish" and bar_high >= fvg.top:
                fvg.mitigated, fvg.mitigated_at = True, bar_idx
            else:
                new_active_fvgs.append(fvg)
        self.active_fvgs = new_active_fvgs

    def get_partial_zone(self, trade: "BTTrade", bar_idx: int) -> Optional[Tuple[float, str]]:
        if trade.fill_bar < 0:
            return None
        is_long = trade.direction == "LONG"
        candidates: List[Tuple[float, str]] = []
        for ob in self.obs:
            if ob.signal_bar > bar_idx or ob.mitigated:
                continue
            if is_long and ob.type == "bullish" and ob.top > trade.fill_price:
                candidates.append((ob.top, "OB"))
            elif (not is_long) and ob.type == "bearish" and ob.bottom < trade.fill_price:
                candidates.append((ob.bottom, "OB"))
        for fvg in self.fvgs:
            if fvg.signal_bar > bar_idx or fvg.mitigated:
                continue
            if is_long and fvg.type == "bullish" and fvg.top > trade.fill_price:
                candidates.append((fvg.top, "FVG"))
            elif (not is_long) and fvg.type == "bearish" and fvg.bottom < trade.fill_price:
                candidates.append((fvg.bottom, "FVG"))
        if not candidates:
            return None
        return min(candidates, key=lambda x: x[0]) if is_long else max(candidates, key=lambda x: x[0])

    def get_nearest_bear_pd_above(self, price: float) -> Optional[float]:
        """Return the bottom of the closest unmitigated Bearish FVG or Bearish OB above price."""
        candidates = [
            f.bottom for f in self.active_fvgs if f.type == "bearish" and f.bottom > price
        ] + [
            o.bottom for o in self.active_obs if o.type == "bearish" and o.bottom > price
        ]
        return min(candidates) if candidates else None

    def get_ob_signals(self, bar_idx: int, strategies: List[str], params: Optional[BacktestParams] = None) -> List[dict]:
        params = params or BacktestParams()
        signals = []
        rsi_val = self.rsis[bar_idx] if self.rsis is not None else 50
        atr_val = self.atrs[bar_idx] if self.atrs is not None else float("nan")
        
        for ob in self.obs:
            if ob.signal_bar != bar_idx or ob.mitigated: continue
            
            if ob.type == "bullish" and self.trend == "uptrend":
                for strat in strategies:
                    entry = ob.top
                    if params.sl_buffer_atr_multiplier > 0 and not np.isnan(atr_val):
                        sl = ob.bottom - (float(atr_val) * params.sl_buffer_atr_multiplier)
                    else:
                        buffer = 0.02 if strat == "OB_WideSL" else 0.01
                        sl = ob.bottom * (1 - buffer)
                    risk = entry - sl
                    if risk <= 0: continue
                    
                    sl_pct = (risk / entry) * 100
                    if params.min_sl_pct > 0 and sl_pct < params.min_sl_pct: continue
                    if params.max_sl_pct > 0 and sl_pct > params.max_sl_pct: continue
                    
                    tp1 = entry + risk * params.tp1_r_mult
                    tp1_pct = ((tp1 - entry) / entry) * 100
                    if params.min_tp_pct > 0 and tp1_pct < params.min_tp_pct: continue
                    
                    tp2 = entry + risk * params.tp2_r_mult
                    tp3 = entry + risk * params.tp3_r_mult
                    rr = (tp2 - entry) / risk
                    
                    if rr < MIN_RR: continue
                    if strat == "OB_Mom" and (np.isnan(rsi_val) or rsi_val <= 50): continue
                        
                    signals.append({
                        "strategy": strat, "direction": "LONG",
                        "entry": entry, "sl": sl, "ob_bottom": ob.bottom,
                        "tp1": tp1, "tp2": tp2, "tp3": tp3,
                        "risk": risk, "signal_bar": bar_idx,
                        "ob_is_down": ob.is_down_candle,
                    })

            elif ob.type == "bearish" and self.trend == "downtrend":
                for strat in strategies:
                    entry = ob.bottom
                    if params.sl_buffer_atr_multiplier > 0 and not np.isnan(atr_val):
                        sl = ob.top + (float(atr_val) * params.sl_buffer_atr_multiplier)
                    else:
                        buffer = 0.02 if strat == "OB_WideSL" else 0.01
                        sl = ob.top * (1 + buffer)
                    risk = sl - entry
                    if risk <= 0: continue
                    
                    sl_pct = (risk / entry) * 100
                    if params.min_sl_pct > 0 and sl_pct < params.min_sl_pct: continue
                    if params.max_sl_pct > 0 and sl_pct > params.max_sl_pct: continue
                    
                    tp1 = entry - risk * params.tp1_r_mult
                    tp1_pct = ((entry - tp1) / entry) * 100
                    if params.min_tp_pct > 0 and tp1_pct < params.min_tp_pct: continue
                    
                    tp2 = entry - risk * params.tp2_r_mult
                    tp3 = entry - risk * params.tp3_r_mult
                    rr = (entry - tp2) / risk
                    
                    if rr < MIN_RR: continue
                    if strat == "OB_Mom" and (np.isnan(rsi_val) or rsi_val >= 50): continue

                    signals.append({
                        "strategy": strat, "direction": "SHORT",
                        "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3,
                        "risk": risk, "signal_bar": bar_idx,
                        "ob_is_down": ob.is_down_candle,
                    })
        return signals

def passes_ict_crash_filters(
    detector: IncrementalDetector,
    bar_idx: int,
    bar_date_norm: str,
    sig: dict,
    params: BacktestParams,
    market_regime: Optional[pd.DataFrame] = None,
) -> bool:
    """Validate SMA trend, structural polarity/HH-HL, liquidity, Bearish PD clearance, 60d overextension, and market regime."""
    if params.ob_polarity == "up" and sig.get("ob_is_down"):
        return False
    if params.ob_polarity == "down" and not sig.get("ob_is_down"):
        return False

    if params.require_true_hh_hl:
        shs = [s for s in detector.swings if s.type == "high" and s.confirmed_at <= bar_idx]
        sls = [s for s in detector.swings if s.type == "low" and s.confirmed_at <= bar_idx]
        if len(shs) < 2 or len(sls) < 2 or shs[-1].value <= shs[-2].value or sls[-1].value <= sls[-2].value:
            return False

    if params.min_volume_20d > 0:
        if "Volume" not in detector.df.columns:
            return False
        v_sub = detector.df["Volume"].iloc[max(0, bar_idx - 20):bar_idx].to_numpy(dtype=float)
        vol_avg = float(np.mean(v_sub)) if len(v_sub) > 0 else float("nan")
        if np.isnan(vol_avg) or vol_avg < params.min_volume_20d:
            return False

    bar_close = float(detector.closes[bar_idx])
    if params.require_sma_trend:
        sma50_arr = detector.df["SMA50"] if "SMA50" in detector.df.columns else None
        sma200_arr = detector.df["SMA200"] if "SMA200" in detector.df.columns else None
        if sma50_arr is None or sma200_arr is None:
            return False
        sma50 = float(sma50_arr.iloc[bar_idx])
        sma200 = float(sma200_arr.iloc[bar_idx])
        if np.isnan(sma50) or np.isnan(sma200):
            return False
        if sig.get("direction") == "LONG" and not (bar_close > sma50 and sma50 > sma200):
            return False
        if sig.get("direction") == "SHORT" and not (bar_close < sma50 and sma50 < sma200):
            return False

    if sig.get("direction") == "LONG":
        if params.min_bear_pd_room_r > 0:
            nearest_bear = detector.get_nearest_bear_pd_above(bar_close)
            if nearest_bear is not None and sig.get("risk", 0.0) > 0:
                room_r = (nearest_bear - sig["entry"]) / sig["risk"]
                if room_r < params.min_bear_pd_room_r:
                    return False

        if params.max_stock_60d_gain_pct > 0:
            base_idx = max(0, bar_idx - 60)
            base_close = float(detector.closes[base_idx])
            if base_close > 0:
                gain_60d = (bar_close / base_close - 1.0) * 100.0
                if gain_60d > params.max_stock_60d_gain_pct:
                    return False

        uses_regime = (
            params.mkt_max_dd20_pct < 0
            or params.mkt_min_breadth50 > 0
            or params.mkt_max_breadth50 < 100.0
        )
        if uses_regime and market_regime is not None and not market_regime.empty:
            if bar_date_norm not in market_regime.index:
                return False
            reg = market_regime.loc[bar_date_norm]
            dd20 = float(reg["mkt_dd20"])
            b50 = float(reg["breadth50"])
            if params.mkt_max_dd20_pct < 0 and (np.isnan(dd20) or dd20 < params.mkt_max_dd20_pct):
                return False
            if params.mkt_min_breadth50 > 0 and (np.isnan(b50) or b50 < params.mkt_min_breadth50):
                return False
            if params.mkt_max_breadth50 < 100.0 and (np.isnan(b50) or b50 > params.mkt_max_breadth50):
                return False

    return True


# ── Walk-Forward Engine ───────────────────────────────────────────────────────
def run_backtest_single(
    df: pd.DataFrame,
    symbol: str,
    strategies: List[str],
    params: Optional[BacktestParams] = None,
    market_regime: Optional[pd.DataFrame] = None,
) -> List[BTTrade]:
    params = params or BacktestParams()
    n = len(df)
    if n < WARMUP_BARS + 5: return []
    detector = IncrementalDetector(df)
    weekly_bias_series = compute_weekly_bias_series(df) if params.weekly_bias else pd.Series(["neutral"] * len(df), index=df.index)
    weekly_bias_arr = weekly_bias_series.to_numpy()
    excluded_dates = set(params.exclude_dates or [])
    trades: List[BTTrade] = []
    open_trades: Dict[str, BTTrade] = {}

    highs = detector.highs
    lows = detector.lows
    opens = detector.opens
    closes = detector.closes
    dates = df["Date"].astype(str).to_numpy()
    volumes = df["Volume"].to_numpy(dtype=float) if "Volume" in df.columns else None
    atrs = detector.atrs
    rsis = detector.rsis

    for bar_idx in range(WARMUP_BARS, n):
        detector.update(bar_idx)
        bar_high, bar_low, bar_close = highs[bar_idx], lows[bar_idx], closes[bar_idx]
        bar_date = dates[bar_idx]
        bar_date_norm = normalize_date_value(bar_date)
        weekly_bias = weekly_bias_arr[bar_idx] if bar_idx < len(weekly_bias_arr) else "neutral"

        for strat_key in list(open_trades.keys()):
            trade = open_trades[strat_key]

            # Attempt fill
            if not trade.filled:
                if bar_idx < trade.entry_bar: continue
                if trade.direction == "LONG" and bar_low <= trade.entry_price:
                    trade.filled, trade.fill_bar, trade.fill_price, trade.entry_date = True, bar_idx, trade.entry_price, bar_date
                    trade.qty = (params.position_value_npr / trade.fill_price) if trade.fill_price > 0 else 0.0
                elif trade.direction == "SHORT" and bar_high >= trade.entry_price:
                    trade.filled, trade.fill_bar, trade.fill_price, trade.entry_date = True, bar_idx, trade.entry_price, bar_date
                    trade.qty = (params.position_value_npr / trade.fill_price) if trade.fill_price > 0 else 0.0
                elif bar_idx - trade.signal_bar > 5:
                    trade.closed, trade.exit_reason, trade.exit_bar, trade.exit_date = True, "NOT_FILLED", bar_idx, bar_date
                    trades.append(trade)
                    del open_trades[strat_key]
                continue

            # Trade is filled — check SL / TP
            if trade.filled and not trade.closed:
                bars_held = bar_idx - trade.fill_bar
                is_long = trade.direction == "LONG"

                # Optional trailing rule: move SL to the previous candle low/high on close break.
                if params.trailing_on_close_below_low and bar_idx > trade.fill_bar:
                    prev_low = lows[bar_idx - 1]
                    prev_high = highs[bar_idx - 1]
                    # record pre-move SL
                    trade.sl_before_move = trade.sl if trade.sl_before_move == 0.0 else trade.sl_before_move
                    # gating: optionally require TP1 reached
                    if params.trailing_only_after_tp1 and trade.tp1_reached_at == -1:
                        pass
                    else:
                        # ATR guard: only move if prev_low is sufficiently above current SL
                        atr_val = atrs[bar_idx] if (atrs is not None and params.trailing_atr_multiplier > 0) else None
                        atr_ok = True
                        if params.trailing_atr_multiplier > 0 and atr_val is not None and not np.isnan(atr_val):
                            atr_ok = prev_low > (trade.sl + float(atr_val) * params.trailing_atr_multiplier)

                        if is_long and bar_close < prev_low and prev_low > trade.sl and atr_ok:
                            trade.sl = prev_low
                            trade.trailing_moved = True
                            trade.trailing_bar = bar_idx
                            trade.sl_after_move = trade.sl
                        elif (not is_long) and bar_close > prev_high and prev_high < trade.sl and atr_ok:
                            trade.sl = prev_high
                            trade.trailing_moved = True
                            trade.trailing_bar = bar_idx
                            trade.sl_after_move = trade.sl

                # Check SL first
                hit_sl = (bar_low <= trade.sl) if is_long else (bar_high >= trade.sl)
                if hit_sl:
                    # Determine whether this SL was after a BE move
                    if trade.sl_moved_to_be:
                        trade.closed, trade.exit_bar, trade.exit_price, trade.exit_reason, trade.exit_date = True, bar_idx, trade.sl, "SL_BE", bar_date
                        trade.be_stopout_reason = "SL_AFTER_MOVE"
                        gross_r = float(params.be_offset_r)
                    else:
                        trade.closed, trade.exit_bar, trade.exit_price, trade.exit_reason, trade.exit_date = True, bar_idx, trade.sl, "SL", bar_date
                        gross_r = -1.0

                    if trade.partial_exited:
                        gross_r = (trade.partial_take_pct * params.tp1_r_mult) + ((1.0 - trade.partial_take_pct) * (float(params.be_offset_r) if trade.sl_moved_to_be else -1.0))

                    apply_trade_costs(trade, gross_r, trade.exit_price, params)

                # Check TPs
                else:
                    tp1_hit = (bar_high >= trade.tp1) if is_long else (bar_low <= trade.tp1)
                    tp2_hit = (bar_high >= trade.tp2) if is_long else (bar_low <= trade.tp2)
                    tp3_hit = (bar_high >= trade.tp3) if is_long else (bar_low <= trade.tp3)

                    if tp1_hit:
                        trade.tp1_hit = True
                    if tp2_hit:
                        trade.tp2_hit = True
                    if tp3_hit:
                        trade.tp3_hit = True

                    # Apply ablation rules when TP1 is hit
                    if tp1_hit and not trade.closed:
                        if trade.strategy == "OB_TP1":
                            trade.closed, trade.exit_bar, trade.exit_price, trade.exit_reason, trade.exit_date = True, bar_idx, trade.tp1, "TP1", bar_date
                            apply_trade_costs(trade, params.tp1_r_mult, trade.exit_price, params)

                        if trade.tp1_reached_at == -1:
                            trade.tp1_reached_at = bar_idx

                        fast_tp1 = (trade.tp1_reached_at - trade.fill_bar) <= params.tp1_within_bars if trade.fill_bar >= 0 else False
                        close_confirmed = (bar_close >= trade.tp1) if is_long else (bar_close <= trade.tp1)
                        vol_ok = True
                        if params.vol_mult_over_avg > 0 and volumes is not None and not np.isnan(volumes[bar_idx]):
                            v_start = max(0, bar_idx - 20)
                            v_sub = volumes[v_start:bar_idx]
                            vol_avg = float(np.mean(v_sub)) if len(v_sub) > 0 else float("nan")
                            if not np.isnan(vol_avg) and vol_avg > 0:
                                vol_ok = volumes[bar_idx] >= vol_avg * params.vol_mult_over_avg
                        inst_ok = True
                        if params.require_institutional_candle:
                            inst_ok = is_institutional_candle((opens[bar_idx], highs[bar_idx], lows[bar_idx], closes[bar_idx]), trade.direction)
                        rsi_ok = True
                        rsi_at_tp1 = rsis[bar_idx] if rsis is not None else 50.0
                        if params.min_rsi_tp1 > 0 and not np.isnan(rsi_at_tp1):
                            rsi_ok = (rsi_at_tp1 >= params.min_rsi_tp1) if is_long else (rsi_at_tp1 <= (100 - params.min_rsi_tp1))

                        be_allowed = trade.strategy in ("OB_BE", "OB_Part", "OB_WideSL", "OB_Trail") and not trade.sl_moved_to_be
                        if params.conditional_BE:
                            if params.only_BE_if_tp1_fast:
                                be_allowed = be_allowed and fast_tp1
                            if params.require_close_above_tp1:
                                be_allowed = be_allowed and close_confirmed
                            if params.be_move_delay_bars > 0:
                                be_allowed = be_allowed and bars_held >= params.be_move_delay_bars
                            be_allowed = be_allowed and vol_ok and inst_ok and rsi_ok

                        if be_allowed:
                            # record pre-move SL and move to BE (plus optional fee-offset R)
                            trade.sl_before_move = trade.sl if trade.sl_before_move == 0.0 else trade.sl_before_move
                            if params.be_offset_r > 0:
                                offset = params.be_offset_r * trade.risk
                                trade.sl = round(trade.fill_price + offset, 2) if is_long else round(trade.fill_price - offset, 2)
                            else:
                                trade.sl = trade.fill_price
                            trade.sl_moved_to_be = True
                            trade.sl_moved_bar = bar_idx
                            trade.sl_after_move = trade.sl
                        
                        if trade.strategy in ("OB_Part", "OB_Part_NoBE", "OB_Trail") and not trade.partial_exited and not params.partial_on_zone:
                            trade.partial_exited = True
                            trade.partial_exit_bar = bar_idx
                            trade.partial_exit_price = trade.tp1
                            trade.partial_exit_reason = "TP1"
                            trade.partial_zone_kind = "TP1"

                    if params.partial_on_zone and trade.strategy in ("OB_Part", "OB_Part_NoBE", "OB_Trail") and not trade.partial_exited:
                        zone = detector.get_partial_zone(trade, bar_idx)
                        if zone is not None:
                            zone_price, zone_kind = zone
                            zone_hit = (bar_high >= zone_price) if is_long else (bar_low <= zone_price)
                            if zone_hit:
                                trade.partial_exited = True
                                trade.partial_exit_bar = bar_idx
                                trade.partial_exit_price = float(zone_price)
                                trade.partial_exit_reason = "ZONE"
                                trade.partial_zone_kind = zone_kind

                    # Exit rule: TP2 hit
                    if trade.tp2_hit and not trade.closed and trade.strategy != "OB_Trail":
                        trade.closed, trade.exit_bar, trade.exit_price, trade.exit_reason, trade.exit_date = True, bar_idx, trade.tp2, "TP2", bar_date
                        if trade.strategy in ("OB_Part", "OB_Part_NoBE"):
                            partial_r = ((trade.partial_exit_price - trade.fill_price) / trade.risk) if is_long else ((trade.fill_price - trade.partial_exit_price) / trade.risk)
                            if trade.partial_exit_price <= 0:
                                partial_r = params.tp1_r_mult
                            gross_r = (trade.partial_take_pct * partial_r) + ((1.0 - trade.partial_take_pct) * params.tp2_r_mult)
                        else:
                            gross_r = params.tp2_r_mult

                        apply_trade_costs(trade, gross_r, trade.exit_price, params)

                # Timeout check
                if not trade.closed and bars_held >= params.trade_timeout:
                    trade.closed, trade.exit_bar, trade.exit_price, trade.exit_reason, trade.exit_date = True, bar_idx, bar_close, "TIMEOUT", bar_date
                    trade.timeout_reached = True
                    pnl_raw = (bar_close - trade.fill_price) if is_long else (trade.fill_price - bar_close)
                    pnl_r_full = pnl_raw / trade.risk
                    if trade.partial_exited:
                        partial_r = ((trade.partial_exit_price - trade.fill_price) / trade.risk) if is_long else ((trade.fill_price - trade.partial_exit_price) / trade.risk)
                        if trade.partial_exit_price <= 0:
                            partial_r = params.tp1_r_mult
                        gross_r = (trade.partial_take_pct * partial_r) + ((1.0 - trade.partial_take_pct) * pnl_r_full)
                    else:
                        gross_r = pnl_r_full

                    apply_trade_costs(trade, gross_r, trade.exit_price, params)

                if trade.closed:
                    trades.append(trade)
                    del open_trades[strat_key]

        # Generate new signals
        signals = detector.get_ob_signals(bar_idx, strategies, params)
        for sig in signals:
            strat = sig["strategy"]
            # NEPSE: only long trades supported — skip SHORT signals
            if sig.get("direction") == "SHORT":
                continue
            if strat in open_trades: continue
            
            # Check structural, SMA trend, liquidity, ICT PD Array clearance, 60d overextension, and market regime
            if not passes_ict_crash_filters(
                detector, bar_idx, bar_date_norm, sig, params, market_regime=market_regime
            ):
                continue

            if should_skip_date(bar_date, excluded_dates) or should_skip_date(bar_date_norm, excluded_dates):
                continue
            if params.weekly_bias:
                if sig["direction"] == "LONG" and weekly_bias != "uptrend":
                    continue
                if sig["direction"] == "SHORT" and weekly_bias != "downtrend":
                    continue
            open_trades[strat] = BTTrade(
                strategy=strat, symbol=symbol, direction=sig["direction"],
                signal_bar=sig["signal_bar"], entry_bar=sig["signal_bar"] + 1,
                entry_price=round(sig["entry"], 2), sl=round(sig["sl"], 2),
                tp1=round(sig["tp1"], 2), tp2=round(sig["tp2"], 2), tp3=round(sig["tp3"], 2),
                risk=round(sig["risk"], 2)
            )
            open_trades[strat].partial_take_pct = params.partial_take_pct

    # End of data closure
    last_bar, last_date, last_close = n - 1, dates[n - 1], closes[n - 1]
    for strat_key, trade in open_trades.items():
        if trade.filled and not trade.closed:
            trade.closed, trade.exit_bar, trade.exit_price, trade.exit_reason, trade.exit_date = True, last_bar, last_close, "END_OF_DATA", last_date
            pnl_raw = (last_close - trade.fill_price) if trade.direction == "LONG" else (trade.fill_price - last_close)
            pnl_r_full = (pnl_raw / trade.risk) if trade.risk else 0
            if trade.partial_exited:
                partial_r = ((trade.partial_exit_price - trade.fill_price) / trade.risk) if trade.direction == "LONG" else ((trade.fill_price - trade.partial_exit_price) / trade.risk)
                if trade.partial_exit_price <= 0:
                    partial_r = params.tp1_r_mult
                gross_r = (trade.partial_take_pct * partial_r) + ((1.0 - trade.partial_take_pct) * pnl_r_full)
            else:
                gross_r = pnl_r_full
            apply_trade_costs(trade, gross_r, trade.exit_price, params)
            trades.append(trade)
        elif not trade.filled:
            trade.closed, trade.exit_reason, trade.exit_bar, trade.exit_date = True, "NOT_FILLED", last_bar, last_date
            trades.append(trade)

    return trades

# ── Metrics Computation ──────────────────────────────────────────────────────
def compute_metrics(trades: List[BTTrade], strategy_name: str) -> dict:
    filled = [t for t in trades if t.filled]
    closed = [t for t in filled if t.closed and t.exit_reason != "NOT_FILLED"]

    if not closed:
        return {"strategy": strategy_name, "total_signals": len(trades), "filled": 0, "wins": 0, "losses": 0, "win_rate": 0, "avg_pnl_r": 0, "profit_factor": 0, "max_drawdown_r": 0, "avg_holding_bars": 0, "tp1_rate": 0, "tp2_rate": 0, "tp3_rate": 0, "sl_rate": 0, "timeout_rate": 0, "total_r": 0, "equity_curve": []}

    strat_wins = [t for t in closed if t.gross_pnl_r > 0]
    strat_losses = [t for t in closed if t.gross_pnl_r <= 0]
    
    net_wins = [t for t in closed if t.pnl_r > 0]
    net_losses = [t for t in closed if t.pnl_r <= 0]
    gross_profit = sum(t.pnl_r for t in net_wins) if net_wins else 0
    gross_loss = abs(sum(t.pnl_r for t in net_losses)) if net_losses else 0.001

    sorted_trades = sorted(closed, key=lambda t: t.exit_bar)
    equity, cum_r, peak, max_dd = [], 0.0, 0.0, 0.0
    for t in sorted_trades:
        cum_r += t.pnl_r
        equity.append({"bar": t.exit_bar, "cum_r": round(cum_r, 2), "date": t.exit_date, "symbol": t.symbol})
        if cum_r > peak: peak = cum_r
        dd = peak - cum_r
        if dd > max_dd: max_dd = dd

    holding_bars = [t.exit_bar - t.fill_bar for t in closed if t.fill_bar >= 0]
    avg_hold = np.mean(holding_bars) if holding_bars else 0

    n = len(closed)
    return {
        "strategy": strategy_name, "total_signals": len(trades), "filled": len(filled), "closed": n,
        "wins": len(strat_wins), "losses": len(strat_losses), "win_rate": round(len(strat_wins) / n * 100, 1) if n else 0,
        "avg_pnl_r": round(np.mean([t.pnl_r for t in closed]), 2), "total_r": round(sum(t.pnl_r for t in closed), 2),
        "profit_factor": round(gross_profit / gross_loss, 2), "max_drawdown_r": round(max_dd, 2),
        "avg_holding_bars": round(avg_hold, 1),
        "tp1_rate": round(sum(1 for t in closed if t.tp1_hit) / n * 100, 1) if n else 0,
        "tp2_rate": round(sum(1 for t in closed if t.tp2_hit) / n * 100, 1) if n else 0,
        "tp3_rate": round(sum(1 for t in closed if t.tp3_hit) / n * 100, 1) if n else 0,
        "sl_rate": round(sum(1 for t in closed if t.exit_reason == "SL") / n * 100, 1) if n else 0,
        "timeout_rate": round(sum(1 for t in closed if t.exit_reason in ("TIMEOUT", "END_OF_DATA")) / n * 100, 1) if n else 0,
        "equity_curve": equity,
    }


# ── Export trades to CSV ─────────────────────────────────────────────────────
def export_trades_csv(trades: List[BTTrade], filename: Path):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for t in trades:
        try:
            rows.append(asdict(t))
        except Exception:
            # fallback: build a small dict
            rows.append({
                'strategy': t.strategy, 'symbol': t.symbol, 'direction': t.direction,
                'signal_bar': t.signal_bar, 'entry_bar': t.entry_bar, 'entry_price': t.entry_price,
                'sl': t.sl, 'tp1': t.tp1, 'tp2': t.tp2, 'tp3': t.tp3, 'risk': t.risk,
                'fill_bar': t.fill_bar, 'fill_price': t.fill_price, 'exit_bar': t.exit_bar,
                'exit_price': t.exit_price, 'exit_reason': t.exit_reason, 'pnl_r': t.pnl_r,
            })
    df = pd.DataFrame(rows)
    df.to_csv(filename, index=False)

# ── HTML Report Generator ────────────────────────────────────────────────────
def generate_report(metrics_list: List[dict], all_trades: List[BTTrade]):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / "backtest_report.html"

    metrics_rows = ""
    for m in metrics_list:
        color = "#10b981" if m["total_r"] > 0 else "#ef4444"
        metrics_rows += f"<tr><td style='font-weight:700;color:{color}'>{m['strategy']}</td><td>{m['total_signals']}</td><td>{m['filled']}</td><td>{m.get('closed', m['filled'])}</td><td>{m['wins']}</td><td>{m['losses']}</td><td style='font-weight:700;color:{color}'>{m['win_rate']}%</td><td>{m['avg_pnl_r']}R</td><td style='font-weight:700;color:{color}'>{m['total_r']}R</td><td>{m['profit_factor']}</td><td style='color:#ef4444'>{m['max_drawdown_r']}R</td><td>{m['avg_holding_bars']} bars</td><td>{m['tp1_rate']}%</td><td>{m['tp2_rate']}%</td><td>{m['tp3_rate']}%</td><td>{m['sl_rate']}%</td><td>{m['timeout_rate']}%</td></tr>"

    equity_datasets = ""
    colors = {"OB_Base": "#64748b", "OB_BE": "#3b82f6", "OB_Part": "#f59e0b", "OB_Mom": "#10b981", "OB_WideSL": "#8b5cf6"}
    for m in metrics_list:
        if not m.get("equity_curve"): continue
        data_points = ",".join(f'{{x:"{p["date"]}",y:{p["cum_r"]}}}' for p in m["equity_curve"])
        c = colors.get(m["strategy"], "#10b981")
        equity_datasets += f"{{label: '{m['strategy']}', data: [{data_points}], borderColor: '{c}', backgroundColor: '{c}11', fill: true, tension: 0.3, pointRadius: 1}},"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NEPSE SMC Ablation Study</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
* {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Segoe UI', sans-serif; }}
body {{ background: #0f111a; color: #e2e8f0; padding: 2rem; }}
h1 {{ font-size: 1.8rem; background: linear-gradient(to right, #60a5fa, #34d399); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }}
h2 {{ font-size: 1.2rem; color: #60a5fa; margin: 2rem 0 1rem; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 0.5rem; }}
table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; }}
th {{ background: rgba(59,130,246,0.15); color: #60a5fa; padding: 10px 8px; text-align: left; border-bottom: 2px solid rgba(59,130,246,0.3); white-space: nowrap; }}
td {{ padding: 8px; border-bottom: 1px solid rgba(255,255,255,0.05); }}
tr:hover {{ background: rgba(255,255,255,0.03); }}
.chart-container {{ background: rgba(25,28,41,.7); border-radius: 8px; padding: 1.5rem; margin: 1rem 0; height: 500px; }}
canvas {{ max-height: 100%; }}
.note {{ background: rgba(245,158,11,0.1); border-left: 3px solid #f59e0b; padding: 1rem; margin: 1rem 0; border-radius: 0 4px 4px 0; color: #fbbf24; font-size: 0.9rem; }}
.scroll-table {{ overflow-x: auto; }}
</style>
</head>
<body>
<h1>NEPSE SMC Ablation Study</h1>
<div class="note"><strong>Variants Tested:</strong><br>
- <strong>OB_Base:</strong> Standard OB rules (1% SL buffer, exit at TP2).<br>
- <strong>OB_BE:</strong> Move SL to Entry after 1.5R.<br>
- <strong>OB_Part:</strong> Move SL to Entry AND book 50% profit at 1.5R. Remaining 50% exits at TP2.<br>
- <strong>OB_Mom:</strong> Standard OB + RSI(14) Trend Filter.<br>
- <strong>OB_WideSL:</strong> Standard OB + 2% SL Buffer + BE after 1.5R.
</div>
<h2>Ablation Metrics</h2>
<div class="scroll-table">
<table>
<thead>
<tr><th>Strategy</th><th>Signals</th><th>Filled</th><th>Closed</th><th>Wins</th><th>Losses</th><th>Win Rate</th><th>Avg P&L</th><th>Total R</th><th>Profit Factor</th><th>Max DD</th><th>Avg Hold</th><th>TP1%</th><th>TP2%</th><th>TP3%</th><th>SL%</th><th>Timeout%</th></tr>
</thead>
<tbody>{metrics_rows}</tbody>
</table>
</div>
<h2>Equity Curves (Cumulative R)</h2>
<div class="chart-container"><canvas id="equityChart"></canvas></div>
<script>
new Chart(document.getElementById('equityChart').getContext('2d'), {{
    type: 'line', data: {{ datasets: [{equity_datasets}] }},
    options: {{ responsive: true, maintainAspectRatio: false, interaction: {{ mode: 'index', intersect: false }}, scales: {{ x: {{ type: 'category', ticks: {{ maxTicksLimit: 20, maxRotation: 45 }} }}, y: {{ title: {{ display: true, text: 'Cumulative R' }} }} }} }}
}});
</script>
</body>
</html>"""
    with open(out_path, "w", encoding="utf-8") as f: f.write(html)

# ── CLI & Main ────────────────────────────────────────────────────────────────
def main():
    print(f"\n  Starting Ablation Study: OB_Base, OB_BE, OB_Part, OB_Mom, OB_WideSL...\n")
    strategies = ["OB_Base", "OB_BE", "OB_Part", "OB_Mom", "OB_WideSL"]
    csv_files = sorted(CSV_DIR.glob("*.csv"))
    
    all_trades: List[BTTrade] = []
    scanned = 0

    for fp in csv_files:
        scanned += 1
        sym = get_symbol(fp)
        sys.stdout.write(f"\r  Backtesting {scanned}/{len(csv_files)}: {sym:<20}")
        sys.stdout.flush()

        df = load_csv(fp)
        if df is None: continue
        df = df.drop_duplicates(subset=["Date"], keep="last")
        df.reset_index(drop=True, inplace=True)

        all_trades.extend(run_backtest_single(df, sym, strategies))

    sys.stdout.write("\r" + " " * 60 + "\r")
    sys.stdout.flush()

    metrics_list = []
    for strat in strategies:
        m = compute_metrics([t for t in all_trades if t.strategy == strat], strat)
        metrics_list.append(m)
        print(f"  [{strat}] Total R: {m['total_r']} R | Win Rate: {m['win_rate']}% | Max DD: {m['max_drawdown_r']}R")

    # Export per-trade CSVs for inspection
    try:
        export_trades_csv(all_trades, OUTPUT_DIR / "trades_all.csv")
        for strat in strategies:
            strat_trades = [t for t in all_trades if t.strategy == strat]
            export_trades_csv(strat_trades, OUTPUT_DIR / f"trades_{strat}.csv")
        print(f"  Exported trades CSVs to {OUTPUT_DIR}")
    except Exception as e:
        print(f"  Warning: failed to export trades CSVs: {e}")

    generate_report(metrics_list, all_trades)

if __name__ == "__main__":
    main()

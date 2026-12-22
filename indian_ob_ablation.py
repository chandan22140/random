from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

if str(Path.cwd()) not in sys.path:
    sys.path.insert(0, str(Path.cwd()))

from backtester import (
    BacktestParams,
    IncrementalDetector,
    WARMUP_BARS,
    is_institutional_candle,
    passes_ict_crash_filters,
)

INITIAL_CAPITAL = 1_000_000.0
MAX_POSITIONS = 5
MAX_POSITION_PCT = 0.20
MAX_RISK_PCT = 0.015
ORDER_VALID_BARS = 5
SESSION_START_MIN = 9 * 60 + 15
SESSION_END_MIN = 15 * 60 + 15
NSE_FEE_SWITCH_YYYYMMDD = 20260301
UPSTOX_DP_FEE_PRE_GST = 20.0  # Assumed Upstox equity delivery DP fee per ISIN per sell day (+18% GST = Rs 23.60)
GST_RATE = 0.18
BENCHMARK_SYMBOL = "NIFTYBEES"
TIMEFRAMES = ("1h_intraday", "1h_delivery", "2h_delivery", "1d_delivery")
REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close", "Volume", "OpenInterest"]
DD_BASIS = "peak_to_trough_daily_mtm_close_including_initial_capital"
BAR_DD_BASIS = "peak_to_trough_bar_mtm_close_including_initial_capital"
NON_EQ_TYPES = {"ETF", "REIT", "INVIT", "BOND", "DEBT", "MF", "INDEX", "GSEC", "SDL", "TBILL"}
NON_EQ_SUFFIX_RE = re.compile(r"-(RE|RR|IV|BL|BT|BZ|BE|SM|ST|N\d+)$")
NON_EQ_NAME_RE = re.compile(r"\b(REIT|INVIT|ETF|BEES)\b")
LONG_DIRECTIONS = {"long", "buy", "bull", "bullish", "1"}


@dataclass(frozen=True)
class AblationConfig:
    config_id: str
    mode: str
    bar_tf: str
    is_intraday: bool
    ablation_group: str
    strategy: str
    use_be: bool
    conditional_BE: bool
    only_BE_if_tp1_fast: bool
    require_close_above_tp1: bool
    be_move_delay_bars: int
    be_offset_r: float
    tp1_within_bars: int
    exit_at_tp1: bool
    partial_take_pct: float
    trailing_on_close_below_low: bool
    trailing_only_after_tp1: bool
    trailing_atr_multiplier: float
    require_sma_trend: bool
    min_sl_pct: float
    max_sl_pct: float
    min_bear_pd_room_r: float
    ob_polarity_filter: str
    sl_buffer_atr_multiplier: float
    tp1_r_mult: float
    tp2_r_mult: float
    tp3_r_mult: float
    trade_timeout: int
    vol_mult_over_avg: float = 1.2
    require_institutional_candle: bool = True

    def signal_key(self) -> Tuple[Any, ...]:
        return (
            self.strategy,
            self.vol_mult_over_avg,
            self.sl_buffer_atr_multiplier,
            self.require_institutional_candle,
            self.require_sma_trend,
            self.min_bear_pd_room_r,
            self.tp1_r_mult,
            self.tp2_r_mult,
            self.tp3_r_mult,
        )


def make_params(cfg: AblationConfig) -> BacktestParams:
    return BacktestParams(
        tp1_within_bars=cfg.tp1_within_bars,
        require_close_above_tp1=cfg.require_close_above_tp1,
        vol_mult_over_avg=cfg.vol_mult_over_avg,
        sl_buffer_atr_multiplier=cfg.sl_buffer_atr_multiplier,
        require_institutional_candle=cfg.require_institutional_candle,
        be_move_delay_bars=cfg.be_move_delay_bars,
        conditional_BE=cfg.conditional_BE,
        only_BE_if_tp1_fast=cfg.only_BE_if_tp1_fast,
        partial_take_pct=cfg.partial_take_pct,
        trailing_on_close_below_low=cfg.trailing_on_close_below_low,
        trailing_only_after_tp1=cfg.trailing_only_after_tp1,
        trailing_atr_multiplier=cfg.trailing_atr_multiplier,
        include_fees_and_tax=False,
        min_sl_pct=0.0,  # Enforced explicitly as fraction to avoid unit mismatch
        max_sl_pct=0.0,
        require_sma_trend=cfg.require_sma_trend,
        min_bear_pd_room_r=cfg.min_bear_pd_room_r,
        be_offset_r=cfg.be_offset_r,
        ob_polarity="all",  # Enforced explicitly via sig["ob_is_down"]
        tp1_r_mult=cfg.tp1_r_mult,
        # The legacy detector divides back from the target price to compare
        # against MIN_RR. A small tolerance preserves the exact 2R preset.
        tp2_r_mult=cfg.tp2_r_mult + 1e-10 if cfg.tp2_r_mult == 2.0 else cfg.tp2_r_mult,
        tp3_r_mult=cfg.tp3_r_mult,
        trade_timeout=cfg.trade_timeout,
    )


def build_configs(modes: Sequence[str] = TIMEFRAMES) -> List[AblationConfig]:
    presets = {
        "1h_intraday": ("1h", True, 3, 4, 2, 6, 0.20, 0.003, 0.04, 0.005, 0.02),
        "1h_delivery": ("1h", False, 14, 35, 14, 70, 0.25, 0.005, 0.06, 0.010, 0.03),
        "2h_delivery": ("2h", False, 8, 20, 10, 40, 0.25, 0.007, 0.08, 0.010, 0.04),
        "1d_delivery": ("1d", False, 7, 20, 10, 40, 0.25, 0.010, 0.10, 0.015, 0.05),
    }
    configs: List[AblationConfig] = []
    for mode in modes:
        tf, intra, tp1_w, t_base, t_short, t_long, atr_buf, sl_min, sl_max, sl_min_t, sl_max_t = presets[mode]
        base = AblationConfig(
            config_id=f"{mode}__india_base", mode=mode, bar_tf=tf, is_intraday=intra,
            ablation_group="baseline", strategy="OB_BE", use_be=True,
            conditional_BE=True, only_BE_if_tp1_fast=True, require_close_above_tp1=True,
            be_move_delay_bars=1, be_offset_r=0.0, tp1_within_bars=tp1_w,
            exit_at_tp1=False, partial_take_pct=0.0,
            trailing_on_close_below_low=False, trailing_only_after_tp1=True,
            trailing_atr_multiplier=0.0, require_sma_trend=False,
            min_sl_pct=sl_min, max_sl_pct=sl_max, min_bear_pd_room_r=0.0,
            ob_polarity_filter="all", sl_buffer_atr_multiplier=atr_buf,
            tp1_r_mult=1.5, tp2_r_mult=3.0, tp3_r_mult=5.0, trade_timeout=t_base,
        )

        def vary(suffix: str, group: str, **kw: Any) -> AblationConfig:
            d = asdict(base)
            d.update(config_id=f"{mode}__{suffix}", ablation_group=group, **kw)
            return AblationConfig(**d)

        configs.extend([
            vary("ob_base", "anchor", strategy="OB_Base", use_be=False, conditional_BE=False,
                 only_BE_if_tp1_fast=False, partial_take_pct=0.0, tp1_within_bars=7,
                 sl_buffer_atr_multiplier=0.0, min_sl_pct=0.0, max_sl_pct=0.0, trade_timeout=20),
            vary("ob_be_nepse", "anchor", strategy="OB_BE", tp1_within_bars=7,
                 sl_buffer_atr_multiplier=0.0, min_sl_pct=0.0, max_sl_pct=0.0, trade_timeout=20),
            base,
            vary("no_be", "be", use_be=False),
            vary("uncond_be", "be", conditional_BE=False, only_BE_if_tp1_fast=False),
            vary("be_any_speed", "be", conditional_BE=True, only_BE_if_tp1_fast=False),
            vary("exit_tp1", "tp", exit_at_tp1=True, partial_take_pct=1.0),
            vary("partial_25", "tp", partial_take_pct=0.25),
            vary("partial_50", "tp", partial_take_pct=0.50),
            vary("partial_75", "tp", partial_take_pct=0.75),
            vary("trail_after_tp1", "trail", trailing_on_close_below_low=True, trailing_only_after_tp1=True),
            vary("trail_always", "trail", trailing_on_close_below_low=True, trailing_only_after_tp1=False),
            vary("sma_trend", "trend", require_sma_trend=True),
            vary("sl_tight_cap", "sl_cap", min_sl_pct=sl_min_t, max_sl_pct=sl_max_t),
            vary("sl_wide_cap", "sl_cap", min_sl_pct=0.0, max_sl_pct=0.0),
            vary("bear_room_1_5r", "bear_room", min_bear_pd_room_r=1.5),
            vary("bear_room_2_5r", "bear_room", min_bear_pd_room_r=2.5),
            vary("pol_down_only", "polarity", ob_polarity_filter="down_only"),
            vary("pol_up_only", "polarity", ob_polarity_filter="up_only"),
            vary("atr_buf_0", "atr_buf", sl_buffer_atr_multiplier=0.0),
            vary("atr_buf_0_5", "atr_buf", sl_buffer_atr_multiplier=0.5),
            vary("target_r_low", "target_r", tp1_r_mult=1.0, tp2_r_mult=2.0, tp3_r_mult=3.5),
            vary("target_r_high", "target_r", tp1_r_mult=2.0, tp2_r_mult=4.0, tp3_r_mult=6.0),
            vary("timeout_short", "timeout", trade_timeout=t_short),
            vary("timeout_long", "timeout", trade_timeout=t_long),
        ])
    return configs


def calc_charges(
    turnover: float, side: str, is_delivery: bool, yyyymmdd: int, apply_dp: bool
) -> Tuple[float, float]:
    if turnover <= 0.0:
        return 0.0, 0.0
    is_buy = side == "buy"
    brokerage = 20.0 if is_delivery else min(20.0, 0.001 * turnover)
    if is_delivery:
        stt = 0.001 * turnover
        stamp = (0.00015 * turnover) if is_buy else 0.0
    else:
        stt = 0.0 if is_buy else (0.00025 * turnover)
        stamp = (0.00003 * turnover) if is_buy else 0.0
    # 0.00297% used through Feb 2026 (documented approximation for 2024 bars); 0.00307% from Mar 2026
    exch_rate = 0.0000297 if yyyymmdd < NSE_FEE_SWITCH_YYYYMMDD else 0.0000307
    exch = exch_rate * turnover
    ipft = (0.000001 * turnover) if yyyymmdd < NSE_FEE_SWITCH_YYYYMMDD else 0.0
    sebi = 0.000001 * turnover
    gst = GST_RATE * (brokerage + exch + ipft)
    dp_total = (UPSTOX_DP_FEE_PRE_GST * (1.0 + GST_RATE)) if (apply_dp and is_delivery and not is_buy) else 0.0
    return brokerage + stt + stamp + exch + ipft + sebi + gst + dp_total, dp_total


def date_to_str(d_int: int) -> str:
    return f"{d_int // 10000:04d}-{(d_int // 100) % 100:02d}-{d_int % 100:02d}"


def dt_to_ns(series: pd.Series) -> np.ndarray:
    naive_utc = series.dt.tz_convert("UTC").dt.tz_localize(None)
    return ((naive_utc - pd.Timestamp("1970-01-01")) // pd.Timedelta("1ns")).to_numpy(dtype=np.int64)


def load_manifest_eligibility(data_dir: Path) -> Tuple[Optional[str], Dict[str, Tuple[bool, str]]]:
    candidates: List[Path] = []
    for base in (data_dir, data_dir.parent):
        for name in ("manifest.csv", "instruments.csv", "nse_manifest.csv", "metadata.csv"):
            p = base / name
            if p.is_file():
                candidates.append(p)
        for pat in ("*manifest*.csv", "*instrument*.csv"):
            candidates.extend(sorted(p for p in base.glob(pat) if p.is_file() and p not in candidates))
    if not candidates:
        return None, {}
    mf_path = candidates[0]
    df = pd.read_csv(mf_path, low_memory=False)
    col_map = {c.strip().lower(): c for c in df.columns}
    sym_col = next((col_map[k] for k in ("symbol", "tradingsymbol", "trading_symbol", "ticker") if k in col_map), None)
    if sym_col is None:
        return str(mf_path), {}
    isin_col = next((col_map[k] for k in ("isin", "isin_code") if k in col_map), None)
    exchange_col = col_map.get("exchange")
    security_col = col_map.get("security_type")
    series_col = next((col_map[k] for k in ("series", "eq_series") if k in col_map), None)
    type_col = next(
        (col_map[k] for k in ("market_type", "instrument_type", "security_type", "type", "category", "segment") if k in col_map),
        None,
    )
    name_col = next((col_map[k] for k in ("name", "company_name", "description") if k in col_map), None)
    type_vals = set(df[type_col].dropna().astype(str).str.upper().str.strip()) if type_col else set()
    require_normal = "NORMAL" in type_vals
    series_vals = set(df[series_col].dropna().astype(str).str.upper().str.strip()) if series_col else set()
    require_eq_series = "EQ" in series_vals

    out: Dict[str, Tuple[bool, str]] = {}
    for _, row in df.iterrows():
        sym = str(row[sym_col]).strip().upper()
        if not sym or sym == "NAN":
            continue
        reasons: List[str] = []
        if exchange_col is not None and str(row[exchange_col]).strip().upper() != "NSE":
            reasons.append("non_nse")
        if security_col is not None and str(row[security_col]).strip().upper() != "NORMAL":
            reasons.append("non_normal")
        if isin_col is not None:
            isin = str(row[isin_col]).strip().upper()
            if not isin.startswith("INE"):
                reasons.append(f"isin={isin[:3]}")
        if require_eq_series and series_col is not None:
            ser = str(row[series_col]).strip().upper()
            if ser != "EQ":
                reasons.append(f"series={ser}")
        if type_col is not None:
            tp = str(row[type_col]).strip().upper()
            if require_normal and tp != "NORMAL":
                reasons.append(f"type={tp}")
            elif tp in NON_EQ_TYPES:
                reasons.append(f"type={tp}")
        if name_col is not None and NON_EQ_NAME_RE.search(str(row[name_col]).upper()):
            reasons.append("name_non_eq")
        out[sym] = (len(reasons) == 0, ";".join(reasons))
    return str(mf_path), out


def list_price_csvs(data_dir: Path) -> Dict[str, Path]:
    skip_tokens = ("manifest", "instrument", "metadata", "universe")
    files: Dict[str, Path] = {}
    for p in sorted(data_dir.glob("*.csv")):
        stem_low = p.stem.lower()
        if p.stem.startswith("_") or any(tok in stem_low for tok in skip_tokens):
            continue
        files[p.stem.upper()] = p
    return files


def load_hourly_csv(path: Path, max_year: int) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in ("Date", "Open", "High", "Low", "Close", "Volume") if c not in df.columns]
    if missing:
        return pd.DataFrame(columns=REQUIRED_COLS)
    if "OpenInterest" not in df.columns:
        df["OpenInterest"] = 0.0
    dt = pd.to_datetime(df["Date"], errors="coerce")
    df = df.loc[dt.notna(), REQUIRED_COLS].copy()
    dt = dt.loc[dt.notna()]
    if dt.dt.tz is None:
        dt = dt.dt.tz_localize("Asia/Kolkata")
    else:
        dt = dt.dt.tz_convert("Asia/Kolkata")
    df["Date"] = dt
    df = df[df["Date"].dt.year <= max_year].copy()  # Enforce strict holdout boundary at load time
    for c in ("Open", "High", "Low", "Close", "Volume", "OpenInterest"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["Volume"] = df["Volume"].fillna(0.0)
    df["OpenInterest"] = df["OpenInterest"].fillna(0.0)
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df["Open"] > 0) & (df["High"] > 0) & (df["Low"] > 0) & (df["Close"] > 0)]
    mins = df["Date"].dt.hour * 60 + df["Date"].dt.minute
    scheduled = range(SESSION_START_MIN, SESSION_END_MIN + 1, 60)
    df = df[mins.isin(scheduled)].sort_values("Date").drop_duplicates(subset=["Date"], keep="last")
    # Fixed regular-session calendar for all timeframes. Omit incomplete symbol-days
    # rather than synthesize prices or assume fills in missing bars.
    daily_bar_count = df.groupby(df["Date"].dt.normalize())["Date"].transform("size")
    return df.loc[daily_bar_count == len(scheduled)].reset_index(drop=True)


def aggregate_bars(df: pd.DataFrame, bar_tf: str) -> pd.DataFrame:
    if df.empty or bar_tf == "1h":
        return df
    mins = df["Date"].dt.hour * 60 + df["Date"].dt.minute
    d_key = df["Date"].dt.year * 10000 + df["Date"].dt.month * 100 + df["Date"].dt.day
    grp_cols: List[Any] = [d_key]
    if bar_tf == "2h":
        grp_cols.append((mins - SESSION_START_MIN) // 120)
    elif bar_tf != "1d":
        raise ValueError(f"Unsupported bar_tf: {bar_tf}")
    # Group real candles only (no forward-filling missing bars)
    agg = df.groupby(grp_cols, sort=True, as_index=False).agg(
        Date=("Date", "first"),
        Open=("Open", "first"),
        High=("High", "max"),
        Low=("Low", "min"),
        Close=("Close", "last"),
        Volume=("Volume", "sum"),
        OpenInterest=("OpenInterest", "last"),
    )
    return agg[REQUIRED_COLS].sort_values("Date").reset_index(drop=True)


def rank_universes(
    csv_map: Dict[str, Path],
    manifest_map: Dict[str, Tuple[bool, str]],
    trade_years: Sequence[int],
    max_year: int,
    min_prior_days: int,
    min_median_turnover: float,
    max_universe: int,
) -> Tuple[Dict[int, Dict[str, float]], List[Dict[str, Any]], Dict[str, Any]]:
    daily_stats: Dict[str, Dict[int, Tuple[int, float]]] = {}
    elig_info: Dict[str, Tuple[bool, str]] = {}
    for sym, path in csv_map.items():
        if sym == BENCHMARK_SYMBOL:
            elig_info[sym] = (False, "benchmark")
            continue
        if manifest_map:
            is_ok, rsn = manifest_map.get(sym, (False, "missing_from_manifest"))
            if not is_ok:
                elig_info[sym] = (False, f"manifest:{rsn}")
                continue
        else:
            if sym.endswith(("BEES", "ETF")) or NON_EQ_SUFFIX_RE.search(sym):
                elig_info[sym] = (False, "heuristic_non_eq")
                continue
        elig_info[sym] = (True, "")
        df_1h = load_hourly_csv(path, max_year=max_year)
        df_1d = aggregate_bars(df_1h, "1d")
        if df_1d.empty:
            continue
        df_1d["year"] = df_1d["Date"].dt.year
        turnover = (df_1h["Close"] * df_1h["Volume"]).groupby(df_1h["Date"].dt.normalize()).sum()
        df_1d["turnover"] = df_1d["Date"].dt.normalize().map(turnover)
        daily_stats[sym] = {
            int(yr): (len(grp), float(grp["turnover"].median()))
            for yr, grp in df_1d.groupby("year")
        }

    ranked_by_year: Dict[int, Dict[str, float]] = {}
    rows: List[Dict[str, Any]] = []
    coverage_years: Dict[str, Any] = {}
    for yr in trade_years:
        prior = yr - 1
        candidates: List[Tuple[float, str, int]] = []
        for sym in sorted(csv_map):
            ok, rsn = elig_info[sym]
            days, med_t = daily_stats.get(sym, {}).get(prior, (0, 0.0))
            if not ok:
                rows.append({"trade_year": yr, "symbol": sym, "rank": 0, "eligible": False,
                             "selected": False, "excluded_reason": rsn,
                             "prior_year_days": days, "prior_year_median_turnover_inr": med_t})
            elif days < min_prior_days:
                rows.append({"trade_year": yr, "symbol": sym, "rank": 0, "eligible": False,
                             "selected": False, "excluded_reason": f"prior_days<{min_prior_days}",
                             "prior_year_days": days, "prior_year_median_turnover_inr": med_t})
            elif med_t < min_median_turnover:
                rows.append({"trade_year": yr, "symbol": sym, "rank": 0, "eligible": False,
                             "selected": False, "excluded_reason": f"turnover<{min_median_turnover:.0f}",
                             "prior_year_days": days, "prior_year_median_turnover_inr": med_t})
            else:
                candidates.append((med_t, sym, days))
        candidates.sort(key=lambda x: (-x[0], x[1]))
        selected_map: Dict[str, float] = {}
        for idx, (med_t, sym, days) in enumerate(candidates, start=1):
            sel = idx <= max_universe
            if sel:
                selected_map[sym] = med_t
            rows.append({"trade_year": yr, "symbol": sym, "rank": idx, "eligible": True,
                         "selected": sel, "excluded_reason": "" if sel else f"rank>{max_universe}",
                         "prior_year_days": days, "prior_year_median_turnover_inr": med_t})
        ranked_by_year[yr] = selected_map
        active_in_yr = sum(1 for sym in selected_map if yr in daily_stats.get(sym, {}))
        coverage_years[str(yr)] = {
            "prior_year_used": prior,
            "eligible_count": len(candidates),
            "selected_count": len(selected_map),
            "selected_with_bars_in_year": active_in_yr,
        }

    coverage = {
        "total_csvs": len(csv_map),
        "benchmark_present": BENCHMARK_SYMBOL in csv_map,
        "manifest_used": bool(manifest_map),
        "ordinary_eq_candidates": sum(1 for ok, _ in elig_info.values() if ok),
        "min_prior_days": min_prior_days,
        "min_median_turnover_inr": min_median_turnover,
        "max_universe": max_universe,
        "years": coverage_years,
    }
    return ranked_by_year, rows, coverage


def load_benchmark_daily(csv_map: Dict[str, Path], max_year: int) -> pd.DataFrame:
    if BENCHMARK_SYMBOL not in csv_map:
        return pd.DataFrame(columns=["date", "Close"])
    df_1d = aggregate_bars(load_hourly_csv(csv_map[BENCHMARK_SYMBOL], max_year=max_year), "1d")
    if df_1d.empty:
        return pd.DataFrame(columns=["date", "Close"])
    df_1d["date"] = df_1d["Date"].dt.strftime("%Y-%m-%d")
    return df_1d[["date", "Close"]].drop_duplicates("date", keep="last").reset_index(drop=True)


class FastIncrementalDetector(IncrementalDetector):
    """Incremental O(n) trend override using existing self.swings objects."""

    def __init__(self, df: pd.DataFrame) -> None:
        self._trend_swing_idx = 0
        self._trend_prev_high: Optional[float] = None
        self._trend_prev_low: Optional[float] = None
        super().__init__(df)

    def _update_trend(self, *args: Any, **kwargs: Any) -> None:
        swings = getattr(self, "swings", [])
        if len(swings) < self._trend_swing_idx:
            self._trend_swing_idx = 0
            self._trend_prev_high = None
            self._trend_prev_low = None
        for sw in swings[self._trend_swing_idx :]:
            sw_type = str(getattr(sw, "type", "")).lower()
            try:
                sw_val = float(getattr(sw, "value", math.nan))
            except (TypeError, ValueError):
                continue
            if math.isnan(sw_val):
                continue
            if sw_type == "high":
                if self._trend_prev_high is not None and sw_val > self._trend_prev_high:
                    self.trend = "uptrend"
                self._trend_prev_high = sw_val
            elif sw_type == "low":
                if self._trend_prev_low is not None and sw_val < self._trend_prev_low:
                    self.trend = "downtrend"
                self._trend_prev_low = sw_val
        self._trend_swing_idx = len(swings)


def extract_symbol_worker(
    args: Tuple[str, str, str, Tuple[int, ...], int, List[AblationConfig]]
) -> Tuple[str, Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, List[Tuple[Any, ...]]]]]:
    symbol, csv_path, bar_tf, trade_years, max_year, configs = args
    if str(Path.cwd()) not in sys.path:
        sys.path.insert(0, str(Path.cwd()))
    df = aggregate_bars(load_hourly_csv(Path(csv_path), max_year=max_year), bar_tf)
    if len(df) <= WARMUP_BARS:
        return symbol, {}, {}

    years_arr = df["Date"].dt.year.to_numpy(dtype=np.int32)
    target_years = set(trade_years)
    if not any(int(y) in target_years for y in np.unique(years_arr)):
        return symbol, {}, {}

    dates_int = (df["Date"].dt.year * 10000 + df["Date"].dt.month * 100 + df["Date"].dt.day).to_numpy(dtype=np.int32)
    mins_arr = (df["Date"].dt.hour * 60 + df["Date"].dt.minute).to_numpy(dtype=np.int32)
    is_eod_1515 = mins_arr >= SESSION_END_MIN
    is_last_of_day = np.empty(len(df), dtype=bool)
    is_last_of_day[:-1] = dates_int[:-1] != dates_int[1:]
    is_last_of_day[-1] = True
    ts_ns = dt_to_ns(df["Date"])
    opens = df["Open"].to_numpy(dtype=np.float64)
    highs = df["High"].to_numpy(dtype=np.float64)
    lows = df["Low"].to_numpy(dtype=np.float64)
    closes = df["Close"].to_numpy(dtype=np.float64)
    volumes = df["Volume"].to_numpy(dtype=np.float64)
    previous_volume = df["Volume"].shift(1).rolling(20, min_periods=1).mean().to_numpy(dtype=np.float64)

    detector = FastIncrementalDetector(df)
    atr_arr: Optional[np.ndarray] = None
    if hasattr(detector, "df") and isinstance(detector.df, pd.DataFrame):
        for col in ("ATR", "atr"):
            if col in detector.df.columns:
                atr_arr = pd.to_numeric(detector.df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                break
    if atr_arr is None:
        atr_arr = np.zeros(len(df), dtype=np.float64)

    # Deduplicate get_ob_signals + passes_ict_crash_filters calls for identical signal-filter keys
    sig_groups: Dict[Tuple[Any, ...], Tuple[BacktestParams, str, List[AblationConfig]]] = {}
    for cfg in configs:
        sk = cfg.signal_key()
        if sk not in sig_groups:
            sig_groups[sk] = (make_params(cfg), cfg.strategy, [])
        sig_groups[sk][2].append(cfg)

    signals_by_year: Dict[int, Dict[str, List[Tuple[Any, ...]]]] = {
        yr: {c.config_id: [] for c in configs} for yr in trade_years
    }
    year_offsets: Dict[int, Tuple[int, int]] = {}
    for yr in trade_years:
        idxs = np.nonzero(years_arr == yr)[0]
        if len(idxs) > 0:
            year_offsets[yr] = (int(idxs[0]), int(idxs[-1]) + 1)

    for i in range(len(df)):
        prev_ob_len = len(detector.obs)
        detector.update(i)
        yr = int(years_arr[i])
        if i < WARMUP_BARS or yr not in year_offsets:
            continue
        cur_obs = detector.obs
        if len(cur_obs) == prev_ob_len:
            continue
        local_i = i - year_offsets[yr][0]
        bar_date_s = date_to_str(int(dates_int[i]))
        new_obs = cur_obs[prev_ob_len:] if len(cur_obs) > prev_ob_len else None

        for params, strat, grp_cfgs in sig_groups.values():
            if new_obs is not None:
                detector.obs = new_obs
            try:
                raw = detector.get_ob_signals(i, [strat], params)
            finally:
                if new_obs is not None:
                    detector.obs = cur_obs
            if not raw:
                continue
            sig_list = [raw] if isinstance(raw, dict) else list(raw)
            for sig in sig_list:
                if not isinstance(sig, dict):
                    continue
                if str(sig.get("direction", "")).lower() not in LONG_DIRECTIONS:
                    continue
                filt = passes_ict_crash_filters(detector, i, bar_date_s, sig, params, market_regime=None)
                if not (filt[0] if isinstance(filt, tuple) else bool(filt)):
                    continue
                entry = float(sig.get("entry") or 0.0)
                sl = float(sig.get("sl") or 0.0)
                tp1 = float(sig.get("tp1") or 0.0)
                tp2 = float(sig.get("tp2") or tp1)
                tp3 = float(sig.get("tp3") or tp2)
                if not (entry > sl > 0.0 and tp1 > entry):
                    continue
                sl_pct = (entry - sl) / entry
                raw_down = sig.get("ob_is_down")
                ob_is_down = None if raw_down is None else bool(raw_down)
                for cfg in grp_cfgs:
                    if cfg.is_intraday and bool(is_eod_1515[i]):
                        continue
                    if cfg.min_sl_pct > 0.0 and sl_pct < cfg.min_sl_pct:
                        continue
                    if cfg.max_sl_pct > 0.0 and sl_pct > cfg.max_sl_pct:
                        continue
                    if cfg.ob_polarity_filter == "down_only" and ob_is_down is not True:
                        continue
                    if cfg.ob_polarity_filter == "up_only" and ob_is_down is not False:
                        continue
                    signals_by_year[yr][cfg.config_id].append(
                        (local_i, entry, sl, tp1, tp2, tp3, -1 if ob_is_down is None else int(ob_is_down))
                    )

    bars_by_year: Dict[int, Dict[str, np.ndarray]] = {}
    for yr, (s_idx, e_idx) in year_offsets.items():
        bars_by_year[yr] = {
            "ts_ns": ts_ns[s_idx:e_idx],
            "date_int": dates_int[s_idx:e_idx],
            "open": opens[s_idx:e_idx],
            "high": highs[s_idx:e_idx],
            "low": lows[s_idx:e_idx],
            "close": closes[s_idx:e_idx],
            "volume": volumes[s_idx:e_idx],
            "previous_volume": previous_volume[s_idx:e_idx],
            "atr": atr_arr[s_idx:e_idx],
            "is_eod_1515": is_eod_1515[s_idx:e_idx],
            "is_last_of_day": is_last_of_day[s_idx:e_idx],
        }
    return symbol, bars_by_year, signals_by_year


@dataclass
class PendingOrder:
    sym_id: int
    symbol: str
    prior_turnover: float
    signal_bar: int
    signal_date_int: int
    signal_ts_ns: int
    entry: float
    sl: float
    tp1: float
    tp2: float
    tp3: float
    ob_is_down: int


@dataclass
class Position:
    trade_id: int
    sym_id: int
    symbol: str
    signal_ts_ns: int
    entry_ts_ns: int
    entry_bar: int
    init_qty: int
    qty: int
    raw_entry: float
    exec_entry: float
    entry_charges: float
    alloc_entry_charges: float
    sl: float
    planned_risk: float
    tp1: float
    tp2: float
    tp3: float
    ob_is_down: int
    tp1_hit: bool = False
    tp2_hit: bool = False
    tp3_hit: bool = False
    tp1_bar: int = -1
    tp1_close_ok: bool = False
    be_moved: bool = False
    pending_next_open_exit: bool = False
    prev_low: Optional[float] = None
    prev_atr: float = 0.0
    leg: int = 0


def simulate_portfolio(
    cfg: AblationConfig,
    trade_year: int,
    sym_bars: Dict[str, Dict[str, np.ndarray]],
    sym_signals: Dict[str, List[Tuple[Any, ...]]],
    ranked_turnover: Dict[str, float],
    slip_bps: float,
    record_details: bool,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
    symbols = sorted(s for s in ranked_turnover if s in sym_bars)
    slip = slip_bps / 10000.0
    is_deliv = not cfg.is_intraday
    bars_list: List[Dict[str, np.ndarray]] = [sym_bars[s] for s in symbols]
    sig_lookup: List[Dict[int, Tuple[Any, ...]]] = []
    ts_chunks: List[np.ndarray] = []
    sym_chunks: List[np.ndarray] = []
    loc_chunks: List[np.ndarray] = []
    for sid, sym in enumerate(symbols):
        b = bars_list[sid]
        n = len(b["ts_ns"])
        if n == 0:
            sig_lookup.append({})
            continue
        ts_chunks.append(b["ts_ns"])
        sym_chunks.append(np.full(n, sid, dtype=np.int32))
        loc_chunks.append(np.arange(n, dtype=np.int32))
        smap: Dict[int, Tuple[Any, ...]] = {}
        for rec in sym_signals.get(sym, []):
            if rec[0] not in smap:
                smap[rec[0]] = rec
        sig_lookup.append(smap)

    if not ts_chunks:
        metrics = compute_metrics(cfg, trade_year, slip_bps, [], [], INITIAL_CAPITAL, 0.0)
        return metrics, [], []

    all_ts = np.concatenate(ts_chunks)
    all_sid = np.concatenate(sym_chunks)
    all_loc = np.concatenate(loc_chunks)
    order = np.lexsort((all_sid, all_ts))
    all_ts, all_sid, all_loc = all_ts[order], all_sid[order], all_loc[order]
    n_events = len(all_ts)

    cash = INITIAL_CAPITAL
    positions: Dict[int, Position] = {}
    pending: Dict[int, PendingOrder] = {}
    last_close: Dict[int, float] = {}
    last_ts_ns: Dict[int, int] = {}
    last_date_int: Dict[int, int] = {}
    dp_charged: Set[Tuple[int, int]] = set()
    trades: List[Dict[str, Any]] = []
    daily_mtm: List[Dict[str, Any]] = []
    bar_peak = INITIAL_CAPITAL
    bar_max_dd = 0.0
    next_trade_id = 1
    current_date = -1

    def sell_leg(pos: Position, qty: int, raw_px: float, reason: str, ts_ns: int, d_int: int, bar_i: int) -> float:
        exec_px = raw_px * (1.0 - slip)
        turnover = qty * exec_px
        dp_key = (pos.sym_id, d_int)
        apply_dp = is_deliv and dp_key not in dp_charged
        exit_chg, dp_fee = calc_charges(turnover, "sell", is_deliv, d_int, apply_dp)
        if apply_dp:
            dp_charged.add(dp_key)
        is_final = qty == pos.qty
        if is_final:
            ent_alloc = pos.entry_charges - pos.alloc_entry_charges
        else:
            ent_alloc = pos.entry_charges * (qty / pos.init_qty)
        pos.alloc_entry_charges += ent_alloc
        pos.qty -= qty
        pos.leg += 1
        gross = qty * (exec_px - pos.raw_entry)
        net = qty * (exec_px - pos.exec_entry) - ent_alloc - exit_chg
        trades.append({
            "config_id": cfg.config_id,
            "mode": cfg.mode,
            "trade_year": trade_year,
            "slippage_bps": slip_bps,
            "trade_id": pos.trade_id,
            "leg": pos.leg,
            "symbol": pos.symbol,
            "signal_ts": str(pd.Timestamp(pos.signal_ts_ns, tz="UTC").tz_convert("Asia/Kolkata")),
            "entry_ts": str(pd.Timestamp(pos.entry_ts_ns, tz="UTC").tz_convert("Asia/Kolkata")),
            "exit_ts": str(pd.Timestamp(ts_ns, tz="UTC").tz_convert("Asia/Kolkata")),
            "qty": qty,
            "init_qty": pos.init_qty,
            "raw_entry": round(pos.raw_entry, 4),
            "exec_entry": round(pos.exec_entry, 4),
            "raw_exit": round(raw_px, 4),
            "exec_exit": round(exec_px, 4),
            "entry_charges_alloc": round(ent_alloc, 4),
            "exit_charges": round(exit_chg, 4),
            "dp_charge": round(dp_fee, 4),
            "gross_pnl": round(gross, 4),
            "net_pnl": round(net, 4),
            "r_multiple": round((exec_px - pos.exec_entry) / max(pos.planned_risk, 1e-9), 4),
            "exit_reason": reason,
            "hold_bars": bar_i - pos.entry_bar,
            "be_moved": pos.be_moved,
            "tp1_hit": pos.tp1_hit,
            "ob_is_down": pos.ob_is_down,
        })
        return turnover - exit_chg

    idx = 0
    while idx < n_events:
        ts_val = int(all_ts[idx])
        end = idx + 1
        while end < n_events and int(all_ts[end]) == ts_val:
            end += 1
        group_sids = all_sid[idx:end]
        group_locs = all_loc[idx:end]
        bar_date_int = int(bars_list[int(group_sids[0])]["date_int"][int(group_locs[0])])

        # Record previous trading day's EOD MTM when calendar date rolls forward
        if current_date != -1 and bar_date_int != current_date:
            pos_val = sum(p.qty * last_close[p.sym_id] for p in positions.values())
            daily_mtm.append({
                "date": date_to_str(current_date),
                "equity": cash + pos_val,
                "cash": cash,
                "positions_value": pos_val,
                "n_open": len(positions),
            })
        current_date = bar_date_int

        cash_start = cash
        equity_start = cash_start + sum(p.qty * last_close[p.sym_id] for p in positions.values())
        open_slots = MAX_POSITIONS - len(positions)
        exit_proceeds = 0.0  # Held back until after entries so same-bar proceeds never fund entries
        closed_this_ts: Set[int] = set()

        # Step 1: Manage existing open positions on this timestamp
        for k in range(len(group_sids)):
            sid = int(group_sids[k])
            if sid not in positions:
                continue
            li = int(group_locs[k])
            b = bars_list[sid]
            o, h, l, c = float(b["open"][li]), float(b["high"][li]), float(b["low"][li]), float(b["close"][li])
            d_int = int(b["date_int"][li])
            is_1515 = bool(b["is_eod_1515"][li])
            is_last_day = bool(b["is_last_of_day"][li])
            atr_v = float(b["atr"][li])
            pos = positions[sid]

            # Scheduled open exits: intraday 15:15 square-off or prospective close-break trailing exit
            if cfg.is_intraday and is_1515:
                exit_proceeds += sell_leg(pos, pos.qty, o, "EOD_1515_OPEN", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue
            if pos.pending_next_open_exit:
                exit_proceeds += sell_leg(pos, pos.qty, o, "TRAIL_CLOSE_BREAK_NEXT_OPEN", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue
            # Gap-aware stop at open, then conservative intrabar stop before any TP
            if o <= pos.sl:
                exit_proceeds += sell_leg(pos, pos.qty, o, "BE_GAP" if pos.be_moved else "SL_GAP", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue
            if l <= pos.sl:
                exit_proceeds += sell_leg(pos, pos.qty, pos.sl, "BE" if pos.be_moved else "SL", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue

            # Targets (only if SL was not breached on this bar)
            if not pos.tp1_hit and h >= pos.tp1:
                pos.tp1_hit = True
                pos.tp1_bar = li
                pos.tp1_close_ok = c >= pos.tp1
                raw_tp1 = o if o >= pos.tp1 else pos.tp1
                if cfg.exit_at_tp1:
                    exit_proceeds += sell_leg(pos, pos.qty, raw_tp1, "TP1_FULL", ts_val, d_int, li)
                    del positions[sid]
                    closed_this_ts.add(sid)
                    continue
                if cfg.partial_take_pct > 0.0:
                    sq = min(pos.qty, int(math.floor(pos.init_qty * cfg.partial_take_pct)))
                    if sq > 0:
                        exit_proceeds += sell_leg(pos, sq, raw_tp1, "TP1_PARTIAL", ts_val, d_int, li)
                        if pos.qty == 0:
                            del positions[sid]
                            closed_this_ts.add(sid)
                            continue
            if pos.tp1_hit and not pos.tp2_hit and h >= pos.tp2:
                pos.tp2_hit = True
                raw_tp2 = o if o >= pos.tp2 else pos.tp2
                exit_proceeds += sell_leg(pos, pos.qty, raw_tp2, "TP2", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue

            if cfg.trade_timeout > 0 and (li - pos.entry_bar) >= cfg.trade_timeout:
                exit_proceeds += sell_leg(pos, pos.qty, c, "TIMEOUT", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue
            if cfg.is_intraday and is_last_day:
                exit_proceeds += sell_leg(pos, pos.qty, c, "EOD_CLOSE_FALLBACK", ts_val, d_int, li)
                del positions[sid]
                closed_this_ts.add(sid)
                continue

            # Prospective BE update (takes effect starting next bar)
            if cfg.use_be and not pos.be_moved and pos.tp1_hit and h >= pos.tp1:
                if not cfg.conditional_BE or (li - pos.entry_bar) >= cfg.be_move_delay_bars:
                    cond_ok = True
                    if cfg.conditional_BE:
                        avg_volume = float(b["previous_volume"][li])
                        cond_ok = (
                            (not cfg.only_BE_if_tp1_fast or pos.tp1_bar - pos.entry_bar <= cfg.tp1_within_bars)
                            and (not cfg.require_close_above_tp1 or c >= pos.tp1)
                            and (not cfg.vol_mult_over_avg or not avg_volume > 0
                                 or float(b["volume"][li]) >= avg_volume * cfg.vol_mult_over_avg)
                            and (not cfg.require_institutional_candle
                                 or is_institutional_candle((o, h, l, c), "LONG"))
                        )
                    if cond_ok:
                        be_lvl = pos.raw_entry + cfg.be_offset_r * pos.planned_risk
                        if be_lvl > pos.sl:
                            pos.sl = be_lvl
                        pos.be_moved = True

            # Prospective close-break trailing exit: close of bar t breaks completed bar t-1's low,
            # so the exit is only knowable after bar t closes and executes at bar t+1's open.
            if cfg.trailing_on_close_below_low and pos.prev_low is not None:
                trail_active = (not cfg.trailing_only_after_tp1) or pos.tp1_hit
                atr_ok = (cfg.trailing_atr_multiplier <= 0.0) or (
                    pos.prev_low > pos.sl + cfg.trailing_atr_multiplier * pos.prev_atr
                )
                if trail_active and atr_ok and c < pos.prev_low:
                    pos.pending_next_open_exit = True
            pos.prev_low = l
            pos.prev_atr = atr_v

        # Step 2: Check pending limit entry orders (deterministic priority: prior-year turnover desc, symbol asc)
        triggered: List[Tuple[float, str, int, int, PendingOrder]] = []
        expired_sids: List[int] = []
        for k in range(len(group_sids)):
            sid = int(group_sids[k])
            if sid not in pending or sid in positions or sid in closed_this_ts:
                continue
            li = int(group_locs[k])
            b = bars_list[sid]
            d_int = int(b["date_int"][li])
            is_1515 = bool(b["is_eod_1515"][li])
            po = pending[sid]
            age = li - po.signal_bar
            if age > ORDER_VALID_BARS or (cfg.is_intraday and (d_int != po.signal_date_int or is_1515
                                                               or bool(b["is_last_of_day"][li]))):
                expired_sids.append(sid)
                continue
            if age >= 1 and float(b["low"][li]) <= po.entry:
                triggered.append((-po.prior_turnover, po.symbol, sid, li, po))
        for sid in expired_sids:
            pending.pop(sid, None)

        triggered.sort(key=lambda x: (x[0], x[1]))
        avail_cash = cash_start
        for _, _, sid, li, po in triggered:
            if open_slots <= 0:
                break
            b = bars_list[sid]
            o, l, c = float(b["open"][li]), float(b["low"][li]), float(b["close"][li])
            d_int = int(b["date_int"][li])
            raw_fill = o if o <= po.entry else po.entry
            exec_buy = raw_fill * (1.0 + slip)
            planned_risk = max(po.entry - po.sl, 1e-9)
            size_risk = max(exec_buy - po.sl, planned_risk)
            max_notional = min(equity_start * MAX_POSITION_PCT, avail_cash)
            qty = min(int(max_notional // exec_buy), int((equity_start * MAX_RISK_PCT) // size_risk))
            buy_chg = 0.0
            while qty > 0:
                buy_chg, _ = calc_charges(qty * exec_buy, "buy", is_deliv, d_int, False)
                if qty * exec_buy + buy_chg <= avail_cash:
                    break
                qty -= 1
            if qty < 1:
                continue
            del pending[sid]
            cost = qty * exec_buy + buy_chg
            avail_cash -= cost
            cash -= cost
            open_slots -= 1
            pos = Position(
                trade_id=next_trade_id, sym_id=sid, symbol=po.symbol,
                signal_ts_ns=po.signal_ts_ns, entry_ts_ns=ts_val, entry_bar=li,
                init_qty=qty, qty=qty, raw_entry=raw_fill, exec_entry=exec_buy,
                entry_charges=buy_chg, alloc_entry_charges=0.0, sl=po.sl,
                planned_risk=planned_risk, tp1=po.tp1, tp2=po.tp2, tp3=po.tp3,
                ob_is_down=po.ob_is_down, prev_low=l, prev_atr=float(b["atr"][li]),
            )
            next_trade_id += 1
            # Conservative fill-bar check: stop first (gap-aware at open), NO fill-bar TP
            if o <= po.sl:
                exit_proceeds += sell_leg(pos, pos.qty, o, "SL_GAP_FILL_BAR", ts_val, d_int, li)
            elif l <= po.sl:
                exit_proceeds += sell_leg(pos, pos.qty, po.sl, "SL_FILL_BAR", ts_val, d_int, li)
            else:
                positions[sid] = pos

        # Step 3: Flush exit proceeds AFTER all entries at this timestamp complete
        cash += exit_proceeds

        # Step 4: Expire orders touching final validity bar, update MTM marks, queue new bar-close signals
        for k in range(len(group_sids)):
            sid = int(group_sids[k])
            li = int(group_locs[k])
            b = bars_list[sid]
            d_int = int(b["date_int"][li])
            last_close[sid] = float(b["close"][li])
            last_ts_ns[sid] = ts_val
            last_date_int[sid] = d_int
            if sid in pending:
                po = pending[sid]
                if (li - po.signal_bar) >= ORDER_VALID_BARS or (cfg.is_intraday and bool(b["is_last_of_day"][li])):
                    del pending[sid]
            if sid not in positions and sid not in pending:
                rec = sig_lookup[sid].get(li)
                if rec is not None and not (cfg.is_intraday and bool(b["is_last_of_day"][li])):
                    pending[sid] = PendingOrder(
                        sym_id=sid, symbol=symbols[sid],
                        prior_turnover=ranked_turnover[symbols[sid]],
                        signal_bar=li, signal_date_int=d_int, signal_ts_ns=ts_val,
                        entry=rec[1], sl=rec[2], tp1=rec[3], tp2=rec[4], tp3=rec[5], ob_is_down=rec[6],
                    )

        bar_eq = cash + sum(p.qty * last_close[p.sym_id] for p in positions.values())
        if bar_eq > bar_peak:
            bar_peak = bar_eq
        bar_dd = (bar_eq / bar_peak - 1.0) * 100.0 if bar_peak > 0 else 0.0
        if bar_dd < bar_max_dd:
            bar_max_dd = bar_dd
        idx = end

    # Annual cutoff liquidation at each symbol's last available close inside the window
    for sid in sorted(list(positions)):
        pos = positions.pop(sid)
        last_bar = len(bars_list[sid]["ts_ns"]) - 1
        cash += sell_leg(pos, pos.qty, last_close[sid], "WINDOW_END", last_ts_ns[sid], last_date_int[sid], last_bar)
    if current_date != -1:
        daily_mtm.append({
            "date": date_to_str(current_date),
            "equity": cash,
            "cash": cash,
            "positions_value": 0.0,
            "n_open": 0,
        })

    metrics = compute_metrics(cfg, trade_year, slip_bps, trades, daily_mtm, cash, bar_max_dd)
    if record_details:
        for row in daily_mtm:
            row.update(config_id=cfg.config_id, mode=cfg.mode, trade_year=trade_year, slippage_bps=slip_bps)
        return metrics, trades, daily_mtm
    return metrics, [], []


def compute_metrics(
    cfg: AblationConfig,
    trade_year: int,
    slip_bps: float,
    trades: List[Dict[str, Any]],
    daily_mtm: List[Dict[str, Any]],
    final_equity: float,
    bar_max_dd_pct: float,
) -> Dict[str, Any]:
    # Aggregate partial exit legs by trade_id so trade count/win rate reflect positions, not legs
    pos_pnl: Dict[int, float] = {}
    pos_r: Dict[int, float] = {}
    pos_qty: Dict[int, int] = {}
    total_charges = 0.0
    total_dp = 0.0
    for tr in trades:
        tid = int(tr["trade_id"])
        pos_pnl[tid] = pos_pnl.get(tid, 0.0) + float(tr["net_pnl"])
        pos_r[tid] = pos_r.get(tid, 0.0) + float(tr["r_multiple"]) * int(tr["qty"])
        pos_qty[tid] = pos_qty.get(tid, 0) + int(tr["qty"])
        total_charges += float(tr["entry_charges_alloc"]) + float(tr["exit_charges"])
        total_dp += float(tr["dp_charge"])
    n_trades = len(pos_pnl)
    wins = sum(1 for v in pos_pnl.values() if v > 0.0)
    gross_win = sum(v for v in pos_pnl.values() if v > 0.0)
    gross_loss = abs(sum(v for v in pos_pnl.values() if v < 0.0))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
    avg_r = float(np.mean([pos_r[t] / max(pos_qty[t], 1) for t in pos_pnl])) if n_trades > 0 else 0.0

    daily_max_dd = 0.0
    sharpe = 0.0
    if daily_mtm:
        eq = np.array([float(r["equity"]) for r in daily_mtm], dtype=np.float64)
        peaks = np.maximum.accumulate(np.concatenate(([INITIAL_CAPITAL], eq)))[1:]
        dds = (eq / np.maximum(peaks, 1e-9) - 1.0) * 100.0
        daily_max_dd = float(np.min(dds))
        prev = np.concatenate(([INITIAL_CAPITAL], eq[:-1]))
        rets = eq / np.maximum(prev, 1e-9) - 1.0
        std = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
        if std > 0:
            sharpe = float((np.mean(rets) / std) * math.sqrt(252.0))

    return {
        "config_id": cfg.config_id,
        "mode": cfg.mode,
        "ablation_group": cfg.ablation_group,
        "trade_year": trade_year,
        "slippage_bps": slip_bps,
        "net_return_pct": round((final_equity / INITIAL_CAPITAL - 1.0) * 100.0, 4),
        "net_pnl_inr": round(final_equity - INITIAL_CAPITAL, 2),
        "final_equity_inr": round(final_equity, 2),
        "n_trades": n_trades,
        "n_legs": len(trades),
        "win_rate_pct": round((wins / n_trades * 100.0) if n_trades > 0 else 0.0, 2),
        "profit_factor": round(pf, 4),
        "avg_r": round(avg_r, 4),
        "sharpe_daily_mtm": round(sharpe, 4),
        "max_dd_daily_mtm_pct": round(daily_max_dd, 4),
        "max_dd_bar_mtm_pct": round(min(bar_max_dd_pct, 0.0), 4),
        "total_charges_inr": round(total_charges, 2),
        "total_dp_inr": round(total_dp, 2),
        "dd_basis": DD_BASIS,
        "bar_dd_basis": BAR_DD_BASIS,
    }


def align_benchmark(
    daily_mtm: List[Dict[str, Any]], bench_df: pd.DataFrame, trade_year: int
) -> Dict[str, Any]:
    if bench_df.empty:
        return {"benchmark_symbol": BENCHMARK_SYMBOL, "bench_return_pct": math.nan,
                "bench_max_dd_pct": math.nan, "bench_sharpe": math.nan, "bench_days": 0}
    sub = bench_df[bench_df["date"].str.startswith(f"{trade_year}-")].copy()
    if daily_mtm:
        dates = pd.DataFrame({"date": [r["date"] for r in daily_mtm]})
        sub = dates.merge(sub, on="date", how="inner")
    if len(sub) < 2:
        return {"benchmark_symbol": BENCHMARK_SYMBOL, "bench_return_pct": math.nan,
                "bench_max_dd_pct": math.nan, "bench_sharpe": math.nan, "bench_days": len(sub)}
    px = sub["Close"].to_numpy(dtype=np.float64)
    eq = INITIAL_CAPITAL * (px / px[0])
    peaks = np.maximum.accumulate(eq)
    mdd = float(np.min((eq / np.maximum(peaks, 1e-9) - 1.0) * 100.0))
    rets = eq[1:] / eq[:-1] - 1.0
    std = float(np.std(rets, ddof=1)) if len(rets) >= 2 else 0.0
    sharpe = float((np.mean(rets) / std) * math.sqrt(252.0)) if std > 0 else 0.0
    return {
        "benchmark_symbol": BENCHMARK_SYMBOL,
        "bench_return_pct": round((px[-1] / px[0] - 1.0) * 100.0, 4),
        "bench_max_dd_pct": round(mdd, 4),
        "bench_sharpe": round(sharpe, 4),
        "bench_days": len(sub),
        "bench_start_date": str(sub["date"].iloc[0]),
        "bench_end_date": str(sub["date"].iloc[-1]),
    }


def quarterly_breakdown(daily_mtm: List[Dict[str, Any]], bench_df: pd.DataFrame) -> List[Dict[str, Any]]:
    if not daily_mtm:
        return []
    df = pd.DataFrame(daily_mtm)
    df["quarter"] = pd.to_datetime(df["date"]).dt.to_period("Q").astype(str)
    if not bench_df.empty:
        df = df.merge(bench_df.rename(columns={"Close": "bench_close"}), on="date", how="left")
    else:
        df["bench_close"] = np.nan
    out: List[Dict[str, Any]] = []
    prev_eq = INITIAL_CAPITAL
    prev_bench: Optional[float] = None
    for (cid, mode, yr, bps, qtr), grp in df.groupby(
        ["config_id", "mode", "trade_year", "slippage_bps", "quarter"], sort=True
    ):
        end_eq = float(grp["equity"].iloc[-1])
        q_ret = (end_eq / prev_eq - 1.0) * 100.0 if prev_eq > 0 else 0.0
        bvals = grp["bench_close"].dropna()
        b_ret = math.nan
        if len(bvals) >= 1:
            base_b = prev_bench if prev_bench is not None else float(bvals.iloc[0])
            b_ret = (float(bvals.iloc[-1]) / base_b - 1.0) * 100.0 if base_b > 0 else math.nan
            prev_bench = float(bvals.iloc[-1])
        out.append({
            "config_id": cid, "mode": mode, "trade_year": int(yr),
            "slippage_bps": float(bps), "quarter": qtr,
            "return_pct": round(q_ret, 4),
            "bench_return_pct": round(b_ret, 4) if not math.isnan(b_ret) else math.nan,
            "end_equity_inr": round(end_eq, 2),
        })
        prev_eq = end_eq
    return out


def extract_mode_data(
    mode: str,
    csv_map: Dict[str, Path],
    ranked_by_year: Dict[int, Dict[str, float]],
    trade_years: Tuple[int, ...],
    max_year: int,
    mode_cfgs: List[AblationConfig],
    workers: int,
) -> Tuple[Dict[int, Dict[str, Dict[str, np.ndarray]]], Dict[int, Dict[str, Dict[str, List[Tuple[Any, ...]]]]]]:
    needed_syms = sorted({s for yr in trade_years for s in ranked_by_year.get(yr, {}) if s in csv_map})
    bar_tf = mode_cfgs[0].bar_tf
    tasks = [(s, str(csv_map[s]), bar_tf, trade_years, max_year, mode_cfgs) for s in needed_syms]
    sym_bars_yr: Dict[int, Dict[str, Dict[str, np.ndarray]]] = {yr: {} for yr in trade_years}
    sym_sigs_yr: Dict[int, Dict[str, Dict[str, List[Tuple[Any, ...]]]]] = {
        yr: {c.config_id: {} for c in mode_cfgs} for yr in trade_years
    }
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(extract_symbol_worker, tasks))
    else:
        results = [extract_symbol_worker(t) for t in tasks]
    for sym, bars_map, sigs_map in results:
        for yr, bdict in bars_map.items():
            sym_bars_yr[yr][sym] = bdict
        for yr, cdict in sigs_map.items():
            for cid, recs in cdict.items():
                if recs:
                    sym_sigs_yr[yr][cid][sym] = recs
    return sym_bars_yr, sym_sigs_yr


def shortlist_hash(frozen_configs: List[Dict[str, Any]]) -> str:
    payload = json.dumps(frozen_configs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def run_select(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    csv_map = list_price_csvs(data_dir)
    if not csv_map:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")
    mf_path, mf_map = load_manifest_eligibility(data_dir)
    trade_years = (2024, 2025)
    ranked_by_year, univ_rows, coverage = rank_universes(
        csv_map, mf_map, trade_years, max_year=2025,
        min_prior_days=args.min_prior_days,
        min_median_turnover=args.min_turnover,
        max_universe=args.max_universe,
    )
    coverage["manifest_path"] = mf_path
    bench_df = load_benchmark_daily(csv_map, max_year=2025)
    pd.DataFrame(univ_rows).to_csv(out_dir / "universe_ranking.csv", index=False)
    (out_dir / "universe_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    all_cfgs = build_configs(TIMEFRAMES)
    metric_rows: Dict[str, Dict[str, Any]] = {}
    bench_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
    mode_cache: Dict[str, Tuple[Any, Any]] = {}
    for mode in TIMEFRAMES:
        mode_cfgs = [c for c in all_cfgs if c.mode == mode]
        sym_bars_yr, sym_sigs_yr = extract_mode_data(
            mode, csv_map, ranked_by_year, trade_years, 2025, mode_cfgs, args.workers
        )
        mode_cache[mode] = (sym_bars_yr, sym_sigs_yr)
        print(f"Evaluating {mode}: {len(mode_cfgs)} configurations", flush=True)
        for yr in trade_years:
            lbl = "disc" if yr == 2024 else "val"
            for cfg in mode_cfgs:
                row = metric_rows.setdefault(
                    cfg.config_id,
                    {"config_id": cfg.config_id, "mode": cfg.mode, "ablation_group": cfg.ablation_group,
                     "strategy": cfg.strategy, "dd_basis": DD_BASIS, "bar_dd_basis": BAR_DD_BASIS},
                )
                for bps, tag in ((args.base_bps, "base"), (args.stress_bps, "stress")):
                    rec_mtm = tag == "base" and cfg.config_id.endswith("__india_base")
                    m, _, mtm = simulate_portfolio(
                        cfg, yr, sym_bars_yr[yr], sym_sigs_yr[yr][cfg.config_id],
                        ranked_by_year[yr], bps, rec_mtm,
                    )
                    if rec_mtm and (mode, yr) not in bench_cache:
                        bench_cache[(mode, yr)] = align_benchmark(mtm, bench_df, yr)
                    binfo = bench_cache.get((mode, yr), align_benchmark([], bench_df, yr))
                    prefix = f"{lbl}_{tag}"
                    for k in ("net_return_pct", "net_pnl_inr", "n_trades", "win_rate_pct",
                              "profit_factor", "avg_r", "sharpe_daily_mtm",
                              "max_dd_daily_mtm_pct", "max_dd_bar_mtm_pct",
                              "total_charges_inr", "total_dp_inr"):
                        row[f"{prefix}_{k}"] = m[k]
                    if tag == "base":
                        row[f"{lbl}_bench_return_pct"] = binfo["bench_return_pct"]
                        row[f"{lbl}_excess_return_pct"] = (
                            round(m["net_return_pct"] - binfo["bench_return_pct"], 4)
                            if not math.isnan(binfo["bench_return_pct"]) else math.nan
                        )

    metrics_df = pd.DataFrame(list(metric_rows.values()))
    metrics_df.to_csv(out_dir / "config_metrics.csv", index=False)

    # Ablation deltas relative to each mode's india_base
    delta_rows: List[Dict[str, Any]] = []
    for mode in TIMEFRAMES:
        base_id = f"{mode}__india_base"
        base_r = metric_rows[base_id]
        for cfg in [c for c in all_cfgs if c.mode == mode]:
            r = metric_rows[cfg.config_id]
            d: Dict[str, Any] = {
                "config_id": cfg.config_id, "mode": mode, "baseline_id": base_id,
                "ablation_group": cfg.ablation_group,
            }
            for col in ("disc_base_net_return_pct", "disc_base_sharpe_daily_mtm", "disc_base_max_dd_daily_mtm_pct",
                        "disc_base_n_trades", "val_base_net_return_pct", "val_base_sharpe_daily_mtm",
                        "val_base_max_dd_daily_mtm_pct", "val_base_profit_factor", "val_base_n_trades",
                        "val_stress_net_return_pct"):
                d[f"delta_{col}"] = round(float(r[col]) - float(base_r[col]), 4)
            delta_rows.append(d)
    pd.DataFrame(delta_rows).to_csv(out_dir / "ablation_deltas.csv", index=False)

    # Qualification & frozen shortlist (cap --top per trading mode)
    qual_rows: List[Dict[str, Any]] = []
    frozen_cfgs: List[AblationConfig] = []
    for mode in TIMEFRAMES:
        min_val_tr = 15 if mode == "1d_delivery" else 20
        min_disc_tr = 10 if mode == "1d_delivery" else 15
        mode_cfgs = [c for c in all_cfgs if c.mode == mode]
        passed: List[Tuple[Tuple[Any, ...], AblationConfig]] = []
        for cfg in mode_cfgs:
            r = metric_rows[cfg.config_id]
            rsn: List[str] = []
            if int(r["val_base_n_trades"]) < min_val_tr:
                rsn.append(f"val_trades<{min_val_tr}")
            if int(r["disc_base_n_trades"]) < min_disc_tr:
                rsn.append(f"disc_trades<{min_disc_tr}")
            if float(r["val_base_net_return_pct"]) <= 0.0:
                rsn.append("val_return<=0")
            if float(r["val_base_profit_factor"]) <= 1.0:
                rsn.append("val_pf<=1")
            if float(r["disc_base_net_return_pct"]) <= 0.0:
                rsn.append("disc_return<=0")
            if not rsn:
                key = (-float(r["val_base_net_return_pct"]), -float(r["val_base_sharpe_daily_mtm"]),
                       -float(r["disc_base_net_return_pct"]), cfg.config_id)
                passed.append((key, cfg))
            qual_rows.append({
                "config_id": cfg.config_id, "mode": mode, "ablation_group": cfg.ablation_group,
                "qualified": len(rsn) == 0, "disqualify_reasons": ";".join(rsn),
                "rank_in_mode": 0, "shortlisted": False,
                "disc_base_net_return_pct": r["disc_base_net_return_pct"],
                "disc_base_n_trades": r["disc_base_n_trades"],
                "val_base_net_return_pct": r["val_base_net_return_pct"],
                "val_base_profit_factor": r["val_base_profit_factor"],
                "val_base_sharpe_daily_mtm": r["val_base_sharpe_daily_mtm"],
                "val_base_n_trades": r["val_base_n_trades"],
                "val_stress_net_return_pct": r["val_stress_net_return_pct"],
            })
        passed.sort(key=lambda x: x[0])
        chosen_rank = {cfg.config_id: i for i, (_, cfg) in enumerate(passed, start=1)}
        for qr in qual_rows:
            if qr["mode"] == mode and qr["config_id"] in chosen_rank:
                rk = chosen_rank[qr["config_id"]]
                qr["rank_in_mode"] = rk
                qr["shortlisted"] = rk <= args.top
        frozen_cfgs.extend(cfg for _, cfg in passed[: args.top])

    pd.DataFrame(qual_rows).to_csv(out_dir / "qualification.csv", index=False)
    frozen_dicts = [asdict(c) for c in frozen_cfgs]
    shortlist_obj = {
        "schema_version": 1,
        "discovery_year": 2024,
        "validation_year": 2025,
        "holdout_year": 2026,
        "top_per_mode": args.top,
        "base_bps": args.base_bps,
        "stress_bps": args.stress_bps,
        "universe_rules": {
            "min_prior_days": args.min_prior_days,
            "min_turnover": args.min_turnover,
            "max_universe": args.max_universe,
        },
        "frozen_ids": [c.config_id for c in frozen_cfgs],
        "shortlist_sha256": shortlist_hash(frozen_dicts),
        "frozen_configs": frozen_dicts,
    }
    (out_dir / "frozen_shortlist.json").write_text(json.dumps(shortlist_obj, indent=2), encoding="utf-8")
    pd.DataFrame(frozen_dicts if frozen_dicts else [{"config_id": ""}]).to_csv(
        out_dir / "frozen_shortlist.csv", index=False
    )

    # Export detailed trades, MTM, and quarterly breakdown for shortlisted configs on 2024/2025
    sel_trades: List[Dict[str, Any]] = []
    sel_mtm: List[Dict[str, Any]] = []
    sel_qtr: List[Dict[str, Any]] = []
    for cfg in frozen_cfgs:
        sym_bars_yr, sym_sigs_yr = mode_cache[cfg.mode]
        for yr in trade_years:
            for bps in (args.base_bps, args.stress_bps):
                _, trs, mtm = simulate_portfolio(
                    cfg, yr, sym_bars_yr[yr], sym_sigs_yr[yr][cfg.config_id],
                    ranked_by_year[yr], bps, True,
                )
                sel_trades.extend(trs)
                sel_mtm.extend(mtm)
                sel_qtr.extend(quarterly_breakdown(mtm, bench_df))
    pd.DataFrame(sel_trades).to_csv(out_dir / "select_trades.csv", index=False)
    pd.DataFrame(sel_mtm).to_csv(out_dir / "select_mtm_daily.csv", index=False)
    pd.DataFrame(sel_qtr).to_csv(out_dir / "select_quarterly.csv", index=False)


def run_holdout(args: argparse.Namespace) -> None:
    out_dir = Path(args.out)
    sl_path = out_dir / "frozen_shortlist.json"
    if not sl_path.is_file():
        raise FileNotFoundError(f"Frozen shortlist not found: {sl_path}. Run --stage select first.")
    shortlist = json.loads(sl_path.read_text(encoding="utf-8"))
    frozen_dicts = shortlist["frozen_configs"]
    expected_hash = shortlist.get("shortlist_sha256", "")
    if shortlist_hash(frozen_dicts) != expected_hash:
        raise ValueError("Frozen shortlist SHA256 mismatch; refusing to run holdout.")
    frozen_cfgs = [AblationConfig(**d) for d in frozen_dicts]
    for key, value in shortlist["universe_rules"].items():
        setattr(args, key, value)
    args.base_bps = shortlist["base_bps"]
    args.stress_bps = shortlist["stress_bps"]

    data_dir = Path(args.data_dir)
    csv_map = list_price_csvs(data_dir)
    mf_path, mf_map = load_manifest_eligibility(data_dir)
    holdout_year = 2026
    ranked_by_year, univ_rows, coverage = rank_universes(
        csv_map, mf_map, (holdout_year,), max_year=holdout_year,
        min_prior_days=args.min_prior_days,
        min_median_turnover=args.min_turnover,
        max_universe=args.max_universe,
    )
    coverage["manifest_path"] = mf_path
    bench_df = load_benchmark_daily(csv_map, max_year=holdout_year)
    pd.DataFrame(univ_rows).to_csv(out_dir / "holdout_universe_ranking.csv", index=False)
    (out_dir / "holdout_universe_coverage.json").write_text(json.dumps(coverage, indent=2), encoding="utf-8")

    stats_rows: List[Dict[str, Any]] = []
    trades_all: List[Dict[str, Any]] = []
    mtm_all: List[Dict[str, Any]] = []
    qtr_all: List[Dict[str, Any]] = []

    by_mode: Dict[str, List[AblationConfig]] = {}
    for cfg in frozen_cfgs:
        by_mode.setdefault(cfg.mode, []).append(cfg)

    for mode, mode_cfgs in by_mode.items():
        sym_bars_yr, sym_sigs_yr = extract_mode_data(
            mode, csv_map, ranked_by_year, (holdout_year,), holdout_year, mode_cfgs, args.workers
        )
        for cfg in mode_cfgs:
            for bps in (args.base_bps, args.stress_bps):
                m, trs, mtm = simulate_portfolio(
                    cfg, holdout_year, sym_bars_yr[holdout_year],
                    sym_sigs_yr[holdout_year][cfg.config_id],
                    ranked_by_year[holdout_year], bps, True,
                )
                binfo = align_benchmark(mtm, bench_df, holdout_year)
                m.update(binfo)
                m["excess_return_pct"] = (
                    round(m["net_return_pct"] - binfo["bench_return_pct"], 4)
                    if not math.isnan(binfo["bench_return_pct"]) else math.nan
                )
                stats_rows.append(m)
                trades_all.extend(trs)
                mtm_all.extend(mtm)
                qtr_all.extend(quarterly_breakdown(mtm, bench_df))

    if not frozen_cfgs:
        stats_rows.append({
            "config_id": "NONE_QUALIFIED", "mode": "ALL", "trade_year": holdout_year,
            "dd_basis": DD_BASIS, **align_benchmark([], bench_df, holdout_year),
        })
    pd.DataFrame(stats_rows).to_csv(out_dir / "holdout_stats.csv", index=False)
    pd.DataFrame(trades_all).to_csv(out_dir / "holdout_trades.csv", index=False)
    pd.DataFrame(mtm_all).to_csv(out_dir / "holdout_mtm_daily.csv", index=False)
    pd.DataFrame(qtr_all).to_csv(out_dir / "holdout_quarterly.csv", index=False)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="NSE cash-equity order-block ablation experiment")
    ap.add_argument("--stage", choices=("select", "holdout"), required=True)
    ap.add_argument("--top", type=int, default=2, help="Max shortlisted configs per trading mode")
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--out", type=str, default="indian_ob_ablation_out")
    ap.add_argument("--data-dir", type=str, default="indian_data/hourly_1h")
    ap.add_argument("--base-bps", type=float, default=5.0)
    ap.add_argument("--stress-bps", type=float, default=10.0)
    ap.add_argument("--min-prior-days", type=int, default=150)
    ap.add_argument("--min-turnover", type=float, default=50_000_000.0)
    ap.add_argument("--max-universe", type=int, default=200)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == "select":
        run_select(args)
    else:
        run_holdout(args)


if __name__ == "__main__":
    main()

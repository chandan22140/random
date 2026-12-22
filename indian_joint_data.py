from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from backtester import calculate_atr
from indian_ob_ablation import (
    aggregate_bars,
    list_price_csvs,
    load_benchmark_daily,
    load_hourly_csv,
    load_manifest_eligibility,
    rank_universes,
)

SWINGS: tuple[int, ...] = (2, 3, 5, 8, 12)
ATR_PERIODS: tuple[int, ...] = (7, 14, 21, 28)
TIMEFRAMES: tuple[str, ...] = ("1h", "2h", "3h", "1d")
FEATURE_FIELDS: tuple[str, ...] = (
    "o",
    "h",
    "l",
    "c",
    "v",
    "vavg",
    "atr",
    "trend",
    "ob",
    "ob_high",
    "ob_low",
    "polarity",
    "sma",
    "room_long",
    "room_short",
    "market",
    "dates",
    "minutes",
)

MIN_PRIOR_DAYS: int = 150
MIN_MEDIAN_TURNOVER: float = 50e6
MIN_TRADE_BARS: int = 20
VAVG_WINDOW: int = 20
SMA_FAST: int = 50
SMA_SLOW: int = 200
BENCH_DD_WINDOW: int = 20
SCHEMA_VERSION: int = 1
MINUTES_PER_DAY: int = 1440
EXCHANGE_TZ: str = "Asia/Kolkata"
RANKING_FILENAMES: tuple[str, ...] = (
    "rank_2023_seed.csv",
    "universe_ranking.csv",
    "holdout_universe_ranking.csv",
)
MANIFEST_FILENAME: str = "manifest.json"
BENCHMARK_FILENAME: str = "benchmark.json"


def _atomic_write_bytes(target: Path, writer: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent,
        prefix=f".{target.stem}.",
        suffix=f".tmp{target.suffix}",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(target: Path, payload: dict[str, Any]) -> None:
    data = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
    _atomic_write_bytes(target, lambda handle: handle.write(data))


def _atomic_write_npz(target: Path, arrays: dict[str, Any]) -> None:
    _atomic_write_bytes(target, lambda handle: np.savez(handle, **arrays))


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value) != 0
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "t", "yes", "y"}


def _parse_float(value: Any, default: float = math.nan) -> float:
    if value is None or value == "":
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _parse_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _row_get(row: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in row:
            return row[key]
    lower_map = {str(k).strip().lower(): v for k, v in row.items()}
    for key in keys:
        lk = key.lower()
        if lk in lower_map:
            return lower_map[lk]
    return None


def _extract_timestamps(obj: pd.DataFrame | pd.Series) -> pd.DatetimeIndex:
    if isinstance(obj.index, pd.DatetimeIndex):
        idx = obj.index
    elif isinstance(obj, pd.DataFrame):
        found: pd.DatetimeIndex | None = None
        for col in ("timestamp", "datetime", "date", "time", "Timestamp", "Datetime", "Date"):
            if col in obj.columns:
                found = pd.DatetimeIndex(pd.to_datetime(obj[col]))
                break
        idx = found if found is not None else pd.DatetimeIndex(pd.to_datetime(obj.index))
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(obj.index))
    if idx.tz is not None:
        idx = idx.tz_convert(EXCHANGE_TZ)
    return idx


def _get_series(df: pd.DataFrame, *candidates: str) -> np.ndarray:
    for col in candidates:
        if col in df.columns:
            return df[col].to_numpy(dtype=np.float64, copy=False)
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for col in candidates:
        actual = lower_map.get(col.lower())
        if actual is not None:
            return df[actual].to_numpy(dtype=np.float64, copy=False)
    raise KeyError(f"Missing required column among {candidates}; got {list(df.columns)}")


def _dates_from_index(idx: pd.DatetimeIndex) -> np.ndarray:
    return (
        idx.year.to_numpy(dtype=np.int32) * 10000
        + idx.month.to_numpy(dtype=np.int32) * 100
        + idx.day.to_numpy(dtype=np.int32)
    )


def _normalize_bars(
    df: pd.DataFrame | None,
    tf: str,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    empty_f = np.empty(0, dtype=np.float64)
    empty_i32 = np.empty(0, dtype=np.int32)
    empty_i64 = np.empty(0, dtype=np.int64)
    if df is None or len(df) == 0:
        return pd.DataFrame(), empty_i32, empty_i32, empty_i64, empty_f, empty_f, empty_f, empty_f, empty_f

    ts = _extract_timestamps(df)
    dates = _dates_from_index(ts)
    if tf == "1d":
        minutes = np.zeros(len(ts), dtype=np.int32)
    else:
        minutes = (
            ts.hour.to_numpy(dtype=np.int32) * 60 + ts.minute.to_numpy(dtype=np.int32)
        )
    keys = dates.astype(np.int64) * MINUTES_PER_DAY + minutes.astype(np.int64)

    need_clean = len(keys) > 1 and not bool(np.all(keys[:-1] < keys[1:]))
    if need_clean:
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        keep = np.empty(len(sorted_keys), dtype=bool)
        keep[:-1] = sorted_keys[:-1] != sorted_keys[1:]
        keep[-1] = True
        sel = order[keep]
        clean_df = df.iloc[sel].copy()
        dates = dates[sel]
        minutes = minutes[sel]
        keys = keys[sel]
    else:
        clean_df = df.copy()

    o = _get_series(clean_df, "open", "Open")
    h = _get_series(clean_df, "high", "High")
    l = _get_series(clean_df, "low", "Low")
    c = _get_series(clean_df, "close", "Close")
    v = _get_series(clean_df, "volume", "Volume")
    return clean_df, dates, minutes, keys, o, h, l, c, v


def _load_benchmark_series(
    csv_map: dict[str, Path],
    max_year: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw = load_benchmark_daily(csv_map, max_year)
    if raw is None or len(raw) == 0:
        raise ValueError(f"load_benchmark_daily returned no rows up to {max_year}")

    ts = _extract_timestamps(raw)
    dates = _dates_from_index(ts)
    if isinstance(raw, pd.Series):
        closes = raw.to_numpy(dtype=np.float64, copy=False)
    else:
        closes = _get_series(raw, "close", "Close", "adj_close", "Adj Close")

    valid = np.isfinite(closes) & (closes > 0.0)
    dates = dates[valid]
    closes = closes[valid]
    if len(dates) == 0:
        raise ValueError("Benchmark daily series has no valid positive closes")

    order = np.argsort(dates, kind="mergesort")
    dates = dates[order]
    closes = closes[order]
    keep = np.empty(len(dates), dtype=bool)
    keep[:-1] = dates[:-1] != dates[1:]
    keep[-1] = True
    dates = dates[keep]
    closes = closes[keep]

    s_close = pd.Series(closes)
    sma50 = s_close.rolling(SMA_FAST, min_periods=SMA_FAST).mean().to_numpy(dtype=np.float64)
    trend = np.zeros(len(closes), dtype=np.float64)
    valid_sma = np.isfinite(sma50)
    trend[valid_sma & (closes > sma50)] = 1.0
    trend[valid_sma & (closes < sma50)] = -1.0

    peak20 = s_close.rolling(BENCH_DD_WINDOW, min_periods=1).max().to_numpy(dtype=np.float64)
    dd20 = np.where(peak20 > 0.0, (closes / peak20) - 1.0, np.nan)
    dd20 = np.minimum(dd20, 0.0)
    return dates, closes, trend, dd20


def _compute_benchmark_returns(
    bench_dates: np.ndarray,
    bench_closes: np.ndarray,
    years: tuple[int, ...],
) -> dict[str, float]:
    bench_years = bench_dates // 10000
    out: dict[str, float] = {}
    for year in years:
        yr_mask = bench_years == year
        if not np.any(yr_mask):
            raise ValueError(f"No benchmark daily data available for year {year}")
        yr_closes = bench_closes[yr_mask]
        prev_mask = bench_years < year
        start_close = float(bench_closes[prev_mask][-1]) if np.any(prev_mask) else float(yr_closes[0])
        end_close = float(yr_closes[-1])
        if not (math.isfinite(start_close) and math.isfinite(end_close) and start_close > 0.0):
            raise ValueError(f"Invalid benchmark closes for year {year}: {start_close} -> {end_close}")
        out[str(year)] = float((end_close / start_close - 1.0) * 100.0)
    return out


def _symbols_from_rows(
    rows: list[dict[str, Any]],
    csv_map: dict[str, Path],
) -> dict[int, list[str]]:
    grouped: dict[int, list[tuple[float, float, str]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        year = _parse_int(_row_get(row, "trade_year", "year"))
        sym_raw = _row_get(row, "symbol", "ticker")
        if year is None or sym_raw is None:
            continue
        sym = str(sym_raw).strip()
        if not sym or sym not in csv_map:
            continue
        elig_raw = _row_get(row, "eligible", "is_eligible")
        rank_val = _parse_float(_row_get(row, "rank", "liquidity_rank"), math.inf)
        if elig_raw is None:
            if not math.isfinite(rank_val):
                continue
        elif not _parse_bool(elig_raw):
            continue
        turnover = _parse_float(
            _row_get(row, "median_turnover", "median_daily_turnover", "prior_median_turnover", "turnover", "rupee_turnover"),
            -math.inf,
        )
        grouped.setdefault(year, []).append((rank_val, -turnover, sym))

    ranked_by_year: dict[int, list[str]] = {}
    for year, entries in grouped.items():
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
        seen: set[str] = set()
        ordered: list[str] = []
        for _, _, sym in entries:
            if sym not in seen:
                seen.add(sym)
                ordered.append(sym)
        ranked_by_year[year] = ordered
    return ranked_by_year


def _symbols_from_ranked_map(
    ranked_obj: Any,
    csv_map: dict[str, Path],
) -> dict[int, list[str]]:
    out: dict[int, list[str]] = {}
    if not isinstance(ranked_obj, dict):
        return out
    for y_key, val in ranked_obj.items():
        year = _parse_int(y_key)
        if year is None:
            continue
        if isinstance(val, dict):
            if not val or not all(str(k).strip() in csv_map for k in val):
                continue
            items: list[tuple[float, str]] = []
            for sym_k, turn_v in val.items():
                sym = str(sym_k).strip()
                if sym in csv_map:
                    items.append((-_parse_float(turn_v, -math.inf), sym))
            items.sort(key=lambda item: (item[0], item[1]))
            out[year] = [sym for _, sym in items]
        elif isinstance(val, (list, tuple)) and val:
            first = val[0]
            if isinstance(first, (list, tuple)) and len(first) >= 2:
                pairs: list[tuple[float, str]] = []
                for entry in val:
                    sym = str(entry[0]).strip()
                    if sym in csv_map:
                        pairs.append((-_parse_float(entry[1], -math.inf), sym))
                pairs.sort(key=lambda item: (item[0], item[1]))
                out[year] = [sym for _, sym in pairs]
            elif isinstance(first, str):
                out[year] = [str(s).strip() for s in val if str(s).strip() in csv_map]
    return out


def _candidate_ranking_paths(data_dir: Path) -> list[Path]:
    root_dir = Path(__file__).resolve().parent
    if data_dir.resolve() != (root_dir / "indian_data" / "hourly_1h").resolve():
        return []
    roots = (
        root_dir / "output" / "indian_joint",
        root_dir / "output" / "indian_ob",
    )
    seen: set[Path] = set()
    paths: list[Path] = []
    for root in roots:
        for name in RANKING_FILENAMES:
            cand = root / name
            try:
                key = cand.resolve()
            except OSError:
                key = cand
            if key not in seen and cand.is_file():
                seen.add(key)
                paths.append(cand)
    return paths


def _resolve_universes(
    data_dir: Path,
    csv_map: dict[str, Path],
    years: list[int],
    universe_size: int,
) -> dict[int, list[str]]:
    universe_by_year: dict[int, list[str]] = {}
    ranking_paths = _candidate_ranking_paths(data_dir)
    for path in ranking_paths:
        if all(y in universe_by_year for y in years):
            break
        try:
            with path.open("r", encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
        except OSError:
            continue
        by_year = _symbols_from_rows(rows, csv_map)
        for year in years:
            if year in universe_by_year:
                continue
            eligible = by_year.get(year, [])
            if len(eligible) >= universe_size:
                universe_by_year[year] = eligible[:universe_size]

    missing_years = [y for y in years if y not in universe_by_year]
    if missing_years:
        _, manifest_map = load_manifest_eligibility(data_dir)
        ranked, rows, _ = rank_universes(
            csv_map,
            manifest_map,
            missing_years,
            max(missing_years) - 1,
            MIN_PRIOR_DAYS,
            MIN_MEDIAN_TURNOVER,
            universe_size,
        )
        from_rows = _symbols_from_rows(rows, csv_map)
        from_map = _symbols_from_ranked_map(ranked, csv_map)
        for year in missing_years:
            selected = from_rows.get(year) or from_map.get(year) or []
            if not selected:
                raise ValueError(f"No eligible symbols ranked for year {year}")
            universe_by_year[year] = selected[:universe_size]

    return universe_by_year


def _aggregate_for_search(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf != "3h":
        return aggregate_bars(df, tf)
    dates = df["Date"].dt.normalize()
    minute = df["Date"].dt.hour * 60 + df["Date"].dt.minute
    group = (minute - (9 * 60 + 15)) // 180
    return df.groupby([dates, group], sort=True).agg(
        Date=("Date", "first"), Open=("Open", "first"), High=("High", "max"),
        Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum"),
    ).reset_index(drop=True)


def _compute_swings_trend(
    h: np.ndarray,
    l: np.ndarray,
    lookbacks: tuple[int, ...],
) -> np.ndarray:
    m = len(h)
    trend = np.zeros((len(lookbacks), m), dtype=np.int8)
    for s_idx, lb in enumerate(lookbacks):
        win = 2 * lb + 1
        if m < win:
            continue
        win_h = sliding_window_view(h, win)
        win_l = sliding_window_view(l, win)
        ch = win_h[:, lb]
        cl = win_l[:, lb]
        finite_h = np.all(np.isfinite(win_h), axis=1)
        finite_l = np.all(np.isfinite(win_l), axis=1)

        is_sh = (
            finite_h
            & (ch > np.max(win_h[:, :lb], axis=1))
            & (ch > np.max(win_h[:, lb + 1 :], axis=1))
        )
        is_sl = (
            finite_l
            & (cl < np.min(win_l[:, :lb], axis=1))
            & (cl < np.min(win_l[:, lb + 1 :], axis=1))
        )

        events = np.flatnonzero(is_sh | is_sl)
        if len(events) == 0:
            continue

        row = trend[s_idx]
        last_sh = math.nan
        last_sl = math.nan
        cur = 0
        prev_i = 0
        shift = 2 * lb
        for r_np in events:
            r = int(r_np)
            i = r + shift
            if cur != 0 and i > prev_i:
                row[prev_i:i] = cur
            if is_sh[r]:
                hv = float(ch[r])
                if not math.isnan(last_sh) and hv > last_sh:
                    cur = 1
                last_sh = hv
            if is_sl[r]:
                lv = float(cl[r])
                if not math.isnan(last_sl) and lv < last_sl:
                    cur = -1
                last_sl = lv
            prev_i = i
        if cur != 0 and prev_i < m:
            row[prev_i:] = cur
    return trend


def _compute_ob_and_clearance(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(c)
    ob = np.zeros(n, dtype=np.int8)
    ob_high = np.full(n, np.nan, dtype=np.float64)
    ob_low = np.full(n, np.nan, dtype=np.float64)
    polarity = np.zeros(n, dtype=np.int8)
    room_long = np.full(n, np.nan, dtype=np.float64)
    room_short = np.full(n, np.nan, dtype=np.float64)
    bulls: list[tuple[float, float]] = []
    bears: list[tuple[float, float]] = []

    for i in range(2, n):
        bulls = [(bottom, top) for bottom, top in bulls if l[i] > bottom]
        bears = [(bottom, top) for bottom, top in bears if h[i] < top]
        j = i - 1
        ob_high[i], ob_low[i] = h[j], l[j]
        polarity[i] = -1 if c[j] < o[j] else 1

        flags = 0
        if l[j] < l[i - 2] and c[i] > h[j] and c[i] > o[i]:
            flags |= 1
            bulls.append((h[j], h[j]))
        if h[j] > h[i - 2] and c[i] < l[j] and c[i] < o[i]:
            flags |= 2
            bears.append((l[j], l[j]))
        if i >= 3:
            if h[i - 3] < l[j]:
                bulls.append((h[i - 3], l[j]))
            if l[i - 3] > h[j]:
                bears.append((h[j], l[i - 3]))

        if i >= MIN_TRADE_BARS:
            ob[i] = flags
            if flags & 1:
                room_long[i] = min((bottom for bottom, _ in bears if bottom > c[i]), default=np.nan)
            if flags & 2:
                room_short[i] = max((top for _, top in bulls if top < c[i]), default=np.nan)
    return ob, ob_high, ob_low, polarity, room_long, room_short


def _compute_symbol_features(
    clean_df: pd.DataFrame,
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    v: np.ndarray,
) -> dict[str, np.ndarray]:
    m = len(c)
    vavg = (
        pd.Series(v)
        .shift(1)
        .rolling(VAVG_WINDOW, min_periods=VAVG_WINDOW)
        .mean()
        .to_numpy(dtype=np.float64)
    )

    atr = np.full((len(ATR_PERIODS), m), np.nan, dtype=np.float64)
    for a_idx, period in enumerate(ATR_PERIODS):
        res = np.asarray(calculate_atr(clean_df, period), dtype=np.float64)
        if res.shape != (m,):
            raise ValueError(f"calculate_atr(period={period}) returned shape {res.shape}, expected ({m},)")
        atr[a_idx] = res

    trend = _compute_swings_trend(h, l, SWINGS)
    ob, ob_high, ob_low, polarity, room_long, room_short = _compute_ob_and_clearance(o, h, l, c)

    s_close = pd.Series(c)
    sma50 = s_close.rolling(SMA_FAST, min_periods=SMA_FAST).mean().to_numpy(dtype=np.float64)
    sma200 = s_close.rolling(SMA_SLOW, min_periods=SMA_SLOW).mean().to_numpy(dtype=np.float64)
    sma = np.zeros(m, dtype=np.int8)
    valid_sma = np.isfinite(c) & np.isfinite(sma50) & np.isfinite(sma200)
    sma[valid_sma & (c > sma50) & (sma50 > sma200)] = 1
    sma[valid_sma & (c < sma50) & (sma50 < sma200)] = -1

    return {
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "vavg": vavg,
        "atr": atr,
        "trend": trend,
        "ob": ob,
        "ob_high": ob_high,
        "ob_low": ob_low,
        "polarity": polarity,
        "sma": sma,
        "room_long": room_long,
        "room_short": room_short,
    }


def _slice_symbol_features(
    keys: np.ndarray,
    feats: dict[str, np.ndarray],
    mask: np.ndarray,
) -> dict[str, np.ndarray]:
    sliced: dict[str, np.ndarray] = {"keys": keys[mask]}
    for name, arr in feats.items():
        if arr.ndim == 2:
            sliced[name] = arr[:, mask].copy()
        else:
            sliced[name] = arr[mask].copy()
    return sliced


def _is_cache_valid(
    cache_dir: Path,
    manifest: dict[str, Any],
    year: int,
    tf: str,
    universe_size: int,
) -> bool:
    cache_key = f"{year}_{tf}"
    npz_path = cache_dir / f"{cache_key}.npz"
    if not npz_path.is_file():
        return False
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            files = set(data.files)
            if not set(FEATURE_FIELDS).issubset(files) or "symbols" not in files:
                return False
            o = data["o"]
            if o.ndim != 2:
                return False
            t_len, n_sym = o.shape
            if (
                data["atr"].shape != (len(ATR_PERIODS), t_len, n_sym)
                or data["trend"].shape != (len(SWINGS), t_len, n_sym)
                or data["market"].shape != (t_len, 3)
                or data["dates"].shape != (t_len,)
                or data["minutes"].shape != (t_len,)
                or data["symbols"].shape != (n_sym,)
            ):
                return False

            meta = manifest.get(cache_key)
            if isinstance(meta, dict):
                if meta.get("schema_version") not in (None, SCHEMA_VERSION):
                    return False
                if meta.get("feature_fields") not in (None, list(FEATURE_FIELDS)):
                    return False
                if meta.get("swings") not in (None, list(SWINGS)):
                    return False
                if meta.get("atr_periods") not in (None, list(ATR_PERIODS)):
                    return False
                req_size = _parse_int(meta.get("requested_universe_size"))
                act_size = _parse_int(meta.get("actual_universe_size"))
                if act_size is not None and act_size != n_sym:
                    return False
                if req_size == universe_size:
                    return True
                if act_size is not None and act_size >= universe_size:
                    return True

            if "swings" in files and data["swings"].tolist() != list(SWINGS):
                return False
            if "atr_periods" in files and data["atr_periods"].tolist() != list(ATR_PERIODS):
                return False

            npz_req = _parse_int(data["requested_universe_size"].item()) if "requested_universe_size" in files else None
            npz_act = (
                _parse_int(data["actual_universe_size"].item())
                if "actual_universe_size" in files
                else (_parse_int(data["universe_size"].item()) if "universe_size" in files else None)
            )
            if npz_act is not None and npz_act != n_sym:
                return False
            if npz_req == universe_size:
                return True
            if npz_act is not None and npz_act >= universe_size:
                return True
    except Exception:
        return False
    return False


def _build_market_array(
    timeline_dates: np.ndarray,
    bench_dates: np.ndarray,
    bench_trend: np.ndarray,
    bench_dd: np.ndarray,
    bench_breadth: np.ndarray,
) -> np.ndarray:
    t_len = len(timeline_dates)
    market = np.full((t_len, 3), np.nan, dtype=np.float64)
    if t_len == 0 or len(bench_dates) == 0:
        return market
    prev_idx = np.searchsorted(bench_dates, timeline_dates, side="left") - 1
    valid = prev_idx >= 0
    if np.any(valid):
        idx = prev_idx[valid]
        market[valid, 0] = bench_trend[idx]
        market[valid, 1] = bench_dd[idx]
        market[valid, 2] = bench_breadth[idx]
    return market


def _assemble_and_write_cache(
    cache_dir: Path,
    manifest_path: Path,
    manifest: dict[str, Any],
    year: int,
    tf: str,
    symbols: list[str],
    universe_size: int,
    sym_slices: dict[str, dict[str, np.ndarray]],
    bench_yr_dates: np.ndarray,
    bench_dates: np.ndarray,
    bench_trend: np.ndarray,
    bench_dd: np.ndarray,
    bench_breadth: np.ndarray,
) -> None:
    key_chunks: list[np.ndarray] = []
    if tf == "1d" and len(bench_yr_dates) > 0:
        key_chunks.append(bench_yr_dates.astype(np.int64) * MINUTES_PER_DAY)
    for sym in symbols:
        data = sym_slices.get(sym)
        if data is not None and len(data["keys"]) > 0:
            key_chunks.append(data["keys"])

    if key_chunks:
        timeline_keys = np.unique(np.concatenate(key_chunks))
    else:
        timeline_keys = np.empty(0, dtype=np.int64)

    t_len = len(timeline_keys)
    n_sym = len(symbols)
    dates = (timeline_keys // MINUTES_PER_DAY).astype(np.int32)
    minutes = (timeline_keys % MINUTES_PER_DAY).astype(np.int32)

    o = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    h = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    l = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    c = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    v = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    vavg = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    atr = np.full((len(ATR_PERIODS), t_len, n_sym), np.nan, dtype=np.float64)
    trend = np.zeros((len(SWINGS), t_len, n_sym), dtype=np.int8)
    ob = np.zeros((t_len, n_sym), dtype=np.int8)
    ob_high = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    ob_low = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    polarity = np.zeros((t_len, n_sym), dtype=np.int8)
    sma = np.zeros((t_len, n_sym), dtype=np.int8)
    room_long = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    room_short = np.full((t_len, n_sym), np.nan, dtype=np.float64)

    if t_len > 0:
        for s_idx, sym in enumerate(symbols):
            data = sym_slices.get(sym)
            if data is None or len(data["keys"]) == 0:
                continue
            pos = np.searchsorted(timeline_keys, data["keys"])
            o[pos, s_idx] = data["o"]
            h[pos, s_idx] = data["h"]
            l[pos, s_idx] = data["l"]
            c[pos, s_idx] = data["c"]
            v[pos, s_idx] = data["v"]
            vavg[pos, s_idx] = data["vavg"]
            atr[:, pos, s_idx] = data["atr"]
            trend[:, pos, s_idx] = data["trend"]
            ob[pos, s_idx] = data["ob"]
            ob_high[pos, s_idx] = data["ob_high"]
            ob_low[pos, s_idx] = data["ob_low"]
            polarity[pos, s_idx] = data["polarity"]
            sma[pos, s_idx] = data["sma"]
            room_long[pos, s_idx] = data["room_long"]
            room_short[pos, s_idx] = data["room_short"]

    market = _build_market_array(dates, bench_dates, bench_trend, bench_dd, bench_breadth)
    sym_arr = np.asarray(symbols, dtype=str) if symbols else np.empty(0, dtype="U1")

    payload: dict[str, Any] = {
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "vavg": vavg,
        "atr": atr,
        "trend": trend,
        "ob": ob,
        "ob_high": ob_high,
        "ob_low": ob_low,
        "polarity": polarity,
        "sma": sma,
        "room_long": room_long,
        "room_short": room_short,
        "market": market,
        "dates": dates,
        "minutes": minutes,
        "symbols": sym_arr,
        "meta_year": np.int32(year),
        "meta_tf": np.asarray(tf, dtype=str),
        "universe_size": np.int32(n_sym),
        "requested_universe_size": np.int32(universe_size),
        "actual_universe_size": np.int32(n_sym),
        "swings": np.asarray(SWINGS, dtype=np.int32),
        "atr_periods": np.asarray(ATR_PERIODS, dtype=np.int32),
    }

    cache_key = f"{year}_{tf}"
    _atomic_write_npz(cache_dir / f"{cache_key}.npz", payload)

    manifest[cache_key] = {
        "schema_version": SCHEMA_VERSION,
        "year": int(year),
        "tf": tf,
        "requested_universe_size": int(universe_size),
        "actual_universe_size": int(n_sym),
        "shape_t": int(t_len),
        "feature_fields": list(FEATURE_FIELDS),
        "swings": list(SWINGS),
        "atr_periods": list(ATR_PERIODS),
        "min_prior_days": int(MIN_PRIOR_DAYS),
        "min_median_turnover": float(MIN_MEDIAN_TURNOVER),
    }
    _atomic_write_json(manifest_path, manifest)


def prepare(
    data_dir: Path,
    cache_dir: Path,
    years: tuple[int, ...],
    universe_size: int,
) -> None:
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    years_norm = tuple(sorted({int(y) for y in years}))
    if not years_norm:
        raise ValueError("years must be non-empty")
    if universe_size <= 0:
        raise ValueError("universe_size must be positive")

    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = cache_dir / MANIFEST_FILENAME
    benchmark_path = cache_dir / BENCHMARK_FILENAME
    manifest = _load_json_dict(manifest_path)
    benchmark = _load_json_dict(benchmark_path)

    needed_tfs_by_year: dict[int, list[str]] = {}
    for year in years_norm:
        missing_tfs = [
            tf for tf in TIMEFRAMES if not _is_cache_valid(cache_dir, manifest, year, tf, universe_size)
        ]
        if missing_tfs:
            needed_tfs_by_year[year] = missing_tfs

    missing_bench_years = tuple(
        y
        for y in years_norm
        if str(y) not in benchmark or not math.isfinite(_parse_float(benchmark.get(str(y))))
    )

    if not needed_tfs_by_year and not missing_bench_years:
        return

    max_year = max(years_norm)
    csv_map = list_price_csvs(data_dir)
    bench_dates, bench_closes, bench_trend, bench_dd = _load_benchmark_series(csv_map, max_year)

    if missing_bench_years:
        new_bench = _compute_benchmark_returns(bench_dates, bench_closes, missing_bench_years)
        benchmark.update(new_bench)
        _atomic_write_json(benchmark_path, benchmark)

    if not needed_tfs_by_year:
        return

    needed_years = sorted(needed_tfs_by_year)
    universe_by_year = _resolve_universes(data_dir, csv_map, needed_years, universe_size)

    needed_tfs_by_symbol: dict[str, set[str]] = {}
    needed_years_by_symbol: dict[str, dict[str, list[int]]] = {}
    for year in needed_years:
        for sym in universe_by_year[year]:
            sym_tfs = needed_tfs_by_symbol.setdefault(sym, set())
            sym_years = needed_years_by_symbol.setdefault(sym, {})
            for tf in needed_tfs_by_year[year]:
                sym_tfs.add(tf)
                sym_years.setdefault(tf, []).append(year)

    slices_store: dict[tuple[int, str], dict[str, dict[str, np.ndarray]]] = {
        (year, tf): {} for year in needed_years for tf in needed_tfs_by_year[year]
    }
    n_bench = len(bench_dates)
    avail_counts: dict[int, np.ndarray] = {y: np.zeros(n_bench, dtype=np.int32) for y in needed_years}
    above_counts: dict[int, np.ndarray] = {y: np.zeros(n_bench, dtype=np.int32) for y in needed_years}
    sym_sets_by_year: dict[int, set[str]] = {y: set(universe_by_year[y]) for y in needed_years}

    for sym, sym_tfs in needed_tfs_by_symbol.items():
        raw_df = load_hourly_csv(csv_map[sym], max_year)
        if raw_df is None or len(raw_df) == 0:
            continue

        daily_df = aggregate_bars(raw_df, "1d")
        d_clean, d_dates, d_minutes, d_keys, d_o, d_h, d_l, d_c, d_v = _normalize_bars(daily_df, "1d")

        if len(d_c) > 0:
            d_sma50 = (
                pd.Series(d_c)
                .rolling(SMA_FAST, min_periods=SMA_FAST)
                .mean()
                .to_numpy(dtype=np.float64)
            )
            b_idx = np.searchsorted(bench_dates, d_dates)
            in_bounds = b_idx < n_bench
            safe_idx = np.where(in_bounds, b_idx, 0)
            matched = in_bounds & (bench_dates[safe_idx] == d_dates)
            avail = matched & np.isfinite(d_c) & np.isfinite(d_sma50)
            if np.any(avail):
                avail_idx = b_idx[avail]
                above_idx = b_idx[avail & (d_c > d_sma50)]
                for year in needed_years:
                    if sym in sym_sets_by_year[year]:
                        avail_counts[year][avail_idx] += 1
                        if len(above_idx) > 0:
                            above_counts[year][above_idx] += 1

        if "1d" in sym_tfs and len(d_c) > 0:
            d_feats = _compute_symbol_features(d_clean, d_o, d_h, d_l, d_c, d_v)
            d_years = d_dates // 10000
            for year in needed_years_by_symbol[sym].get("1d", ()):
                yr_mask = d_years == year
                if np.any(yr_mask):
                    slices_store[(year, "1d")][sym] = _slice_symbol_features(d_keys, d_feats, yr_mask)

        for tf in sorted(sym_tfs):
            if tf == "1d":
                continue
            tf_df = _aggregate_for_search(raw_df, tf)
            t_clean, t_dates, _, t_keys, t_o, t_h, t_l, t_c, t_v = _normalize_bars(tf_df, tf)
            if len(t_c) == 0:
                continue
            t_feats = _compute_symbol_features(t_clean, t_o, t_h, t_l, t_c, t_v)
            t_years = t_dates // 10000
            for year in needed_years_by_symbol[sym].get(tf, ()):
                yr_mask = t_years == year
                if np.any(yr_mask):
                    slices_store[(year, tf)][sym] = _slice_symbol_features(t_keys, t_feats, yr_mask)

    bench_years = bench_dates // 10000
    for year in needed_years:
        breadth = np.full(n_bench, np.nan, dtype=np.float64)
        denom = avail_counts[year]
        np.divide(above_counts[year], denom, out=breadth, where=denom > 0)
        bench_yr_dates = bench_dates[bench_years == year]
        symbols = universe_by_year[year]
        for tf in needed_tfs_by_year[year]:
            sym_slices = slices_store.pop((year, tf))
            _assemble_and_write_cache(
                cache_dir=cache_dir,
                manifest_path=manifest_path,
                manifest=manifest,
                year=year,
                tf=tf,
                symbols=symbols,
                universe_size=universe_size,
                sym_slices=sym_slices,
                bench_yr_dates=bench_yr_dates,
                bench_dates=bench_dates,
                bench_trend=bench_trend,
                bench_dd=bench_dd,
                bench_breadth=breadth,
            )


def load_market(cache_dir: Path, year: int, tf: str) -> tuple[np.ndarray, ...]:
    path = Path(cache_dir) / f"{int(year)}_{tf}.npz"
    with np.load(path, allow_pickle=False) as data:
        return tuple(data[field] for field in FEATURE_FIELDS)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Prepare cached NSE OHLCV and signal arrays.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--universe-size", type=int, default=80)
    args = parser.parse_args()
    prepare(args.data_dir, args.cache_dir, tuple(args.years), args.universe_size)


if __name__ == "__main__":
    _cli()

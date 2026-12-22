"""Compact real FX quote pilot for simplified ICT kill-zone sweep/reclaim rules.

HistData Generic ASCII ticks (YYYYMMDD HHMMSSNNN, fixed UTC-5 no DST) are
converted to America/New_York DST. Only one month and a simplified FX adaptation
(not canonical full CISD, not ES/NQ, not DOM). No annualization is reported.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

PIP = 0.0001
SLIPPAGE_PIPS = 0.2
SLIPPAGE_PX = SLIPPAGE_PIPS * PIP
NY_TZ = "America/New_York"
DEFAULT_INPUT = Path("output/indian_ict_overnight/external_data/provider_samples/histdata_eurusd_202406.zip")
WINDOWS = {"asian": (20, 22), "london": (2, 5), "ny": (7, 9)}  # NY local [start, end)
RULES = (("london_sweeps_asian", "asian", "london", -1), ("ny_sweeps_london", "london", "ny", 0))
DISCLAIMER = (
    "Single-month EUR/USD HistData quote feed; simplified 5m midpoint sweep/reclaim "
    "adaptation (not canonical full CISD, not ES/NQ, not DOM); no annualization."
)


def load_ticks(zip_path: Path) -> tuple[pd.DataFrame, dict]:
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as fh:
            df = pd.read_csv(fh, header=None, names=["ts", "bid", "ask", "vol"],
                             dtype={"ts": str, "bid": float, "ask": float})
    raw_rows = len(df)
    naive = pd.to_datetime(df["ts"], format="%Y%m%d %H%M%S%f", errors="coerce")
    valid = naive.notna() & np.isfinite(df["bid"]) & np.isfinite(df["ask"]) & (df["bid"] > 0) & (df["ask"] >= df["bid"])
    df = df.loc[valid, ["bid", "ask"]].copy()
    utc = (naive.loc[valid] + pd.Timedelta(hours=5)).dt.tz_localize("UTC")
    ny = utc.dt.tz_convert(NY_TZ)
    df["ts_ns"] = utc.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    df["ny_day"] = (ny.dt.year * 10000 + ny.dt.month * 100 + ny.dt.day).to_numpy()
    df["ny_min"] = (ny.dt.hour * 60 + ny.dt.minute).to_numpy()
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["spread_pips"] = (df["ask"] - df["bid"]) / PIP
    df = df.sort_values("ts_ns", kind="mergesort").reset_index(drop=True)
    span_s = float((df["ts_ns"].iloc[-1] - df["ts_ns"].iloc[0]) / 1e9) if len(df) > 1 else 0.0
    meta = {
        "input": str(zip_path), "csv_member": csv_name,
        "raw_rows": int(raw_rows), "clean_rows": int(len(df)),
        "span_seconds": round(span_s, 3),
        "start_ny": str(pd.Timestamp(int(df["ts_ns"].iloc[0]), tz="UTC").tz_convert(NY_TZ)) if len(df) else None,
        "end_ny": str(pd.Timestamp(int(df["ts_ns"].iloc[-1]), tz="UTC").tz_convert(NY_TZ)) if len(df) else None,
        "mean_spread_pips": round(float(df["spread_pips"].mean()), 4),
        "median_spread_pips": round(float(df["spread_pips"].median()), 4),
    }
    return df, meta


def sample_one_per_minute(df: pd.DataFrame) -> pd.DataFrame:
    """First observed quote per UTC minute; preserves actual tick time (no peeking)."""
    if df.empty:
        return df.copy()
    minute_id = df["ts_ns"].to_numpy() // 60_000_000_000
    keep = np.empty(len(minute_id), dtype=bool)
    keep[0] = True
    keep[1:] = minute_id[1:] != minute_id[:-1]
    return df.iloc[keep].reset_index(drop=True)


def shift_day_key(day_key: int, delta_days: int) -> int:
    ts = pd.Timestamp(year=day_key // 10000, month=(day_key // 100) % 100, day=day_key % 100) + pd.Timedelta(days=delta_days)
    return ts.year * 10000 + ts.month * 100 + ts.day


def window_bounds_ns(day_key: int, start_h: int, end_h: int) -> tuple[int, int]:
    d = f"{day_key // 10000:04d}-{(day_key // 100) % 100:02d}-{day_key % 100:02d}"
    s = pd.Timestamp(f"{d} {start_h:02d}:00:00", tz=NY_TZ).tz_convert("UTC")
    e = pd.Timestamp(f"{d} {end_h:02d}:00:00", tz=NY_TZ).tz_convert("UTC")
    return int(s.value), int(e.value)


def detect_first_signal(
    ts_ns: np.ndarray, mid: np.ndarray, win_start_ns: int, win_end_ns: int, ref_high: float, ref_low: float
) -> tuple[dict | None, int]:
    """First completed 5m midpoint bar sweep-and-reclaim; reject simultaneous two-sided."""
    i0 = int(np.searchsorted(ts_ns, win_start_ns, side="left"))
    i1 = int(np.searchsorted(ts_ns, win_end_ns, side="left"))
    if i1 <= i0 or ref_high <= ref_low:
        return None, 0
    bar_ns = 300_000_000_000
    buckets = (ts_ns[i0:i1] - win_start_ns) // bar_ns
    mids = mid[i0:i1]
    two_sided_rejected = 0
    pos = 0
    n = len(buckets)
    while pos < n:
        b = int(buckets[pos])
        end = pos + 1
        while end < n and buckets[end] == b:
            end += 1
        bar_end_ns = win_start_ns + (b + 1) * bar_ns
        if bar_end_ns <= win_end_ns:
            b_high = float(mids[pos:end].max())
            b_low = float(mids[pos:end].min())
            b_close = float(mids[end - 1])
            swept_h = b_high > ref_high
            swept_l = b_low < ref_low
            if swept_h and swept_l:
                two_sided_rejected += 1
            elif swept_h and b_close < ref_high:
                return {"side": -1, "stop": b_high, "tp": ref_low, "signal_ts_ns": bar_end_ns}, two_sided_rejected
            elif swept_l and b_close > ref_low:
                return {"side": 1, "stop": b_low, "tp": ref_high, "signal_ts_ns": bar_end_ns}, two_sided_rejected
        pos = end
    return None, two_sided_rejected


def execute_signal(
    ts_ns: np.ndarray, bid: np.ndarray, ask: np.ndarray, sig: dict, win_end_ns: int
) -> dict:
    """Causal bid/ask execution with adverse 0.2 pip/side slippage and gap handling."""
    side, stop, tp, sig_ns = sig["side"], sig["stop"], sig["tp"], sig["signal_ts_ns"]
    entry_i = int(np.searchsorted(ts_ns, sig_ns, side="left"))
    end_i = int(np.searchsorted(ts_ns, win_end_ns, side="left"))
    if entry_i >= end_i:
        return {"status": "rejected_no_quote"}
    entry_raw = float(ask[entry_i] if side == 1 else bid[entry_i])
    entry_px = entry_raw + side * SLIPPAGE_PX
    if (side == 1 and not (stop < entry_px < tp)) or (side == -1 and not (tp < entry_px < stop)):
        return {"status": "rejected_invalid_geometry", "entry_raw": entry_raw, "entry_px": entry_px}
    exit_i, exit_reason = end_i, "time_exit"
    for j in range(entry_i, end_i):
        px = bid[j] if side == 1 else ask[j]
        if (side == 1 and px <= stop) or (side == -1 and px >= stop):
            exit_i, exit_reason = j, "stop"
            break
        if (side == 1 and px >= tp) or (side == -1 and px <= tp):
            exit_i, exit_reason = j, "tp"
            break
    if exit_i >= len(ts_ns) or (
        exit_reason == "time_exit" and ts_ns[exit_i] - win_end_ns > 300_000_000_000
    ):
        return {"status": "unobserved_time_exit", "entry_raw": entry_raw, "entry_px": entry_px}
    exit_raw = float(bid[exit_i] if side == 1 else ask[exit_i])
    exit_px = exit_raw - side * SLIPPAGE_PX
    gross_pips = side * (exit_raw - entry_raw) / PIP
    net_pips = side * (exit_px - entry_px) / PIP
    return {
        "status": "filled", "exit_reason": exit_reason,
        "entry_ts": str(pd.Timestamp(int(ts_ns[entry_i]), tz="UTC").tz_convert(NY_TZ)),
        "exit_ts": str(pd.Timestamp(int(ts_ns[exit_i]), tz="UTC").tz_convert(NY_TZ)),
        "hold_seconds": round(float((ts_ns[exit_i] - ts_ns[entry_i]) / 1e9), 3),
        "entry_raw": round(entry_raw, 6), "exit_raw": round(exit_raw, 6),
        "entry_px": round(entry_px, 6), "exit_px": round(exit_px, 6),
        "entry_spread_pips": round(float((ask[entry_i] - bid[entry_i]) / PIP), 4),
        "exit_spread_pips": round(float((ask[exit_i] - bid[exit_i]) / PIP), 4),
        "gross_pips": round(gross_pips, 4), "net_pips": round(net_pips, 4),
    }


def run_pilot(df_full: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    arms = {"full_quotes": df_full, "1m_sampled": sample_one_per_minute(df_full)}
    ts_f, mid_f = df_full["ts_ns"].to_numpy(), df_full["mid"].to_numpy()
    days = sorted(int(d) for d in df_full["ny_day"].unique())
    trade_rows, summary_rows = [], []
    for rule_name, ref_win, trade_win, ref_offset in RULES:
        rs, re = WINDOWS[ref_win]
        ws, we = WINDOWS[trade_win]
        sessions_checked, signals_found, two_sided_rej = 0, 0, 0
        arm_records = {arm: [] for arm in arms}
        for d in days:
            ref_s, ref_e = window_bounds_ns(shift_day_key(d, ref_offset), rs, re)
            ri0, ri1 = int(np.searchsorted(ts_f, ref_s, side="left")), int(np.searchsorted(ts_f, ref_e, side="left"))
            if ri1 <= ri0:
                continue
            ref_high, ref_low = float(mid_f[ri0:ri1].max()), float(mid_f[ri0:ri1].min())
            ws_ns, we_ns = window_bounds_ns(d, ws, we)
            if np.searchsorted(ts_f, we_ns, side="left") <= np.searchsorted(ts_f, ws_ns, side="left"):
                continue
            sessions_checked += 1
            sig, rej2 = detect_first_signal(ts_f, mid_f, ws_ns, we_ns, ref_high, ref_low)
            two_sided_rej += rej2
            if sig is None:
                continue
            signals_found += 1
            for arm_name, adf in arms.items():
                res = execute_signal(adf["ts_ns"].to_numpy(), adf["bid"].to_numpy(), adf["ask"].to_numpy(), sig, we_ns)
                row = {
                    "rule": rule_name, "arm": arm_name, "date": d,
                    "side": "long" if sig["side"] == 1 else "short",
                    "ref_high": round(ref_high, 6), "ref_low": round(ref_low, 6),
                    "signal_ts": str(pd.Timestamp(sig["signal_ts_ns"], tz="UTC").tz_convert(NY_TZ)),
                    "stop": round(sig["stop"], 6), "tp": round(sig["tp"], 6), **res,
                }
                trade_rows.append(row)
                arm_records[arm_name].append(row)
        for arm_name, recs in arm_records.items():
            filled = [r for r in recs if r["status"] == "filled"]
            nets = np.array([r["net_pips"] for r in filled], dtype=float)
            eq = np.cumsum(nets) if len(nets) else np.array([], dtype=float)
            dd = float(np.max(np.maximum.accumulate(np.insert(eq, 0, 0.0))[1:] - eq)) if len(eq) else 0.0
            summary_rows.append({
                "rule": rule_name, "arm": arm_name, "sessions_checked": sessions_checked,
                "signals": signals_found, "rejected_two_sided": two_sided_rej,
                "rejected_invalid_geometry": sum(r["status"] == "rejected_invalid_geometry" for r in recs),
                "rejected_no_quote": sum(r["status"] == "rejected_no_quote" for r in recs),
                "trades": len(filled), "wins": int((nets > 0).sum()) if len(nets) else 0,
                "total_net_pips": round(float(nets.sum()), 4) if len(nets) else 0.0,
                "mean_net_pips": round(float(nets.mean()), 4) if len(nets) else 0.0,
                "mean_entry_spread_pips": round(float(np.mean([r["entry_spread_pips"] for r in filled])), 4) if filled else 0.0,
                "mean_hold_seconds": round(float(np.mean([r["hold_seconds"] for r in filled])), 3) if filled else 0.0,
                "max_drawdown_pips": round(dd, 4),
            })
    return pd.DataFrame(trade_rows), pd.DataFrame(summary_rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Simplified ICT kill-zone FX quote pilot (EUR/USD).")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="HistData tick zip path.")
    p.add_argument("--out", type=Path, default=Path("external_data"), help="Output root directory.")
    args = p.parse_args()
    out_dir = args.out / "fx_session_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    df, meta = load_ticks(args.input)
    trades, summary = run_pilot(df)
    trades.to_csv(out_dir / "trades.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    report = {
        **meta, "slippage_pips_per_side": SLIPPAGE_PIPS, "windows_ny_local": WINDOWS,
        "disclaimer": DISCLAIMER, "summary": summary.to_dict(orient="records"),
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_dir}: {meta['clean_rows']} ticks, {meta['span_seconds']}s, mean spread {meta['mean_spread_pips']} pips")
    print(summary.to_string(index=False) if len(summary) else "No signals found.")


if __name__ == "__main__":
    main()

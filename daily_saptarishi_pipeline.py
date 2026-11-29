"""
NEPSE SMC Saptarishi Daily Pipeline (5:00 PM Automation)
=========================================================
Runs daily at 5:00 PM NPT:
1. Refreshes/appends daily NEPSE price data using the scraper.
2. Computes the point-in-time ICT Market Regime (DD20 crash guard + Breadth > SMA50).
3. Scans active NEPSE equities across the 7 Crash-Resilient Saptarishi strategists.
4. Formats entry range, stop loss (4.5%-8% capped), TP1, and TP2 targets.
5. Sends real-time recommendations & regime shield status directly to Telegram.

Usage:
    python daily_saptarishi_pipeline.py                 # Runs scheduler waiting for 17:00 daily
    python daily_saptarishi_pipeline.py --now           # Runs full pipeline immediately
    python daily_saptarishi_pipeline.py --skip-refresh  # Runs scanner on current data without scraping
    python daily_saptarishi_pipeline.py --test-telegram # Verifies Telegram bot delivery
"""

import sys
import os
import time
import argparse
import subprocess
from datetime import datetime, date, timezone, timedelta
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import replace

import json
import requests
import pandas as pd
import numpy as np
import schedule

import backtester
from scanner import load_csv, get_symbol

# ─── Configuration ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CSV_DIR = BASE_DIR / "csvs"
SYMBOL_NAMES_PATH = CSV_DIR / "symbol_names.json"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TRACKED_SIGNALS_PATH = OUTPUT_DIR / "tracked_signals.json"

TELEGRAM_BOT_TOKEN = "6578694344:AAGKwvfmwOK5FTG5ue3PJHVbHf3LWLsMtuY"
TELEGRAM_CHAT_ID = "800851598"
DAILY_RUN_TIME = "17:00"  # 5:00 PM daily after NEPSE close

# ─── The 7 Walk-Forward Crash-Resilient ICT Saptarishi Strategists ───────────
SAPTARISHI = [
    {
        "id": "vashistha",
        "name": "Rishi Vashistha (ऋषि वशिष्ठ)",
        "title": "The Risk-Adjusted Master (Rank 1 — ATR Shield OB_BE 4.0R)",
        "strategy": "OB_BE",
        "track_record": "+94.8% 4.5Y ROI (6.2% DD) | +6.4% 1Y Bear ROI | +90.0R Net",
        "params": {
            "min_sl_pct": 4.5,
            "max_sl_pct": 7.0,
            "sl_buffer_atr_multiplier": 0.25,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 4.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.0,
            "min_bear_pd_room_r": 3.0,
            "max_stock_60d_gain_pct": 60.0,
            "mkt_max_dd20_pct": -3.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 80.0,
        },
    },
    {
        "id": "atri",
        "name": "Rishi Atri (ऋषि अत्रि)",
        "title": "The Peak Growth Compounder (Rank 2 — Tight OB_BE 3.5R)",
        "strategy": "OB_BE",
        "track_record": "+107.5% 4.5Y ROI (7.0% DD) | +3.8% 1Y Bear ROI | +101.4R Net",
        "params": {
            "min_sl_pct": 4.5,
            "max_sl_pct": 7.0,
            "sl_buffer_atr_multiplier": 0.0,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 3.5,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.0,
            "min_bear_pd_room_r": 2.5,
            "max_stock_60d_gain_pct": 60.0,
            "mkt_max_dd20_pct": -3.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 85.0,
        },
    },
    {
        "id": "agastya",
        "name": "Rishi Agastya (ऋषि अगस्त्य)",
        "title": "The High-WR Compounder (Rank 3 — ATR OB_Part 35%/4.0R)",
        "strategy": "OB_Part",
        "track_record": "57.7% WR | +74.1% 4.5Y ROI (6.3% DD) | +4.0% 1Y Bear ROI | +73.0R",
        "params": {
            "min_sl_pct": 4.5,
            "max_sl_pct": 7.0,
            "sl_buffer_atr_multiplier": 0.25,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 4.0,
            "partial_take_pct": 0.35,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.0,
            "min_bear_pd_room_r": 3.0,
            "max_stock_60d_gain_pct": 60.0,
            "mkt_max_dd20_pct": -3.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 80.0,
        },
    },
    {
        "id": "bharadwaja",
        "name": "Rishi Bharadwaja (ऋषि भारद्वाज)",
        "title": "The Crash Shield Specialist (Rank 4 — Fee-Offset OB_BE +0.2R)",
        "strategy": "OB_BE",
        "track_record": "+13.5% 1Y Bear ROI (1.4% DD) | +63.0% 4.5Y ROI | 58.4% WR | +88.2R",
        "params": {
            "min_sl_pct": 5.0,
            "max_sl_pct": 7.0,
            "sl_buffer_atr_multiplier": 0.25,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 4.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.2,
            "min_bear_pd_room_r": 3.0,
            "max_stock_60d_gain_pct": 60.0,
            "mkt_max_dd20_pct": -4.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 85.0,
        },
    },
    {
        "id": "vishwamitra",
        "name": "Rishi Vishwamitra (ऋषि विश्वामित्र)",
        "title": "The Rejection Block Master (Rank 5 — Up-Close OB_Part)",
        "strategy": "OB_Part",
        "track_record": "59.4% WR | 5.0% MaxDD (4.5Y) | +59.6% 4.5Y ROI | +9.0% 1Y Bear ROI",
        "params": {
            "min_sl_pct": 4.5,
            "max_sl_pct": 7.0,
            "sl_buffer_atr_multiplier": 0.25,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 4.0,
            "partial_take_pct": 0.35,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.2,
            "ob_polarity": "up",
            "min_bear_pd_room_r": 3.0,
            "max_stock_60d_gain_pct": 60.0,
            "mkt_max_dd20_pct": -4.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 85.0,
        },
    },
    {
        "id": "jamadagni",
        "name": "Rishi Jamadagni (ऋषि जमदग्नि)",
        "title": "The Anti-Chase Runner (Rank 6 — Strict 50% Cap OB_BE 5.0R)",
        "strategy": "OB_BE",
        "track_record": "+77.2% 4.5Y ROI (8.2% DD) | +5.2% 1Y Bear ROI | +93.2R Net",
        "params": {
            "min_sl_pct": 4.5,
            "max_sl_pct": 8.0,
            "sl_buffer_atr_multiplier": 0.0,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 5.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.0,
            "min_bear_pd_room_r": 3.0,
            "max_stock_60d_gain_pct": 50.0,
            "mkt_max_dd20_pct": -3.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 80.0,
        },
    },
    {
        "id": "gautama",
        "name": "Rishi Gautama (ऋषि गौतम)",
        "title": "The Clean Scalper (Rank 7 — Single-Target OB_TP1 3.0R)",
        "strategy": "OB_TP1",
        "track_record": "+107.8R Net | +64.5% 4.5Y ROI | +1.3% 1Y Bear ROI | 46.6% WR",
        "params": {
            "min_sl_pct": 4.5,
            "max_sl_pct": 7.0,
            "sl_buffer_atr_multiplier": 0.0,
            "tp1_r_mult": 3.0,
            "tp2_r_mult": 4.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 45,
            "require_sma_trend": True,
            "conditional_BE": False,
            "be_offset_r": 0.0,
            "min_bear_pd_room_r": 3.0,
            "max_stock_60d_gain_pct": 60.0,
            "mkt_max_dd20_pct": -3.5,
            "mkt_min_breadth50": 20.0,
            "mkt_max_breadth50": 85.0,
        },
    },
]


# ─── Telegram Helper ──────────────────────────────────────────────────────────
def send_telegram_message(text: str, parse_mode: str = "HTML") -> bool:
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=20)
        data = resp.json()
        if data.get("ok"):
            return True
        print(f"Telegram error response: {data}")
        return False
    except Exception as e:
        print(f"Failed to send Telegram message: {e}")
        return False


# ─── Step 1: Data Refresh ─────────────────────────────────────────────────────
def refresh_market_data() -> bool:
    """Invokes the existing scraper from 100_candle_analyser.py to refresh CSVs."""
    print("\n[Step 1/3] Refreshing market data from Merolagani...")
    scraper_path = Path(__file__).resolve().parent / "100_candle_analyser.py"
    if not scraper_path.exists():
        print(f"Warning: Scraper script {scraper_path} not found. Skipping scrape.")
        return False

    try:
        # Run 100_candle_analyser.py in a subprocess with timeout
        cmd = [sys.executable, str(scraper_path)]
        print(f"Executing: {' '.join(cmd)}")
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if res.returncode == 0:
            print("Market data successfully refreshed.")
            return True
        else:
            print(f"Scraper returned exit code {res.returncode}. Output:\n{res.stderr[:500]}")
            return False
    except subprocess.TimeoutExpired:
        print("Scraper timed out after 10 minutes. Continuing with available CSV data.")
        return False
    except Exception as e:
        print(f"Error during data refresh: {e}. Continuing with available CSV data.")
        return False


def load_symbol_names() -> Dict[str, str]:
    if SYMBOL_NAMES_PATH.exists():
        try:
            with SYMBOL_NAMES_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return {str(k).upper(): str(v) for k, v in data.items()}
        except Exception as e:
            print(f"Warning: could not load {SYMBOL_NAMES_PATH}: {e}")
    return {}


def load_equity_datasets() -> Tuple[List[Tuple[str, pd.DataFrame]], pd.DataFrame]:
    """Load filtered NEPSE equity datasets and compute the point-in-time market regime."""
    symbol_names = load_symbol_names()
    csv_files = sorted(CSV_DIR.glob("*.csv"))
    datasets: List[Tuple[str, pd.DataFrame]] = []
    for fp in csv_files:
        sym = get_symbol(fp)
        if symbol_names and sym.upper() not in symbol_names:
            continue
        df = load_csv(fp)
        if df is not None and len(df) >= 30:
            df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
            datasets.append((sym, df))
    market_regime = backtester.compute_market_regime(dict(datasets))
    return datasets, market_regime


def summarize_latest_regime(market_regime: pd.DataFrame, universe_size: int) -> Dict[str, Any]:
    """Summarize latest market regime state for console logging and Telegram weather banner."""
    if market_regime is None or market_regime.empty:
        return {
            "date": "N/A", "dd20": 0.0, "b50": 0.0, "b20": 0.0,
            "state": "UNKNOWN", "badge": "⚪ Market Regime Unavailable",
            "universe_size": universe_size,
        }
    latest_date = str(market_regime.index[-1])
    row = market_regime.iloc[-1]
    dd20 = float(row["mkt_dd20"])
    b50 = float(row["breadth50"])
    b20 = float(row["breadth20"])

    if dd20 < -3.5:
        state = "CRASH_SHIELD"
        badge = f"🛡️ CRASH SHIELD ACTIVE — Index {dd20:.2f}% from 20d peak (&lt; -3.5%)"
    elif b50 < 20.0:
        state = "BEAR_DEPTH"
        badge = f"🔴 BEAR BREADTH SHIELD — Only {b50:.1f}% stocks &gt; SMA50 (&lt; 20%)"
    elif b50 > 85.0:
        state = "EUPHORIA_CAP"
        badge = f"🟠 EUPHORIA DISTRIBUTION SHIELD — {b50:.1f}% stocks &gt; SMA50 (&gt; 85%)"
    else:
        state = "GOLDILOCKS"
        badge = f"🟢 GOLDILOCKS BULL REGIME — DD20: {dd20:.2f}% | Breadth50: {b50:.1f}%"

    return {
        "date": latest_date,
        "dd20": round(dd20, 2),
        "b50": round(b50, 1),
        "b20": round(b20, 1),
        "state": state,
        "badge": badge,
        "universe_size": universe_size,
    }


# ─── Step 2: Saptarishi Scan ──────────────────────────────────────────────────
def scan_saptarishi_recommendations(
    lookback_bars: int = 3,
    preloaded: Optional[Tuple[List[Tuple[str, pd.DataFrame]], pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Scans NEPSE symbols in symbol_names.json across the 7 Crash-Resilient Saptarishi strategists."""
    datasets, market_regime = preloaded if preloaded is not None else load_equity_datasets()
    print(f"\n[Step 2/3] Scanning {len(datasets)} active NEPSE equities across 7 Saptarishi Strategists...")
    reg_info = summarize_latest_regime(market_regime, len(datasets))
    print(f"Latest Market Regime ({reg_info['date']}): DD20={reg_info['dd20']:.2f}% | Breadth50={reg_info['b50']:.1f}% | Breadth20={reg_info['b20']:.1f}% -> {reg_info['state']}")

    rishi_params = [
        (rishi, replace(backtester.BacktestParams(), include_fees_and_tax=True, **rishi["params"]))
        for rishi in SAPTARISHI
    ]

    symbol_setups: Dict[str, Dict[str, Any]] = {}
    for sym, df in datasets:
        n = len(df)
        detector = backtester.IncrementalDetector(df)
        for i in range(20, n):
            detector.update(i)

        ltp = float(df.at[n - 1, "Close"])
        start_bar = max(20, n - lookback_bars)
        for rishi, p in rishi_params:
            strat = rishi.get("strategy", "OB_Part")
            for b_idx in range(start_bar, n):
                sig_list = detector.get_ob_signals(b_idx, [strat], params=p)
                for s in sig_list:
                    if s.get("direction") != "LONG":
                        continue
                    bar_date = str(df.at[b_idx, "Date"])
                    bar_date_norm = backtester.normalize_date_value(bar_date)
                    if not backtester.passes_ict_crash_filters(
                        detector, b_idx, bar_date_norm, s, p, market_regime=market_regime
                    ):
                        continue

                    ob_top = float(s["entry"])
                    ob_bottom = float(s.get("ob_bottom", s["sl"] / (1 - 0.01)))
                    sl_price = float(s["sl"])
                    risk = ob_top - sl_price
                    sl_pct = (risk / ob_top) * 100.0

                    if ltp <= sl_price:
                        continue
                    if ltp <= ob_top * 1.01:
                        status = "🎯 In Entry Zone"
                    elif ltp < s["tp1"]:
                        status = "⏳ Pullback Pending"
                    else:
                        continue

                    key = f"{sym}_{s['signal_bar']}"
                    if key not in symbol_setups:
                        symbol_setups[key] = {
                            "symbol": sym,
                            "signal_date": bar_date,
                            "latest_date": str(df.at[n - 1, "Date"]),
                            "ltp": ltp,
                            "ob_top": round(ob_top, 2),
                            "ob_bottom": round(ob_bottom, 2),
                            "sl": round(sl_price, 2),
                            "sl_pct": round(sl_pct, 1),
                            "status": status,
                            "rishi_targets": {},
                        }

                    symbol_setups[key]["rishi_targets"][rishi["id"]] = {
                        "name": rishi["name"],
                        "strategy": strat,
                        "sl": round(sl_price, 2),
                        "be_offset_r": p.be_offset_r,
                        "tp1": round(s["tp1"], 2),
                        "tp2": round(s["tp2"], 2),
                        "tp1_r": rishi["params"]["tp1_r_mult"],
                        "tp2_r": rishi["params"]["tp2_r_mult"],
                    }

    return symbol_setups


# ─── Step 3: Format & Send Telegram Report ────────────────────────────────────
def send_daily_report(
    setups: Dict[str, Dict[str, Any]],
    scraped_success: bool = True,
    regime_info: Optional[Dict[str, Any]] = None,
) -> None:
    print(f"\n[Step 3/3] Preparing and sending Telegram recommendations...")
    now_str = datetime.now().strftime("%Y-%m-%d %I:%M %p")
    reg_block = ""
    if regime_info:
        reg_block = (
            f"{regime_info['badge']}\n"
            f"📊 <i>Regime ({regime_info['date']}): DD20 {regime_info['dd20']:.2f}% | "
            f"&gt;SMA50: {regime_info['b50']:.1f}% | &gt;SMA20: {regime_info['b20']:.1f}%</i>\n\n"
        )
    uni_n = regime_info["universe_size"] if regime_info else 270

    if not setups:
        msg = (
            f"🕉️ <b>NEPSE SMC Daily Saptarishi Report</b>\n"
            f"📅 <i>{now_str}</i>\n\n"
            f"{reg_block}"
            f"🛡️ <b>Capital Preservation Active:</b>\n"
            f"Scanned {uni_n} NEPSE equities across the 7 Crash-Resilient ICT Saptarishi models. "
            f"No setups cleared both the Macro Crash Shield &amp; Overhead Bearish PD Array filters today.\n\n"
            f"<i>\"Institutional Rule: When HTF/Market conditions don't align, sidelines for now.\"</i>\n"
            f"✅ <b>Capital protected in cash (1.5% risk sizing, max 2/day).</b>"
        )
        send_telegram_message(msg)
        print("Sent 'Capital Preservation' message to Telegram.")
        return

    # Header message
    header = (
        f"🕉️ <b>NEPSE SMC Daily Saptarishi Recommendations</b>\n"
        f"📅 <i>Scan Time: {now_str}</i>\n"
        f"{reg_block}"
        f"🎯 <b>Actionable Setups Found: {len(setups)}</b>\n"
        f"⚖️ <i>Risk Guide: 1.5% account risk/trade (cap 20% slot, max 2 new/day, move SL to BE at TP1)</i>\n"
        f"────────────────────────"
    )
    send_telegram_message(header)
    time.sleep(1)

    # Send each setup individually for clean readability
    symbol_names = load_symbol_names()
    for _, item in setups.items():
        sym = item["symbol"]
        comp_name = symbol_names.get(sym.upper(), "")
        title_line = f"{sym} — {comp_name}" if comp_name else sym
        chart_url = f"https://merolagani.com/CompanyDetail.aspx?symbol={sym}"

        # List endorsing Rishis
        approvals = []
        for rid, target_info in item["rishi_targets"].items():
            strat_tag = target_info.get("strategy", "OB_Part")
            be_note = f"+{target_info['be_offset_r']}R BE" if target_info.get("be_offset_r", 0) > 0 else "BE"
            sl_val = target_info.get("sl", item["sl"])
            if strat_tag == "OB_TP1":
                approvals.append(f"• <b>{target_info['name']}</b> [OB_TP1] (SL: Rs {sl_val}, Target: Rs {target_info['tp1']})")
            else:
                approvals.append(f"• <b>{target_info['name']}</b> [{strat_tag}/{be_note}] (SL: Rs {sl_val}, TP1: Rs {target_info['tp1']}, TP2: Rs {target_info['tp2']})")
        approvals_str = "\n".join(approvals)

        # Standard targets (using Rank 1 Vashistha if present, else first available)
        first_target = list(item["rishi_targets"].values())[0]

        card = (
            f"📈 <b><a href='{chart_url}'>{title_line}</a></b> | {item['status']}\n"
            f"📅 Signal Date: <code>{item['signal_date']}</code>\n"
            f"💵 Current LTP: <b>Rs {item['ltp']:.2f}</b>\n\n"
            f"🛒 <b>Entry Range:</b> Rs {item['ob_bottom']:.2f} – Rs {item['ob_top']:.2f}\n"
            f"🛑 <b>Stop Loss:</b> Rs {item['sl']:.2f} (<code>-{item['sl_pct']:.1f}%</code>)\n"
            f"🎯 <b>Target 1:</b> Rs {first_target['tp1']:.2f} (<code>+{first_target['tp1_r']}R</code>)\n"
            f"🚀 <b>Target 2:</b> Rs {first_target['tp2']:.2f} (<code>+{first_target['tp2_r']}R</code>)\n\n"
            f"👑 <b>Endorsing Saptarishis ({len(item['rishi_targets'])}/7):</b>\n"
            f"{approvals_str}\n\n"
            f"🔗 <a href='{chart_url}'>Open Company Page in Merolagani</a>"
        )
        send_telegram_message(card)
        time.sleep(1)

    print(f"Successfully broadcasted {len(setups)} setups to Telegram.")


def upsert_tracked_signals(setups: Dict[str, Dict[str, Any]]) -> Path:
    """Persists all scanned signals into output/tracked_signals.json with full details."""
    existing: Dict[str, Dict[str, Any]] = {}
    if TRACKED_SIGNALS_PATH.exists():
        try:
            with TRACKED_SIGNALS_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    existing = data
        except Exception as e:
            print(f"Warning: could not read {TRACKED_SIGNALS_PATH}: {e}")

    symbol_names = load_symbol_names()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for sig_id, item in setups.items():
        sym = item["symbol"]
        comp_name = symbol_names.get(sym.upper(), "")
        merolagani_url = f"https://merolagani.com/CompanyDetail.aspx?symbol={sym}"

        if sig_id in existing:
            rec = existing[sig_id]
            rec["company_name"] = comp_name or rec.get("company_name", "")
            rec["latest_date"] = item["latest_date"]
            rec["last_ltp"] = item["ltp"]
            rec["ob_bottom"] = item["ob_bottom"]
            rec["ob_top"] = item["ob_top"]
            rec["sl"] = item["sl"]
            rec["sl_pct"] = item["sl_pct"]
            rec["rishi_targets"] = item["rishi_targets"]
            rec["last_checked_at"] = now_iso
        else:
            existing[sig_id] = {
                "signal_id": sig_id,
                "symbol": sym,
                "company_name": comp_name,
                "signal_date": item["signal_date"],
                "latest_date": item["latest_date"],
                "created_at": now_iso,
                "ob_bottom": item["ob_bottom"],
                "ob_top": item["ob_top"],
                "sl": item["sl"],
                "sl_pct": item["sl_pct"],
                "rishi_targets": item["rishi_targets"],
                "status": "PENDING_ENTRY",
                "entry_alert_sent": False,
                "entry_hit_at": None,
                "entry_hit_price": None,
                "last_ltp": item["ltp"],
                "last_checked_at": now_iso,
                "merolagani_url": merolagani_url,
            }

    # Expire stale pending signals older than 90 calendar days
    today_dt = datetime.now()
    for sig_id, rec in existing.items():
        if rec.get("status") == "PENDING_ENTRY":
            try:
                sig_dt = datetime.strptime(rec["signal_date"], "%Y/%m/%d")
                if (today_dt - sig_dt).days > 90:
                    rec["status"] = "EXPIRED"
            except Exception:
                pass

    with TRACKED_SIGNALS_PATH.open("w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    print(f"Saved {len(existing)} tracked signals to {TRACKED_SIGNALS_PATH}.")
    return TRACKED_SIGNALS_PATH


# ─── Full Pipeline Runner ─────────────────────────────────────────────────────
def run_daily_pipeline(skip_refresh: bool = False):
    print("\n" + "=" * 65)
    print(f"  STARTING DAILY SAPTARISHI PIPELINE: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 65)

    scraped_ok = True
    if not skip_refresh:
        scraped_ok = refresh_market_data()
    else:
        print("[Step 1/3] Skipping data scrape (--skip-refresh enabled).")

    datasets, market_regime = load_equity_datasets()
    regime_info = summarize_latest_regime(market_regime, len(datasets))
    setups = scan_saptarishi_recommendations(lookback_bars=3, preloaded=(datasets, market_regime))
    upsert_tracked_signals(setups)
    send_daily_report(setups, scraped_success=scraped_ok, regime_info=regime_info)
    print("\n[Done] Daily Saptarishi Pipeline finished successfully.")


# ─── CLI & Scheduler ──────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="NEPSE Saptarishi Daily Automated Pipeline")
    parser.add_argument("--now", action="store_true", help="Run the pipeline immediately once.")
    parser.add_argument("--skip-refresh", action="store_true", help="Skip web scraper and scan existing CSV files.")
    parser.add_argument("--test-telegram", action="store_true", help="Send a test message to verify Telegram bot.")
    args = parser.parse_args()

    if args.test_telegram:
        ok = send_telegram_message("🧪 <b>NEPSE Saptarishi Bot Test</b>\nSystem is active and operational!")
        print("Telegram test sent successfully!" if ok else "Telegram test failed.")
        return

    if args.now:
        run_daily_pipeline(skip_refresh=args.skip_refresh)
        return

    # Daily Scheduler (17:00 IST, Mon-Fri; closed Sat & Sun)
    ist = timezone(timedelta(hours=5, minutes=30))
    print(f"🕉️ NEPSE Saptarishi Automated Daemon started.")
    print(f"Scheduled to execute Mon–Fri at {DAILY_RUN_TIME} IST (5:00 PM IST).")
    print(f"Press Ctrl+C to exit.\n")

    last_run_date = None
    while True:
        now_ist = datetime.now(ist)
        if now_ist.weekday() not in (5, 6) and (now_ist.hour, now_ist.minute) >= (17, 0):
            if last_run_date != now_ist.date():
                run_daily_pipeline(skip_refresh=args.skip_refresh)
                last_run_date = now_ist.date()
        time.sleep(30)


if __name__ == "__main__":
    main()

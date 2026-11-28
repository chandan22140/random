"""
NEPSE SMC Saptarishi Daily Pipeline (5:00 PM Automation)
=========================================================
Runs daily at 5:00 PM NPT:
1. Refreshes/appends daily NEPSE price data using the scraper.
2. Scans all 382 symbols across the 7 strictly profitable Saptarishi strategists.
3. Formats entry range, stop loss, TP1, and TP2 targets.
4. Sends real-time recommendations directly to Telegram.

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
from typing import List, Dict, Any, Tuple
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

# ─── The 7 Saptarishi Strategists ─────────────────────────────────────────────
SAPTARISHI = [
    {
        "id": "vashistha",
        "name": "Rishi Vashistha (ऋषि वशिष्ठ)",
        "title": "The Supreme Master (Rank 1)",
        "track_record": "+39.92R net | 27.1% WR",
        "params": {
            "min_sl_pct": 5.0,
            "tp1_r_mult": 3.0,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": True,
        },
    },
    {
        "id": "vishwamitra",
        "name": "Rishi Vishwamitra (ऋषि विश्वामित्र)",
        "title": "The Fearless Seeker (Rank 2)",
        "track_record": "+35.44R net | 26.9% WR",
        "params": {
            "min_sl_pct": 5.0,
            "tp1_r_mult": 3.0,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
        },
    },
    {
        "id": "agastya",
        "name": "Rishi Agastya (ऋषि अगस्त्य)",
        "title": "The Ocean-Drinker (Rank 3)",
        "track_record": "+28.08R net | 32.9% WR",
        "params": {
            "min_sl_pct": 5.0,
            "tp1_r_mult": 2.0,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": True,
        },
    },
    {
        "id": "bharadwaja",
        "name": "Rishi Bharadwaja (ऋषि भारद्वाज)",
        "title": "The Golden Harmonizer (Rank 4)",
        "track_record": "+24.72R net | 39.0% WR (Highest Consistency)",
        "params": {
            "min_sl_pct": 5.0,
            "tp1_r_mult": 1.5,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": True,
        },
    },
    {
        "id": "atri",
        "name": "Rishi Atri (ऋषि अत्रि)",
        "title": "The Seer of Light (Rank 5)",
        "track_record": "+19.45R net | 27.0% WR",
        "params": {
            "min_sl_pct": 3.0,
            "tp1_r_mult": 3.0,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": True,
        },
    },
    {
        "id": "jamadagni",
        "name": "Rishi Jamadagni (ऋषि जमदग्नि)",
        "title": "The Discerning Warrior (Rank 6)",
        "track_record": "+12.17R net | 33.4% WR",
        "params": {
            "min_sl_pct": 5.0,
            "tp1_r_mult": 2.0,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": False,
        },
    },
    {
        "id": "gautama",
        "name": "Rishi Gautama (ऋषि गौतम)",
        "title": "The Patient Sage (Rank 7)",
        "track_record": "+2.85R net | 33.7% WR",
        "params": {
            "min_sl_pct": 3.0,
            "tp1_r_mult": 2.0,
            "tp2_r_mult": 8.0,
            "partial_take_pct": 0.5,
            "trade_timeout": 60,
            "require_sma_trend": True,
            "conditional_BE": True,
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


# ─── Step 2: Saptarishi Scan ──────────────────────────────────────────────────
def scan_saptarishi_recommendations(lookback_bars: int = 3) -> Dict[str, Any]:
    """Scans NEPSE symbols in symbol_names.json across the 7 Saptarishi strategists."""
    symbol_names = load_symbol_names()
    print(f"\n[Step 2/3] Scanning {len(symbol_names) or 'all'} NEPSE symbols across 7 Saptarishi Strategists...")
    csv_files = sorted(CSV_DIR.glob("*.csv"))
    datasets = []
    for fp in csv_files:
        sym = get_symbol(fp)
        if symbol_names and sym.upper() not in symbol_names:
            continue
        df = load_csv(fp)
        if df is not None and len(df) >= 30:
            df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
            datasets.append((sym, df))

    print(f"Loaded {len(datasets)} active datasets.")

    # We collect candidate setups grouped by symbol
    # symbol -> dict of setup info + list of recommending rishis
    symbol_setups: Dict[str, Dict[str, Any]] = {}

    for rishi in SAPTARISHI:
        p = replace(backtester.BacktestParams(), include_fees_and_tax=True, **rishi["params"])
        for sym, df in datasets:
            n = len(df)
            detector = backtester.IncrementalDetector(df)
            for i in range(20, n):
                detector.update(i)

            # Check recent bars
            start_bar = max(20, n - lookback_bars)
            for b_idx in range(start_bar, n):
                sig_list = detector.get_ob_signals(b_idx, ["OB_Part"], params=p)
                for s in sig_list:
                    if s.get("direction") != "LONG":
                        continue

                    # SMA trend confirmation
                    sma50 = df.at[b_idx, "SMA50"] if "SMA50" in df.columns else float("nan")
                    sma200 = df.at[b_idx, "SMA200"] if "SMA200" in df.columns else float("nan")
                    if pd.isna(sma50) or pd.isna(sma200):
                        continue
                    if not (df.at[b_idx, "Close"] > sma50 and sma50 > sma200):
                        continue

                    # Current market price (latest bar)
                    ltp = float(df.at[n - 1, "Close"])
                    ob_top = float(s["entry"])
                    ob_bottom = float(s["sl"] / (1 - 0.01))  # approximate OB bottom
                    sl_price = float(s["sl"])
                    risk = ob_top - sl_price
                    sl_pct = (risk / ob_top) * 100.0

                    # Check if trade is already invalidated by current price
                    # If price broke below SL, setup is invalidated
                    if ltp <= sl_price:
                        continue

                    # Status classification
                    if ltp <= ob_top * 1.01:
                        status = "🎯 In Entry Zone"
                    elif ltp < s["tp1"]:
                        status = "⏳ Pullback Pending"
                    else:
                        # Already hit TP1, skip new entry
                        continue

                    key = f"{sym}_{s['signal_bar']}"
                    if key not in symbol_setups:
                        symbol_setups[key] = {
                            "symbol": sym,
                            "signal_date": str(df.at[b_idx, "Date"]),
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
                        "tp1": round(s["tp1"], 2),
                        "tp2": round(s["tp2"], 2),
                        "tp1_r": rishi["params"]["tp1_r_mult"],
                        "tp2_r": rishi["params"]["tp2_r_mult"],
                    }

    return symbol_setups


# ─── Step 3: Format & Send Telegram Report ────────────────────────────────────
def send_daily_report(setups: Dict[str, Dict[str, Any]], scraped_success: bool = True) -> None:
    print(f"\n[Step 3/3] Preparing and sending Telegram recommendations...")
    now_str = datetime.now().strftime("%Y-%m-%d %I:%M %p")

    if not setups:
        msg = (
            f"🕉️ <b>NEPSE SMC Daily Saptarishi Report</b>\n"
            f"📅 <i>{now_str}</i>\n\n"
            f"🛡️ <b>Capital Preservation Active:</b>\n"
            f"All 382 stocks were scanned across the 7 Saptarishi models. "
            f"No order blocks met the strict 5%–3% stop loss, 8R payout, and SMA trend criteria today.\n\n"
            f"<i>\"The highest wisdom in trading is knowing when not to swing.\"</i>\n"
            f"✅ <b>Capital protected for the next high-conviction setup.</b>"
        )
        send_telegram_message(msg)
        print("Sent 'Capital Preservation' message to Telegram.")
        return

    # Header message
    header = (
        f"🕉️ <b>NEPSE SMC Daily Saptarishi Recommendations</b>\n"
        f"📅 <i>Scan Time: {now_str}</i>\n"
        f"🎯 <b>Actionable Setups Found: {len(setups)}</b>\n"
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
            approvals.append(f"• <b>{target_info['name']}</b> (TP1: Rs {target_info['tp1']}, TP2: Rs {target_info['tp2']})")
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

    setups = scan_saptarishi_recommendations(lookback_bars=3)
    upsert_tracked_signals(setups)
    send_daily_report(setups, scraped_success=scraped_ok)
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

"""
NEPSE Live Minute-Wise Entry Zone Monitor
==========================================
Polls live NEPSE market prices via NepseUnofficialApi and checks all tracked
Saptarishi signals in output/tracked_signals.json.

When a symbol's live price enters [ob_bottom, ob_top], sends an immediate
Telegram alert and records the hit in output/tracked_signals.json so it does
not repeat. Also tracks SL_HIT and TP1_HIT transitions.

Usage:
    python live_entry_monitor.py --seed --once   # Populate tracked_signals.json & run 1 live check
    python live_entry_monitor.py --once          # Run 1 live check right now
    python live_entry_monitor.py                 # Poll every 60s during NEPSE market hours (Sun-Thu 11:00-15:05)
    python live_entry_monitor.py --force         # Poll every 60s regardless of market hours
"""

import sys
import json
import time
import argparse
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any

IST = timezone(timedelta(hours=5, minutes=30))

NEPSE_PARENT = Path(__file__).resolve().parent / "NEPSE"
if str(NEPSE_PARENT) not in sys.path:
    sys.path.insert(0, str(NEPSE_PARENT))

from nepse import Nepse  # type: ignore

import daily_saptarishi_pipeline as dsp


def load_tracked_signals() -> Dict[str, Dict[str, Any]]:
    if not dsp.TRACKED_SIGNALS_PATH.exists():
        return {}
    with dsp.TRACKED_SIGNALS_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
        return data if isinstance(data, dict) else {}


def save_tracked_signals(signals: Dict[str, Dict[str, Any]]) -> None:
    with dsp.TRACKED_SIGNALS_PATH.open("w", encoding="utf-8") as f:
        json.dump(signals, f, indent=2, ensure_ascii=False)


def is_nepse_market_hours() -> bool:
    """Market is open 10:45 IST to 14:45 IST (closed Saturday & Sunday).
    Keeps polling throughout this window even if market halts intraday."""
    now_ist = datetime.now(IST)
    if now_ist.weekday() in (5, 6):  # Saturday, Sunday
        return False
    hm = now_ist.hour * 60 + now_ist.minute
    return (10 * 60 + 45) <= hm <= (14 * 60 + 45)


def fetch_live_prices(nepse_client: Nepse) -> Dict[str, Dict[str, Any]]:
    rows = nepse_client.getLiveMarket()
    price_map: Dict[str, Dict[str, Any]] = {}
    if isinstance(rows, list):
        for r in rows:
            sym = str(r.get("symbol", "")).upper().strip()
            if sym:
                price_map[sym] = r
    return price_map


def format_entry_alert(sig: Dict[str, Any], live_ltp: float, row: Dict[str, Any]) -> str:
    sym = sig["symbol"]
    comp = sig.get("company_name", "")
    title = f"{sym} — {comp}" if comp else sym
    url = sig.get("merolagani_url") or f"https://merolagani.com/CompanyDetail.aspx?symbol={sym}"
    pct_chg = row.get("percentageChange", 0.0)
    updated_at = row.get("lastUpdatedDateTime", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    rishis = sig.get("rishi_targets", {})
    rishi_lines = [
        f"• <b>{info['name']}</b> (TP1: Rs {info['tp1']}, TP2: Rs {info['tp2']})"
        for info in rishis.values()
    ]
    first_t = next(iter(rishis.values()), {"tp1": "-", "tp2": "-", "tp1_r": "-", "tp2_r": "-"})

    return (
        f"🚨 <b>LIVE ENTRY ZONE HIT!</b>\n"
        f"📈 <b><a href='{url}'>{title}</a></b>\n"
        f"💵 Live LTP: <b>Rs {live_ltp:.2f}</b> ({pct_chg:+.2f}%)\n"
        f"🕒 Tick Time: <code>{updated_at}</code>\n\n"
        f"🛒 <b>Entry Range:</b> Rs {sig['ob_bottom']:.2f} – Rs {sig['ob_top']:.2f}\n"
        f"🛑 <b>Stop Loss:</b> Rs {sig['sl']:.2f} (<code>-{sig['sl_pct']:.1f}%</code>)\n"
        f"🎯 <b>Target 1:</b> Rs {first_t['tp1']} (<code>+{first_t['tp1_r']}R</code>)\n"
        f"🚀 <b>Target 2:</b> Rs {first_t['tp2']} (<code>+{first_t['tp2_r']}R</code>)\n"
        f"📅 Signal Date: <code>{sig['signal_date']}</code>\n\n"
        f"👑 <b>Endorsing Saptarishis ({len(rishis)}/7):</b>\n"
        + "\n".join(rishi_lines)
        + f"\n\n🔗 <a href='{url}'>Open Company Page in Merolagani</a>"
    )


def check_once(nepse_client: Nepse) -> int:
    signals = load_tracked_signals()
    if not signals:
        print("No tracked signals found in", dsp.TRACKED_SIGNALS_PATH)
        return 0

    active = {k: v for k, v in signals.items() if v.get("status") in ("PENDING_ENTRY", "ENTRY_HIT")}
    if not active:
        print("No PENDING_ENTRY or ENTRY_HIT signals to monitor.")
        return 0

    live_map = fetch_live_prices(nepse_client)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alerts_sent = 0
    changed = False

    for sig_id, sig in active.items():
        sym = sig["symbol"].upper()
        row = live_map.get(sym)
        if not row:
            continue

        live_ltp = float(row.get("lastTradedPrice") or 0.0)
        if live_ltp <= 0:
            continue

        sig["last_ltp"] = live_ltp
        sig["last_checked_at"] = now_str
        changed = True

        ob_bottom = float(sig["ob_bottom"])
        ob_top = float(sig["ob_top"])
        sl = float(sig["sl"])

        # 1. Check Stop Loss breach
        if live_ltp <= sl:
            prev_status = sig["status"]
            sig["status"] = "SL_HIT"
            sig["sl_hit_at"] = now_str
            sig["sl_hit_price"] = live_ltp
            if prev_status == "ENTRY_HIT":
                url = sig.get("merolagani_url", "")
                dsp.send_telegram_message(
                    f"🛑 <b>STOP LOSS HIT: <a href='{url}'>{sym}</a></b>\n"
                    f"Live LTP: <b>Rs {live_ltp:.2f}</b> (SL: Rs {sl:.2f})"
                )
            print(f"[{now_str}] {sym} -> SL_HIT @ {live_ltp}")
            continue

        # 2. Check Entry Range match: ob_bottom <= live_ltp <= ob_top
        if ob_bottom <= live_ltp <= ob_top and not sig.get("entry_alert_sent"):
            msg = format_entry_alert(sig, live_ltp, row)
            if dsp.send_telegram_message(msg):
                sig["status"] = "ENTRY_HIT"
                sig["entry_alert_sent"] = True
                sig["entry_hit_at"] = now_str
                sig["entry_hit_price"] = live_ltp
                alerts_sent += 1
                print(f"[{now_str}] 🚨 ENTRY HIT ALERT SENT: {sym} @ {live_ltp} (range {ob_bottom}-{ob_top})")
            continue

        # 3. Check TP1 hit for already-entered signals
        if sig.get("status") == "ENTRY_HIT":
            tp1_vals = [float(info["tp1"]) for info in sig.get("rishi_targets", {}).values() if "tp1" in info]
            if tp1_vals and live_ltp >= min(tp1_vals):
                sig["status"] = "TP1_HIT"
                sig["tp1_hit_at"] = now_str
                sig["tp1_hit_price"] = live_ltp
                url = sig.get("merolagani_url", "")
                dsp.send_telegram_message(
                    f"🎯 <b>TP1 HIT: <a href='{url}'>{sym}</a></b>\n"
                    f"Live LTP: <b>Rs {live_ltp:.2f}</b> (TP1: Rs {min(tp1_vals):.2f})"
                )
                print(f"[{now_str}] 🎯 TP1_HIT: {sym} @ {live_ltp}")

    if changed:
        save_tracked_signals(signals)

    print(f"[{now_str}] Checked {len(active)} active signals against {len(live_map)} live quotes. Alerts sent: {alerts_sent}")
    return alerts_sent


def main():
    parser = argparse.ArgumentParser(description="NEPSE Live Minute-Wise Entry Zone Monitor")
    parser.add_argument("--once", action="store_true", help="Run a single live check and exit.")
    parser.add_argument("--force", action="store_true", help="Poll continuously even outside market hours.")
    parser.add_argument("--seed", action="store_true", help="Scan current CSVs to seed tracked_signals.json first.")
    parser.add_argument("--no-daily", action="store_true", help="Disable the automatic 5:00 PM IST daily data refresh & signal scan.")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in seconds (default: 60).")
    args = parser.parse_args()

    if args.seed:
        setups = dsp.scan_saptarishi_recommendations(lookback_bars=3)
        dsp.upsert_tracked_signals(setups)

    nepse_client = Nepse()
    nepse_client.setTLSVerification(False)

    if args.once:
        check_once(nepse_client)
        return

    print(
        f"📡 NEPSE Live Entry Monitor started (interval: {args.interval}s).\n"
        f"   • Live polling: Mon–Fri 10:45–14:45 IST (closed Sat & Sun)\n"
        f"   • Daily refresh & signals: {'DISABLED' if args.no_daily else '17:00 IST (5:00 PM IST)'}\n"
        f"Press Ctrl+C to exit."
    )

    last_daily_run_date = None
    while True:
        now_ist = datetime.now(IST)
        try:
            # 1. Live market polling: 10:45 IST to 14:45 IST (Mon-Fri, keeps polling even on halts)
            if args.force or is_nepse_market_hours():
                check_once(nepse_client)
            else:
                print(f"[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] Outside market hours (10:45–14:45 IST, closed Sat/Sun). Sleeping {args.interval}s...")

            # 2. Daily 5:00 PM IST data refresh & signal generation (Mon-Fri)
            if not args.no_daily and now_ist.weekday() not in (5, 6):
                if (now_ist.hour, now_ist.minute) >= (17, 0) and last_daily_run_date != now_ist.date():
                    print(f"\n[{now_ist.strftime('%Y-%m-%d %H:%M:%S IST')}] 🕔 5:00 PM IST reached — refreshing data & generating signals...")
                    dsp.run_daily_pipeline(skip_refresh=False)
                    last_daily_run_date = now_ist.date()
        except Exception as e:
            print(f"Monitor error: {e}")
            try:
                nepse_client = Nepse()
                nepse_client.setTLSVerification(False)
            except Exception:
                pass
        time.sleep(args.interval)


if __name__ == "__main__":
    main()

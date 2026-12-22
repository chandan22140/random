#!/usr/bin/env python3
"""Checkpointed public external-data collector and lightweight NSE event/regime diagnostic.

Collects verified public inputs under <out>/public (never modifies existing backtest DBs):
  1. NSE participant-wise F&O OI positioning (FII index futures long/short; NOT cash flows)
  2. US CFTC Traders in Financial Futures (TFF) ZIPs (2022-2026; ES/NQ; collected only)
  3. Federal Reserve FOMC calendar & statements (2023-2026, America/New_York DST-aware)
  4. US Treasury daily yield curve XML (2022-2026)
  5. Fed US Broad Dollar Index proxy (FRED DTWEXBGS; H.10 Mondays 16:15 ET lag note)
  6. BLS archive host availability probe (logs 403 cleanly; never circumvents)

Diagnostic: raw next-open NIFTYBEES gap/volatility comparisons vs same-year same-weekday controls.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import html as html_lib
import io
import json
import math
import re
import statistics
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from typing import Any

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment]

NSE_FAO_URL = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{ddmmyyyy}.csv"
CFTC_TFF_URL = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{year}.zip"
FOMC_INDEX_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
FOMC_BASE_URL = "https://www.federalreserve.gov"
TREASURY_XML_URL = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
    "pages/xml?data=daily_treasury_yield_curve&field_tdr_date_value={year}"
)
H10_XML_URL = "https://www.federalreserve.gov/releases/h10/data/FRB_h10_xml.zip"
BLS_ARCHIVE_URL = "https://download.bls.gov/pub/time.series/cu/"

USER_AGENT = "Mozilla/5.0 (compatible; NSE-Study-PublicInputs/1.0)"
YEARS_MACRO = (2022, 2023, 2024, 2025, 2026)
YEARS_PILOT = (2023, 2024, 2025, 2026)
IST_FIXED = timezone(timedelta(hours=5, minutes=30), name="IST")
MONTHS = {m.lower(): i for i, m in enumerate(
    ("", "January", "February", "March", "April", "May", "June",
     "July", "August", "September", "October", "November", "December")
) if m}


def _nth_sunday(year: int, month: int, n: int) -> date:
    d = date(year, month, 1)
    first_sun = d + timedelta(days=(6 - d.weekday()) % 7)
    return first_sun + timedelta(weeks=n - 1)


def ny_dt(y: int, m: int, d: int, hh: int, mm: int) -> datetime:
    """Build DST-aware America/New_York datetime without requiring Windows tzdata."""
    if ZoneInfo is not None:
        try:
            return datetime(y, m, d, hh, mm, tzinfo=ZoneInfo("America/New_York"))
        except Exception:
            pass
    start = datetime.combine(_nth_sunday(y, 3, 2), dtime(2, 0))
    end = datetime.combine(_nth_sunday(y, 11, 1), dtime(2, 0))
    naive = datetime(y, m, d, hh, mm)
    offset = -4 if start <= naive < end else -5
    return naive.replace(tzinfo=timezone(timedelta(hours=offset), name="EDT" if offset == -4 else "EST"))


def ist_tz() -> Any:
    if ZoneInfo is not None:
        try:
            return ZoneInfo("Asia/Kolkata")
        except Exception:
            pass
    return IST_FIXED


IST = ist_tz()


def _num(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s in (".", "-", "N/A", "NA", "null"):
        return None
    try:
        v = float(s)
        return v if math.isfinite(v) else None
    except ValueError:
        return None


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False), encoding="utf-8")
    tmp.replace(path)


class Fetcher:
    """Rate-limited, checkpointed HTTP fetcher using stdlib urllib only."""

    def __init__(self, checkpoint_path: Path, min_gap: float = 1.0, timeout: int = 20):
        self.checkpoint_path = checkpoint_path
        self.min_gap = max(0.0, min_gap)
        self.timeout = timeout
        self._last_ts = 0.0
        self.requests_made = 0
        self.state: dict[str, dict[str, Any]] = {}
        if checkpoint_path.exists():
            try:
                self.state = json.loads(checkpoint_path.read_text(encoding="utf-8"))
            except Exception:
                self.state = {}

    def save(self) -> None:
        _write_json(self.checkpoint_path, self.state)

    def _pace(self) -> None:
        wait = self.min_gap - (time.monotonic() - self._last_ts)
        if wait > 0:
            time.sleep(wait)
        self._last_ts = time.monotonic()

    def fetch_to_file(
        self, url: str, dest: Path, validator=None, retries: int = 2, skip_permanent: bool = True
    ) -> tuple[bool, int | None, str]:
        if dest.exists() and dest.stat().st_size > 0:
            data = dest.read_bytes()
            if validator is None or validator(data):
                return True, 200, "cached"
        prev = self.state.get(url)
        if skip_permanent and prev and prev.get("http_code") in (403, 404, 410):
            return False, prev["http_code"], f"checkpoint_skip_{prev['http_code']}"

        last_code: int | None = None
        last_err = "unknown"
        for attempt in range(retries + 1):
            self._pace()
            self.requests_made += 1
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    code = int(getattr(resp, "status", 200))
                    data = resp.read()
                if validator is not None and not validator(data):
                    last_code, last_err = code, "validation_failed"
                    break
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(dest.suffix + ".tmp")
                tmp.write_bytes(data)
                tmp.replace(dest)
                self.state[url] = {"status": "ok", "http_code": code, "bytes": len(data)}
                self.save()
                return True, code, "downloaded"
            except urllib.error.HTTPError as e:
                last_code, last_err = int(e.code), f"http_{e.code}"
                if last_code in (400, 401, 403, 404, 410):
                    break
            except Exception as e:
                last_code, last_err = None, f"error_{type(e).__name__}"
            if attempt < retries:
                time.sleep(min(4.0, 1.0 * (2 ** attempt)))

        self.state[url] = {"status": "unavailable", "http_code": last_code, "note": last_err}
        self.save()
        return False, last_code, last_err


@dataclass
class Session:
    trade_date: date
    open_ts: datetime
    close_ts: datetime
    open_px: float
    high_px: float
    low_px: float
    close_px: float
    bars: int
    prev_close: float | None = None
    gap_ret: float | None = None
    intraday_ret: float | None = None
    cc_ret: float | None = None

    @property
    def year(self) -> int:
        return self.trade_date.year

    @property
    def weekday(self) -> str:
        return self.trade_date.strftime("%a")


def load_sessions(csv_path: Path) -> list[Session]:
    """Load hourly NIFTYBEES CSV into daily IST session records with next-open gaps."""
    grouped: dict[date, list[tuple[datetime, float, float, float, float]]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            dt = datetime.fromisoformat(row["Date"].strip()).astimezone(IST)
            o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
            grouped.setdefault(dt.date(), []).append((dt, o, h, l, c))

    sessions: list[Session] = []
    prev_c: float | None = None
    for d in sorted(grouped):
        bars = sorted(grouped[d], key=lambda x: x[0])
        o, c = bars[0][1], bars[-1][4]
        s = Session(
            trade_date=d, open_ts=bars[0][0], close_ts=bars[-1][0],
            open_px=o, high_px=max(b[2] for b in bars), low_px=min(b[3] for b in bars),
            close_px=c, bars=len(bars), prev_close=prev_c,
            gap_ret=(o - prev_c) / prev_c if prev_c else None,
            intraday_ret=(c - o) / o if o else None,
            cc_ret=(c - prev_c) / prev_c if prev_c else None,
        )
        sessions.append(s)
        prev_c = c
    return sessions


def _is_nse_fao_csv(data: bytes) -> bool:
    txt = data[:4096].decode("utf-8-sig", errors="replace").lower()
    return "<html" not in txt and "client type" in txt and "future index long" in txt


def _parse_nse_fao(path: Path, trade_date: date) -> dict[str, Any] | None:
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    reader = list(csv.reader(lines))
    hdr_idx = next((i for i, r in enumerate(reader) if r and r[0].strip().lower() == "client type"), None)
    if hdr_idx is None:
        return None
    headers = [h.strip() for h in reader[hdr_idx]]
    idx = {h.lower(): j for j, h in enumerate(headers)}
    by_type: dict[str, list[str]] = {}
    for row in reader[hdr_idx + 1:]:
        if row and row[0].strip():
            by_type[row[0].strip().upper()] = [c.strip() for c in row]
    if "FII" not in by_type:
        return None

    def get(ptype: str, col: str) -> float | None:
        r, j = by_type.get(ptype), idx.get(col.lower())
        return _num(r[j]) if r is not None and j is not None and j < len(r) else None

    fii_l = get("FII", "Future Index Long")
    fii_s = get("FII", "Future Index Short")
    if fii_l is None or fii_s is None:
        return None
    tot_l, tot_s = get("TOTAL", "Future Index Long"), get("TOTAL", "Future Index Short")
    dii_l, dii_s = get("DII", "Future Index Long"), get("DII", "Future Index Short")
    cli_l, cli_s = get("CLIENT", "Future Index Long"), get("CLIENT", "Future Index Short")
    pro_l, pro_s = get("PRO", "Future Index Long"), get("PRO", "Future Index Short")
    return {
        "trade_date": trade_date.isoformat(),
        "fii_fut_idx_long": int(fii_l),
        "fii_fut_idx_short": int(fii_s),
        "fii_fut_idx_net": int(fii_l - fii_s),
        "fii_fut_idx_long_share": round(fii_l / (fii_l + fii_s), 6) if (fii_l + fii_s) > 0 else "",
        "dii_fut_idx_net": int(dii_l - dii_s) if dii_l is not None and dii_s is not None else "",
        "client_fut_idx_net": int(cli_l - cli_s) if cli_l is not None and cli_s is not None else "",
        "pro_fut_idx_net": int(pro_l - pro_s) if pro_l is not None and pro_s is not None else "",
        "total_fut_idx_long": int(tot_l) if tot_l is not None else "",
        "total_fut_idx_short": int(tot_s) if tot_s is not None else "",
        "position_type": "derivatives_oi_positioning_not_cash_flow",
        "source_file": path.name,
    }


def collect_nse_fao(
    fetcher: Fetcher, out_dir: Path, sessions: list[Session], phase: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_dir = out_dir / "raw" / "nse_fao"
    s_idx = {s.trade_date: i for i, s in enumerate(sessions)}
    rows: list[dict[str, Any]] = []
    counts = {"attempted": 0, "valid": 0, "missing_or_invalid": 0}
    per_year: dict[int, int] = {}

    if phase == "quick":
        targets: list[date] = []
        for y in YEARS_PILOT:
            targets.extend([s.trade_date for s in sessions if s.year == y][:30])
        cap_per_year = 15
    else:
        targets = [s.trade_date for s in sessions]
        cap_per_year = 10_000

    for d in targets:
        if per_year.get(d.year, 0) >= cap_per_year:
            continue
        url = NSE_FAO_URL.format(ddmmyyyy=d.strftime("%d%m%Y"))
        dest = raw_dir / f"fao_participant_oi_{d.strftime('%d%m%Y')}.csv"
        counts["attempted"] += 1
        ok, _, _ = fetcher.fetch_to_file(url, dest, validator=_is_nse_fao_csv, retries=1)
        parsed = _parse_nse_fao(dest, d) if ok and dest.exists() else None
        if not parsed:
            counts["missing_or_invalid"] += 1
            continue
        i = s_idx[d]
        for lag, label in ((1, "lag1"), (2, "lag2")):
            if i + lag < len(sessions):
                ns = sessions[i + lag]
                parsed[f"next_open_{label}_date"] = ns.trade_date.isoformat()
                parsed[f"next_open_{label}_gap_ret"] = round(ns.gap_ret, 6) if ns.gap_ret is not None else ""
                parsed[f"next_open_{label}_cc_ret"] = round(ns.cc_ret, 6) if ns.cc_ret is not None else ""
            else:
                parsed[f"next_open_{label}_date"] = ""
                parsed[f"next_open_{label}_gap_ret"] = ""
                parsed[f"next_open_{label}_cc_ret"] = ""
        rows.append(parsed)
        per_year[d.year] = per_year.get(d.year, 0) + 1
        counts["valid"] += 1

    fields = [
        "trade_date", "fii_fut_idx_long", "fii_fut_idx_short", "fii_fut_idx_net",
        "fii_fut_idx_long_share", "dii_fut_idx_net", "client_fut_idx_net", "pro_fut_idx_net",
        "total_fut_idx_long", "total_fut_idx_short", "next_open_lag1_date", "next_open_lag1_gap_ret",
        "next_open_lag1_cc_ret", "next_open_lag2_date", "next_open_lag2_gap_ret",
        "next_open_lag2_cc_ret", "position_type", "source_file",
    ]
    _write_csv(out_dir / "nse_fii_participant_oi.csv", fields, rows)
    meta = {
        "source_url_pattern": NSE_FAO_URL,
        "phase": phase,
        "counts": counts,
        "valid_by_year": {str(k): v for k, v in sorted(per_year.items())},
        "note": "Participant-wise derivatives OI (contracts), NOT FII/DII cash flows. "
                "EOD release assumed after 15:30 IST; lag1=next NSE open, lag2=extra 1-session buffer.",
    }
    return rows, meta


def _is_valid_zip(data: bytes) -> bool:
    return data[:2] == b"PK" and zipfile.is_zipfile(io.BytesIO(data))


def collect_cftc_tff(fetcher: Fetcher, out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_dir = out_dir / "raw" / "cftc"
    rows: list[dict[str, Any]] = []
    year_status: dict[str, str] = {}

    for y in YEARS_MACRO:
        url = CFTC_TFF_URL.format(year=y)
        dest = raw_dir / f"fut_fin_txt_{y}.zip"
        ok, code, status = fetcher.fetch_to_file(url, dest, validator=_is_valid_zip, retries=2)
        year_status[str(y)] = f"{status} (http={code})"
        if not (ok and dest.exists()):
            continue
        with zipfile.ZipFile(dest) as zf:
            members = [n for n in zf.namelist() if n.lower().endswith((".txt", ".csv"))]
            if not members:
                year_status[str(y)] = "zip_no_txt"
                continue
            with zf.open(members[0]) as fh:
                reader = csv.DictReader(io.TextIOWrapper(fh, encoding="utf-8-sig", errors="replace"))
                for r in reader:
                    r = {k.strip(): (v.strip() if v else "") for k, v in r.items() if k}
                    name = r.get("Market_and_Exchange_Names", "")
                    code_m = r.get("CFTC_Contract_Market_Code", "")
                    up = name.upper()
                    tag = ""
                    if code_m == "13874A" or ("E-MINI S&P 500" in up and "MICRO" not in up and "CONSOLIDATED" not in up):
                        tag = "ES"
                    elif code_m == "209742" or ("NASDAQ" in up and "MINI" in up and "MICRO" not in up and "CONSOLIDATED" not in up):
                        tag = "NQ"
                    if not tag:
                        continue
                    as_of = r.get("Report_Date_as_YYYY-MM-DD", "")
                    if not as_of and r.get("As_of_Date_In_Form_YYMMDD"):
                        as_of = datetime.strptime(r["As_of_Date_In_Form_YYMMDD"], "%y%m%d").date().isoformat()
                    oi = _num(r.get("Open_Interest_All"))
                    rec: dict[str, Any] = {
                        "as_of_date": as_of,
                        "contract_tag": tag,
                        "cftc_contract_code": code_m,
                        "market_and_exchange_names": name,
                        "open_interest": int(oi) if oi is not None else "",
                    }
                    for cat, col in (
                        ("dealer", "Dealer"), ("asset_mgr", "Asset_Mgr"),
                        ("lev_money", "Lev_Money"), ("other_rept", "Other_Rept"),
                    ):
                        lg = _num(r.get(f"{col}_Positions_Long_All"))
                        sh = _num(r.get(f"{col}_Positions_Short_All"))
                        if lg is not None and sh is not None:
                            net = lg - sh
                            rec[f"{cat}_net"] = int(net)
                            rec[f"{cat}_net_pct_oi"] = round(net / oi, 6) if oi else ""
                        else:
                            rec[f"{cat}_net"], rec[f"{cat}_net_pct_oi"] = "", ""
                    rec["source_zip"] = dest.name
                    rec["signal_test_status"] = "collected_only_not_tested_no_exact_publish_ts"
                    rows.append(rec)

    rows.sort(key=lambda r: (r["as_of_date"], r["contract_tag"]))
    fields = [
        "as_of_date", "contract_tag", "cftc_contract_code", "market_and_exchange_names",
        "open_interest", "dealer_net", "dealer_net_pct_oi", "asset_mgr_net", "asset_mgr_net_pct_oi",
        "lev_money_net", "lev_money_net_pct_oi", "other_rept_net", "other_rept_net_pct_oi",
        "source_zip", "signal_test_status",
    ]
    _write_csv(out_dir / "cftc_tff_es_nq.csv", fields, rows)
    meta = {
        "source_url_pattern": CFTC_TFF_URL,
        "year_status": year_status,
        "rows_extracted": len(rows),
        "es_rows": sum(1 for r in rows if r["contract_tag"] == "ES"),
        "nq_rows": sum(1 for r in rows if r["contract_tag"] == "NQ"),
        "note": "As-of dates differ from release dates (typically Tuesday as-of, Friday 15:30 ET release, "
                "holiday/outage shifts). Excluded from trading signal tests absent exact publish timestamps.",
    }
    return rows, meta


def _strip_html(raw: bytes) -> str:
    txt = html_lib.unescape(raw.decode("utf-8", errors="replace"))
    txt = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", txt, flags=re.I | re.S)
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", txt)).strip()


def collect_fomc(
    fetcher: Fetcher, out_dir: Path, sessions: list[Session]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_dir = out_dir / "raw" / "fomc"
    idx_path = raw_dir / "fomccalendars.htm"
    ok, code, status = fetcher.fetch_to_file(
        FOMC_INDEX_URL, idx_path, validator=lambda b: b"monetary" in b.lower(), retries=2
    )
    if not (ok and idx_path.exists()):
        _write_csv(out_dir / "fomc_statements.csv", ["statement_date", "url"], [])
        return [], {"source_url": FOMC_INDEX_URL, "index_status": f"{status} (http={code})", "rows": 0}

    idx_html = idx_path.read_text(encoding="utf-8", errors="replace")
    found = sorted(set(re.findall(r"/newsevents/pressreleases/monetary(202[3-6]\d{4})a\.htm", idx_html, re.I)))
    open_times = [s.open_ts for s in sessions]
    rows: list[dict[str, Any]] = []
    verified_time = 0

    for ymd in found:
        sd = datetime.strptime(ymd, "%Y%m%d").date()
        rel_path = f"/newsevents/pressreleases/monetary{ymd}a.htm"
        url = FOMC_BASE_URL + rel_path
        page_path = raw_dir / f"monetary{ymd}a.htm"
        p_ok, _, p_status = fetcher.fetch_to_file(
            url, page_path, validator=lambda b: b"federal reserve" in b.lower(), retries=1
        )
        hh, mm, time_src, date_ok = 14, 0, "default_1400_et", False
        if p_ok and page_path.exists():
            plain = _strip_html(page_path.read_bytes())
            dm = re.search(
                r"\b(January|February|March|April|May|June|July|August|September|October|November|December)"
                r"\s+(\d{1,2}),\s*(202[3-6])\b", plain
            )
            if dm:
                p_date = date(int(dm.group(3)), MONTHS[dm.group(1).lower()], int(dm.group(2)))
                date_ok = p_date == sd
            tm = re.search(r"For release at\s+(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)", plain, re.I)
            if tm:
                h, mn, ap = int(tm.group(1)), int(tm.group(2)), tm.group(3).lower().replace(".", "")
                hh = (h % 12) + (12 if ap == "pm" else 0)
                mm, time_src = mn, "page_parsed"
                verified_time += 1
            elif "immediate release" in plain.lower():
                time_src = "immediate_default_1400_et"

        ts_ny = ny_dt(sd.year, sd.month, sd.day, hh, mm)
        ts_ist = ts_ny.astimezone(IST)
        pos = bisect.bisect_right(open_times, ts_ist)
        rec: dict[str, Any] = {
            "statement_date": sd.isoformat(),
            "release_ts_ny": ts_ny.isoformat(),
            "release_ts_ist": ts_ist.isoformat(),
            "release_ts_utc": ts_ny.astimezone(timezone.utc).isoformat(),
            "time_source": time_src,
            "date_verified": date_ok,
            "page_status": p_status,
            "url": url,
            "first_nse_open_date": "",
            "first_nse_open_ts_ist": "",
            "hours_to_nse_open": "",
            "next_open_gap_ret": "",
            "next_open_intraday_ret": "",
            "next_open_cc_ret": "",
        }
        if pos < len(sessions):
            ns = sessions[pos]
            rec.update({
                "first_nse_open_date": ns.trade_date.isoformat(),
                "first_nse_open_ts_ist": ns.open_ts.isoformat(),
                "hours_to_nse_open": round((ns.open_ts - ts_ist).total_seconds() / 3600.0, 2),
                "next_open_gap_ret": round(ns.gap_ret, 6) if ns.gap_ret is not None else "",
                "next_open_intraday_ret": round(ns.intraday_ret, 6) if ns.intraday_ret is not None else "",
                "next_open_cc_ret": round(ns.cc_ret, 6) if ns.cc_ret is not None else "",
            })
        rows.append(rec)

    fields = [
        "statement_date", "release_ts_ny", "release_ts_ist", "release_ts_utc", "time_source",
        "date_verified", "page_status", "url", "first_nse_open_date", "first_nse_open_ts_ist",
        "hours_to_nse_open", "next_open_gap_ret", "next_open_intraday_ret", "next_open_cc_ret",
    ]
    _write_csv(out_dir / "fomc_statements.csv", fields, rows)
    meta = {
        "source_url": FOMC_INDEX_URL,
        "index_status": f"{status} (http={code})",
        "statements_found_2023_2026": len(rows),
        "times_parsed_from_pages": verified_time,
        "matched_to_nse_open": sum(1 for r in rows if r["first_nse_open_date"]),
        "note": "America/New_York DST-aware; regular statements 14:00 ET. Matched to first strictly later NSE open.",
    }
    return rows, meta


def collect_treasury(fetcher: Fetcher, out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_dir = out_dir / "raw" / "treasury"
    by_date: dict[str, dict[str, Any]] = {}
    year_status: dict[str, str] = {}

    for y in YEARS_MACRO:
        url = TREASURY_XML_URL.format(year=y)
        dest = raw_dir / f"daily_treasury_yield_curve_{y}.xml"
        ok, code, status = fetcher.fetch_to_file(
            url, dest, validator=lambda b: b"NEW_DATE" in b and b"<feed" in b[:2048].lower(), retries=2
        )
        year_status[str(y)] = f"{status} (http={code})"
        if not (ok and dest.exists()):
            continue
        root = ET.fromstring(dest.read_bytes())
        for elem in root.iter():
            if elem.tag.rsplit("}", 1)[-1] != "properties":
                continue
            vals = {c.tag.rsplit("}", 1)[-1]: (c.text or "").strip() for c in elem}
            nd = vals.get("NEW_DATE", "")[:10]
            if not nd:
                continue
            y3m, y30 = _num(vals.get("BC_3MONTH")), _num(vals.get("BC_30YEAR"))
            y2, y10 = _num(vals.get("BC_2YEAR")), _num(vals.get("BC_10YEAR"))
            by_date[nd] = {
                "date": nd,
                "bc_3month": y3m if y3m is not None else "",
                "bc_2year": y2 if y2 is not None else "",
                "bc_10year": y10 if y10 is not None else "",
                "bc_30year": y30 if y30 is not None else "",
                "slope_10y_2y": round(y10 - y2, 4) if y10 is not None and y2 is not None else "",
            }

    rows = [by_date[k] for k in sorted(by_date)]
    _write_csv(
        out_dir / "treasury_yield_curve.csv",
        ["date", "bc_3month", "bc_2year", "bc_10year", "bc_30year", "slope_10y_2y"],
        rows,
    )
    meta = {
        "source_url_pattern": TREASURY_XML_URL,
        "year_status": year_status,
        "rows": len(rows),
        "note": "Published US EOD (no intraday timestamp in XML); collected only with provenance.",
    }
    return rows, meta


def collect_broad_dollar(fetcher: Fetcher, out_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    dest = out_dir.parent / "provider_samples" / "FRB_h10_xml.zip"
    if dest.is_file() and zipfile.is_zipfile(dest):
        ok, code, status = True, None, "cached_official_archive"
    else:
        ok, code, status = fetcher.fetch_to_file(
            H10_XML_URL, dest, validator=lambda b: b.startswith(b"PK"), retries=2,
        )
    rows: list[dict[str, Any]] = []
    if ok and dest.exists():
        with zipfile.ZipFile(dest) as archive, archive.open("H10_data.xml") as source:
            for _, series in ET.iterparse(source, events=("end",)):
                if series.tag.rsplit("}", 1)[-1] != "Series":
                    continue
                if series.get("SERIES_NAME") != "JRXWTFB_N.B":
                    series.clear()
                    continue
                for observation in series:
                    d_str = observation.get("TIME_PERIOD", "")
                    val = _num(observation.get("OBS_VALUE"))
                    if val is None or d_str < "2022-01-01":
                        continue
                    od = date.fromisoformat(d_str)
                    avail_d = od + timedelta(days=8 - od.weekday())
                    revised = "2026-11-01" <= d_str <= "2026-12-04"
                    if revised:
                        avail_d = max(avail_d, date(2026, 12, 9))
                    rows.append({
                        "obs_date": d_str,
                        "dtwexbgs": val,
                        "conservative_avail_ts_ny": ny_dt(avail_d.year, avail_d.month, avail_d.day, 16, 15).isoformat(),
                        "dec_2026_correction_window": revised,
                        "proxy_note": "Fed nominal broad USD index, a daily proxy for dollar conditions",
                    })
                break
    _write_csv(
        out_dir / "us_broad_dollar.csv",
        ["obs_date", "dtwexbgs", "conservative_avail_ts_ny", "dec_2026_correction_window", "proxy_note"],
        rows,
    )
    meta = {
        "source_url": H10_XML_URL,
        "status": f"{status} (http={code})",
        "h10_fallback_probe": None,
        "rows_2022_plus": len(rows),
        "note": "Broad dollar proxy (NOT ICE DXY). H.10 releases prior week's daily values Mondays 16:15 ET "
                "(holiday shifts); Dec 2026 official corrections noted. Conservative Tue 16:15 ET lag logged; untested.",
    }
    return rows, meta


def check_bls_status(fetcher: Fetcher, out_dir: Path) -> dict[str, Any]:
    dest = out_dir / "raw" / "bls" / "cu_index.htm"
    ok, code, status = fetcher.fetch_to_file(BLS_ARCHIVE_URL, dest, retries=0, skip_permanent=False)
    return {
        "source_url": BLS_ARCHIVE_URL,
        "available": ok,
        "http_code": code,
        "status": "unavailable_403" if code == 403 else status,
        "note": "Logged only; no credentials or circumvention attempted.",
    }


def _stats_bps(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean_bps": None, "median_bps": None, "std_bps": None, "abs_mean_bps": None}
    bps = [v * 10_000.0 for v in vals]
    return {
        "n": len(bps),
        "mean_bps": round(statistics.mean(bps), 2),
        "median_bps": round(statistics.median(bps), 2),
        "std_bps": round(statistics.stdev(bps), 2) if len(bps) >= 2 else None,
        "abs_mean_bps": round(statistics.mean(abs(x) for x in bps), 2),
    }


def run_fomc_diagnostic(
    fomc_rows: list[dict[str, Any]], sessions: list[Session], out_dir: Path, event_name: str = "fomc"
) -> dict[str, Any]:
    event_dates = {r["first_nse_open_date"] for r in fomc_rows if r["first_nse_open_date"]}
    sess_by_date = {s.trade_date.isoformat(): s for s in sessions}
    controls_by_yw: dict[tuple[int, str], list[float]] = {}
    for s in sessions:
        if s.trade_date.isoformat() not in event_dates and s.gap_ret is not None:
            controls_by_yw.setdefault((s.year, s.weekday), []).append(s.gap_ret)

    ev_gaps: list[float] = []
    matched_yw: set[tuple[int, str]] = set()
    diag_rows: list[dict[str, Any]] = []
    for r in fomc_rows:
        ed = r["first_nse_open_date"]
        s = sess_by_date.get(ed)
        if not s or s.gap_ret is None:
            continue
        matched_yw.add((s.year, s.weekday))
        ctrls = controls_by_yw.get((s.year, s.weekday), [])
        cs = _stats_bps(ctrls)
        ev_gaps.append(s.gap_ret)
        diag_rows.append({
            "statement_date": r["statement_date"],
            "first_nse_open_date": ed,
            "year": s.year,
            "weekday": s.weekday,
            "event_gap_bps": round(s.gap_ret * 10_000.0, 2),
            "ctrl_n": cs["n"],
            "ctrl_mean_gap_bps": cs["mean_bps"],
            "ctrl_std_gap_bps": cs["std_bps"],
            "ctrl_abs_mean_gap_bps": cs["abs_mean_bps"],
        })

    unique_ctrls = [g for yw in sorted(matched_yw) for g in controls_by_yw.get(yw, [])]
    _write_csv(
        out_dir / f"diagnostic_events_{event_name}.csv",
        ["statement_date", "first_nse_open_date", "year", "weekday", "event_gap_bps",
         "ctrl_n", "ctrl_mean_gap_bps", "ctrl_std_gap_bps", "ctrl_abs_mean_gap_bps"],
        diag_rows,
    )
    es, cs = _stats_bps(ev_gaps), _stats_bps(unique_ctrls)
    return {
        "event": es,
        "same_year_weekday_controls": cs,
        "diff_mean_bps": round(es["mean_bps"] - cs["mean_bps"], 2) if es["mean_bps"] is not None and cs["mean_bps"] is not None else None,
        "diff_abs_mean_bps": round(es["abs_mean_bps"] - cs["abs_mean_bps"], 2) if es["abs_mean_bps"] is not None and cs["abs_mean_bps"] is not None else None,
        "vol_ratio": round(es["std_bps"] / cs["std_bps"], 3) if es["std_bps"] and cs["std_bps"] else None,
        "note": "Modest descriptive diagnostic only (raw NIFTYBEES next-open gap, no costs/stops/sizing).",
    }


def run_fii_diagnostic(fii_rows: list[dict[str, Any]], out_dir: Path, phase: str) -> dict[str, Any]:
    buckets: dict[str, dict[str, list[float]]] = {
        "fii_net_pos": {"lag1": [], "lag2": []},
        "fii_net_neg_or_zero": {"lag1": [], "lag2": []},
    }
    for r in fii_rows:
        key = "fii_net_pos" if r["fii_fut_idx_net"] > 0 else "fii_net_neg_or_zero"
        for lag in ("lag1", "lag2"):
            v = _num(r.get(f"next_open_{lag}_gap_ret"))
            if v is not None:
                buckets[key][lag].append(v)

    summary_rows = []
    out: dict[str, Any] = {"phase": phase, "pilot_warning": phase == "quick", "regimes": {}}
    for key, lags in buckets.items():
        s1, s2 = _stats_bps(lags["lag1"]), _stats_bps(lags["lag2"])
        out["regimes"][key] = {"lag1_next_open": s1, "lag2_extra_session": s2}
        summary_rows.append({
            "regime": key, "n_lag1": s1["n"], "lag1_mean_bps": s1["mean_bps"],
            "lag1_std_bps": s1["std_bps"], "n_lag2": s2["n"],
            "lag2_mean_bps": s2["mean_bps"], "lag2_std_bps": s2["std_bps"],
        })
    _write_csv(
        out_dir / "diagnostic_fii_positioning.csv",
        ["regime", "n_lag1", "lag1_mean_bps", "lag1_std_bps", "n_lag2", "lag2_mean_bps", "lag2_std_bps"],
        summary_rows,
    )
    return out


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    s = report["sources"]
    fd, pd = report["diagnostics"]["fomc_next_open"], report["diagnostics"]["fii_positioning"]
    lines = [
        "# Indian ICT Wide Public Inputs Report",
        "",
        f"- Generated (UTC): `{report['generated_utc']}` | Phase: `{report['phase']}` | HTTP requests made: `{report['requests_made']}`",
        f"- Benchmark: `{report['benchmark']['path']}` ({report['benchmark']['sessions']} NSE sessions, {report['benchmark']['start']} to {report['benchmark']['end']}, TZ `Asia/Kolkata` +05:30)",
        "",
        "## Source Summary & Coverage",
        "",
        f"- **NSE Participant OI (`nse_fii_participant_oi.csv`)**: `{s['nse_fao']['source_url_pattern']}` | valid={s['nse_fao']['counts']['valid']}, attempted={s['nse_fao']['counts']['attempted']}, missing/invalid={s['nse_fao']['counts']['missing_or_invalid']}, by_year={s['nse_fao']['valid_by_year']}. {s['nse_fao']['note']}",
        f"- **CFTC TFF ES/NQ (`cftc_tff_es_nq.csv`)**: `{s['cftc_tff']['source_url_pattern']}` | rows={s['cftc_tff']['rows_extracted']} (ES={s['cftc_tff']['es_rows']}, NQ={s['cftc_tff']['nq_rows']}). Status={s['cftc_tff']['year_status']}. {s['cftc_tff']['note']}",
        f"- **FOMC Statements (`fomc_statements.csv`)**: `{s['fomc']['source_url']}` | found={s['fomc'].get('statements_found_2023_2026', 0)}, times_parsed={s['fomc'].get('times_parsed_from_pages', 0)}, matched={s['fomc'].get('matched_to_nse_open', 0)}. Index={s['fomc']['index_status']}.",
        f"- **US Treasury Daily Yield Curve (`treasury_yield_curve.csv`)**: `{s['treasury']['source_url_pattern']}` | rows={s['treasury']['rows']}. Status={s['treasury']['year_status']}.",
        f"- **Fed Broad Dollar Proxy (`us_broad_dollar.csv`)**: `{s['broad_dollar']['source_url']}` | rows={s['broad_dollar']['rows_2022_plus']}. Status={s['broad_dollar']['status']}. {s['broad_dollar']['note']}",
        f"- **BLS Archive Host**: `{s['bls']['source_url']}` | status=`{s['bls']['status']}`, http=`{s['bls']['http_code']}`.",
        "",
        "## Lightweight Initial Diagnostics (NOT Canonical Strategies)",
        "",
        f"- **FOMC first later NSE open gap** (`event` n={fd['event']['n']}, mean={fd['event']['mean_bps']} bps, std={fd['event']['std_bps']} bps, |mean|={fd['event']['abs_mean_bps']} bps) vs **unique same-year same-weekday non-event controls** (n={fd['same_year_weekday_controls']['n']}, mean={fd['same_year_weekday_controls']['mean_bps']} bps, std={fd['same_year_weekday_controls']['std_bps']} bps, |mean|={fd['same_year_weekday_controls']['abs_mean_bps']} bps); diff_mean={fd['diff_mean_bps']} bps, diff_|mean|={fd['diff_abs_mean_bps']} bps, vol_ratio={fd['vol_ratio']}.",
        f"- **FII Index-Futures OI Positioning ({pd['phase']} sample; pilot_warning={pd['pilot_warning']})**:",
        *[
            f"  - `{k}`: lag1 n={v['lag1_next_open']['n']} mean={v['lag1_next_open']['mean_bps']} bps std={v['lag1_next_open']['std_bps']} bps; "
            f"lag2 n={v['lag2_extra_session']['n']} mean={v['lag2_extra_session']['mean_bps']} bps std={v['lag2_extra_session']['std_bps']} bps"
            for k, v in pd["regimes"].items()
        ],
        "",
        "## Diagnostic vs Canonical Strategy Scope",
        "",
        "- Measures raw descriptive NIFTYBEES next-open overnight gap returns and dispersion only (zero fees, slippage, intraday stops/targets, sizing, or optimization).",
        "- CFTC TFF, US Treasury yields, and Broad Dollar DTWEXBGS are collected and validated with provenance/lag notes ONLY — excluded from signal testing absent exact publish timestamps.",
        "- No existing backtest databases were read or modified.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect public external inputs for the NSE ICT study.")
    ap.add_argument("--out", default="output/indian_ict_overnight/external_data", help="Base output directory.")
    ap.add_argument("--phase", choices=("quick", "full"), required=True, help="quick pilot or full resume.")
    ap.add_argument("--benchmark", default="indian_data/hourly_1h/NIFTYBEES.csv", help="Local NIFTYBEES hourly CSV.")
    ap.add_argument("--min-gap", type=float, default=1.0, help="Seconds between HTTP requests.")
    ap.add_argument("--timeout", type=int, default=20, help="HTTP timeout in seconds.")
    args = ap.parse_args()

    out_dir = Path(args.out) / "public"
    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = load_sessions(Path(args.benchmark))
    fetcher = Fetcher(out_dir / "checkpoint.json", min_gap=args.min_gap, timeout=args.timeout)

    nse_rows, nse_meta = collect_nse_fao(fetcher, out_dir, sessions, args.phase)
    _, cftc_meta = collect_cftc_tff(fetcher, out_dir)
    fomc_rows, fomc_meta = collect_fomc(fetcher, out_dir, sessions)
    _, tsy_meta = collect_treasury(fetcher, out_dir)
    _, usd_meta = collect_broad_dollar(fetcher, out_dir)
    bls_meta = check_bls_status(fetcher, out_dir)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "phase": args.phase,
        "requests_made": fetcher.requests_made,
        "benchmark": {
            "path": str(args.benchmark),
            "sessions": len(sessions),
            "start": sessions[0].trade_date.isoformat() if sessions else None,
            "end": sessions[-1].trade_date.isoformat() if sessions else None,
            "timezone": "Asia/Kolkata (+05:30)",
        },
        "sources": {
            "nse_fao": nse_meta, "cftc_tff": cftc_meta, "fomc": fomc_meta,
            "treasury": tsy_meta, "broad_dollar": usd_meta, "bls": bls_meta,
        },
        "diagnostics": {
            "fomc_next_open": run_fomc_diagnostic(fomc_rows, sessions, out_dir),
            "fii_positioning": run_fii_diagnostic(nse_rows, out_dir, args.phase),
        },
    }
    _write_json(out_dir / "public_inputs_report.json", report)
    _write_markdown(out_dir / "public_inputs_report.md", report)
    print(f"Wrote public inputs and report to {out_dir} (requests_made={fetcher.requests_made})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

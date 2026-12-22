#!/usr/bin/env python3
"""Read-only, live-writer-safe stdlib review CLI for Indian ICT/SMC research outputs.

Reads SQLite WAL results produced by ``indian_ict_wide_run.py`` (plus optional
``indian_ict_wide_pipeline.py`` sidecars and ``experiments/indian_ict_wide_catalog.csv``)
and atomically writes ``findings.md`` and structured CSVs under ``<out>/findings/``.

Key disclosures enforced in every output:
- 2023/2024 are historical discovery/selection folds.
- 2025 (validation) and 2026 (latest local data) have been examined previously in
  this workspace; there is NO independent out-of-sample holdout.
- Historical backtest metrics are net of modeled fees/slippage only; no real or
  future live results are projected or extrapolated.
- Not all source recipes are standalone executable strategies: the 97-file catalog
  maps directly testable families, proxies, six overlay families, course notes,
  duplicates, and blocked concepts with missing canonical inputs.
- Sector (as-of Nifty500 ``industry.csv``), flagged security (PCA/IPO/other), and
  fund/ETF cohorts are kept strictly descriptive.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import tempfile
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


# ---------------------------------------------------------------------------
# Constants aligned with indian_ict_wide_run.py
# ---------------------------------------------------------------------------

REVIEW_VERSION = "1.0.0"
INITIAL_CAPITAL = 1_000_000.0
DEFAULT_PARTICIPATION = 0.01

SELECTION_YEARS = (2023, 2024)
VALIDATION_YEARS = (2025,)
EXAMINED_LATEST_YEARS = (2026,)
DEFAULT_YEARS = (2023, 2024, 2025, 2026)

FOLD_ROLES: Dict[int, str] = {
    2023: "selection",
    2024: "selection",
    2025: "validation",
    2026: "examined_latest",
}

SIDE_LABELS: Dict[int, str] = {
    0: "long",
    1: "short",
    2: "long_short",
}

CORE_PAIRED_COSTS_BPS = (5.0, 10.0)
EXTENDED_COSTS_BPS = (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)

EXPECTED_TABLES = (
    "meta",
    "families",
    "book_catalog",
    "panel_stats",
    "cohorts",
    "evaluations",
    "freezes",
    "freeze_entries",
)

STAGE_ORDER = (
    "A_core",
    "B_categories",
    "C_variants",
    "D_sensitivity",
    "E_frozen_replay",
    "F_deeper_selection",
)

STAGE_PRIORITY: Dict[str, int] = {
    "E_frozen_replay": 0,
    "D_sensitivity": 1,
    "A_core": 2,
    "B_categories": 3,
    "C_variants": 4,
    "F_deeper_selection": 5,
}

BLOCKED_STATUSES = {
    "blocked",
    "blocked_missing_metadata",
    "overlay_only",
    "zero_stocks",
    "sparse_skipped",
}

DEFAULT_TIMEOUT_BY_SLEEVE_TF: Dict[Tuple[str, str], int] = {
    ("intraday", "1h"): 0,
    ("intraday", "2h"): 0,
    ("delivery", "1h"): 35,
    ("delivery", "2h"): 20,
    ("delivery", "1d"): 20,
    ("weekly", "1w"): 12,
}

CORE_PARAM_DEFAULTS: Dict[str, Dict[str, float]] = {
    "intraday": {
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": 0.002,
        "max_stop": 0.08,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": 3.0,
        "timeout": 0.0,
        "be_mode": 0.0,
        "be_speed": 0.0,
        "be_volume": 0.0,
        "be_offset": 0.0,
        "be_candle": 0.0,
        "partial": 1.0,
        "trail_mode": 0.0,
        "trail_atr": 0.0,
        "sma": 0.0,
        "polarity": 0.0,
        "room": 0.0,
        "mkt_trend": 0.0,
        "max_mkt_dd": 0.0,
        "min_breadth": 0.0,
        "max_breadth": 0.0,
        "slots": 10.0,
        "max_weight": 0.15,
        "risk": 0.005,
        "max_new_day": 5.0,
    },
    "delivery": {
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": 0.005,
        "max_stop": 0.20,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": 5.0,
        "timeout": 20.0,
        "be_mode": 0.0,
        "be_speed": 0.0,
        "be_volume": 0.0,
        "be_offset": 0.0,
        "be_candle": 0.0,
        "partial": 1.0,
        "trail_mode": 0.0,
        "trail_atr": 0.0,
        "sma": 0.0,
        "polarity": 0.0,
        "room": 0.0,
        "mkt_trend": 0.0,
        "max_mkt_dd": 0.0,
        "min_breadth": 0.0,
        "max_breadth": 0.0,
        "slots": 10.0,
        "max_weight": 0.15,
        "risk": 0.005,
        "max_new_day": 5.0,
    },
    "weekly": {
        "atr_buffer": 0.0,
        "stop_buffer_pct": 0.0,
        "min_stop": 0.01,
        "max_stop": 0.30,
        "tp1": 2.0,
        "tp2": 0.0,
        "entry_expiry": 2.0,
        "timeout": 12.0,
        "be_mode": 0.0,
        "be_speed": 0.0,
        "be_volume": 0.0,
        "be_offset": 0.0,
        "be_candle": 0.0,
        "partial": 1.0,
        "trail_mode": 0.0,
        "trail_atr": 0.0,
        "sma": 0.0,
        "polarity": 0.0,
        "room": 0.0,
        "mkt_trend": 0.0,
        "max_mkt_dd": 0.0,
        "min_breadth": 0.0,
        "max_breadth": 0.0,
        "slots": 10.0,
        "max_weight": 0.15,
        "risk": 0.005,
        "max_new_day": 5.0,
    },
}

# Known canonical-to-proxy mappings (augmented dynamically from catalog CSV).
KNOWN_CANONICAL_PROXIES: Dict[str, List[str]] = {
    "news_macro_events_canonical": [],
    "london_ny_reversal_canonical": ["nse_early_reversal", "nse_late_reversal", "killzone_time_overlay"],
    "silver_bullet_canonical": ["silver_bullet_nse"],
    "es_nq_smt_canonical": ["smt_niftybees", "rs_nifty_proxy"],
}

KNOWN_CONTROL_TARGETS: Dict[str, str] = {
    "ctrl_raw_ob": "order_block",
}

QUICK_MAX_MD_ROWS = 15
FULL_MAX_MD_ROWS = 30
QUICK_CSV_LINE_COUNT_MAX_BYTES = 5 * 1024 * 1024
FULL_CSV_LINE_COUNT_MAX_BYTES = 128 * 1024 * 1024
QUICK_OPTIONAL_DB_COUNT_MAX_BYTES = 200 * 1024 * 1024
JSON_PARSE_MAX_BYTES = 5 * 1024 * 1024
QUICK_DETAIL_CSV_ROW_CAP = 50_000


# ---------------------------------------------------------------------------
# Safe value, formatting, stats, and atomic IO helpers
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str) and not val.strip():
        return None
    try:
        out = float(val)
    except Exception:
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _safe_int(val: Any, default: Optional[int] = None) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    f = _safe_float(val)
    if f is None:
        return default
    try:
        return int(round(f))
    except Exception:
        return default


def _safe_json_loads(raw: Any, default: Any = None) -> Any:
    if raw is None:
        return default
    if isinstance(raw, (dict, list)):
        return raw
    txt = str(raw).strip()
    if not txt:
        return default
    try:
        return json.loads(txt)
    except Exception:
        return default


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _round_cost(val: Any) -> Optional[float]:
    f = _safe_float(val)
    if f is None:
        return None
    return round(f, 6)


def _round_part(val: Any) -> Optional[float]:
    f = _safe_float(val)
    if f is None:
        return None
    return round(f, 8)


def _fmt_num(val: Any, digits: int = 2, suffix: str = "") -> str:
    f = _safe_float(val)
    if f is None:
        return "NA"
    return f"{f:.{digits}f}{suffix}"


def _fmt_int(val: Any) -> str:
    i = _safe_int(val)
    if i is None:
        return "NA"
    return f"{i}"


def _md_escape(val: Any) -> str:
    if val is None:
        return ""
    return str(val).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return None
    return float(sum(clean) / len(clean))


def _median_or_none(vals: Sequence[float]) -> Optional[float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return None
    return float(statistics.median(clean))


def _percentile(sorted_vals: Sequence[float], q: float) -> Optional[float]:
    n = len(sorted_vals)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _iqr_str(vals: Sequence[float], digits: int = 2) -> str:
    clean = sorted(v for v in vals if math.isfinite(v))
    if not clean:
        return "NA"
    q25 = _percentile(clean, 0.25)
    q75 = _percentile(clean, 0.75)
    if q25 is None or q75 is None:
        return "NA"
    return f"[{q25:.{digits}f}, {q75:.{digits}f}]"


def _pct_pos(vals: Sequence[float]) -> Optional[float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return None
    return 100.0 * float(sum(1 for v in clean if v > 0.0)) / float(len(clean))


def _trade_floor_for_sleeve(sleeve: str) -> int:
    sl = str(sleeve).strip().lower()
    if sl == "intraday":
        return 20
    if sl == "weekly":
        return 6
    return 10


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    count = 0
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(list(fieldnames))
            for row in rows:
                writer.writerow(["" if row.get(col) is None else row.get(col) for col in fieldnames])
                count += 1
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                pass
        os.replace(tmp_path, path)
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise
    return count


def _csv_val_round(val: Any, digits: int = 4) -> Any:
    f = _safe_float(val)
    if f is None:
        return ""
    return round(f, digits)


def _compact_params(
    params_raw: Any,
    sleeve: str,
    tf: str,
    entry_policy: Optional[int] = None,
    participation: Optional[float] = None,
) -> str:
    params = _safe_json_loads(params_raw, {})
    if not isinstance(params, dict) or not params:
        return "NA"
    base = CORE_PARAM_DEFAULTS.get(str(sleeve).lower(), CORE_PARAM_DEFAULTS["delivery"])
    default_to = DEFAULT_TIMEOUT_BY_SLEEVE_TF.get((str(sleeve).lower(), str(tf)), base.get("timeout", 20.0))

    parts: List[str] = []

    def _diff(key: str, ref: float) -> bool:
        v = _safe_float(params.get(key))
        return v is not None and abs(v - ref) > 1e-9

    tp1 = _safe_float(params.get("tp1"))
    tp2 = _safe_float(params.get("tp2"))
    partial = _safe_float(params.get("partial"))
    if tp1 is not None:
        if tp2 is not None and tp2 > 0.0:
            p_txt = f"/{partial:g}" if partial is not None else ""
            parts.append(f"tp={tp1:g}/{tp2:g}{p_txt}")
        else:
            parts.append(f"tp={tp1:g}")

    to_val = _safe_float(params.get("timeout"))
    if to_val is not None and (abs(to_val - default_to) > 1e-9 or to_val > 0.0):
        parts.append(f"to={int(round(to_val))}")

    exp_val = _safe_float(params.get("entry_expiry"))
    if exp_val is not None and _diff("entry_expiry", base["entry_expiry"]):
        parts.append(f"exp={int(round(exp_val))}")

    if _diff("atr_buffer", 0.0):
        parts.append(f"abuf={_safe_float(params['atr_buffer']):g}")
    if _diff("stop_buffer_pct", 0.0):
        parts.append(f"sbuf={_safe_float(params['stop_buffer_pct']):g}")
    if _diff("be_mode", 0.0):
        be_off = _safe_float(params.get("be_offset")) or 0.0
        parts.append(f"be={int(round(_safe_float(params['be_mode']) or 0))}(+{be_off:g})" if be_off else f"be={int(round(_safe_float(params['be_mode']) or 0))}")
    if _diff("trail_mode", 0.0):
        t_atr = _safe_float(params.get("trail_atr")) or 0.0
        parts.append(f"tr={int(round(_safe_float(params['trail_mode']) or 0))}({t_atr:g})")

    slots = _safe_float(params.get("slots"))
    max_w = _safe_float(params.get("max_weight"))
    risk = _safe_float(params.get("risk"))
    if any(_diff(k, base[k]) for k in ("slots", "max_weight", "risk", "max_new_day")):
        s_txt = f"{int(round(slots))}" if slots is not None else "?"
        w_txt = f"{max_w:g}" if max_w is not None else "?"
        r_txt = f"{risk:g}" if risk is not None else "?"
        parts.append(f"sz={s_txt}/{w_txt}/{r_txt}")

    if _diff("mkt_trend", 0.0):
        parts.append(f"mt={int(round(_safe_float(params['mkt_trend']) or 0))}")
    if _diff("max_mkt_dd", 0.0):
        parts.append(f"mdd={_safe_float(params['max_mkt_dd']):g}")
    if _diff("min_breadth", 0.0):
        parts.append(f"br>={_safe_float(params['min_breadth']):g}")
    if _diff("max_breadth", 0.0):
        parts.append(f"br<={_safe_float(params['max_breadth']):g}")

    if entry_policy is not None and entry_policy != 0:
        parts.append(f"ep={entry_policy}")
    p_f = _safe_float(participation)
    if p_f is not None and abs(p_f - DEFAULT_PARTICIPATION) > 1e-9:
        parts.append(f"part={p_f:g}")

    if not parts:
        return "core"
    if len(parts) <= 1 and parts[0].startswith("tp="):
        return f"core({parts[0]})"
    return ",".join(parts)


def _fmt_regime_cell(
    bull_ret: Any,
    bear_ret: Any,
    neut_ret: Any,
    bull_days: Any = None,
    bear_days: Any = None,
    neut_days: Any = None,
) -> str:
    b_d = _safe_int(bull_days, None)
    r_d = _safe_int(bear_days, None)
    n_d = _safe_int(neut_days, None)
    segs: List[str] = []
    b_v = _safe_float(bull_ret)
    r_v = _safe_float(bear_ret)
    n_v = _safe_float(neut_ret)
    if b_v is not None and (b_d is None or b_d > 0):
        segs.append(f"B:{b_v:.1f}%")
    if r_v is not None and (r_d is None or r_d > 0):
        segs.append(f"D:{r_v:.1f}%")
    if n_v is not None and (n_d is None or n_d > 0):
        segs.append(f"N:{n_v:.1f}%")
    return " ".join(segs) if segs else "NA"


# ---------------------------------------------------------------------------
# Read-only live-writer-safe SQLite helper
# ---------------------------------------------------------------------------

def _open_db_ro(db_path: Path, timeout_sec: float = 30.0) -> sqlite3.Connection:
    uri = db_path.resolve().as_uri() + "?mode=ro"
    last_err: Optional[Exception] = None
    for attempt in range(3):
        try:
            conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute(f"PRAGMA busy_timeout={int(timeout_sec * 1000)};")
            conn.execute("PRAGMA query_only=ON;")
            return conn
        except sqlite3.OperationalError as exc:
            last_err = exc
            time.sleep(0.25 * (attempt + 1))
    assert last_err is not None
    raise last_err


def _inspect_schema(conn: sqlite3.Connection) -> Dict[str, List[str]]:
    tables: Dict[str, List[str]] = {}
    rows = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    for r in rows:
        tname = str(r[0])
        try:
            cols = [str(c[1]) for c in conn.execute(f'PRAGMA table_info("{tname}")').fetchall()]
        except sqlite3.Error:
            cols = []
        tables[tname] = cols
    return tables


def _begin_snapshot(conn: sqlite3.Connection) -> bool:
    for attempt in range(3):
        try:
            conn.execute("BEGIN")
            # Force read snapshot acquisition now via harmless sqlite_master read.
            conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
            return True
        except sqlite3.OperationalError:
            time.sleep(0.2 * (attempt + 1))
    return False


def _end_snapshot(conn: sqlite3.Connection, active: bool) -> None:
    if not active:
        return
    try:
        conn.execute("ROLLBACK")
    except sqlite3.Error:
        pass


# ---------------------------------------------------------------------------
# Sidecar & catalog loaders (read-only, error tolerant)
# ---------------------------------------------------------------------------

def _load_sidecar_json(path: Path) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    if not path.exists() or not path.is_file():
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data, None
        return None, f"{path.name}: expected JSON object"
    except Exception as exc:
        return None, f"{path.name}: {type(exc).__name__}: {exc}"


def _verify_freeze_json(freeze_path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "exists": freeze_path.exists(),
        "path": str(freeze_path),
        "checksum_ok": False,
        "stored_sha256": "",
        "calc_sha256": "",
        "selection_years": [],
        "selection_cost_bps": None,
        "selection_category": "",
        "n_selected": None,
        "entries_len": 0,
        "error": "",
    }
    if not freeze_path.exists():
        return info
    try:
        data = json.loads(freeze_path.read_text(encoding="utf-8"))
        stored = str(data.get("sha256", ""))
        payload = {k: v for k, v in data.items() if k != "sha256"}
        calc = _sha256_text(_canonical_json(payload))
        entries = data.get("entries", [])
        info.update({
            "stored_sha256": stored,
            "calc_sha256": calc,
            "checksum_ok": bool(stored and stored == calc),
            "selection_years": list(data.get("selection_years", [])),
            "selection_cost_bps": _safe_float(data.get("selection_cost_bps")),
            "selection_category": str(data.get("selection_category", "")),
            "n_selected": _safe_int(data.get("n_selected")),
            "entries_len": len(entries) if isinstance(entries, list) else 0,
            "raw_data": data,
        })
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def _find_catalog_csv(out_dir: Path) -> Optional[Path]:
    script_dir = Path(__file__).resolve().parent
    candidates = (
        script_dir / "experiments" / "indian_ict_wide_catalog.csv",
        out_dir / "experiments" / "indian_ict_wide_catalog.csv",
        Path("experiments/indian_ict_wide_catalog.csv"),
    )
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _load_catalog(out_dir: Path, conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> Tuple[List[Dict[str, Any]], str]:
    cat_path = _find_catalog_csv(out_dir)
    if cat_path is not None:
        rows: List[Dict[str, Any]] = []
        try:
            with cat_path.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for r in reader:
                    rows.append({str(k).strip(): ("" if v is None else str(v).strip()) for k, v in r.items() if k is not None})
            return rows, str(cat_path)
        except Exception:
            pass
    if "book_catalog" in schema and "row_json" in schema["book_catalog"]:
        rows = []
        for (raw,) in conn.execute("SELECT row_json FROM book_catalog").fetchall():
            obj = _safe_json_loads(raw, None)
            if isinstance(obj, dict):
                rows.append({str(k): ("" if v is None else str(v)) for k, v in obj.items()})
        if rows:
            return rows, "sqlite:book_catalog"
    return [], "unavailable"


# ---------------------------------------------------------------------------
# Data loaders from SQLite snapshot
# ---------------------------------------------------------------------------

def _load_meta(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> Dict[str, str]:
    if "meta" not in schema:
        return {}
    return {str(r[0]): "" if r[1] is None else str(r[1]) for r in conn.execute("SELECT key, value FROM meta").fetchall()}


def _load_families(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    if "families" not in schema:
        return out
    cols = schema["families"]
    sel = [c for c in ("slug", "name", "status", "sources_json", "styles_json", "definition", "limitations") if c in cols]
    if "slug" not in sel:
        return out
    for r in conn.execute(f"SELECT {','.join(sel)} FROM families ORDER BY slug").fetchall():
        d = {c: r[c] for c in sel}
        slug = str(d["slug"])
        out[slug] = {
            "slug": slug,
            "name": str(d.get("name") or slug),
            "status": str(d.get("status") or "unknown").strip().lower(),
            "sources": _safe_json_loads(d.get("sources_json"), []),
            "styles": _safe_json_loads(d.get("styles_json"), []),
            "definition": str(d.get("definition") or ""),
            "limitations": str(d.get("limitations") or ""),
        }
    return out


def _load_panel_stats(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> List[Dict[str, Any]]:
    if "panel_stats" not in schema:
        return []
    return [dict(r) for r in conn.execute("SELECT * FROM panel_stats ORDER BY year, tf").fetchall()]


def _load_cohorts(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> List[Dict[str, Any]]:
    if "cohorts" not in schema:
        return []
    return [dict(r) for r in conn.execute("SELECT * FROM cohorts ORDER BY year, tf, cohort_group, category").fetchall()]


def _load_freeze_entries(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    freezes: List[Dict[str, Any]] = []
    entries: List[Dict[str, Any]] = []
    if "freezes" in schema:
        freezes = [dict(r) for r in conn.execute("SELECT * FROM freezes ORDER BY created_utc DESC").fetchall()]
    if "freeze_entries" in schema:
        entries = [dict(r) for r in conn.execute(
            "SELECT * FROM freeze_entries ORDER BY freeze_id, strategy, sleeve, tf, side_mode, rank"
        ).fetchall()]
    return freezes, entries


# ---------------------------------------------------------------------------
# Analysis 1: Stage Summary
# ---------------------------------------------------------------------------

def analyze_stage_summary(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> Dict[str, Any]:
    if "evaluations" not in schema:
        return {"rows": [], "totals": {}, "distinct_configs_ok": 0, "total_sim_ids": 0, "distinct_costs": [], "distinct_years": [], "distinct_tfs": [], "b_panels_ok": 0}
    ecols = set(schema["evaluations"])
    has_cost = "cost_bps" in ecols
    has_year = "year" in ecols
    has_tf = "tf" in ecols
    has_created = "created_utc" in ecols
    has_cat = "category" in ecols
    has_cfg = "config_id" in ecols
    has_strat = "strategy" in ecols

    sql = (
        "SELECT stage, status, COUNT(*) AS row_count"
        f", {'COUNT(DISTINCT strategy)' if has_strat else '0'} AS distinct_strategies"
        f", {'COUNT(DISTINCT config_id)' if has_cfg else '0'} AS distinct_configs"
        f", {'COUNT(DISTINCT category)' if has_cat else '0'} AS distinct_categories"
        f", {'COUNT(DISTINCT year)' if has_year else '0'} AS distinct_years"
        f", {'COUNT(DISTINCT tf)' if has_tf else '0'} AS distinct_tfs"
        f", {'MIN(created_utc)' if has_created else 'NULL'} AS min_created_utc"
        f", {'MAX(created_utc)' if has_created else 'NULL'} AS max_created_utc"
        " FROM evaluations GROUP BY stage, status"
        " ORDER BY stage, status"
    )
    rows = [dict(r) for r in conn.execute(sql).fetchall()]
    stage_rank = {s: i for i, s in enumerate(STAGE_ORDER)}
    rows.sort(key=lambda r: (stage_rank.get(str(r["stage"]), 99), str(r["stage"]), str(r["status"])))

    totals_by_stage: Dict[str, int] = defaultdict(int)
    totals_by_status: Dict[str, int] = defaultdict(int)
    total_rows = 0
    for r in rows:
        cnt = int(r["row_count"] or 0)
        totals_by_stage[str(r["stage"])] += cnt
        totals_by_status[str(r["status"])] += cnt
        total_rows += cnt

    distinct_configs_ok = 0
    if has_cfg:
        distinct_configs_ok = int(conn.execute("SELECT COUNT(DISTINCT config_id) FROM evaluations WHERE status='ok'").fetchone()[0] or 0)
    distinct_costs = [_round_cost(r[0]) for r in conn.execute(
        "SELECT DISTINCT cost_bps FROM evaluations WHERE cost_bps IS NOT NULL ORDER BY cost_bps"
    ).fetchall()] if has_cost else []
    distinct_costs = [c for c in distinct_costs if c is not None]
    distinct_years = [int(r[0]) for r in conn.execute(
        "SELECT DISTINCT year FROM evaluations WHERE year IS NOT NULL ORDER BY year"
    ).fetchall()] if has_year else []
    distinct_tfs = [str(r[0]) for r in conn.execute(
        "SELECT DISTINCT tf FROM evaluations WHERE tf IS NOT NULL ORDER BY tf"
    ).fetchall()] if has_tf else []

    b_panels_ok = 0
    if has_year and has_tf:
        b_panels_ok = int(conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT year, tf FROM evaluations WHERE stage='B_categories' AND status='ok')"
        ).fetchone()[0] or 0)

    return {
        "rows": rows,
        "total_rows": total_rows,
        "totals_by_stage": dict(totals_by_stage),
        "totals_by_status": dict(totals_by_status),
        "distinct_configs_ok": distinct_configs_ok,
        "distinct_costs": distinct_costs,
        "distinct_years": distinct_years,
        "distinct_tfs": distinct_tfs,
        "b_panels_ok": b_panels_ok,
    }


# ---------------------------------------------------------------------------
# Analysis 2: Exact Unobserved vs Blocked vs Tested/No-Trades Coverage
# ---------------------------------------------------------------------------

def analyze_coverage(
    conn: sqlite3.Connection,
    schema: Mapping[str, List[str]],
    families: Mapping[str, Dict[str, Any]],
    cohorts: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    fam_info: Dict[str, Dict[str, Any]] = {k: dict(v) for k, v in families.items()}
    cat_meta: Dict[str, Dict[str, Any]] = {}

    for c in cohorts:
        cat = str(c.get("category") or "")
        if not cat:
            continue
        sc = _safe_int(c.get("stock_count"), 0) or 0
        if cat not in cat_meta:
            cat_meta[cat] = {
                "category": cat,
                "cohort_group": str(c.get("cohort_group") or "unknown"),
                "cohort_label": str(c.get("cohort_label") or cat),
                "descriptive_only": int(_safe_int(c.get("descriptive_only"), 0) or 0),
                "min_stock_count": sc,
                "max_stock_count": sc,
                "panels_present": 1,
            }
        else:
            m = cat_meta[cat]
            m["min_stock_count"] = min(m["min_stock_count"], sc)
            m["max_stock_count"] = max(m["max_stock_count"], sc)
            m["panels_present"] += 1

    # Raw status aggregates per (strategy, category) and per (strategy, category, year, tf)
    pair_stats: Dict[Tuple[str, str], Dict[str, Any]] = {}
    cell_bucket_counts: Counter = Counter()
    cell_sub_counts: Counter = Counter()

    if "evaluations" in schema:
        sql = """
            SELECT strategy, family_status, category, cohort_group, descriptive_only,
                   status,
                   COUNT(*) AS n_rows,
                   SUM(CASE WHEN status='ok' AND COALESCE(trades, 0) > 0 THEN 1 ELSE 0 END) AS n_ok_pos,
                   SUM(CASE WHEN status='ok' AND COALESCE(trades, 0) = 0 THEN 1 ELSE 0 END) AS n_ok_zero,
                   SUM(CASE WHEN status='ok' THEN COALESCE(trades, 0) ELSE 0 END) AS sum_trades,
                   COUNT(DISTINCT year) AS n_years,
                   COUNT(DISTINCT tf) AS n_tfs,
                   MAX(stock_count) AS max_stocks
            FROM evaluations
            GROUP BY strategy, family_status, category, cohort_group, descriptive_only, status
        """
        for r in conn.execute(sql).fetchall():
            strat = str(r["strategy"] or "")
            cat = str(r["category"] or "")
            st = str(r["status"] or "")
            if strat and strat not in fam_info:
                fam_info[strat] = {
                    "slug": strat,
                    "name": strat,
                    "status": str(r["family_status"] or "unknown").lower(),
                    "styles": [],
                    "sources": [],
                    "definition": "",
                    "limitations": "",
                }
            if cat and cat not in cat_meta:
                sc = _safe_int(r["max_stocks"], 0) or 0
                cat_meta[cat] = {
                    "category": cat,
                    "cohort_group": str(r["cohort_group"] or "unknown"),
                    "cohort_label": cat,
                    "descriptive_only": int(_safe_int(r["descriptive_only"], 0) or 0),
                    "min_stock_count": sc,
                    "max_stock_count": sc,
                    "panels_present": 0,
                }
            ps = pair_stats.setdefault((strat, cat), {
                "total_rows": 0,
                "n_ok_pos_trades": 0,
                "n_ok_zero_trades": 0,
                "n_sparse_zero_signals": 0,
                "n_blocked": 0,
                "n_blocked_missing_metadata": 0,
                "n_overlay_only": 0,
                "n_zero_stocks": 0,
                "n_sparse_skipped": 0,
                "n_error": 0,
                "n_pending": 0,
                "n_other": 0,
                "sum_trades_ok": 0,
                "statuses": set(),
            })
            n_rows = int(r["n_rows"] or 0)
            ps["total_rows"] += n_rows
            ps["n_ok_pos_trades"] += int(r["n_ok_pos"] or 0)
            ps["n_ok_zero_trades"] += int(r["n_ok_zero"] or 0)
            ps["sum_trades_ok"] += int(r["sum_trades"] or 0)
            ps["statuses"].add(st)
            if st == "sparse_zero_signals":
                ps["n_sparse_zero_signals"] += n_rows
            elif st == "blocked":
                ps["n_blocked"] += n_rows
            elif st == "blocked_missing_metadata":
                ps["n_blocked_missing_metadata"] += n_rows
            elif st == "overlay_only":
                ps["n_overlay_only"] += n_rows
            elif st == "zero_stocks":
                ps["n_zero_stocks"] += n_rows
            elif st == "sparse_skipped":
                ps["n_sparse_skipped"] += n_rows
            elif st == "error":
                ps["n_error"] += n_rows
            elif st == "pending":
                ps["n_pending"] += n_rows
            elif st != "ok":
                ps["n_other"] += n_rows

        # Exact (strategy, category, year, tf) observed coverage breakdown
        yt_sql = """
            SELECT strategy, category, year, tf,
                   COUNT(*) AS n_rows,
                   SUM(CASE WHEN status='ok' AND COALESCE(trades, 0) > 0 THEN 1 ELSE 0 END) AS n_ok_pos,
                   SUM(CASE WHEN status='ok' AND COALESCE(trades, 0) = 0 THEN 1 ELSE 0 END) AS n_ok_zero,
                   SUM(CASE WHEN status='sparse_zero_signals' THEN 1 ELSE 0 END) AS n_szs,
                   SUM(CASE WHEN status IN ('blocked','blocked_missing_metadata','overlay_only','zero_stocks','sparse_skipped') THEN 1 ELSE 0 END) AS n_blk,
                   SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS n_err
            FROM evaluations
            GROUP BY strategy, category, year, tf
        """
        for r in conn.execute(yt_sql).fetchall():
            if int(r["n_ok_pos"] or 0) > 0:
                b, sb = "tested_with_trades", "ok_with_trades"
            elif int(r["n_ok_zero"] or 0) > 0 or int(r["n_szs"] or 0) > 0:
                b = "tested_no_trades"
                if int(r["n_ok_zero"] or 0) > 0 and int(r["n_szs"] or 0) > 0:
                    sb = "ok_zero_and_sparse_zero_signals"
                elif int(r["n_ok_zero"] or 0) > 0:
                    sb = "ok_zero_trades"
                else:
                    sb = "sparse_zero_signals"
            elif int(r["n_blk"] or 0) > 0:
                b, sb = "blocked", "blocked_explicit_row"
            elif int(r["n_err"] or 0) > 0:
                b, sb = "error_only", "error"
            else:
                b, sb = "other_non_trade", "other"
            cell_bucket_counts[b] += 1
            cell_sub_counts[sb] += 1

    # Also gather distinct years/tfs per (strategy, category) cleanly
    pair_yt: Dict[Tuple[str, str], Tuple[Set[int], Set[str]]] = defaultdict(lambda: (set(), set()))
    if "evaluations" in schema:
        for strat, cat, yr, tf in conn.execute("SELECT DISTINCT strategy, category, year, tf FROM evaluations").fetchall():
            ys, tfs = pair_yt[(str(strat), str(cat))]
            if yr is not None:
                ys.add(int(yr))
            if tf is not None:
                tfs.add(str(tf))

    fam_list = sorted(fam_info.keys())
    cat_list = sorted(cat_meta.keys(), key=lambda c: (cat_meta[c]["descriptive_only"], cat_meta[c]["cohort_group"], c))

    # Track whether an overlay family had ANY ok standalone row anywhere
    overlay_has_ok: Dict[str, bool] = {}
    for slug, info in fam_info.items():
        if info["status"] == "overlay":
            overlay_has_ok[slug] = any(
                pair_stats.get((slug, c), {}).get("n_ok_pos_trades", 0) > 0
                or pair_stats.get((slug, c), {}).get("n_ok_zero_trades", 0) > 0
                for c in cat_list
            )

    matrix_rows: List[Dict[str, Any]] = []
    bucket_counts: Counter = Counter()
    sub_counts: Counter = Counter()
    bucket_by_fam_status: Dict[str, Counter] = defaultdict(Counter)
    bucket_by_cat_group: Dict[str, Counter] = defaultdict(Counter)
    fam_roll: Dict[str, Counter] = defaultdict(Counter)
    cat_roll: Dict[str, Counter] = defaultdict(Counter)

    for slug in fam_list:
        f_status = fam_info[slug]["status"]
        for cat in cat_list:
            cm = cat_meta[cat]
            ps = pair_stats.get((slug, cat))
            if ps is None or ps["total_rows"] == 0:
                # Important runner semantics:
                # - Blocked families record status='blocked' only at category='all_ordinary_equity', tf='ALL'.
                # - Overlays with 0 standalone signals in Stage A skip Stage B silently.
                if f_status == "blocked":
                    bucket = "blocked"
                    sub_bucket = "blocked_family_implied"
                elif f_status == "overlay" and not overlay_has_ok.get(slug, False):
                    bucket = "blocked"
                    sub_bucket = "overlay_no_standalone_stage_b"
                else:
                    bucket = "unobserved"
                    sub_bucket = "unobserved_no_row"
                ys_str = ""
                tfs_str = ""
                rec_counts = {
                    "total_rows": 0,
                    "n_ok_pos_trades": 0,
                    "n_ok_zero_trades": 0,
                    "n_sparse_zero_signals": 0,
                    "n_blocked": 0,
                    "n_blocked_missing_metadata": 0,
                    "n_overlay_only": 0,
                    "n_zero_stocks": 0,
                    "n_sparse_skipped": 0,
                    "n_error": 0,
                    "sum_trades_ok": 0,
                }
            else:
                if ps["n_ok_pos_trades"] > 0:
                    bucket = "tested_with_trades"
                    sub_bucket = "ok_with_trades"
                elif ps["n_ok_zero_trades"] > 0 or ps["n_sparse_zero_signals"] > 0:
                    bucket = "tested_no_trades"
                    if ps["n_ok_zero_trades"] > 0 and ps["n_sparse_zero_signals"] > 0:
                        sub_bucket = "ok_zero_and_sparse_zero_signals"
                    elif ps["n_ok_zero_trades"] > 0:
                        sub_bucket = "ok_zero_trades"
                    else:
                        sub_bucket = "sparse_zero_signals"
                elif (
                    ps["n_blocked"] + ps["n_blocked_missing_metadata"]
                    + ps["n_overlay_only"] + ps["n_zero_stocks"] + ps["n_sparse_skipped"]
                ) > 0:
                    bucket = "blocked"
                    reasons = []
                    if ps["n_blocked"] > 0:
                        reasons.append("blocked")
                    if ps["n_blocked_missing_metadata"] > 0:
                        reasons.append("blocked_missing_metadata")
                    if ps["n_overlay_only"] > 0:
                        reasons.append("overlay_only")
                    if ps["n_zero_stocks"] > 0:
                        reasons.append("zero_stocks")
                    if ps["n_sparse_skipped"] > 0:
                        reasons.append("sparse_skipped")
                    sub_bucket = "+".join(reasons)
                elif ps["n_error"] > 0:
                    bucket = "error_only"
                    sub_bucket = "error"
                else:
                    bucket = "other_non_trade"
                    sub_bucket = "pending_or_other"
                ys_set, tfs_set = pair_yt.get((slug, cat), (set(), set()))
                ys_str = ",".join(str(y) for y in sorted(ys_set))
                tfs_str = ",".join(sorted(tfs_set))
                rec_counts = ps

            bucket_counts[bucket] += 1
            sub_counts[sub_bucket] += 1
            bucket_by_fam_status[f_status][bucket] += 1
            bucket_by_cat_group[cm["cohort_group"]][bucket] += 1
            fam_roll[slug][bucket] += 1
            fam_roll[slug][f"sub:{sub_bucket}"] += 1
            cat_roll[cat][bucket] += 1
            cat_roll[cat][f"sub:{sub_bucket}"] += 1

            matrix_rows.append({
                "strategy": slug,
                "family_status": f_status,
                "category": cat,
                "cohort_group": cm["cohort_group"],
                "descriptive_only": cm["descriptive_only"],
                "coverage_bucket": bucket,
                "coverage_detail": sub_bucket,
                "total_rows": rec_counts["total_rows"],
                "ok_with_trades_rows": rec_counts["n_ok_pos_trades"],
                "ok_zero_trades_rows": rec_counts["n_ok_zero_trades"],
                "sparse_zero_signals_rows": rec_counts["n_sparse_zero_signals"],
                "blocked_rows": rec_counts["n_blocked"],
                "blocked_missing_metadata_rows": rec_counts["n_blocked_missing_metadata"],
                "overlay_only_rows": rec_counts["n_overlay_only"],
                "zero_stocks_rows": rec_counts["n_zero_stocks"],
                "sparse_skipped_rows": rec_counts["n_sparse_skipped"],
                "error_rows": rec_counts["n_error"],
                "sum_trades_ok": rec_counts["sum_trades_ok"],
                "years_observed": ys_str,
                "tfs_observed": tfs_str,
            })

    total_expected = len(fam_list) * len(cat_list)
    conservation_ok = (sum(bucket_counts.values()) == total_expected)

    # Family rollup rows
    n_cats = len(cat_list)
    by_family_rows: List[Dict[str, Any]] = []
    for slug in fam_list:
        rc = fam_roll[slug]
        tw = rc["tested_with_trades"]
        tn = rc["tested_no_trades"]
        bk = rc["blocked"]
        er = rc["error_only"]
        un = rc["unobserved"]
        by_family_rows.append({
            "strategy": slug,
            "family_status": fam_info[slug]["status"],
            "expected_categories": n_cats,
            "tested_with_trades": tw,
            "tested_no_trades": tn,
            "blocked": bk,
            "blocked_family_implied": rc["sub:blocked_family_implied"],
            "overlay_no_standalone_b": rc["sub:overlay_no_standalone_stage_b"],
            "error_only": er,
            "unobserved": un,
            "pct_tested": round(100.0 * (tw + tn) / n_cats, 2) if n_cats > 0 else "",
            "pct_with_trades": round(100.0 * tw / n_cats, 2) if n_cats > 0 else "",
        })

    # Category rollup rows
    n_fams = len(fam_list)
    by_category_rows: List[Dict[str, Any]] = []
    for cat in cat_list:
        cm = cat_meta[cat]
        rc = cat_roll[cat]
        tw = rc["tested_with_trades"]
        tn = rc["tested_no_trades"]
        by_category_rows.append({
            "category": cat,
            "cohort_group": cm["cohort_group"],
            "cohort_label": cm["cohort_label"],
            "descriptive_only": cm["descriptive_only"],
            "min_stock_count": cm["min_stock_count"],
            "max_stock_count": cm["max_stock_count"],
            "panels_present": cm["panels_present"],
            "expected_families": n_fams,
            "tested_with_trades": tw,
            "tested_no_trades": tn,
            "blocked": rc["blocked"],
            "error_only": rc["error_only"],
            "unobserved": rc["unobserved"],
            "pct_tested": round(100.0 * (tw + tn) / n_fams, 2) if n_fams > 0 else "",
            "pct_with_trades": round(100.0 * tw / n_fams, 2) if n_fams > 0 else "",
        })

    # Expected panel-level cells (for transparency when live run is partial)
    n_panels_loaded = len({(int(c["year"]), str(c["tf"])) for c in cohorts if c.get("year") is not None and c.get("tf") is not None})

    return {
        "families_count": len(fam_list),
        "categories_count": len(cat_list),
        "panels_in_cohorts": n_panels_loaded,
        "total_expected_pairs": total_expected,
        "conservation_ok": conservation_ok,
        "bucket_counts": dict(bucket_counts),
        "sub_counts": dict(sub_counts),
        "bucket_by_fam_status": {k: dict(v) for k, v in sorted(bucket_by_fam_status.items())},
        "bucket_by_cat_group": {k: dict(v) for k, v in sorted(bucket_by_cat_group.items())},
        "cell_bucket_counts": dict(cell_bucket_counts),
        "cell_sub_counts": dict(cell_sub_counts),
        "matrix_rows": matrix_rows,
        "by_family_rows": by_family_rows,
        "by_category_rows": by_category_rows,
        "cat_meta": cat_meta,
        "fam_info": fam_info,
    }


# ---------------------------------------------------------------------------
# Analysis 3: Joined-Key & Annual Fold Reset Integrity Verification
# ---------------------------------------------------------------------------

def analyze_integrity(
    conn: sqlite3.Connection,
    schema: Mapping[str, List[str]],
    panel_stats: Sequence[Mapping[str, Any]],
    freeze_info: Mapping[str, Any],
    freeze_entries: Sequence[Mapping[str, Any]],
    freezes_tbl: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def _add(name: str, status: str, detail: str, count_issue: int = 0) -> None:
        checks.append({
            "check_name": name,
            "status": status,
            "issue_count": count_issue,
            "detail": detail,
        })

    # 1. Expected tables present
    missing_tables = [t for t in EXPECTED_TABLES if t not in schema]
    if missing_tables:
        _add("sqlite_schema_tables", "WARN", f"Missing tables: {','.join(missing_tables)}", len(missing_tables))
    else:
        _add("sqlite_schema_tables", "PASS", f"All {len(EXPECTED_TABLES)} expected runner tables present.", 0)

    if "evaluations" not in schema:
        _add("evaluations_table", "FAIL", "evaluations table absent; downstream checks skipped.", 1)
        return checks

    # 2. Fold role mapping matches runner rule
    bad_fold_role = int(conn.execute(
        """
        SELECT COUNT(*) FROM evaluations
        WHERE (year IN (2023, 2024) AND fold_role != 'selection')
           OR (year = 2025 AND fold_role != 'validation')
           OR (year = 2026 AND fold_role != 'examined_latest')
        """
    ).fetchone()[0] or 0)
    _add(
        "fold_role_mapping",
        "PASS" if bad_fold_role == 0 else "FAIL",
        "2023/2024=selection, 2025=validation, 2026=examined_latest",
        bad_fold_role,
    )

    # 3. Side label matches side_mode
    bad_side = int(conn.execute(
        """
        SELECT COUNT(*) FROM evaluations
        WHERE (side_mode = 0 AND side_label != 'long')
           OR (side_mode = 1 AND side_label != 'short')
           OR (side_mode = 2 AND side_label != 'long_short')
           OR side_mode NOT IN (0, 1, 2)
        """
    ).fetchone()[0] or 0)
    _add(
        "side_mode_label_consistency",
        "PASS" if bad_side == 0 else "FAIL",
        "0=long, 1=short, 2=long_short",
        bad_side,
    )

    # 4. Delivery & weekly strictly long-only (no shorts allowed)
    bad_short = int(conn.execute(
        "SELECT COUNT(*) FROM evaluations WHERE sleeve IN ('delivery', 'weekly') AND side_mode != 0"
    ).fetchone()[0] or 0)
    _add(
        "delivery_weekly_long_only",
        "PASS" if bad_short == 0 else "FAIL",
        "No delivery/weekly short or long_short sleeves permitted.",
        bad_short,
    )

    # 5. Annual fold reset: ₹1,000,000 capital check via charges_pct_cap vs total_fees
    cap_err_cnt = 0
    cap_checked = 0
    max_cap_diff = 0.0
    for total_fees, charges_pct in conn.execute(
        "SELECT total_fees, charges_pct_cap FROM evaluations "
        "WHERE status='ok' AND total_fees IS NOT NULL AND charges_pct_cap IS NOT NULL"
    ).fetchall():
        f_v = _safe_float(total_fees)
        c_v = _safe_float(charges_pct)
        if f_v is None or c_v is None:
            continue
        expected = (f_v / INITIAL_CAPITAL) * 100.0
        diff = abs(expected - c_v)
        max_cap_diff = max(max_cap_diff, diff)
        cap_checked += 1
        if diff > 1e-4:
            cap_err_cnt += 1
    _add(
        "annual_capital_reset_10L",
        "PASS" if (cap_checked > 0 and cap_err_cnt == 0) else ("INFO" if cap_checked == 0 else "FAIL"),
        f"checked={cap_checked} ok rows; max |charges_pct_cap - fees/1e6*100| = {max_cap_diff:.6f}",
        cap_err_cnt,
    )

    # 6. Annual fold reset: CAGR formula matches single-fold days_in_fold
    cagr_err_cnt = 0
    cagr_checked = 0
    max_cagr_diff = 0.0
    for tf, net_ret, cagr_pct, days_in_fold in conn.execute(
        "SELECT tf, net_return_pct, cagr_pct, days_in_fold FROM evaluations "
        "WHERE status='ok' AND net_return_pct IS NOT NULL AND cagr_pct IS NOT NULL AND days_in_fold >= 2"
    ).fetchall():
        nr = _safe_float(net_ret)
        cg = _safe_float(cagr_pct)
        dn = _safe_int(days_in_fold)
        if nr is None or cg is None or dn is None or dn < 2:
            continue
        ratio = 1.0 + nr / 100.0
        if ratio <= 0.0:
            continue
        ann = 52.0 if str(tf) == "1w" else 252.0
        try:
            calc = (ratio ** (ann / float(dn)) - 1.0) * 100.0
        except OverflowError:
            continue
        if not math.isfinite(calc):
            continue
        diff = abs(calc - cg)
        max_cagr_diff = max(max_cagr_diff, diff)
        cagr_checked += 1
        if diff > 0.05:
            cagr_err_cnt += 1
    _add(
        "annual_cagr_single_fold_reset",
        "PASS" if (cagr_checked > 0 and cagr_err_cnt == 0) else ("INFO" if cagr_checked == 0 else "WARN"),
        f"checked={cagr_checked} ok rows; max |cagr - single_fold_annualized(net_ret, days_in_fold)| = {max_cagr_diff:.4f} pp",
        cagr_err_cnt,
    )

    # 7. panel_stats annual slice reset sanity
    ps_bad = 0
    ps_details: List[str] = []
    for p in panel_stats:
        nb_tot = _safe_int(p.get("n_bars_total"), 0) or 0
        ts = _safe_int(p.get("trade_start"), 0) or 0
        nb_tr = _safe_int(p.get("n_bars_trade"), 0) or 0
        nd_tr = _safe_int(p.get("n_days_trade"), 0) or 0
        if ts < 0 or nb_tr <= 0 or nd_tr <= 0 or (ts + nb_tr != nb_tot):
            ps_bad += 1
            ps_details.append(f"{p.get('year')}/{p.get('tf')}")
    _add(
        "panel_stats_fold_slices",
        "PASS" if (panel_stats and ps_bad == 0) else ("INFO" if not panel_stats else "WARN"),
        f"{len(panel_stats)} panels checked; mismatches={ps_details[:8]}",
        ps_bad,
    )

    # 8. evaluations <-> panel_stats join check (year, tf)
    if "panel_stats" in schema and panel_stats:
        mism_ps = int(conn.execute(
            """
            SELECT COUNT(*) FROM evaluations e
            JOIN panel_stats p ON e.year = p.year AND e.tf = p.tf
            WHERE e.status = 'ok'
              AND (e.days_in_fold != p.n_days_trade
                   OR (e.bench_ret_pct IS NOT NULL AND p.bench_ret_pct IS NOT NULL
                       AND ABS(e.bench_ret_pct - p.bench_ret_pct) > 1e-4))
            """
        ).fetchone()[0] or 0)
        unmatched_ps = int(conn.execute(
            """
            SELECT COUNT(*) FROM evaluations e
            LEFT JOIN panel_stats p ON e.year = p.year AND e.tf = p.tf
            WHERE e.status = 'ok' AND p.year IS NULL
            """
        ).fetchone()[0] or 0)
        _add(
            "join_evaluations_panel_stats",
            "PASS" if (mism_ps == 0 and unmatched_ps == 0) else "WARN",
            f"key=(year,tf); days/bench_mismatches={mism_ps}, unmatched_ok_rows={unmatched_ps}",
            mism_ps + unmatched_ps,
        )

    # 9. evaluations <-> cohorts join check (year, tf, category)
    if "cohorts" in schema:
        mism_coh = int(conn.execute(
            """
            SELECT COUNT(*) FROM evaluations e
            JOIN cohorts c ON e.year = c.year AND e.tf = c.tf AND e.category = c.category
            WHERE e.status = 'ok'
              AND (e.stock_count != c.stock_count OR e.descriptive_only != c.descriptive_only)
            """
        ).fetchone()[0] or 0)
        unmatched_coh = int(conn.execute(
            """
            SELECT COUNT(*) FROM evaluations e
            LEFT JOIN cohorts c ON e.year = c.year AND e.tf = c.tf AND e.category = c.category
            WHERE e.status = 'ok' AND c.category IS NULL
            """
        ).fetchone()[0] or 0)
        _add(
            "join_evaluations_cohorts",
            "PASS" if (mism_coh == 0 and unmatched_coh == 0) else "WARN",
            f"key=(year,tf,category); count/desc_mismatches={mism_coh}, unmatched_ok_rows={unmatched_coh}",
            mism_coh + unmatched_coh,
        )

    # 10. Core duplicate key check (stage, category, strategy, profile, tf, sleeve, side_mode, year, cost_bps, participation)
    dup_core = int(conn.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT stage, category, strategy, profile, tf, sleeve, side_mode, year,
                   ROUND(cost_bps, 6) AS cb, ROUND(participation, 8) AS pt, COUNT(*) AS cnt
            FROM evaluations
            WHERE stage IN ('A_core', 'B_categories')
              AND status IN ('ok', 'sparse_zero_signals')
            GROUP BY stage, category, strategy, profile, tf, sleeve, side_mode, year, cb, pt
            HAVING cnt > 1
        )
        """
    ).fetchone()[0] or 0)
    _add(
        "core_matched_key_uniqueness",
        "PASS" if dup_core == 0 else "WARN",
        "key=(stage,category,strategy,profile,tf,sleeve,side_mode,year,cost_bps,participation)",
        dup_core,
    )

    # 11. Checksummed selection_freeze.json check
    if freeze_info.get("exists"):
        ok = bool(freeze_info.get("checksum_ok"))
        sel_yrs = freeze_info.get("selection_years") or []
        yrs_parsed = [_safe_int(y) for y in sel_yrs]
        yrs_ok = (len(yrs_parsed) == 2 and all(y is not None for y in yrs_parsed) and sorted(int(y) for y in yrs_parsed if y is not None) == [2023, 2024])
        _add(
            "selection_freeze_sha256",
            "PASS" if (ok and yrs_ok) else "FAIL",
            f"sha256_ok={ok}, selection_years={sel_yrs}, cost_bps={freeze_info.get('selection_cost_bps')}, "
            f"category={freeze_info.get('selection_category')}, n_selected={freeze_info.get('n_selected')}",
            0 if (ok and yrs_ok) else 1,
        )
    else:
        _add("selection_freeze_sha256", "INFO", "selection_freeze.json not present yet (freeze not built or live run earlier stage).", 0)

    # 12. freeze_entries <-> evaluations exact join check on (config_id, category)
    if freeze_entries:
        mism_fe = 0
        unmatched_fe_2324 = 0
        matched_fe_2526 = 0
        for fe in freeze_entries:
            cfg = fe["config_id"]
            cat = fe["category"]
            erows = conn.execute(
                "SELECT year, strategy, profile, tf, sleeve, side_mode, params_json "
                "FROM evaluations WHERE config_id=? AND category=? AND status IN ('ok','sparse_zero_signals')",
                (cfg, cat),
            ).fetchall()
            if not erows:
                unmatched_fe_2324 += 1
                continue
            yrs_seen = set()
            for er in erows:
                yrs_seen.add(int(er["year"]))
                if (
                    str(er["strategy"]) != str(fe["strategy"])
                    or int(er["profile"]) != int(fe["profile"])
                    or str(er["tf"]) != str(fe["tf"])
                    or str(er["sleeve"]) != str(fe["sleeve"])
                    or int(er["side_mode"]) != int(fe["side_mode"])
                ):
                    mism_fe += 1
            if 2025 in yrs_seen or 2026 in yrs_seen:
                matched_fe_2526 += 1
        _add(
            "join_freeze_entries_evaluations",
            "PASS" if (mism_fe == 0 and unmatched_fe_2324 == 0) else "WARN",
            f"entries={len(freeze_entries)}; field_mismatches={mism_fe}, unmatched_any={unmatched_fe_2324}, "
            f"replayed_in_2025_or_2026={matched_fe_2526}, freezes_tbl_rows={len(freezes_tbl)}",
            mism_fe + unmatched_fe_2324,
        )
    else:
        _add("join_freeze_entries_evaluations", "INFO", "freeze_entries table empty; using Stage A/B core matched keys for discovery.", 0)

    # 13. Non-zero realistic fee warning check (0 bps count)
    zero_bps = int(conn.execute("SELECT COUNT(*) FROM evaluations WHERE ABS(COALESCE(cost_bps, -1)) < 1e-9").fetchone()[0] or 0)
    if zero_bps > 0:
        _add("zero_cost_sensitivity_flag", "INFO", f"{zero_bps} rows at 0.0 bps exist (sensitivity_only; excluded from headline net).", 0)

    return checks


# ---------------------------------------------------------------------------
# Analysis 4: Frozen Selection Replay (2023-24 -> descriptive 2025/26)
# ---------------------------------------------------------------------------

def analyze_discovery_frozen(
    conn: sqlite3.Connection,
    schema: Mapping[str, List[str]],
    freeze_entries: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    if not freeze_entries or "evaluations" not in schema:
        return []

    out: List[Dict[str, Any]] = []
    # Index evaluations by (config_id, category) for fast lookup
    cfg_set = sorted({str(fe["config_id"]) for fe in freeze_entries})
    eval_map: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    chunk_size = 400
    for i in range(0, len(cfg_set), chunk_size):
        chunk = cfg_set[i:i + chunk_size]
        ph = ",".join("?" for _ in chunk)
        rows = conn.execute(
            f"""
            SELECT config_id, category, strategy, profile, tf, sleeve, side_mode, side_label,
                   year, fold_role, cost_bps, participation, entry_policy, status,
                   net_return_pct, max_drawdown_pct, trades, win_rate_pct, profit_factor,
                   pf_infinite, total_fees, charges_pct_cap, annualized_sharpe,
                   active_eq_days_pct, excess_vs_bench_pct,
                   bull_ret_pct, bear_ret_pct, neutral_ret_pct,
                   bull_days, bear_days, neutral_days, params_json
            FROM evaluations
            WHERE config_id IN ({ph})
              AND status IN ('ok', 'sparse_zero_signals')
            """,
            chunk,
        ).fetchall()
        for r in rows:
            eval_map[(str(r["config_id"]), str(r["category"]))].append(dict(r))

    for fe in freeze_entries:
        cfg = str(fe["config_id"])
        cat = str(fe["category"])
        strat = str(fe["strategy"])
        prof = int(fe["profile"])
        tf = str(fe["tf"])
        sl = str(fe["sleeve"])
        sm = int(fe["side_mode"])
        erows = eval_map.get((cfg, cat), [])

        # Group by (year, round_cost)
        by_yc: Dict[Tuple[int, float], Dict[str, Any]] = {}
        ep_seen: Optional[int] = None
        part_seen: Optional[float] = None
        for er in erows:
            # Verify exact matched key consistency
            if (
                str(er["strategy"]) != strat
                or int(er["profile"]) != prof
                or str(er["tf"]) != tf
                or str(er["sleeve"]) != sl
                or int(er["side_mode"]) != sm
            ):
                continue
            cb = _round_cost(er["cost_bps"])
            if cb is None:
                continue
            yr = int(er["year"])
            key = (yr, cb)
            if key not in by_yc:
                by_yc[key] = er
            if ep_seen is None and er.get("entry_policy") is not None:
                ep_seen = _safe_int(er["entry_policy"])
            if part_seen is None and er.get("participation") is not None:
                part_seen = _safe_float(er["participation"])

        def _g(yr: int, bps: float, col: str) -> Any:
            row = by_yc.get((yr, bps))
            return row.get(col) if row is not None else None

        sel_23 = _safe_float(fe.get("sel_2023_ret"))
        sel_24 = _safe_float(fe.get("sel_2024_ret"))
        if sel_23 is None:
            sel_23 = _safe_float(_g(2023, 10.0, "net_return_pct"))
        if sel_24 is None:
            sel_24 = _safe_float(_g(2024, 10.0, "net_return_pct"))
        sel_avg_10 = _mean_or_none([x for x in (sel_23, sel_24) if x is not None])

        r25_10 = _safe_float(_g(2025, 10.0, "net_return_pct"))
        r26_10 = _safe_float(_g(2026, 10.0, "net_return_pct"))
        later_avg_10 = _mean_or_none([x for x in (r25_10, r26_10) if x is not None])
        decay_10 = (later_avg_10 - sel_avg_10) if (later_avg_10 is not None and sel_avg_10 is not None) else None

        tr_sel = _safe_int(fe.get("sel_total_trades"), 0) or 0
        floor = _trade_floor_for_sleeve(sl)

        reg25 = _fmt_regime_cell(
            _g(2025, 10.0, "bull_ret_pct"), _g(2025, 10.0, "bear_ret_pct"), _g(2025, 10.0, "neutral_ret_pct"),
            _g(2025, 10.0, "bull_days"), _g(2025, 10.0, "bear_days"), _g(2025, 10.0, "neutral_days"),
        )
        reg26 = _fmt_regime_cell(
            _g(2026, 10.0, "bull_ret_pct"), _g(2026, 10.0, "bear_ret_pct"), _g(2026, 10.0, "neutral_ret_pct"),
            _g(2026, 10.0, "bull_days"), _g(2026, 10.0, "bear_days"), _g(2026, 10.0, "neutral_days"),
        )

        out.append({
            "freeze_id": str(fe.get("freeze_id") or ""),
            "rank": _safe_int(fe.get("rank")),
            "config_id": cfg,
            "category": cat,
            "strategy": strat,
            "profile": prof,
            "tf": tf,
            "sleeve": sl,
            "side_mode": sm,
            "side_label": SIDE_LABELS.get(sm, str(sm)),
            "selection_score": _csv_val_round(fe.get("selection_score"), 6),
            "params_short": _compact_params(fe.get("params_json"), sl, tf, ep_seen, part_seen),
            "sel_total_trades": tr_sel,
            "low_trade_freeze": int(tr_sel < floor),
            "ret_2023_5bps": _csv_val_round(_g(2023, 5.0, "net_return_pct"), 3),
            "ret_2023_10bps": _csv_val_round(sel_23, 3),
            "tr_2023_10bps": _safe_int(_g(2023, 10.0, "trades"), ""),
            "ret_2024_5bps": _csv_val_round(_g(2024, 5.0, "net_return_pct"), 3),
            "ret_2024_10bps": _csv_val_round(sel_24, 3),
            "tr_2024_10bps": _safe_int(_g(2024, 10.0, "trades"), ""),
            "sel_avg_10bps": _csv_val_round(sel_avg_10, 3),
            "sel_mean_sharpe": _csv_val_round(fe.get("sel_mean_sharpe"), 3),
            "sel_max_dd": _csv_val_round(fe.get("sel_max_dd"), 3),
            "ret_2025_5bps": _csv_val_round(_g(2025, 5.0, "net_return_pct"), 3),
            "ret_2025_10bps": _csv_val_round(r25_10, 3),
            "ret_2025_15bps": _csv_val_round(_g(2025, 15.0, "net_return_pct"), 3),
            "ret_2025_20bps": _csv_val_round(_g(2025, 20.0, "net_return_pct"), 3),
            "dd_2025_10bps": _csv_val_round(_g(2025, 10.0, "max_drawdown_pct"), 3),
            "sh_2025_10bps": _csv_val_round(_g(2025, 10.0, "annualized_sharpe"), 3),
            "tr_2025_10bps": _safe_int(_g(2025, 10.0, "trades"), ""),
            "fees_2025_10bps": _csv_val_round(_g(2025, 10.0, "total_fees"), 1),
            "excess_2025_10bps": _csv_val_round(_g(2025, 10.0, "excess_vs_bench_pct"), 3),
            "regime_2025_10bps": reg25,
            "ret_2026_5bps": _csv_val_round(_g(2026, 5.0, "net_return_pct"), 3),
            "ret_2026_10bps": _csv_val_round(r26_10, 3),
            "ret_2026_15bps": _csv_val_round(_g(2026, 15.0, "net_return_pct"), 3),
            "ret_2026_20bps": _csv_val_round(_g(2026, 20.0, "net_return_pct"), 3),
            "dd_2026_10bps": _csv_val_round(_g(2026, 10.0, "max_drawdown_pct"), 3),
            "sh_2026_10bps": _csv_val_round(_g(2026, 10.0, "annualized_sharpe"), 3),
            "tr_2026_10bps": _safe_int(_g(2026, 10.0, "trades"), ""),
            "fees_2026_10bps": _csv_val_round(_g(2026, 10.0, "total_fees"), 1),
            "excess_2026_10bps": _csv_val_round(_g(2026, 10.0, "excess_vs_bench_pct"), 3),
            "regime_2026_10bps": reg26,
            "later_avg_10bps": _csv_val_round(later_avg_10, 3),
            "decay_later_minus_sel_10bps": _csv_val_round(decay_10, 3),
        })

    out.sort(key=lambda r: (
        -(_safe_float(r["selection_score"]) if _safe_float(r["selection_score"]) is not None else -1e9),
        str(r["strategy"]),
        str(r["tf"]),
        str(r["sleeve"]),
        int(r["rank"] or 99),
    ))
    return out


# ---------------------------------------------------------------------------
# Analysis 5: Core Matched Keys (category,strategy,profile,tf,sleeve,side)
# ---------------------------------------------------------------------------

def analyze_discovery_core_matched(
    conn: sqlite3.Connection,
    schema: Mapping[str, List[str]],
) -> Dict[str, Any]:
    if "evaluations" not in schema:
        return {
            "primary_rows": [],
            "descriptive_rows": [],
            "yearly_primary_summary": [],
            "cohort_group_summary": [],
            "discovery_bucket_summary": [],
            "c_variant_waves": [],
        }

    sql = """
        SELECT stage, category, cohort_group, descriptive_only,
               strategy, family_status, profile, tf, sleeve, side_mode, side_label,
               year, cost_bps, participation, entry_policy, status, stock_count,
               net_return_pct, max_drawdown_pct, trades, win_rate_pct,
               profit_factor, pf_infinite, total_fees, charges_pct_cap,
               annualized_sharpe, active_eq_days_pct, excess_vs_bench_pct,
               bull_ret_pct, bear_ret_pct, neutral_ret_pct,
               bull_days, bear_days, neutral_days, params_json
        FROM evaluations
        WHERE stage IN ('A_core', 'B_categories')
          AND status IN ('ok', 'sparse_zero_signals')
          AND ROUND(cost_bps, 6) IN (5.0, 10.0)
    """
    # Map (category, strategy, profile, tf, sleeve, side_mode) -> {(year, bps): row}
    grouped: Dict[Tuple[str, str, int, str, str, int], Dict[Tuple[int, float], Dict[str, Any]]] = defaultdict(dict)
    key_meta: Dict[Tuple[str, str, int, str, str, int], Dict[str, Any]] = {}

    for r in conn.execute(sql).fetchall():
        d = dict(r)
        cat = str(d["category"])
        strat = str(d["strategy"])
        prof = int(d["profile"])
        tf = str(d["tf"])
        sl = str(d["sleeve"])
        sm = int(d["side_mode"])
        yr = int(d["year"])
        cb = _round_cost(d["cost_bps"])
        if cb is None:
            continue
        mkey = (cat, strat, prof, tf, sl, sm)
        if mkey not in key_meta:
            key_meta[mkey] = {
                "category": cat,
                "cohort_group": str(d["cohort_group"] or "unknown"),
                "descriptive_only": int(_safe_int(d["descriptive_only"], 0) or 0),
                "strategy": strat,
                "family_status": str(d["family_status"] or "unknown"),
                "profile": prof,
                "tf": tf,
                "sleeve": sl,
                "side_mode": sm,
                "side_label": SIDE_LABELS.get(sm, str(d["side_label"] or sm)),
                "entry_policy": _safe_int(d["entry_policy"], 0),
                "participation": _safe_float(d["participation"]),
                "params_json": d.get("params_json"),
                "max_stock_count": _safe_int(d["stock_count"], 0) or 0,
            }
        else:
            sc = _safe_int(d["stock_count"], 0) or 0
            if sc > key_meta[mkey]["max_stock_count"]:
                key_meta[mkey]["max_stock_count"] = sc

        yk = (yr, cb)
        existing = grouped[mkey].get(yk)
        if existing is None:
            grouped[mkey][yk] = d
        else:
            # Prefer A_core for all_ordinary_equity, B_categories otherwise.
            pref_stage = "A_core" if cat == "all_ordinary_equity" else "B_categories"
            if str(d["stage"]) == pref_stage and str(existing["stage"]) != pref_stage:
                grouped[mkey][yk] = d

    primary_rows: List[Dict[str, Any]] = []
    descriptive_rows: List[Dict[str, Any]] = []
    # For aggregate stats at 10 bps
    yr_vals_primary: Dict[Tuple[int, float], List[Dict[str, Any]]] = defaultdict(list)
    cg_vals: Dict[Tuple[str, int, int], List[Dict[str, Any]]] = defaultdict(list)

    # Discovery buckets on primary cohorts @10 bps
    disc_pos_trade_floor: List[Dict[str, Any]] = []
    disc_pos_thin: List[Dict[str, Any]] = []
    disc_neg_or_mixed: List[Dict[str, Any]] = []
    disc_no_trades: List[Dict[str, Any]] = []
    disc_unobserved: List[Dict[str, Any]] = []

    for mkey in sorted(grouped.keys()):
        km = key_meta[mkey]
        by_yc = grouped[mkey]
        sl = km["sleeve"]
        tf = km["tf"]
        floor = _trade_floor_for_sleeve(sl)

        def _g(yr: int, bps: float, col: str) -> Any:
            row = by_yc.get((yr, bps))
            return row.get(col) if row is not None else None

        r23_5 = _safe_float(_g(2023, 5.0, "net_return_pct"))
        r23_10 = _safe_float(_g(2023, 10.0, "net_return_pct"))
        t23 = _safe_int(_g(2023, 10.0, "trades"), None)
        r24_5 = _safe_float(_g(2024, 5.0, "net_return_pct"))
        r24_10 = _safe_float(_g(2024, 10.0, "net_return_pct"))
        t24 = _safe_int(_g(2024, 10.0, "trades"), None)
        r25_5 = _safe_float(_g(2025, 5.0, "net_return_pct"))
        r25_10 = _safe_float(_g(2025, 10.0, "net_return_pct"))
        t25 = _safe_int(_g(2025, 10.0, "trades"), None)
        r26_5 = _safe_float(_g(2026, 5.0, "net_return_pct"))
        r26_10 = _safe_float(_g(2026, 10.0, "net_return_pct"))
        t26 = _safe_int(_g(2026, 10.0, "trades"), None)

        sel_avg_10 = _mean_or_none([x for x in (r23_10, r24_10) if x is not None])
        later_avg_10 = _mean_or_none([x for x in (r25_10, r26_10) if x is not None])
        sel_tr_tot = sum(x for x in (t23, t24) if x is not None)
        later_tr_tot = sum(x for x in (t25, t26) if x is not None)
        yrs_with_trades = sum(1 for x in (t23, t24, t25, t26) if x is not None and x > 0)
        yrs_observed_10 = sum(1 for y in (2023, 2024, 2025, 2026) if (y, 10.0) in by_yc)

        reg_2324 = _fmt_regime_cell(
            _mean_or_none([x for x in (_safe_float(_g(2023, 10.0, "bull_ret_pct")), _safe_float(_g(2024, 10.0, "bull_ret_pct"))) if x is not None]),
            _mean_or_none([x for x in (_safe_float(_g(2023, 10.0, "bear_ret_pct")), _safe_float(_g(2024, 10.0, "bear_ret_pct"))) if x is not None]),
            _mean_or_none([x for x in (_safe_float(_g(2023, 10.0, "neutral_ret_pct")), _safe_float(_g(2024, 10.0, "neutral_ret_pct"))) if x is not None]),
        )
        reg_2526 = _fmt_regime_cell(
            _mean_or_none([x for x in (_safe_float(_g(2025, 10.0, "bull_ret_pct")), _safe_float(_g(2026, 10.0, "bull_ret_pct"))) if x is not None]),
            _mean_or_none([x for x in (_safe_float(_g(2025, 10.0, "bear_ret_pct")), _safe_float(_g(2026, 10.0, "bear_ret_pct"))) if x is not None]),
            _mean_or_none([x for x in (_safe_float(_g(2025, 10.0, "neutral_ret_pct")), _safe_float(_g(2026, 10.0, "neutral_ret_pct"))) if x is not None]),
        )

        # Discovery classification (strictly from 2023-24 @10 bps)
        if t23 is None and t24 is None:
            disc_bucket = "unobserved_23_24"
        elif sel_tr_tot == 0:
            disc_bucket = "no_trades_23_24"
        elif (r23_10 is not None and r23_10 > 0.0) and (r24_10 is not None and r24_10 > 0.0):
            if sel_tr_tot >= floor and (t23 or 0) >= 2 and (t24 or 0) >= 2:
                disc_bucket = "pos_both_23_24_meets_floor"
            else:
                disc_bucket = "pos_both_23_24_thin"
        elif sel_avg_10 is not None and sel_avg_10 > 0.0:
            disc_bucket = "pos_avg_only_mixed_years"
        else:
            disc_bucket = "non_pos_23_24"

        rec = {
            "category": km["category"],
            "cohort_group": km["cohort_group"],
            "descriptive_only": km["descriptive_only"],
            "strategy": km["strategy"],
            "family_status": km["family_status"],
            "profile": km["profile"],
            "tf": tf,
            "sleeve": sl,
            "side_mode": km["side_mode"],
            "side_label": km["side_label"],
            "max_stock_count": km["max_stock_count"],
            "params_short": _compact_params(km["params_json"], sl, tf, km["entry_policy"], km["participation"]),
            "years_observed_10bps": yrs_observed_10,
            "years_with_trades": yrs_with_trades,
            "discovery_bucket": disc_bucket,
            "ret_2023_5bps": _csv_val_round(r23_5, 3),
            "ret_2023_10bps": _csv_val_round(r23_10, 3),
            "dd_2023_10bps": _csv_val_round(_g(2023, 10.0, "max_drawdown_pct"), 3),
            "sh_2023_10bps": _csv_val_round(_g(2023, 10.0, "annualized_sharpe"), 3),
            "tr_2023_10bps": "" if t23 is None else t23,
            "ret_2024_5bps": _csv_val_round(r24_5, 3),
            "ret_2024_10bps": _csv_val_round(r24_10, 3),
            "dd_2024_10bps": _csv_val_round(_g(2024, 10.0, "max_drawdown_pct"), 3),
            "sh_2024_10bps": _csv_val_round(_g(2024, 10.0, "annualized_sharpe"), 3),
            "tr_2024_10bps": "" if t24 is None else t24,
            "sel_avg_10bps": _csv_val_round(sel_avg_10, 3),
            "sel_trades_total": sel_tr_tot,
            "ret_2025_5bps": _csv_val_round(r25_5, 3),
            "ret_2025_10bps": _csv_val_round(r25_10, 3),
            "dd_2025_10bps": _csv_val_round(_g(2025, 10.0, "max_drawdown_pct"), 3),
            "sh_2025_10bps": _csv_val_round(_g(2025, 10.0, "annualized_sharpe"), 3),
            "tr_2025_10bps": "" if t25 is None else t25,
            "fees_2025_10bps": _csv_val_round(_g(2025, 10.0, "total_fees"), 1),
            "ret_2026_5bps": _csv_val_round(r26_5, 3),
            "ret_2026_10bps": _csv_val_round(r26_10, 3),
            "dd_2026_10bps": _csv_val_round(_g(2026, 10.0, "max_drawdown_pct"), 3),
            "sh_2026_10bps": _csv_val_round(_g(2026, 10.0, "annualized_sharpe"), 3),
            "tr_2026_10bps": "" if t26 is None else t26,
            "fees_2026_10bps": _csv_val_round(_g(2026, 10.0, "total_fees"), 1),
            "later_avg_10bps": _csv_val_round(later_avg_10, 3),
            "later_trades_total": later_tr_tot,
            "decay_later_minus_sel_10bps": _csv_val_round(
                (later_avg_10 - sel_avg_10) if (later_avg_10 is not None and sel_avg_10 is not None) else None, 3
            ),
            "regime_23_24_10bps": reg_2324,
            "regime_25_26_10bps": reg_2526,
        }

        if km["descriptive_only"] == 1:
            descriptive_rows.append(rec)
        else:
            primary_rows.append(rec)
            if disc_bucket == "pos_both_23_24_meets_floor":
                disc_pos_trade_floor.append(rec)
            elif disc_bucket == "pos_both_23_24_thin":
                disc_pos_thin.append(rec)
            elif disc_bucket == "no_trades_23_24":
                disc_no_trades.append(rec)
            elif disc_bucket == "unobserved_23_24":
                disc_unobserved.append(rec)
            else:
                disc_neg_or_mixed.append(rec)

        for (yr, bps), er in by_yc.items():
            if km["descriptive_only"] == 0:
                yr_vals_primary[(yr, bps)].append(er)
            if bps == 10.0:
                cg_vals[(km["cohort_group"], km["descriptive_only"], yr)].append(er)

    # Sort best 2023-24 discovery first
    def _sort_key(r: Mapping[str, Any]) -> Tuple[Any, ...]:
        sa = _safe_float(r["sel_avg_10bps"])
        return (-(sa if sa is not None else -1e9), -(int(r["sel_trades_total"] or 0)), r["category"], r["strategy"], r["tf"], r["sleeve"])

    primary_rows.sort(key=_sort_key)
    descriptive_rows.sort(key=_sort_key)

    yearly_primary_summary: List[Dict[str, Any]] = []
    for (yr, bps) in sorted(yr_vals_primary.keys()):
        items = yr_vals_primary[(yr, bps)]
        traded = [x for x in items if (_safe_int(x.get("trades"), 0) or 0) > 0]
        rets_all = [v for v in (_safe_float(x.get("net_return_pct")) for x in items) if v is not None]
        rets_tr = [v for v in (_safe_float(x.get("net_return_pct")) for x in traded) if v is not None]
        dds_tr = [v for v in (_safe_float(x.get("max_drawdown_pct")) for x in traded) if v is not None]
        shs_tr = [v for v in (_safe_float(x.get("annualized_sharpe")) for x in traded) if v is not None]
        trs = [float(_safe_int(x.get("trades"), 0) or 0) for x in traded]
        fees = [v for v in (_safe_float(x.get("total_fees")) for x in traded) if v is not None]
        yearly_primary_summary.append({
            "year": yr,
            "fold_role": FOLD_ROLES.get(yr, "other"),
            "cost_bps": bps,
            "matched_rows": len(items),
            "with_trades": len(traded),
            "zero_trades": len(items) - len(traded),
            "pct_pos_all": _csv_val_round(_pct_pos(rets_all), 2),
            "pct_pos_traded": _csv_val_round(_pct_pos(rets_tr), 2),
            "median_ret_traded": _csv_val_round(_median_or_none(rets_tr), 3),
            "iqr_ret_traded": _iqr_str(rets_tr, 2),
            "mean_ret_traded": _csv_val_round(_mean_or_none(rets_tr), 3),
            "median_dd_traded": _csv_val_round(_median_or_none(dds_tr), 3),
            "median_sharpe_traded": _csv_val_round(_median_or_none(shs_tr), 3),
            "median_trades": _csv_val_round(_median_or_none(trs), 1),
            "median_fees": _csv_val_round(_median_or_none(fees), 1),
        })

    cohort_group_summary: List[Dict[str, Any]] = []
    for (cg, desc, yr) in sorted(cg_vals.keys()):
        items = cg_vals[(cg, desc, yr)]
        traded = [x for x in items if (_safe_int(x.get("trades"), 0) or 0) > 0]
        rets_tr = [v for v in (_safe_float(x.get("net_return_pct")) for x in traded) if v is not None]
        dds_tr = [v for v in (_safe_float(x.get("max_drawdown_pct")) for x in traded) if v is not None]
        trs = [float(_safe_int(x.get("trades"), 0) or 0) for x in traded]
        cohort_group_summary.append({
            "cohort_group": cg,
            "descriptive_only": desc,
            "year": yr,
            "rows_10bps": len(items),
            "with_trades": len(traded),
            "pct_pos_traded": _csv_val_round(_pct_pos(rets_tr), 2),
            "median_ret_traded": _csv_val_round(_median_or_none(rets_tr), 3),
            "median_dd_traded": _csv_val_round(_median_or_none(dds_tr), 3),
            "median_trades": _csv_val_round(_median_or_none(trs), 1),
        })

    discovery_bucket_summary: List[Dict[str, Any]] = []
    bucket_defs: List[Tuple[str, List[Dict[str, Any]]]] = [
        ("pos_both_23_24_meets_floor", disc_pos_trade_floor),
        ("pos_both_23_24_thin", disc_pos_thin),
        ("pos_avg_only_or_non_pos", disc_neg_or_mixed),
        ("no_trades_23_24", disc_no_trades),
    ]
    if disc_unobserved:
        bucket_defs.append(("unobserved_23_24", disc_unobserved))
    for b_label, b_list in bucket_defs:
        s_vals = [v for v in (_safe_float(x["sel_avg_10bps"]) for x in b_list) if v is not None]
        v25 = [v for v in (_safe_float(x["ret_2025_10bps"]) for x in b_list) if v is not None]
        v26 = [v for v in (_safe_float(x["ret_2026_10bps"]) for x in b_list) if v is not None]
        tr25 = [float(_safe_int(x["tr_2025_10bps"], 0) or 0) for x in b_list if x["tr_2025_10bps"] != ""]
        tr26 = [float(_safe_int(x["tr_2026_10bps"], 0) or 0) for x in b_list if x["tr_2026_10bps"] != ""]
        discovery_bucket_summary.append({
            "discovery_bucket": b_label,
            "count": len(b_list),
            "median_sel_23_24_10bps": _csv_val_round(_median_or_none(s_vals), 3),
            "n_2025": len(v25),
            "median_2025_10bps": _csv_val_round(_median_or_none(v25), 3),
            "pct_pos_2025_10bps": _csv_val_round(_pct_pos(v25), 2),
            "median_tr_2025": _csv_val_round(_median_or_none(tr25), 1),
            "n_2026": len(v26),
            "median_2026_10bps": _csv_val_round(_median_or_none(v26), 3),
            "pct_pos_2026_10bps": _csv_val_round(_pct_pos(v26), 2),
            "median_tr_2026": _csv_val_round(_median_or_none(tr26), 1),
        })

    # Stage C parameter variant wave summary (if present, 2023-24 @10 bps)
    c_variant_waves: List[Dict[str, Any]] = []
    has_c = int(conn.execute("SELECT COUNT(*) FROM evaluations WHERE stage='C_variants' AND status='ok'").fetchone()[0] or 0) > 0
    if has_c:
        cw_sql = """
            SELECT wave, COUNT(*) AS rows_ok,
                   SUM(CASE WHEN COALESCE(trades,0)>0 THEN 1 ELSE 0 END) AS with_trades,
                   AVG(CASE WHEN COALESCE(trades,0)>0 THEN net_return_pct END) AS avg_ret,
                   AVG(CASE WHEN COALESCE(trades,0)>0 THEN max_drawdown_pct END) AS avg_dd,
                   AVG(CASE WHEN COALESCE(trades,0)>0 THEN annualized_sharpe END) AS avg_sh
            FROM evaluations
            WHERE stage='C_variants' AND status='ok' AND ROUND(cost_bps,6)=10.0
            GROUP BY wave ORDER BY avg_ret DESC
        """
        for r in conn.execute(cw_sql).fetchall():
            c_variant_waves.append({
                "wave": str(r["wave"]),
                "rows_ok": int(r["rows_ok"] or 0),
                "with_trades": int(r["with_trades"] or 0),
                "avg_ret_10bps": _csv_val_round(r["avg_ret"], 3),
                "avg_dd_10bps": _csv_val_round(r["avg_dd"], 3),
                "avg_sh_10bps": _csv_val_round(r["avg_sh"], 3),
            })

    return {
        "primary_rows": primary_rows,
        "descriptive_rows": descriptive_rows,
        "yearly_primary_summary": yearly_primary_summary,
        "cohort_group_summary": cohort_group_summary,
        "discovery_bucket_summary": discovery_bucket_summary,
        "c_variant_waves": c_variant_waves,
    }


# ---------------------------------------------------------------------------
# Analysis 6: Cost Pairs (5/10 bps, exact 15/20 when present) & Sensitivity
# ---------------------------------------------------------------------------

def analyze_costs(conn: sqlite3.Connection, schema: Mapping[str, List[str]]) -> Dict[str, Any]:
    if "evaluations" not in schema:
        return {
            "cost_curve_summary": [],
            "pair_rows": [],
            "pair_summary": {},
            "participation_summary": [],
            "counts_by_bps": {},
        }

    # Exact per-cost summary across all ok rows
    cost_curve_summary: List[Dict[str, Any]] = []
    counts_by_bps: Dict[float, int] = {}
    curve_by_bps: Dict[float, List[Dict[str, Any]]] = defaultdict(list)

    sql_all = """
        SELECT cost_bps, status, descriptive_only, trades, net_return_pct,
               max_drawdown_pct, total_fees, charges_pct_cap, annualized_sharpe
        FROM evaluations
        WHERE status IN ('ok', 'sparse_zero_signals') AND cost_bps IS NOT NULL
    """
    for r in conn.execute(sql_all).fetchall():
        cb = _round_cost(r["cost_bps"])
        if cb is None:
            continue
        counts_by_bps[cb] = counts_by_bps.get(cb, 0) + 1
        if _safe_int(r["descriptive_only"], 0) == 0:
            curve_by_bps[cb].append(dict(r))

    for cb in sorted(curve_by_bps.keys()):
        items = curve_by_bps[cb]
        traded = [x for x in items if (_safe_int(x.get("trades"), 0) or 0) > 0]
        rets = [v for v in (_safe_float(x.get("net_return_pct")) for x in traded) if v is not None]
        fees = [v for v in (_safe_float(x.get("total_fees")) for x in traded) if v is not None]
        chgs = [v for v in (_safe_float(x.get("charges_pct_cap")) for x in traded) if v is not None]
        shs = [v for v in (_safe_float(x.get("annualized_sharpe")) for x in traded) if v is not None]
        tag = "sensitivity_zero_cost" if abs(cb) < 1e-9 else "net_after_fees"
        cost_curve_summary.append({
            "cost_bps": cb,
            "mode_note": tag,
            "rows_total_all_cohorts": counts_by_bps.get(cb, 0),
            "rows_primary": len(items),
            "with_trades_primary": len(traded),
            "pct_pos_traded": _csv_val_round(_pct_pos(rets), 2),
            "median_ret_traded": _csv_val_round(_median_or_none(rets), 3),
            "mean_ret_traded": _csv_val_round(_mean_or_none(rets), 3),
            "median_sharpe_traded": _csv_val_round(_median_or_none(shs), 3),
            "median_fees": _csv_val_round(_median_or_none(fees), 1),
            "median_charges_pct_cap": _csv_val_round(_median_or_none(chgs), 3),
        })

    # Exact paired comparison on (config_id, category, strategy, profile, tf, sleeve, side_mode, year, participation)
    sql_pairs = """
        SELECT stage, config_id, category, descriptive_only, strategy, profile,
               tf, sleeve, side_mode, year, participation, cost_bps,
               net_return_pct, max_drawdown_pct, trades, total_fees, annualized_sharpe
        FROM evaluations
        WHERE status = 'ok'
          AND ROUND(cost_bps, 6) IN (0.0, 5.0, 10.0, 15.0, 20.0, 30.0)
    """
    grouped: Dict[Tuple[Any, ...], Dict[float, Dict[str, Any]]] = defaultdict(dict)
    for r in conn.execute(sql_pairs).fetchall():
        d = dict(r)
        cb = _round_cost(d["cost_bps"])
        pt = _round_part(d["participation"])
        if cb is None or pt is None:
            continue
        key = (
            str(d["config_id"]), str(d["category"]), str(d["strategy"]), int(d["profile"]),
            str(d["tf"]), str(d["sleeve"]), int(d["side_mode"]), int(d["year"]), pt,
        )
        existing = grouped[key].get(cb)
        if existing is None or STAGE_PRIORITY.get(str(d["stage"]), 99) < STAGE_PRIORITY.get(str(existing["stage"]), 99):
            grouped[key][cb] = d

    pair_rows: List[Dict[str, Any]] = []
    n_pairs_5_10 = 0
    n_unpaired_5 = 0
    n_unpaired_10 = 0
    n_flip_pos5_neg10 = 0
    n_trade_drift_5_10 = 0
    deltas_5_10: List[float] = []
    n_with_15 = 0
    n_with_20 = 0
    deltas_10_15: List[float] = []
    deltas_15_20: List[float] = []
    surv_10_to_15 = 0
    pos_10_with_15 = 0
    surv_10_to_20 = 0
    pos_10_with_20 = 0

    for key, by_c in grouped.items():
        has5 = 5.0 in by_c
        has10 = 10.0 in by_c
        has15 = 15.0 in by_c
        has20 = 20.0 in by_c
        if has5 and not has10:
            n_unpaired_5 += 1
        elif has10 and not has5:
            n_unpaired_10 += 1

        if has10 and has15:
            r10_t = by_c[10.0]
            r15_t = by_c[15.0]
            ret10_t = _safe_float(r10_t["net_return_pct"])
            ret15_t = _safe_float(r15_t["net_return_pct"])
            tr10_t = _safe_int(r10_t["trades"], 0) or 0
            d15_10_t = (ret15_t - ret10_t) if (ret15_t is not None and ret10_t is not None) else None
            n_with_15 += 1
            if d15_10_t is not None and tr10_t > 0:
                deltas_10_15.append(d15_10_t)
            if ret10_t is not None and ret10_t > 0.0 and ret15_t is not None:
                pos_10_with_15 += 1
                if ret15_t > 0.0:
                    surv_10_to_15 += 1
        if has10 and has20:
            r10_t = by_c[10.0]
            r20_t = by_c[20.0]
            r15_t = by_c.get(15.0)
            ret10_t = _safe_float(r10_t["net_return_pct"])
            ret15_t = _safe_float(r15_t["net_return_pct"]) if r15_t is not None else None
            ret20_t = _safe_float(r20_t["net_return_pct"])
            d20_15_t = (ret20_t - ret15_t) if (ret20_t is not None and ret15_t is not None) else None
            n_with_20 += 1
            if d20_15_t is not None and r15_t is not None and (_safe_int(r15_t["trades"], 0) or 0) > 0:
                deltas_15_20.append(d20_15_t)
            if ret10_t is not None and ret10_t > 0.0 and ret20_t is not None:
                pos_10_with_20 += 1
                if ret20_t > 0.0:
                    surv_10_to_20 += 1

        if not (has5 and has10):
            continue

        n_pairs_5_10 += 1
        r5 = by_c[5.0]
        r10 = by_c[10.0]
        r15 = by_c.get(15.0)
        r20 = by_c.get(20.0)
        r0 = by_c.get(0.0)

        ret5 = _safe_float(r5["net_return_pct"])
        ret10 = _safe_float(r10["net_return_pct"])
        tr5 = _safe_int(r5["trades"], 0) or 0
        tr10 = _safe_int(r10["trades"], 0) or 0
        d10_5 = (ret10 - ret5) if (ret10 is not None and ret5 is not None) else None
        if d10_5 is not None and (tr5 > 0 or tr10 > 0):
            deltas_5_10.append(d10_5)
        if ret5 is not None and ret10 is not None and ret5 > 0.0 and ret10 <= 0.0:
            n_flip_pos5_neg10 += 1
        if tr5 != tr10:
            n_trade_drift_5_10 += 1

        ret15 = _safe_float(r15["net_return_pct"]) if r15 is not None else None
        ret20 = _safe_float(r20["net_return_pct"]) if r20 is not None else None
        d15_10 = (ret15 - ret10) if (ret15 is not None and ret10 is not None) else None
        d20_15 = (ret20 - ret15) if (ret20 is not None and ret15 is not None) else None

        cfg_id, cat, strat, prof, tf, sl, sm, yr, pt = key
        pair_rows.append({
            "config_id": cfg_id,
            "stage_10bps": str(r10["stage"]),
            "category": cat,
            "descriptive_only": _safe_int(r10["descriptive_only"], 0),
            "strategy": strat,
            "profile": prof,
            "tf": tf,
            "sleeve": sl,
            "side_label": SIDE_LABELS.get(sm, str(sm)),
            "year": yr,
            "participation": pt,
            "ret_0bps_sens_only": _csv_val_round(_safe_float(r0["net_return_pct"]) if r0 else None, 3),
            "ret_5bps": _csv_val_round(ret5, 3),
            "ret_10bps": _csv_val_round(ret10, 3),
            "delta_10_minus_5": _csv_val_round(d10_5, 3),
            "ret_15bps": _csv_val_round(ret15, 3),
            "ret_20bps": _csv_val_round(ret20, 3),
            "delta_15_minus_10": _csv_val_round(d15_10, 3),
            "delta_20_minus_15": _csv_val_round(d20_15, 3),
            "trades_5bps": tr5,
            "trades_10bps": tr10,
            "trade_drift": int(tr5 != tr10),
            "fees_5bps": _csv_val_round(_safe_float(r5["total_fees"]), 1),
            "fees_10bps": _csv_val_round(_safe_float(r10["total_fees"]), 1),
            "dd_10bps": _csv_val_round(_safe_float(r10["max_drawdown_pct"]), 3),
            "sh_10bps": _csv_val_round(_safe_float(r10["annualized_sharpe"]), 3),
        })

    # Prioritize rows with 15/20 bps then largest drag magnitude
    pair_rows.sort(key=lambda r: (
        0 if (r["ret_15bps"] != "" or r["ret_20bps"] != "") else 1,
        int(r["descriptive_only"] or 0),
        _safe_float(r["delta_10_minus_5"]) if _safe_float(r["delta_10_minus_5"]) is not None else 0.0,
    ))

    # Participation sensitivity if present
    participation_summary: List[Dict[str, Any]] = []
    if int(conn.execute("SELECT COUNT(*) FROM evaluations WHERE wave='D_participation' AND status='ok'").fetchone()[0] or 0) > 0:
        ps_sql = """
            SELECT participation, COUNT(*) AS rows_ok,
                   SUM(CASE WHEN COALESCE(trades,0)>0 THEN 1 ELSE 0 END) AS with_trades,
                   AVG(CASE WHEN COALESCE(trades,0)>0 THEN net_return_pct END) AS avg_ret,
                   AVG(CASE WHEN COALESCE(trades,0)>0 THEN max_drawdown_pct END) AS avg_dd,
                   AVG(CASE WHEN COALESCE(trades,0)>0 THEN annualized_sharpe END) AS avg_sh
            FROM evaluations
            WHERE wave='D_participation' AND status='ok' AND ROUND(cost_bps,6)=10.0
            GROUP BY participation ORDER BY participation
        """
        for r in conn.execute(ps_sql).fetchall():
            pt_v = _safe_float(r["participation"])
            note = "sensitivity_uncapped_volume" if (pt_v is not None and abs(pt_v) < 1e-9) else ""
            participation_summary.append({
                "participation": pt_v,
                "note": note,
                "rows_ok": int(r["rows_ok"] or 0),
                "with_trades": int(r["with_trades"] or 0),
                "avg_ret_10bps": _csv_val_round(r["avg_ret"], 3),
                "avg_dd_10bps": _csv_val_round(r["avg_dd"], 3),
                "avg_sh_10bps": _csv_val_round(r["avg_sh"], 3),
            })

    return {
        "cost_curve_summary": cost_curve_summary,
        "pair_rows": pair_rows,
        "pair_summary": {
            "n_pairs_5_10": n_pairs_5_10,
            "n_unpaired_5": n_unpaired_5,
            "n_unpaired_10": n_unpaired_10,
            "n_flip_pos5_neg10": n_flip_pos5_neg10,
            "n_trade_drift_5_10": n_trade_drift_5_10,
            "median_delta_10_minus_5_traded": _median_or_none(deltas_5_10),
            "iqr_delta_10_minus_5_traded": _iqr_str(deltas_5_10, 3),
            "n_pairs_with_15bps": n_with_15,
            "n_pairs_with_20bps": n_with_20,
            "median_delta_15_minus_10_traded": _median_or_none(deltas_10_15),
            "median_delta_20_minus_15_traded": _median_or_none(deltas_15_20),
            "pos_10_with_15": pos_10_with_15,
            "surv_10_to_15": surv_10_to_15,
            "pos_10_with_20": pos_10_with_20,
            "surv_10_to_20": surv_10_to_20,
        },
        "participation_summary": participation_summary,
        "counts_by_bps": counts_by_bps,
    }


# ---------------------------------------------------------------------------
# Analysis 7: Thin False Positives & Fragile Winners
# ---------------------------------------------------------------------------

def analyze_thin_false_positives(
    primary_rows: Sequence[Mapping[str, Any]],
    pair_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    # Build cost-fragile lookup from exact paired 5/10/15/20 rows (primary only)
    fragile_5_10: Set[Tuple[str, str, int, str, str, str]] = set()
    fragile_10_1520: Set[Tuple[str, str, int, str, str, str]] = set()
    for pr in pair_rows:
        if (_safe_int(pr.get("descriptive_only"), 0) or 0) != 0:
            continue
        k = (
            str(pr["category"]), str(pr["strategy"]), int(pr["profile"]),
            str(pr["tf"]), str(pr["sleeve"]), str(pr["side_label"]),
        )
        r5 = _safe_float(pr["ret_5bps"])
        r10 = _safe_float(pr["ret_10bps"])
        r15 = _safe_float(pr["ret_15bps"])
        r20 = _safe_float(pr["ret_20bps"])
        if r5 is not None and r10 is not None and r5 > 0.0 and r10 <= 0.0:
            fragile_5_10.add(k)
        if r10 is not None and r10 > 0.0:
            if (r15 is not None and r15 <= 0.0) or (r20 is not None and r20 <= 0.0):
                fragile_10_1520.add(k)

    flag_counts: Counter = Counter()
    flagged_rows: List[Dict[str, Any]] = []

    for r in primary_rows:
        r23 = _safe_float(r["ret_2023_10bps"])
        r24 = _safe_float(r["ret_2024_10bps"])
        r25 = _safe_float(r["ret_2025_10bps"])
        r26 = _safe_float(r["ret_2026_10bps"])
        sel_avg = _safe_float(r["sel_avg_10bps"])
        t23 = _safe_int(r["tr_2023_10bps"], 0) or 0
        t24 = _safe_int(r["tr_2024_10bps"], 0) or 0
        sel_tr = _safe_int(r["sel_trades_total"], 0) or 0
        floor = _trade_floor_for_sleeve(str(r["sleeve"]))
        k = (
            str(r["category"]), str(r["strategy"]), int(r["profile"]),
            str(r["tf"]), str(r["sleeve"]), str(r["side_label"]),
        )

        flags: List[str] = []
        is_disc_pos = (sel_avg is not None and sel_avg > 0.0)
        both_pos_2324 = (r23 is not None and r23 > 0.0 and r24 is not None and r24 > 0.0)

        if is_disc_pos and sel_tr < floor:
            flags.append("thin_trades_below_floor")
        if is_disc_pos and ((r23 is not None and t23 < 5) or (r24 is not None and t24 < 5)):
            flags.append("thin_single_year_lt5_trades")
        if is_disc_pos and ((r23 is not None and r23 <= 0.0) or (r24 is not None and r24 <= 0.0)):
            flags.append("single_year_spike_mixed_sign")
        if both_pos_2324 and ((r25 is not None and r25 <= 0.0) or (r26 is not None and r26 <= 0.0)):
            flags.append("discovery_pos_reversed_2025_26")
        if k in fragile_5_10:
            flags.append("cost_fragile_pos5_neg10")
        if is_disc_pos and k in fragile_10_1520:
            flags.append("cost_fragile_pos10_neg15_20")

        if not flags:
            continue
        for fl in flags:
            flag_counts[fl] += 1
        flagged_rows.append({
            "category": r["category"],
            "strategy": r["strategy"],
            "profile": r["profile"],
            "tf": r["tf"],
            "sleeve": r["sleeve"],
            "side_label": r["side_label"],
            "flags": ";".join(flags),
            "n_flags": len(flags),
            "sel_avg_10bps": r["sel_avg_10bps"],
            "ret_2023_10bps": r["ret_2023_10bps"],
            "ret_2024_10bps": r["ret_2024_10bps"],
            "sel_trades_total": sel_tr,
            "trade_floor": floor,
            "ret_2025_10bps": r["ret_2025_10bps"],
            "tr_2025_10bps": r["tr_2025_10bps"],
            "ret_2026_10bps": r["ret_2026_10bps"],
            "tr_2026_10bps": r["tr_2026_10bps"],
            "params_short": r["params_short"],
        })

    flagged_rows.sort(key=lambda r: (
        -int(r["n_flags"]),
        -(_safe_float(r["sel_avg_10bps"]) if _safe_float(r["sel_avg_10bps"]) is not None else -1e9),
        int(r["sel_trades_total"]),
    ))

    return {
        "flag_counts": dict(flag_counts),
        "total_flagged": len(flagged_rows),
        "rows": flagged_rows,
    }


# ---------------------------------------------------------------------------
# Analysis 8: Comparable Controls, Benchmark, Catalog 97, Overlays, Proxies
# ---------------------------------------------------------------------------

def analyze_controls_and_proxies(
    conn: sqlite3.Connection,
    schema: Mapping[str, List[str]],
    families: Mapping[str, Dict[str, Any]],
    panel_stats: Sequence[Mapping[str, Any]],
    catalog_rows: Sequence[Mapping[str, Any]],
    catalog_source: str,
) -> Dict[str, Any]:
    # 1. Catalog summary (exact counts from CSV / book_catalog)
    disp_counts: Counter = Counter()
    cat_status_counts: Counter = Counter()
    primary_fam_counts: Counter = Counter()
    overlay_pdfs: List[str] = []
    blocked_pdfs: List[str] = []
    external_overlay_pdfs: List[str] = []
    canonical_to_proxies: Dict[str, Set[str]] = {k: set(v) for k, v in KNOWN_CANONICAL_PROXIES.items()}
    catalog_export_rows: List[Dict[str, Any]] = []

    for r in catalog_rows:
        fn = str(r.get("filename") or r.get("rel_path") or "")
        disp = str(r.get("disposition") or "unknown").lower()
        st = str(r.get("status") or "unknown").lower()
        pfam = str(r.get("primary_family") or "").strip()
        fams_raw = [x.strip() for x in str(r.get("families") or "").split(";") if x.strip()]
        notes = str(r.get("notes") or "")

        disp_counts[disp] += 1
        cat_status_counts[st] += 1
        if pfam:
            primary_fam_counts[pfam] += 1
        if st == "overlay" or disp == "overlay":
            overlay_pdfs.append(fn)
            if not pfam:
                external_overlay_pdfs.append(fn)
        if st == "blocked" or disp == "blocked":
            blocked_pdfs.append(fn)

        canon_in_row = [f for f in fams_raw if f.endswith("_canonical")]
        non_canon_in_row = [f for f in fams_raw if not f.endswith("_canonical")]
        for cf in canon_in_row:
            s = canonical_to_proxies.setdefault(cf, set())
            for nf in non_canon_in_row:
                s.add(nf)

        catalog_export_rows.append({
            "filename": fn,
            "disposition": disp,
            "status": st,
            "primary_family": pfam,
            "families": ";".join(fams_raw),
            "db_family_status": families.get(pfam, {}).get("status", "") if pfam else "external_engine_overlay",
            "duplicate_of": str(r.get("duplicate_of") or ""),
            "notes": notes,
        })

    # DB families by status
    db_fam_by_status: Dict[str, List[str]] = defaultdict(list)
    for slug, info in sorted(families.items()):
        db_fam_by_status[info["status"]].append(slug)

    # 2. Comparable controls across years (all_ordinary_equity, 10 bps, baseline profile=0)
    controls_rows: List[Dict[str, Any]] = []

    # 2a. Benchmark NIFTYBEES rows per (year, tf)
    for p in panel_stats:
        controls_rows.append({
            "control_type": "benchmark_niftybees",
            "control_name": "NIFTYBEES",
            "compared_to": "buy_and_hold_local_panel",
            "category": "benchmark",
            "tf": str(p.get("tf")),
            "sleeve": "benchmark",
            "side_label": "long",
            "year": _safe_int(p.get("year")),
            "cost_bps": 0.0,
            "control_ret_pct": _csv_val_round(p.get("bench_ret_pct"), 3),
            "target_ret_pct": "",
            "delta_target_minus_control": "",
            "control_dd_pct": _csv_val_round(p.get("bench_max_dd_pct"), 3),
            "control_sharpe": _csv_val_round(p.get("bench_sharpe"), 3),
            "control_trades": "",
            "note": f"days={p.get('n_days_trade')} B/D/N={p.get('bench_bull_days')}/{p.get('bench_bear_days')}/{p.get('bench_neutral_days')}",
        })

    # 2b. Strategy control pairs (e.g., ctrl_raw_ob vs order_block)
    ctrl_slugs = [s for s in sorted(families.keys()) if s.startswith("ctrl_") or s in KNOWN_CONTROL_TARGETS]
    if "evaluations" in schema and ctrl_slugs:
        for ctrl_slug in ctrl_slugs:
            target_slug = KNOWN_CONTROL_TARGETS.get(ctrl_slug, "")
            if not target_slug:
                continue
            sql_c = """
                SELECT c.category, c.tf, c.sleeve, c.side_label, c.year, c.cost_bps,
                       c.net_return_pct AS ctrl_ret, c.max_drawdown_pct AS ctrl_dd,
                       c.annualized_sharpe AS ctrl_sh, c.trades AS ctrl_tr,
                       t.net_return_pct AS tgt_ret, t.max_drawdown_pct AS tgt_dd,
                       t.annualized_sharpe AS tgt_sh, t.trades AS tgt_tr
                FROM evaluations c
                LEFT JOIN evaluations t
                  ON t.stage = c.stage
                 AND t.category = c.category
                 AND t.profile = c.profile
                 AND t.tf = c.tf
                 AND t.sleeve = c.sleeve
                 AND t.side_mode = c.side_mode
                 AND t.year = c.year
                 AND ROUND(t.cost_bps, 6) = ROUND(c.cost_bps, 6)
                 AND t.strategy = ?
                 AND t.status IN ('ok', 'sparse_zero_signals')
                WHERE c.strategy = ?
                  AND c.stage = 'A_core'
                  AND c.profile = 0
                  AND ROUND(c.cost_bps, 6) IN (5.0, 10.0)
                  AND c.status IN ('ok', 'sparse_zero_signals')
                ORDER BY c.tf, c.sleeve, c.side_mode, c.year, c.cost_bps
            """
            for r in conn.execute(sql_c, (target_slug, ctrl_slug)).fetchall():
                cr = _safe_float(r["ctrl_ret"])
                tr = _safe_float(r["tgt_ret"])
                delta = (tr - cr) if (tr is not None and cr is not None) else None
                controls_rows.append({
                    "control_type": "raw_vs_filtered_control",
                    "control_name": ctrl_slug,
                    "compared_to": target_slug,
                    "category": str(r["category"]),
                    "tf": str(r["tf"]),
                    "sleeve": str(r["sleeve"]),
                    "side_label": str(r["side_label"]),
                    "year": _safe_int(r["year"]),
                    "cost_bps": _round_cost(r["cost_bps"]),
                    "control_ret_pct": _csv_val_round(cr, 3),
                    "target_ret_pct": _csv_val_round(tr, 3),
                    "delta_target_minus_control": _csv_val_round(delta, 3),
                    "control_dd_pct": _csv_val_round(r["ctrl_dd"], 3),
                    "control_sharpe": _csv_val_round(r["ctrl_sh"], 3),
                    "control_trades": _safe_int(r["ctrl_tr"], ""),
                    "note": f"tgt_tr={_safe_int(r['tgt_tr'], 'NA')} tgt_dd={_fmt_num(r['tgt_dd'])}",
                })

    # 2c. Direct vs Proxy family status summary across years (A_core, all_ordinary_equity, 5/10 bps)
    status_year_rows: List[Dict[str, Any]] = []
    if "evaluations" in schema:
        grouped_sy: Dict[Tuple[str, int, float], List[Dict[str, Any]]] = defaultdict(list)
        fams_sy: Dict[Tuple[str, int, float], Set[str]] = defaultdict(set)
        for r in conn.execute(
            "SELECT family_status, strategy, year, cost_bps, net_return_pct, max_drawdown_pct, "
            "trades, active_eq_days_pct, excess_vs_bench_pct "
            "FROM evaluations WHERE stage='A_core' AND status='ok' AND ROUND(cost_bps,6) IN (5.0, 10.0)"
        ).fetchall():
            cb = _round_cost(r["cost_bps"])
            if cb is None:
                continue
            k = (str(r["family_status"]), int(r["year"]), cb)
            grouped_sy[k].append(dict(r))
            fams_sy[k].add(str(r["strategy"]))

        for k in sorted(grouped_sy.keys()):
            fst, yr, cb = k
            items = grouped_sy[k]
            traded = [x for x in items if (_safe_int(x.get("trades"), 0) or 0) > 0]
            rets = [v for v in (_safe_float(x.get("net_return_pct")) for x in traded) if v is not None]
            exs = [v for v in (_safe_float(x.get("excess_vs_bench_pct")) for x in traded) if v is not None]
            act = [v for v in (_safe_float(x.get("active_eq_days_pct")) for x in traded) if v is not None]
            status_year_rows.append({
                "family_status": fst,
                "year": yr,
                "cost_bps": cb,
                "n_families": len(fams_sy[k]),
                "rows_ok": len(items),
                "with_trades": len(traded),
                "pct_pos_traded": _csv_val_round(_pct_pos(rets), 2),
                "median_ret_traded": _csv_val_round(_median_or_none(rets), 3),
                "median_excess_vs_bench": _csv_val_round(_median_or_none(exs), 3),
                "median_active_days_pct": _csv_val_round(_median_or_none(act), 2),
            })

    # 2d. Specific proxy performance vs canonical blocked inputs (2023-24 vs 2025-26 @10 bps, A_core)
    proxy_comp_rows: List[Dict[str, Any]] = []
    if "evaluations" in schema:
        for canon_name in sorted(canonical_to_proxies.keys()):
            proxies = sorted(canonical_to_proxies[canon_name])
            if not proxies:
                proxy_comp_rows.append({
                    "canonical_input": canon_name,
                    "proxy_family": "(none - blocked)",
                    "db_status": families.get(canon_name, {}).get("status", "blocked"),
                    "n_23_24": 0,
                    "med_23_24_10bps": "",
                    "n_25_26": 0,
                    "med_25_26_10bps": "",
                    "note": families.get(canon_name, {}).get("limitations", "missing canonical input"),
                })
                continue
            for pf in proxies:
                if pf not in families:
                    continue
                p_rows = conn.execute(
                    "SELECT year, net_return_pct, trades FROM evaluations "
                    "WHERE stage='A_core' AND strategy=? AND status='ok' AND ROUND(cost_bps,6)=10.0",
                    (pf,),
                ).fetchall()
                s_vals = [float(r["net_return_pct"]) for r in p_rows if int(r["year"]) in (2023, 2024) and _safe_float(r["net_return_pct"]) is not None and (_safe_int(r["trades"], 0) or 0) > 0]
                l_vals = [float(r["net_return_pct"]) for r in p_rows if int(r["year"]) in (2025, 2026) and _safe_float(r["net_return_pct"]) is not None and (_safe_int(r["trades"], 0) or 0) > 0]
                proxy_comp_rows.append({
                    "canonical_input": canon_name,
                    "proxy_family": pf,
                    "db_status": families.get(pf, {}).get("status", "unknown"),
                    "n_23_24": len(s_vals),
                    "med_23_24_10bps": _csv_val_round(_median_or_none(s_vals), 3),
                    "n_25_26": len(l_vals),
                    "med_25_26_10bps": _csv_val_round(_median_or_none(l_vals), 3),
                    "note": f"proxy substitute for blocked {canon_name}",
                })

    return {
        "catalog_source": catalog_source,
        "catalog_total_rows": len(catalog_rows),
        "disp_counts": dict(disp_counts),
        "cat_status_counts": dict(cat_status_counts),
        "unique_primary_families_in_catalog": len(primary_fam_counts),
        "overlay_pdf_count": len(overlay_pdfs),
        "external_overlay_pdfs": external_overlay_pdfs,
        "blocked_pdf_count": len(blocked_pdfs),
        "db_fam_by_status": {k: v for k, v in sorted(db_fam_by_status.items())},
        "canonical_to_proxies": {k: sorted(v) for k, v in sorted(canonical_to_proxies.items())},
        "catalog_export_rows": catalog_export_rows,
        "controls_rows": controls_rows,
        "status_year_rows": status_year_rows,
        "proxy_comp_rows": proxy_comp_rows,
    }


# ---------------------------------------------------------------------------
# Analysis 9: Optional interactions/ and robustness/ directories
# ---------------------------------------------------------------------------

def _count_file_lines_safe(path: Path, max_bytes: int) -> Any:
    try:
        sz = path.stat().st_size
    except OSError:
        return "NA"
    if sz > max_bytes:
        return "skipped_size"
    lines = 0
    try:
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                lines += chunk.count(b"\n")
        return max(0, lines - 1)  # approximate data rows excluding header
    except Exception:
        return "NA"


def scan_optional_dirs(out_dir: Path, quick: bool) -> Dict[str, Any]:
    results: Dict[str, Any] = {
        "any_present": False,
        "dirs": {},
        "rows": [],
    }
    csv_limit = QUICK_CSV_LINE_COUNT_MAX_BYTES if quick else FULL_CSV_LINE_COUNT_MAX_BYTES

    for dname in ("interactions", "robustness"):
        dpath = out_dir / dname
        if not dpath.exists() or not dpath.is_dir():
            continue
        files: List[Path] = []
        try:
            for root, _dirs, fnames in os.walk(dpath):
                for fn in sorted(fnames):
                    # Ignore atomic write temp files
                    if fn.endswith(".tmp") or ".tmp." in fn:
                        continue
                    files.append(Path(root) / fn)
        except OSError:
            continue
        if not files:
            continue

        results["any_present"] = True
        ext_counts: Counter = Counter()
        total_bytes = 0
        latest_mtime = 0.0
        dir_rows: List[Dict[str, Any]] = []

        for fp in sorted(files):
            try:
                st = fp.stat()
            except OSError:
                continue
            ext = fp.suffix.lower() or "(no_ext)"
            ext_counts[ext] += 1
            total_bytes += st.st_size
            latest_mtime = max(latest_mtime, st.st_mtime)
            rel = str(fp.relative_to(out_dir)).replace("\\", "/")
            mtime_iso = datetime.fromtimestamp(st.st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            data_rows: Any = ""
            summary_note = ""

            if ext == ".csv":
                data_rows = _count_file_lines_safe(fp, csv_limit)
            elif ext == ".json" and st.st_size <= JSON_PARSE_MAX_BYTES:
                obj, err = _load_sidecar_json(fp)
                if obj is not None:
                    pick = []
                    for k in ("status", "stage", "completed", "completed_ok", "error_count", "n_rows", "rows", "count"):
                        if k in obj:
                            pick.append(f"{k}={obj[k]}")
                    summary_note = "; ".join(pick[:6])
                elif err:
                    summary_note = f"parse_err:{err}"
            elif ext in (".sqlite", ".db"):
                if quick and st.st_size > QUICK_OPTIONAL_DB_COUNT_MAX_BYTES:
                    summary_note = "sqlite_present_count_skipped_quick"
                else:
                    try:
                        oc = _open_db_ro(fp, timeout_sec=10.0)
                        try:
                            oschema = _inspect_schema(oc)
                            t_parts = []
                            for tn in sorted(oschema.keys()):
                                try:
                                    cnt = int(oc.execute(f'SELECT COUNT(*) FROM "{tn}"').fetchone()[0] or 0)
                                    t_parts.append(f"{tn}={cnt}")
                                except sqlite3.Error:
                                    t_parts.append(f"{tn}=err")
                            summary_note = "; ".join(t_parts[:8])
                        finally:
                            oc.close()
                    except Exception as exc:
                        summary_note = f"sqlite_open_err:{type(exc).__name__}"

            rec = {
                "directory": dname,
                "rel_path": rel,
                "ext": ext,
                "size_bytes": st.st_size,
                "mtime_utc": mtime_iso,
                "approx_data_rows": data_rows,
                "summary": summary_note,
            }
            dir_rows.append(rec)
            results["rows"].append(rec)

        results["dirs"][dname] = {
            "file_count": len(dir_rows),
            "total_bytes": total_bytes,
            "latest_mtime_utc": datetime.fromtimestamp(latest_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if latest_mtime > 0 else "",
            "ext_counts": dict(ext_counts),
        }

    return results


# ---------------------------------------------------------------------------
# Markdown Renderer (findings.md)
# ---------------------------------------------------------------------------

def render_findings_md(
    *,
    out_dir: Path,
    db_path: Path,
    quick: bool,
    snapshot_utc: str,
    progress: Optional[Dict[str, Any]],
    pipeline: Optional[Dict[str, Any]],
    run_cfg: Optional[Dict[str, Any]],
    meta: Mapping[str, str],
    panel_stats: Sequence[Mapping[str, Any]],
    stage_info: Mapping[str, Any],
    cov: Mapping[str, Any],
    integrity: Sequence[Mapping[str, Any]],
    frozen_rows: Sequence[Mapping[str, Any]],
    freeze_info: Mapping[str, Any],
    core: Mapping[str, Any],
    costs: Mapping[str, Any],
    tfp: Mapping[str, Any],
    ctrl: Mapping[str, Any],
    opt: Mapping[str, Any],
    warnings: Sequence[str],
) -> str:
    max_rows = QUICK_MAX_MD_ROWS if quick else FULL_MAX_MD_ROWS
    lines: List[str] = []

    lines.append("# Indian ICT/SMC Wide Research — Review Findings")
    lines.append("")
    lines.append(f"- **Snapshot (UTC)**: `{snapshot_utc}` | **Mode**: `{'quick' if quick else 'full'}` | **Review v**: `{REVIEW_VERSION}`")
    lines.append(f"- **Output dir**: `{out_dir.as_posix()}` | **DB**: `{db_path.name}` (read-only WAL snapshot)")
    if progress:
        lines.append(
            f"- **Live Runner State**: status=`{progress.get('status')}` | stage=`{progress.get('stage')}` | "
            f"updated=`{progress.get('updated_utc')}` | mem=`{_fmt_num(progress.get('memory_mb'), 0)} MB` | "
            f"errors=`{progress.get('error_count', 0)}`"
        )
    if pipeline:
        lines.append(
            f"- **Pipeline State**: stage=`{pipeline.get('stage')}` | exit_codes=`{json.dumps(pipeline.get('exit_codes', {}), sort_keys=True)}`"
        )
    lines.append(
        f"- **DB Totals**: `{stage_info.get('total_rows', 0)}` evaluation rows | "
        f"`{stage_info.get('distinct_configs_ok', 0)}` distinct ok configs | "
        f"years=`{stage_info.get('distinct_years', [])}` | tfs=`{stage_info.get('distinct_tfs', [])}` | "
        f"costs=`{stage_info.get('distinct_costs', [])}`"
    )
    lines.append("")

    # Mandatory disclosures
    lines.append("## Critical Disclosures & Epistemic Boundaries")
    lines.append("")
    lines.append("- The study ranks strategies on 2023 and 2024. It uses 2025 and 2026 for historical checks because earlier experiments in this workspace had already examined both years.")
    lines.append("- Returns, drawdowns, and Sharpe ratios describe historical simulations after modeled fees and slippage.")
    related_reports = (
        ("Weekly cost-stress shortlist", "historical_shortlist.md"),
        ("Category cost stress", "category_stress/report.md"),
        ("Expanded category cost replay", "category_stress_expanded/report.md"),
        ("Book-based targets versus matched 2R", "theory_exits/report.md"),
        ("Book content audit", "book_audit/book_content_audit.md"),
        ("Book-driven follow-up simulations", "book_models/report_live.md"),
        ("Matched hyperparameter interactions", "interactions/report_interactions.md"),
        ("Individual-stock dispersion", "robustness/report.md"),
    )
    links = [f"[{title}](../{path})" for title, path in related_reports if (out_dir / path).is_file()]
    if links:
        lines.append("- " + " · ".join(links))
    lines.append("- **Not all recipes are standalone**: The catalog maps `" + str(ctrl["catalog_total_rows"]) + "` source documents (`" + str(ctrl["catalog_source"]) + "`), separating direct strategies, proxies, `" + str(len(ctrl["db_fam_by_status"].get("overlay", []))) + "` overlay families (plus external position-sizing engine overlay), course notes, duplicates, and blocked concepts with missing canonical inputs.")
    lines.append("- **Multiple-testing / winner's curse**: `" + str(stage_info.get("distinct_configs_ok", 0)) + "` distinct ok configurations exist in this DB snapshot. Selection-fold rankings carry selection bias; inspect paired 2025/2026 decay, trade floors, and cost survival.")
    lines.append("- **Shorting & execution assumptions**: Cash-intraday shorts (1h/2h) assume theoretical availability, >=100% notional collateral (no leverage), and 15:15 IST square-off; borrow, auction, circuit, and ban constraints are not evidenced locally. Delivery (1h/2h/1d) and weekly (1w) sleeves are strictly long-only.")
    lines.append("- Industry groups use current NSE Indices constituent snapshots. Flagged securities and funds appear as descriptive groups. The source snapshot may omit delisted stocks and historical listing or short-sale restrictions.")
    lines.append(
        f"- **Metadata availability**: `cap.csv` available=`{meta.get('cap_csv_available', 'unknown')}` | "
        f"`industry.csv` available=`{meta.get('industry_csv_available', 'unknown')}` | "
        f"Stage B ok `(year,tf)` panels=`{stage_info.get('b_panels_ok', 0)}/16`"
    )
    if warnings:
        for w in warnings[:12]:
            lines.append(f"- **Sidecar warning**: {_md_escape(w)}")
    lines.append("")

    # 1. Stage Summary
    lines.append("## 1. Stage & Execution Status")
    lines.append("")
    if stage_info["rows"]:
        lines.append("| Stage | Status | Rows | Strategies | Configs | Categories | Years | TFs | Last Updated (UTC) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---|")
        for r in stage_info["rows"]:
            lines.append(
                f"| {_md_escape(r['stage'])} | {_md_escape(r['status'])} | {int(r['row_count'])} | "
                f"{int(r['distinct_strategies'])} | {int(r['distinct_configs'])} | {int(r['distinct_categories'])} | "
                f"{int(r['distinct_years'])} | {int(r['distinct_tfs'])} | {_md_escape(r['max_created_utc'])} |"
            )
    else:
        lines.append("_No rows present in `evaluations`._")
    lines.append("")

    # 2. Exact Coverage
    bc = cov["bucket_counts"]
    sc = cov["sub_counts"]
    lines.append("## 2. Exact Family × Category Coverage (Unobserved vs Blocked vs Tested / No Trades)")
    lines.append("")
    lines.append(
        f"- **Universe**: `{cov['families_count']}` families × `{cov['categories_count']}` categories = "
        f"`{cov['total_expected_pairs']}` pairs (`conservation_ok={cov['conservation_ok']}`, "
        f"cohorts panels loaded=`{cov['panels_in_cohorts']}`)"
    )
    lines.append(
        f"- **Exact pair totals**: "
        f"`tested_with_trades={bc.get('tested_with_trades', 0)}`, "
        f"`tested_no_trades={bc.get('tested_no_trades', 0)}`, "
        f"`blocked={bc.get('blocked', 0)}`, "
        f"`error_only={bc.get('error_only', 0)}`, "
        f"`unobserved={bc.get('unobserved', 0)}`"
    )
    lines.append(
        f"- **Sub-status breakdown**: "
        f"`ok_with_trades={sc.get('ok_with_trades', 0)}`, "
        f"`ok_zero_trades={sc.get('ok_zero_trades', 0)}`, "
        f"`sparse_zero_signals={sc.get('sparse_zero_signals', 0)}`, "
        f"`blocked_family_implied={sc.get('blocked_family_implied', 0)}`, "
        f"`overlay_no_standalone_stage_b={sc.get('overlay_no_standalone_stage_b', 0)}`, "
        f"`unobserved_no_row={sc.get('unobserved_no_row', 0)}`"
    )
    lines.append("")
    lines.append("| Family Status | Tested w/ Trades | Tested No Trades | Blocked | Error Only | Unobserved |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for fst, cnts in cov["bucket_by_fam_status"].items():
        lines.append(
            f"| {_md_escape(fst)} | {cnts.get('tested_with_trades', 0)} | {cnts.get('tested_no_trades', 0)} | "
            f"{cnts.get('blocked', 0)} | {cnts.get('error_only', 0)} | {cnts.get('unobserved', 0)} |"
        )
    lines.append("")
    lines.append("| Cohort Group | Tested w/ Trades | Tested No Trades | Blocked | Error Only | Unobserved |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for cg, cnts in cov["bucket_by_cat_group"].items():
        lines.append(
            f"| {_md_escape(cg)} | {cnts.get('tested_with_trades', 0)} | {cnts.get('tested_no_trades', 0)} | "
            f"{cnts.get('blocked', 0)} | {cnts.get('error_only', 0)} | {cnts.get('unobserved', 0)} |"
        )
    if cov["cell_bucket_counts"]:
        cb_cell = cov["cell_bucket_counts"]
        lines.append("")
        lines.append(
            f"- **Observed `(strategy, category, year, tf)` cells**: "
            f"`tested_with_trades={cb_cell.get('tested_with_trades', 0)}`, "
            f"`tested_no_trades={cb_cell.get('tested_no_trades', 0)}`, "
            f"`blocked={cb_cell.get('blocked', 0)}`, "
            f"`error_only={cb_cell.get('error_only', 0)}`"
        )
    lines.append("")

    # 3. Integrity: Joined Keys & Annual Fold Reset
    lines.append("## 3. Verification: Exact Joined Keys & Annual Fold Reset")
    lines.append("")
    lines.append("| Check | Status | Issues | Detail |")
    lines.append("|---|---|---:|---|")
    for ck in integrity:
        lines.append(
            f"| {_md_escape(ck['check_name'])} | `{ck['status']}` | {int(ck['issue_count'])} | {_md_escape(ck['detail'])} |"
        )
    lines.append("")

    # 4. Panel & Benchmark / Regime Context
    if panel_stats:
        lines.append("## 4. Annual Fold Panels, Benchmark & Regime Days")
        lines.append("")
        lines.append("| Year | TF | Trade/Total Bars | Days | Ord | ETF | PCA | IPO | Flag | Bench % | Bench DD% | Bench Sh | Bull/Bear/Neut | Lots |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for p in panel_stats:
            lines.append(
                f"| {p['year']} | {p['tf']} | {p['n_bars_trade']}/{p['n_bars_total']} | {p['n_days_trade']} | "
                f"{p['n_ordinary']} | {p['n_fund_etf']} | {p['n_pca']} | {p['n_ipo']} | {p['n_other_flag']} | "
                f"{_fmt_num(p['bench_ret_pct'])} | {_fmt_num(p['bench_max_dd_pct'])} | {_fmt_num(p['bench_sharpe'])} | "
                f"{p['bench_bull_days']}/{p['bench_bear_days']}/{p['bench_neutral_days']} | {p['has_lot_size']} |"
            )
        lines.append("")

    # 5. Discovery 2023-24 -> Descriptive 2025/26
    lines.append("## 5. Profitability & Trade-Sample Outcomes (2023–24 Discovery -> Descriptive 2025/26 Net)")
    lines.append("")

    if frozen_rows:
        lines.append(
            f"### 5a. Frozen Selection Replay (`freeze_entries` matched on `(config_id, category)`, "
            f"checksum_ok=`{freeze_info.get('checksum_ok')}`, n=`{len(frozen_rows)}`)"
        )
        lines.append("")
        lines.append("| Strategy | Prof | TF | Sleeve | Side | Rk | Params | Sel23% | Sel24% | SelTr | 2025 @10% (Tr) | 2026 @10% (Tr) | Decay pp | Reg25 | Reg26 |")
        lines.append("|---|---:|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|")
        for r in frozen_rows[:max_rows]:
            lines.append(
                f"| {_md_escape(r['strategy'])} | {r['profile']} | {r['tf']} | {r['sleeve']} | {r['side_label']} | {r['rank']} | "
                f"`{_md_escape(r['params_short'])}` | {_fmt_num(r['ret_2023_10bps'])} | {_fmt_num(r['ret_2024_10bps'])} | "
                f"{r['sel_total_trades']} | {_fmt_num(r['ret_2025_10bps'])} ({_fmt_int(r['tr_2025_10bps'])}) | "
                f"{_fmt_num(r['ret_2026_10bps'])} ({_fmt_int(r['tr_2026_10bps'])}) | "
                f"{_fmt_num(r['decay_later_minus_sel_10bps'])} | {_md_escape(r['regime_2025_10bps'])} | {_md_escape(r['regime_2026_10bps'])} |"
            )
        lines.append("")
    else:
        lines.append("_No `freeze_entries` replay rows present yet; using matched Stage A/B core key `(category,strategy,profile,tf,sleeve,side)` below._")
        lines.append("")

    lines.append("### 5b. Primary Cohorts Yearly Summary (Matched Stage A/B Core Keys, Net After Fees)")
    lines.append("")
    if core["yearly_primary_summary"]:
        lines.append("| Year | Role | Cost bps | Rows | Traded | ZeroTr | %Pos (Traded) | Med Ret% | IQR Ret% | Mean Ret% | Med DD% | Med Sh | Med Tr | Med Fees INR |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in core["yearly_primary_summary"]:
            lines.append(
                f"| {r['year']} | {r['fold_role']} | {r['cost_bps']:g} | {r['matched_rows']} | {r['with_trades']} | "
                f"{r['zero_trades']} | {_fmt_num(r['pct_pos_traded'], 1)} | {_fmt_num(r['median_ret_traded'])} | "
                f"{_md_escape(r['iqr_ret_traded'])} | {_fmt_num(r['mean_ret_traded'])} | {_fmt_num(r['median_dd_traded'])} | "
                f"{_fmt_num(r['median_sharpe_traded'])} | {_fmt_num(r['median_trades'], 1)} | {_fmt_num(r['median_fees'], 0)} |"
            )
    else:
        lines.append("_No primary Stage A/B ok rows at 5/10 bps yet._")
    lines.append("")

    lines.append("### 5c. 2023–24 Discovery Buckets -> Descriptive 2025/26 Net @10 bps (Primary Cohorts Only)")
    lines.append("")
    if core["discovery_bucket_summary"]:
        lines.append("| Discovery Bucket (2023–24 @10 bps) | Keys | Med 23–24% | n25 | Med 25% | %Pos25 | Med Tr25 | n26 | Med 26% | %Pos26 | Med Tr26 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in core["discovery_bucket_summary"]:
            lines.append(
                f"| `{r['discovery_bucket']}` | {r['count']} | {_fmt_num(r['median_sel_23_24_10bps'])} | "
                f"{r['n_2025']} | {_fmt_num(r['median_2025_10bps'])} | {_fmt_num(r['pct_pos_2025_10bps'], 1)} | "
                f"{_fmt_num(r['median_tr_2025'], 1)} | {r['n_2026']} | {_fmt_num(r['median_2026_10bps'])} | "
                f"{_fmt_num(r['pct_pos_2026_10bps'], 1)} | {_fmt_num(r['median_tr_2026'], 1)} |"
            )
    lines.append("")

    if core["primary_rows"]:
        lines.append(f"### 5d. Top Primary Matched Keys by 2023–24 Avg Net @10 bps (Top {min(max_rows, len(core['primary_rows']))})")
        lines.append("")
        lines.append("| Category | Strategy | P | TF | Sleeve | Side | Params | 23 @5/10% | 24 @5/10% | SelTr | 25 @5/10% (Tr) | 26 @5/10% (Tr) | Reg23-24 | Reg25-26 |")
        lines.append("|---|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|")
        for r in core["primary_rows"][:max_rows]:
            lines.append(
                f"| {_md_escape(r['category'])} | {_md_escape(r['strategy'])} | {r['profile']} | {r['tf']} | {r['sleeve']} | "
                f"{r['side_label']} | `{_md_escape(r['params_short'])}` | "
                f"{_fmt_num(r['ret_2023_5bps'],1)}/{_fmt_num(r['ret_2023_10bps'],1)} | "
                f"{_fmt_num(r['ret_2024_5bps'],1)}/{_fmt_num(r['ret_2024_10bps'],1)} | {r['sel_trades_total']} | "
                f"{_fmt_num(r['ret_2025_5bps'],1)}/{_fmt_num(r['ret_2025_10bps'],1)} ({_fmt_int(r['tr_2025_10bps'])}) | "
                f"{_fmt_num(r['ret_2026_5bps'],1)}/{_fmt_num(r['ret_2026_10bps'],1)} ({_fmt_int(r['tr_2026_10bps'])}) | "
                f"{_md_escape(r['regime_23_24_10bps'])} | {_md_escape(r['regime_25_26_10bps'])} |"
            )
        lines.append("")

    if core["c_variant_waves"]:
        lines.append("### 5e. Stage C Parameter Variant Waves (2023–24 @10 bps)")
        lines.append("")
        lines.append("| Wave | OK Rows | Traded | Avg Ret% | Avg DD% | Avg Sharpe |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for w in core["c_variant_waves"]:
            lines.append(
                f"| `{_md_escape(w['wave'])}` | {w['rows_ok']} | {w['with_trades']} | "
                f"{_fmt_num(w['avg_ret_10bps'])} | {_fmt_num(w['avg_dd_10bps'])} | {_fmt_num(w['avg_sh_10bps'])} |"
            )
        lines.append("")

    # 6. Costs & Paired Sensitivity
    ps = costs["pair_summary"]
    lines.append("## 6. Transaction Cost Pairs (5/10 bps, Exact 15/20 When Present) & Sensitivity")
    lines.append("")
    lines.append(
        f"- **Exact 5/10 bps pairs**: `{ps.get('n_pairs_5_10', 0)}` "
        f"(unpaired 5=`{ps.get('n_unpaired_5', 0)}`, unpaired 10=`{ps.get('n_unpaired_10', 0)}`, "
        f"pos@5→neg@10 flips=`{ps.get('n_flip_pos5_neg10', 0)}`, trade-count drift=`{ps.get('n_trade_drift_5_10', 0)}`)"
    )
    lines.append(
        f"- **Traded drag (10 − 5 bps)**: median=`{_fmt_num(ps.get('median_delta_10_minus_5_traded'), 3)} pp` "
        f"IQR=`{ps.get('iqr_delta_10_minus_5_traded', 'NA')}`"
    )
    lines.append(
        f"- **Exact 15/20 bps coverage**: paired w/ 15 bps=`{ps.get('n_pairs_with_15bps', 0)}` "
        f"(med 15−10=`{_fmt_num(ps.get('median_delta_15_minus_10_traded'), 3)} pp`, "
        f"pos@10 surviving 15=`{ps.get('surv_10_to_15', 0)}/{ps.get('pos_10_with_15', 0)}`) | "
        f"paired w/ 20 bps=`{ps.get('n_pairs_with_20bps', 0)}` "
        f"(med 20−15=`{_fmt_num(ps.get('median_delta_20_minus_15_traded'), 3)} pp`, "
        f"pos@10 surviving 20=`{ps.get('surv_10_to_20', 0)}/{ps.get('pos_10_with_20', 0)}`)"
    )
    lines.append("")
    if costs["cost_curve_summary"]:
        lines.append("| Cost bps | Note | Rows (All) | Primary | Traded | %Pos | Med Ret% | Mean Ret% | Med Sh | Med Fees INR | Med Chg%Cap |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in costs["cost_curve_summary"]:
            lines.append(
                f"| {r['cost_bps']:g} | {r['mode_note']} | {r['rows_total_all_cohorts']} | {r['rows_primary']} | "
                f"{r['with_trades_primary']} | {_fmt_num(r['pct_pos_traded'], 1)} | {_fmt_num(r['median_ret_traded'])} | "
                f"{_fmt_num(r['mean_ret_traded'])} | {_fmt_num(r['median_sharpe_traded'])} | "
                f"{_fmt_num(r['median_fees'], 0)} | {_fmt_num(r['median_charges_pct_cap'], 3)} |"
            )
        lines.append("")
    if costs["participation_summary"]:
        lines.append("### Participation Cap Sensitivity (`D_participation`, @10 bps)")
        lines.append("")
        lines.append("| Participation | Note | OK Rows | Traded | Avg Ret% | Avg DD% | Avg Sh |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|")
        for r in costs["participation_summary"]:
            lines.append(
                f"| {_fmt_num(r['participation'], 3)} | {r['note']} | {r['rows_ok']} | {r['with_trades']} | "
                f"{_fmt_num(r['avg_ret_10bps'])} | {_fmt_num(r['avg_dd_10bps'])} | {_fmt_num(r['avg_sh_10bps'])} |"
            )
        lines.append("")

    # 7. Thin False Positives
    lines.append("## 7. Thin False Positives & Fragile Discovery Winners")
    lines.append("")
    lines.append(f"- **Total flagged primary matched keys**: `{tfp['total_flagged']}`")
    if tfp["flag_counts"]:
        for fl, cnt in sorted(tfp["flag_counts"].items(), key=lambda kv: (-kv[1], kv[0])):
            lines.append(f"  - `{fl}`: `{cnt}`")
    lines.append("")
    if tfp["rows"]:
        lines.append("| Category | Strategy | TF | Sleeve | Side | Flags | SelAvg% | SelTr/Flr | 2025% (Tr) | 2026% (Tr) |")
        lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|")
        for r in tfp["rows"][:max_rows]:
            lines.append(
                f"| {_md_escape(r['category'])} | {_md_escape(r['strategy'])} | {r['tf']} | {r['sleeve']} | "
                f"{r['side_label']} | `{_md_escape(r['flags'])}` | {_fmt_num(r['sel_avg_10bps'])} | "
                f"{r['sel_trades_total']}/{r['trade_floor']} | "
                f"{_fmt_num(r['ret_2025_10bps'])} ({_fmt_int(r['tr_2025_10bps'])}) | "
                f"{_fmt_num(r['ret_2026_10bps'])} ({_fmt_int(r['tr_2026_10bps'])}) |"
            )
        lines.append("")

    # 8. Comparable Controls & Catalog / Overlays / Missing Canonical / Proxies
    lines.append("## 8. Comparable Controls, Catalog Mapping (97), Overlays & Proxies")
    lines.append("")
    lines.append(
        f"- **Catalog source**: `{ctrl['catalog_source']}` (`{ctrl['catalog_total_rows']}` rows, "
        f"`{ctrl['unique_primary_families_in_catalog']}` unique `primary_family` slugs)"
    )
    lines.append(f"- **Catalog dispositions**: `{json.dumps(ctrl['disp_counts'], sort_keys=True)}`")
    lines.append(f"- **Catalog statuses**: `{json.dumps(ctrl['cat_status_counts'], sort_keys=True)}`")
    ovl_fams = ctrl["db_fam_by_status"].get("overlay", [])
    blk_fams = ctrl["db_fam_by_status"].get("blocked", [])
    lines.append(
        f"- **DB overlay families (`{len(ovl_fams)}`)**: `{', '.join(ovl_fams) or 'none'}` "
        f"(PDF rows marked overlay: `{ctrl['overlay_pdf_count']}`; external engine overlay PDFs: `{ctrl['external_overlay_pdfs']}`)"
    )
    lines.append(
        f"- **DB blocked canonical families (`{len(blk_fams)}`)**: `{', '.join(blk_fams) or 'none'}` "
        f"(PDF rows marked blocked: `{ctrl['blocked_pdf_count']}`)"
    )
    lines.append("")

    if ctrl["status_year_rows"]:
        lines.append("### 8a. Direct vs Proxy vs Overlay Status Summary (Stage A `all_ordinary_equity`)")
        lines.append("")
        lines.append("| Family Status | Year | Cost bps | Fams | Rows | Traded | %Pos | Med Ret% | Med Excess vs Bench% | Med ActiveDays% |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in ctrl["status_year_rows"]:
            lines.append(
                f"| {_md_escape(r['family_status'])} | {r['year']} | {r['cost_bps']:g} | {r['n_families']} | "
                f"{r['rows_ok']} | {r['with_trades']} | {_fmt_num(r['pct_pos_traded'], 1)} | "
                f"{_fmt_num(r['median_ret_traded'])} | {_fmt_num(r['median_excess_vs_bench'])} | "
                f"{_fmt_num(r['median_active_days_pct'], 1)} |"
            )
        lines.append("")

    if ctrl["proxy_comp_rows"]:
        lines.append("### 8b. Missing Canonical Inputs vs NSE/NIFTYBEES Proxies (Stage A @10 bps)")
        lines.append("")
        lines.append("| Blocked Canonical Input | Proxy Family | DB Status | n 23–24 | Med 23–24% | n 25–26 | Med 25–26% | Note |")
        lines.append("|---|---|---|---:|---:|---:|---:|---|")
        for r in ctrl["proxy_comp_rows"]:
            lines.append(
                f"| `{_md_escape(r['canonical_input'])}` | `{_md_escape(r['proxy_family'])}` | {r['db_status']} | "
                f"{r['n_23_24']} | {_fmt_num(r['med_23_24_10bps'])} | {r['n_25_26']} | "
                f"{_fmt_num(r['med_25_26_10bps'])} | {_md_escape(r['note'])} |"
            )
        lines.append("")

    raw_ctrls = [r for r in ctrl["controls_rows"] if r["control_type"] == "raw_vs_filtered_control" and _round_cost(r["cost_bps"]) == 10.0]
    if raw_ctrls:
        lines.append("### 8c. Raw Control vs Filtered Counterpart (`ctrl_raw_ob` vs `order_block`, Stage A @10 bps)")
        lines.append("")
        lines.append("| Control | Target | TF | Sleeve | Side | Year | Ctrl Ret% | Target Ret% | Δ(Tgt−Ctrl) pp | Ctrl Tr | Note |")
        lines.append("|---|---|---|---|---|---:|---:|---:|---:|---:|---|")
        for r in raw_ctrls[:max_rows]:
            lines.append(
                f"| `{r['control_name']}` | `{r['compared_to']}` | {r['tf']} | {r['sleeve']} | {r['side_label']} | "
                f"{r['year']} | {_fmt_num(r['control_ret_pct'])} | {_fmt_num(r['target_ret_pct'])} | "
                f"{_fmt_num(r['delta_target_minus_control'])} | {_fmt_int(r['control_trades'])} | {_md_escape(r['note'])} |"
            )
        lines.append("")

    # 9. Descriptive Cohorts (Sector Snapshot, Flagged, Fund/ETF)
    lines.append("## 9. Descriptive Cohorts (Sector Snapshot, Flagged Securities, Fund/ETF — Non-Selection)")
    lines.append("")
    desc_groups = [r for r in core["cohort_group_summary"] if r["descriptive_only"] == 1]
    if desc_groups:
        lines.append("> Industry groups use current NSE Indices constituents. Flagged equities and ETFs are modeled with cash-equity fee and lot assumptions.")
        lines.append("")
        lines.append("| Cohort Group | Year | Rows @10 | Traded | %Pos (Traded) | Med Ret% | Med DD% | Med Tr |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for r in desc_groups:
            lines.append(
                f"| {_md_escape(r['cohort_group'])} | {r['year']} | {r['rows_10bps']} | {r['with_trades']} | "
                f"{_fmt_num(r['pct_pos_traded'], 1)} | {_fmt_num(r['median_ret_traded'])} | "
                f"{_fmt_num(r['median_dd_traded'])} | {_fmt_num(r['median_trades'], 1)} |"
            )
        lines.append("")
    else:
        lines.append("_No descriptive cohort rows (`industry_asof` / `security_flag` / `fund_etf`) recorded in this snapshot yet._")
        lines.append("")

    # 10. Optional interactions/ and robustness/ ONLY if files present
    if opt["any_present"]:
        lines.append("## 10. Optional `interactions/` and `robustness/` Artifact Counts")
        lines.append("")
        lines.append("| Directory | Files | Total Bytes | Extensions | Latest UTC |")
        lines.append("|---|---:|---:|---|---|")
        for dname, info in sorted(opt["dirs"].items()):
            ext_txt = ", ".join(f"{k}:{v}" for k, v in sorted(info["ext_counts"].items()))
            lines.append(
                f"| `{dname}/` | {info['file_count']} | {info['total_bytes']} | `{ext_txt}` | `{info['latest_mtime_utc']}` |"
            )
        lines.append("")
        lines.append("See `optional_artifacts.csv` for per-file row/table summaries.")
        lines.append("")

    # 11. Exported CSV index
    lines.append("## Exported Files (`findings/`)")
    lines.append("")
    lines.append("- `findings.md`, `stage_summary.csv`, `coverage_family_category.csv`, `coverage_by_family.csv`, `coverage_by_category.csv`")
    lines.append("- `discovery_frozen.csv`, `discovery_core_matched.csv`, `descriptive_cohorts.csv`")
    lines.append("- `cost_pairs_5_10.csv`, `cost_sensitivity.csv`, `thin_false_positives.csv`")
    lines.append("- `controls_comparison.csv`, `catalog_proxy_mapping.csv`, `integrity_checks.csv`")
    if opt["any_present"]:
        lines.append("- `optional_artifacts.csv`")
    lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only live-writer-safe review generator for indian_ict_wide_run.py outputs."
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Run output directory containing results.sqlite (writes under <out>/findings/).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Faster mode: compact Markdown tables and skip expensive scans on huge optional files.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    t0 = time.perf_counter()
    args = build_parser().parse_args(argv)
    out_dir = args.out.resolve()
    db_path = out_dir / "results.sqlite"
    if not db_path.exists():
        print(f"[error] results.sqlite not found at {db_path}", file=sys.stderr)
        return 1

    findings_dir = out_dir / "findings"
    snapshot_utc = _utc_now_iso()
    sidecar_warnings: List[str] = []

    progress, e_p = _load_sidecar_json(out_dir / "progress.json")
    if e_p:
        sidecar_warnings.append(e_p)
    pipeline, e_pl = _load_sidecar_json(out_dir / "pipeline.json")
    if e_pl:
        sidecar_warnings.append(e_pl)
    run_cfg, e_rc = _load_sidecar_json(out_dir / "run_config.json")
    if e_rc:
        sidecar_warnings.append(e_rc)
    freeze_info = _verify_freeze_json(out_dir / "selection_freeze.json")
    if freeze_info.get("error"):
        sidecar_warnings.append(f"selection_freeze.json: {freeze_info['error']}")

    conn = _open_db_ro(db_path, timeout_sec=30.0)
    snap_active = False
    try:
        snap_active = _begin_snapshot(conn)
        schema = _inspect_schema(conn)
        meta = _load_meta(conn, schema)
        families = _load_families(conn, schema)
        panel_stats = _load_panel_stats(conn, schema)
        cohorts = _load_cohorts(conn, schema)
        freezes_tbl, freeze_entries = _load_freeze_entries(conn, schema)
        catalog_rows, catalog_source = _load_catalog(out_dir, conn, schema)

        stage_info = analyze_stage_summary(conn, schema)
        cov = analyze_coverage(conn, schema, families, cohorts)
        integrity = analyze_integrity(conn, schema, panel_stats, freeze_info, freeze_entries, freezes_tbl)
        frozen_rows = analyze_discovery_frozen(conn, schema, freeze_entries)
        core = analyze_discovery_core_matched(conn, schema)
        costs = analyze_costs(conn, schema)
        tfp = analyze_thin_false_positives(core["primary_rows"], costs["pair_rows"])
        ctrl = analyze_controls_and_proxies(conn, schema, cov["fam_info"], panel_stats, catalog_rows, catalog_source)
    finally:
        _end_snapshot(conn, snap_active)
        try:
            conn.close()
        except Exception:
            pass

    opt = scan_optional_dirs(out_dir, quick=bool(args.quick))

    # Optional detail-row cap strictly for --quick on massive DBs (summary stats stay exact!)
    core_export = core["primary_rows"]
    pairs_export = costs["pair_rows"]
    tfp_export = tfp["rows"]
    if args.quick:
        if len(core_export) > QUICK_DETAIL_CSV_ROW_CAP:
            sidecar_warnings.append(f"quick mode capped discovery_core_matched.csv at {QUICK_DETAIL_CSV_ROW_CAP} of {len(core_export)} rows (summaries exact).")
            core_export = core_export[:QUICK_DETAIL_CSV_ROW_CAP]
        if len(pairs_export) > QUICK_DETAIL_CSV_ROW_CAP:
            sidecar_warnings.append(f"quick mode capped cost_pairs_5_10.csv at {QUICK_DETAIL_CSV_ROW_CAP} of {len(pairs_export)} rows (summaries exact).")
            pairs_export = pairs_export[:QUICK_DETAIL_CSV_ROW_CAP]
        if len(tfp_export) > QUICK_DETAIL_CSV_ROW_CAP:
            sidecar_warnings.append(f"quick mode capped thin_false_positives.csv at {QUICK_DETAIL_CSV_ROW_CAP} of {len(tfp_export)} rows (counts exact).")
            tfp_export = tfp_export[:QUICK_DETAIL_CSV_ROW_CAP]

    # Atomic CSV writes
    _atomic_write_csv(
        findings_dir / "stage_summary.csv",
        (
            "stage", "status", "row_count", "distinct_strategies", "distinct_configs",
            "distinct_categories", "distinct_years", "distinct_tfs", "min_created_utc", "max_created_utc",
        ),
        stage_info["rows"],
    )
    _atomic_write_csv(
        findings_dir / "coverage_family_category.csv",
        (
            "strategy", "family_status", "category", "cohort_group", "descriptive_only",
            "coverage_bucket", "coverage_detail", "total_rows", "ok_with_trades_rows",
            "ok_zero_trades_rows", "sparse_zero_signals_rows", "blocked_rows",
            "blocked_missing_metadata_rows", "overlay_only_rows", "zero_stocks_rows",
            "sparse_skipped_rows", "error_rows", "sum_trades_ok", "years_observed", "tfs_observed",
        ),
        cov["matrix_rows"],
    )
    _atomic_write_csv(
        findings_dir / "coverage_by_family.csv",
        (
            "strategy", "family_status", "expected_categories", "tested_with_trades",
            "tested_no_trades", "blocked", "blocked_family_implied", "overlay_no_standalone_b",
            "error_only", "unobserved", "pct_tested", "pct_with_trades",
        ),
        cov["by_family_rows"],
    )
    _atomic_write_csv(
        findings_dir / "coverage_by_category.csv",
        (
            "category", "cohort_group", "cohort_label", "descriptive_only", "min_stock_count",
            "max_stock_count", "panels_present", "expected_families", "tested_with_trades",
            "tested_no_trades", "blocked", "error_only", "unobserved", "pct_tested", "pct_with_trades",
        ),
        cov["by_category_rows"],
    )
    _atomic_write_csv(
        findings_dir / "discovery_frozen.csv",
        (
            "freeze_id", "rank", "config_id", "category", "strategy", "profile", "tf", "sleeve",
            "side_mode", "side_label", "selection_score", "params_short", "sel_total_trades",
            "low_trade_freeze", "ret_2023_5bps", "ret_2023_10bps", "tr_2023_10bps",
            "ret_2024_5bps", "ret_2024_10bps", "tr_2024_10bps", "sel_avg_10bps",
            "sel_mean_sharpe", "sel_max_dd", "ret_2025_5bps", "ret_2025_10bps",
            "ret_2025_15bps", "ret_2025_20bps", "dd_2025_10bps", "sh_2025_10bps",
            "tr_2025_10bps", "fees_2025_10bps", "excess_2025_10bps", "regime_2025_10bps",
            "ret_2026_5bps", "ret_2026_10bps", "ret_2026_15bps", "ret_2026_20bps",
            "dd_2026_10bps", "sh_2026_10bps", "tr_2026_10bps", "fees_2026_10bps",
            "excess_2026_10bps", "regime_2026_10bps", "later_avg_10bps", "decay_later_minus_sel_10bps",
        ),
        frozen_rows,
    )
    core_cols = (
        "category", "cohort_group", "descriptive_only", "strategy", "family_status",
        "profile", "tf", "sleeve", "side_mode", "side_label", "max_stock_count",
        "params_short", "years_observed_10bps", "years_with_trades", "discovery_bucket",
        "ret_2023_5bps", "ret_2023_10bps", "dd_2023_10bps", "sh_2023_10bps", "tr_2023_10bps",
        "ret_2024_5bps", "ret_2024_10bps", "dd_2024_10bps", "sh_2024_10bps", "tr_2024_10bps",
        "sel_avg_10bps", "sel_trades_total",
        "ret_2025_5bps", "ret_2025_10bps", "dd_2025_10bps", "sh_2025_10bps", "tr_2025_10bps", "fees_2025_10bps",
        "ret_2026_5bps", "ret_2026_10bps", "dd_2026_10bps", "sh_2026_10bps", "tr_2026_10bps", "fees_2026_10bps",
        "later_avg_10bps", "later_trades_total", "decay_later_minus_sel_10bps",
        "regime_23_24_10bps", "regime_25_26_10bps",
    )
    _atomic_write_csv(findings_dir / "discovery_core_matched.csv", core_cols, core_export)
    _atomic_write_csv(findings_dir / "descriptive_cohorts.csv", core_cols, core["descriptive_rows"])
    _atomic_write_csv(
        findings_dir / "cost_pairs_5_10.csv",
        (
            "config_id", "stage_10bps", "category", "descriptive_only", "strategy", "profile",
            "tf", "sleeve", "side_label", "year", "participation", "ret_0bps_sens_only",
            "ret_5bps", "ret_10bps", "delta_10_minus_5", "ret_15bps", "ret_20bps",
            "delta_15_minus_10", "delta_20_minus_15", "trades_5bps", "trades_10bps",
            "trade_drift", "fees_5bps", "fees_10bps", "dd_10bps", "sh_10bps",
        ),
        pairs_export,
    )
    _atomic_write_csv(
        findings_dir / "cost_sensitivity.csv",
        (
            "cost_bps", "mode_note", "rows_total_all_cohorts", "rows_primary",
            "with_trades_primary", "pct_pos_traded", "median_ret_traded", "mean_ret_traded",
            "median_sharpe_traded", "median_fees", "median_charges_pct_cap",
        ),
        costs["cost_curve_summary"],
    )
    _atomic_write_csv(
        findings_dir / "thin_false_positives.csv",
        (
            "category", "strategy", "profile", "tf", "sleeve", "side_label", "flags",
            "n_flags", "sel_avg_10bps", "ret_2023_10bps", "ret_2024_10bps", "sel_trades_total",
            "trade_floor", "ret_2025_10bps", "tr_2025_10bps", "ret_2026_10bps", "tr_2026_10bps",
            "params_short",
        ),
        tfp_export,
    )
    _atomic_write_csv(
        findings_dir / "controls_comparison.csv",
        (
            "control_type", "control_name", "compared_to", "category", "tf", "sleeve",
            "side_label", "year", "cost_bps", "control_ret_pct", "target_ret_pct",
            "delta_target_minus_control", "control_dd_pct", "control_sharpe",
            "control_trades", "note",
        ),
        ctrl["controls_rows"],
    )
    _atomic_write_csv(
        findings_dir / "catalog_proxy_mapping.csv",
        (
            "filename", "disposition", "status", "primary_family", "families",
            "db_family_status", "duplicate_of", "notes",
        ),
        ctrl["catalog_export_rows"],
    )
    _atomic_write_csv(
        findings_dir / "integrity_checks.csv",
        ("check_name", "status", "issue_count", "detail"),
        integrity,
    )
    if opt["any_present"]:
        _atomic_write_csv(
            findings_dir / "optional_artifacts.csv",
            ("directory", "rel_path", "ext", "size_bytes", "mtime_utc", "approx_data_rows", "summary"),
            opt["rows"],
        )

    md_text = render_findings_md(
        out_dir=out_dir,
        db_path=db_path,
        quick=bool(args.quick),
        snapshot_utc=snapshot_utc,
        progress=progress,
        pipeline=pipeline,
        run_cfg=run_cfg,
        meta=meta,
        panel_stats=panel_stats,
        stage_info=stage_info,
        cov=cov,
        integrity=integrity,
        frozen_rows=frozen_rows,
        freeze_info=freeze_info,
        core=core,
        costs=costs,
        tfp=tfp,
        ctrl=ctrl,
        opt=opt,
        warnings=sidecar_warnings,
    )
    _atomic_write_text(findings_dir / "findings.md", md_text)

    elapsed = time.perf_counter() - t0
    bc = cov["bucket_counts"]
    print(
        f"[review] ok mode={'quick' if args.quick else 'full'} out={findings_dir} "
        f"rows={stage_info['total_rows']} pairs={cov['total_expected_pairs']} "
        f"(trades={bc.get('tested_with_trades', 0)}, no_trades={bc.get('tested_no_trades', 0)}, "
        f"blocked={bc.get('blocked', 0)}, unobserved={bc.get('unobserved', 0)}) "
        f"pairs_5_10={costs['pair_summary']['n_pairs_5_10']} elapsed={elapsed:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

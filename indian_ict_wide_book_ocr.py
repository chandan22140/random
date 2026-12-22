"""Resumable native Windows OCR supplement for ICT_books PDFs flagged needs_image_review.

Renders flagged pages via PyMuPDF to a single reusable temporary PNG and OCRs them
through one persistent `-NoProfile` Windows PowerShell 5.1 subprocess calling
`Windows.Media.Ocr.OcrEngine` (via `experiments/indian_ict_book_ocr_bridge.ps1`).

Strict invariants:
- No raw OCR text or book excerpts are ever written to disk, logged, or printed.
- Only source paths/page numbers, fixed concept/rule-cue labels, counts, and status
  codes are persisted in atomic SQLite/CSV/Markdown outputs under `--out`.
- Image-label OCR does NOT guarantee chart rule interpretation.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import indian_ict_wide_book_audit as audit  # noqa: E402

DEFAULT_BOOKS_DIR = audit.DEFAULT_BOOKS_DIR
DEFAULT_AUDIT_DIR = audit.DEFAULT_OUT_DIR
DEFAULT_CATALOG_CSV = audit.DEFAULT_CATALOG_CSV
DEFAULT_OCR_ROOT = audit.DEFAULT_OUT_DIR / "ocr"
BRIDGE_SCRIPT = REPO_ROOT / "experiments" / "indian_ict_book_ocr_bridge.ps1"
TMP_IMAGE_NAME = "_ocr_current_page.png"

OCR_CAVEAT = "image_label_ocr_does_not_guarantee_chart_rule_interpretation"
CHART_LIKELY_NAME_RE = re.compile(
    r"(?:chart|slide|ttrades|diagram|visual|cheat|cheatsheet|pdf download|"
    r"lecture|note|playbook|blueprint|model|setup|guide|example|walkthrough)",
    re.I,
)
SAFE_ERR_TYPE_RE = re.compile(r"[^A-Za-z0-9_.-]")
DONE_STATUSES = frozenset((
    "ok",
    "no_text",
    "render_error",
    "ocr_error",
    "ocr_timeout",
    "pdf_open_error",
))
OCR_PE_FIELDS = [
    "filename", "rel_path", "is_duplicate", "duplicate_of", "page_num",
    "priority_bucket", "lex_word_count", "lex_image_count", "lex_text_class",
    "ocr_status", "error_type", "error_note",
    "ocr_word_count", "ocr_char_count", "ocr_line_count", "engine_lang",
    "elapsed_ms", "concept_id", "concept_label", "kind", "mapped_families",
    "match_type", "phrase_hits", "acronym_hits", "seq_proximity_hit",
    "rule_cue_groups", "rule_cue_count", "evidence_tier",
    "new_vs_lexical", "lex_tier", "caveat",
]
DELTA_FIELDS = [
    "concept_id", "label", "kind", "mapped_families", "data_bucket",
    "lex_unique_books_hit", "lex_unique_pages_hit", "lex_evidence_category",
    "ocr_unique_books_hit", "ocr_unique_pages_hit", "ocr_total_pages_hit",
    "ocr_new_pages_on_reviewed", "ocr_new_unique_pages", "ocr_new_unique_books",
    "ocr_possible_rule_pages", "ocr_seq_prox_pages",
    "newly_recoverable_from_zero", "newly_recoverable_for_catalog",
]


@dataclass(frozen=True)
class CandidatePage:
    rel_path: str
    filename: str
    page_num: int
    is_duplicate: bool
    duplicate_of: str
    word_count: int
    image_count: int
    text_class: str
    lex_had_hit: bool
    priority_bucket: int
    chart_likely_hint: bool


@dataclass
class LexicalBaseline:
    candidates: List[CandidatePage]
    lex_concept_books: Dict[str, Set[str]]
    lex_concept_pages: Dict[str, Set[Tuple[str, int]]]
    page_lex_hits: Dict[Tuple[str, int], Dict[str, str]]
    lex_evidence_cat: Dict[str, str]
    source: str


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_bool(val: object) -> bool:
    return str(val or "").strip().lower() in ("true", "1", "yes")


def _parse_int(val: object, default: int = 0) -> int:
    try:
        return int(float(str(val).strip()))
    except (TypeError, ValueError):
        return default


def _safe_err_type(val: object) -> str:
    cleaned = SAFE_ERR_TYPE_RE.sub("", str(val or ""))[:48]
    return cleaned or "unknown"


def _parse_deadline_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    s = raw.strip()
    if s.endswith(("Z", "z")):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _validate_out_dir(out_arg: Path) -> Path:
    allowed = (REPO_ROOT / DEFAULT_OCR_ROOT).resolve()
    target = out_arg.resolve() if out_arg.is_absolute() else (Path.cwd() / out_arg).resolve()
    if target != allowed and allowed not in target.parents:
        raise ValueError(
            f"--out must be under {DEFAULT_OCR_ROOT.as_posix()} (got {out_arg})"
        )
    return target


def _priority_key(p: CandidatePage) -> Tuple[int, int, int, int, int, int, str, int]:
    # Bucket 0: <8 extracted words (empty_or_image_only / extract_error)
    # Bucket 1: short_text_chart_likely (8-44 words)
    # Bucket 2: medium_text flagged needs_image_review (45-119 words with images)
    return (
        p.priority_bucket,
        int(p.is_duplicate),
        0 if p.image_count > 0 else 1,
        0 if p.chart_likely_hint else 1,
        0 if not p.lex_had_hit else 1,
        p.word_count,
        -p.image_count,
        p.rel_path.lower(),
        p.page_num,
    )


def _make_candidate(
    rel_path: str,
    filename: str,
    page_num: int,
    is_dup: bool,
    dup_of: str,
    wc: int,
    ic: int,
    tcls: str,
    lex_had_hit: bool,
) -> CandidatePage:
    if wc < 8 or tcls in ("empty_or_image_only", "extract_error"):
        bucket = 0
    elif tcls == "short_text_chart_likely" or wc < 45:
        bucket = 1
    else:
        bucket = 2
    chart_hint = bool(ic > 0 or CHART_LIKELY_NAME_RE.search(filename))
    return CandidatePage(
        rel_path=rel_path,
        filename=filename,
        page_num=page_num,
        is_duplicate=is_dup,
        duplicate_of=dup_of,
        word_count=wc,
        image_count=ic,
        text_class=tcls,
        lex_had_hit=lex_had_hit,
        priority_bucket=bucket,
        chart_likely_hint=chart_hint,
    )


def _load_lexical_baseline(books_dir: Path, audit_dir: Path, catalog_path: Path) -> LexicalBaseline:
    pe_path = audit_dir / "page_evidence.csv"
    gaps_path = audit_dir / "setup_gaps.csv"
    lex_evidence_cat: Dict[str, str] = {}
    if gaps_path.exists():
        with gaps_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                cid = (row.get("concept_id") or "").strip()
                if cid:
                    lex_evidence_cat[cid] = (row.get("evidence_category") or "").strip()

    lex_concept_books: Dict[str, Set[str]] = defaultdict(set)
    lex_concept_pages: Dict[str, Set[Tuple[str, int]]] = defaultdict(set)
    page_lex_hits: Dict[Tuple[str, int], Dict[str, str]] = defaultdict(dict)

    if pe_path.exists():
        flagged: Dict[Tuple[str, int], dict] = {}
        with pe_path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                rel = (row.get("rel_path") or "").strip().replace("\\", "/")
                fn = (row.get("filename") or Path(rel).name).strip()
                pnum = _parse_int(row.get("page_num"), 0)
                if not rel or pnum <= 0:
                    continue
                is_dup = _parse_bool(row.get("is_duplicate"))
                dup_of = (row.get("duplicate_of") or "").strip()
                wc = _parse_int(row.get("word_count"), 0)
                ic = _parse_int(row.get("image_count"), 0)
                tcls = (row.get("text_class") or "").strip()
                need_img = _parse_bool(row.get("needs_image_review"))
                kind = (row.get("kind") or "").strip()
                cid = (row.get("concept_id") or "").strip()
                tier = (row.get("evidence_tier") or "").strip()
                key = (rel, pnum)

                if kind in ("catalog", "gap") and cid:
                    page_lex_hits[key][cid] = tier
                    if not is_dup:
                        lex_concept_books[cid].add(rel)
                        lex_concept_pages[cid].add(key)

                if need_img:
                    cur = flagged.get(key)
                    if cur is None:
                        flagged[key] = {
                            "rel": rel, "fn": fn, "pnum": pnum, "is_dup": is_dup,
                            "dup_of": dup_of, "wc": wc, "ic": ic, "tcls": tcls,
                            "had_hit": kind in ("catalog", "gap"),
                        }
                    elif kind in ("catalog", "gap"):
                        cur["had_hit"] = True

        candidates = [
            _make_candidate(
                v["rel"], v["fn"], v["pnum"], v["is_dup"], v["dup_of"],
                v["wc"], v["ic"], v["tcls"], v["had_hit"],
            )
            for v in flagged.values()
        ]
        candidates.sort(key=_priority_key)
        return LexicalBaseline(
            candidates=candidates,
            lex_concept_books=lex_concept_books,
            lex_concept_pages=lex_concept_pages,
            page_lex_hits=page_lex_hits,
            lex_evidence_cat=lex_evidence_cat,
            source=pe_path.as_posix(),
        )

    # Fallback: scan PDFs directly with indian_ict_wide_book_audit rules.
    candidates = _scan_pdfs_fallback(
        books_dir, catalog_path, lex_concept_books, lex_concept_pages, page_lex_hits
    )
    candidates.sort(key=_priority_key)
    return LexicalBaseline(
        candidates=candidates,
        lex_concept_books=lex_concept_books,
        lex_concept_pages=lex_concept_pages,
        page_lex_hits=page_lex_hits,
        lex_evidence_cat=lex_evidence_cat,
        source=f"live_scan:{books_dir.as_posix()}",
    )


def _scan_pdfs_fallback(
    books_dir: Path,
    catalog_path: Path,
    lex_concept_books: Dict[str, Set[str]],
    lex_concept_pages: Dict[str, Set[Tuple[str, int]]],
    page_lex_hits: Dict[Tuple[str, int], Dict[str, str]],
) -> List[CandidatePage]:
    import fitz  # type: ignore

    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    cat_by_rel, cat_by_name = audit._load_catalog(catalog_path)
    compiled = audit._compile_specs(audit.CONCEPT_SPECS)
    pdfs = sorted(
        (p for p in books_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: (p.relative_to(books_dir).as_posix().lower(), len(p.stem)),
    ) if books_dir.exists() else []

    out: List[CandidatePage] = []
    for p in pdfs:
        rel = p.relative_to(books_dir).as_posix()
        crow = cat_by_rel.get(audit._norm_key(rel)) or cat_by_name.get(audit._norm_key(p.name)) or {}
        dup_of = (crow.get("duplicate_of") or "").strip()
        is_dup = bool(dup_of)
        try:
            with fitz.open(str(p)) as doc:
                for idx in range(int(doc.page_count)):
                    pnum = idx + 1
                    key = (rel, pnum)
                    try:
                        page = doc.load_page(idx)
                        raw = page.get_text("text") or ""
                        try:
                            ic = len(page.get_images(full=False))
                        except Exception:
                            ic = 0
                    except Exception:
                        out.append(_make_candidate(rel, p.name, pnum, is_dup, dup_of, 0, 0, "extract_error", False))
                        continue
                    rnorm = audit._WS_RE.sub(" ", raw).strip()
                    lnorm = rnorm.lower()
                    wc = len(audit._WORD_RE.findall(lnorm))
                    tcls, need_img = audit._classify_page(wc, ic)
                    starts = [m.start() for m in audit._TOK_RE.finditer(rnorm)] if rnorm else []
                    cues = [n for n, pat in audit.RULE_CUES if pat.search(lnorm)]
                    cn = len(cues)
                    had_hit = False
                    for item in compiled:
                        sp = item["spec"]
                        ph = sum(len(pat.findall(lnorm)) for pat in item["phrases"])
                        ah = sum(len(pat.findall(rnorm)) for pat in item["acronyms"])
                        sh = audit._has_prox_seq(item["seq"], rnorm, starts, sp.prox_window) if item["seq"] else False
                        if ph or ah or sh:
                            had_hit = True
                            tier = audit._tier(ph, ah, sh, cn, wc)
                            page_lex_hits[key][sp.concept_id] = tier
                            if not is_dup:
                                lex_concept_books[sp.concept_id].add(rel)
                                lex_concept_pages[sp.concept_id].add(key)
                    if need_img:
                        out.append(_make_candidate(rel, p.name, pnum, is_dup, dup_of, wc, ic, tcls, had_hit))
        except Exception:
            continue
    return out


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=FULL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pages (
            rel_path TEXT NOT NULL,
            page_num INTEGER NOT NULL,
            filename TEXT NOT NULL,
            is_duplicate INTEGER NOT NULL,
            duplicate_of TEXT NOT NULL,
            priority_bucket INTEGER NOT NULL,
            lex_word_count INTEGER NOT NULL,
            lex_image_count INTEGER NOT NULL,
            lex_text_class TEXT NOT NULL,
            lex_had_hit INTEGER NOT NULL,
            lex_concept_count INTEGER NOT NULL,
            status TEXT NOT NULL,
            error_type TEXT NOT NULL,
            error_note TEXT NOT NULL,
            ocr_word_count INTEGER NOT NULL,
            ocr_char_count INTEGER NOT NULL,
            ocr_line_count INTEGER NOT NULL,
            ocr_cue_groups TEXT NOT NULL,
            ocr_cue_count INTEGER NOT NULL,
            ocr_concept_count INTEGER NOT NULL,
            ocr_new_concept_count INTEGER NOT NULL,
            ocr_poss_rule_count INTEGER NOT NULL,
            engine_lang TEXT NOT NULL,
            elapsed_ms INTEGER NOT NULL,
            processed_utc TEXT NOT NULL,
            PRIMARY KEY (rel_path, page_num)
        );
        CREATE TABLE IF NOT EXISTS hits (
            rel_path TEXT NOT NULL,
            page_num INTEGER NOT NULL,
            concept_id TEXT NOT NULL,
            concept_label TEXT NOT NULL,
            kind TEXT NOT NULL,
            mapped_families TEXT NOT NULL,
            match_type TEXT NOT NULL,
            phrase_hits INTEGER NOT NULL,
            acronym_hits INTEGER NOT NULL,
            seq_proximity_hit INTEGER NOT NULL,
            rule_cue_groups TEXT NOT NULL,
            rule_cue_count INTEGER NOT NULL,
            evidence_tier TEXT NOT NULL,
            new_vs_lexical INTEGER NOT NULL,
            lex_tier TEXT NOT NULL,
            PRIMARY KEY (rel_path, page_num, concept_id)
        );
        """
    )
    conn.commit()
    return conn


def _set_meta(conn: sqlite3.Connection, key: str, value: str) -> None:
    conn.execute(
        "INSERT INTO meta(key, value) VALUES(?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (key, value),
    )


def _get_meta(conn: sqlite3.Connection, key: str, default: str = "") -> str:
    row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row else default


class PersistentOcrBridge:
    """Single persistent `-NoProfile` PowerShell 5.1 WinRT OCR subprocess."""

    def __init__(self, script_path: Path, preferred_lang: str = "", init_timeout: float = 35.0) -> None:
        self.script_path = script_path
        self.preferred_lang = preferred_lang
        self.init_timeout = init_timeout
        self.proc: Optional[subprocess.Popen[str]] = None
        self._out_q: queue.Queue[Optional[str]] = queue.Queue()
        self._req_seq = 0
        self._stderr_lines = 0
        self.engine_lang = ""
        self.max_dim = 4096
        self.restarts = 0

    def start(self) -> None:
        if not self.script_path.exists():
            raise FileNotFoundError(f"Bridge script not found: {self.script_path}")
        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy", "Bypass",
            "-File", str(self.script_path),
        ]
        if self.preferred_lang:
            cmd.extend(["-PreferredLang", self.preferred_lang])
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._out_q = queue.Queue()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creationflags,
        )
        threading.Thread(target=self._pump_stdout, args=(self.proc, self._out_q), daemon=True).start()
        threading.Thread(target=self._drain_stderr, args=(self.proc,), daemon=True).start()

        deadline = time.monotonic() + self.init_timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                self.kill()
                raise TimeoutError("bridge_init_timeout")
            try:
                line = self._out_q.get(timeout=rem)
            except queue.Empty:
                self.kill()
                raise TimeoutError("bridge_init_timeout")
            if line is None:
                self.kill()
                raise RuntimeError("bridge_eof_during_init")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("event") == "ready" and msg.get("ok"):
                self.engine_lang = str(msg.get("engine_lang") or "")
                self.max_dim = max(1024, min(8192, _parse_int(msg.get("max_dim"), 4096)))
                return
            if msg.get("event") == "init_error":
                err_type = _safe_err_type(msg.get("error_type"))
                self.kill()
                raise RuntimeError(f"bridge_init_error:{err_type}")

    @staticmethod
    def _pump_stdout(proc: subprocess.Popen[str], out_q: queue.Queue[Optional[str]]) -> None:
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                out_q.put(line)
        except Exception:
            pass
        finally:
            out_q.put(None)

    def _drain_stderr(self, proc: subprocess.Popen[str]) -> None:
        try:
            assert proc.stderr is not None
            for _ in proc.stderr:
                self._stderr_lines += 1
        except Exception:
            pass

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ocr_image(self, image_path: Path, timeout_s: float) -> Tuple[bool, str, int, str, str]:
        """Returns (ok, ocr_text_or_empty, line_count, error_type, error_note)."""
        if not self.is_alive():
            self.start()
            self.restarts += 1
        assert self.proc is not None and self.proc.stdin is not None
        self._req_seq += 1
        req_id = str(self._req_seq)
        timeout_ms = max(1000, min(120000, int(timeout_s * 1000)))
        req = {
            "cmd": "ocr",
            "id": req_id,
            "path": str(image_path.resolve()),
            "timeout_ms": timeout_ms,
        }
        try:
            self.proc.stdin.write(json.dumps(req, ensure_ascii=True) + "\n")
            self.proc.stdin.flush()
        except Exception as exc:
            self.kill()
            return False, "", 0, _safe_err_type(type(exc).__name__), "bridge_write_failed"

        hard_deadline = time.monotonic() + (timeout_ms / 1000.0) + 5.0
        while True:
            rem = hard_deadline - time.monotonic()
            if rem <= 0:
                self.kill()
                return False, "", 0, "TimeoutError", "bridge_hard_timeout"
            try:
                line = self._out_q.get(timeout=rem)
            except queue.Empty:
                self.kill()
                return False, "", 0, "TimeoutError", "bridge_hard_timeout"
            if line is None:
                self.kill()
                return False, "", 0, "EOFError", "bridge_eof"
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(msg.get("id") or "") != req_id:
                continue
            if msg.get("ok"):
                text = str(msg.get("text") or "")
                lc = max(0, _parse_int(msg.get("line_count"), 0))
                return True, text, lc, "", ""
            err_type = _safe_err_type(msg.get("error_type"))
            err_code = _safe_err_type(msg.get("error_code") or "winrt_ocr_failed")
            return False, "", 0, err_type, err_code

    def close(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write('{"cmd":"quit"}\n')
                proc.stdin.flush()
            proc.wait(timeout=3.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.wait(timeout=2.0)
            except Exception:
                pass

    def kill(self) -> None:
        proc = self.proc
        self.proc = None
        if proc is None:
            return
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=2.0)
        except Exception:
            pass


def _render_page_png(page: object, tmp_png: Path, dpi: int, max_dim: int) -> Tuple[bool, str, str]:
    """Render one PDF page to the single reusable PNG path."""
    rect = page.rect  # type: ignore[attr-defined]
    w, h = float(rect.width), float(rect.height)
    if w <= 0 or h <= 0:
        return False, "ValueError", "empty_page_rect"

    import fitz  # type: ignore

    zoom = dpi / 72.0
    longest = max(w, h)
    if longest * zoom > max_dim:
        zoom = max_dim / longest
    elif longest * zoom < 1000.0:
        zoom = min(1600.0 / longest, 4.0)
    zoom = max(0.5, min(4.0, zoom))

    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB, alpha=False)  # type: ignore[attr-defined]
    try:
        pix.save(str(tmp_png))
    finally:
        pix = None

    try:
        sz = tmp_png.stat().st_size
    except OSError as exc:
        return False, _safe_err_type(type(exc).__name__), "image_stat_failed"
    if sz <= 0:
        return False, "ValueError", "empty_rendered_image"
    if sz > 15 * 1024 * 1024:
        # One conservative downscale retry for unusually dense scans.
        mat2 = fitz.Matrix(zoom * 0.6, zoom * 0.6)
        pix2 = page.get_pixmap(matrix=mat2, colorspace=fitz.csRGB, alpha=False)  # type: ignore[attr-defined]
        try:
            pix2.save(str(tmp_png))
        finally:
            pix2 = None
        if tmp_png.stat().st_size > 15 * 1024 * 1024:
            return False, "ValueError", "image_too_large"
    return True, "", ""


def _score_ocr_text(
    raw_text: str,
    compiled: Sequence[dict],
    lex_hits_for_page: Dict[str, str],
) -> Tuple[int, int, str, int, List[dict]]:
    """Score OCR text purely in memory and return only labels/counts (never text)."""
    rnorm = audit._WS_RE.sub(" ", raw_text).strip()
    lnorm = rnorm.lower()
    wc = len(audit._WORD_RE.findall(lnorm))
    cc = len(rnorm)
    if cc == 0:
        return 0, 0, "", 0, []

    starts = [m.start() for m in audit._TOK_RE.finditer(rnorm)]
    cues = [name for name, pat in audit.RULE_CUES if pat.search(lnorm)]
    cn = len(cues)
    cstr = ";".join(cues)
    hits: List[dict] = []

    for item in compiled:
        sp = item["spec"]
        ph = sum(len(pat.findall(lnorm)) for pat in item["phrases"])
        ah = sum(len(pat.findall(rnorm)) for pat in item["acronyms"])
        sh = audit._has_prox_seq(item["seq"], rnorm, starts, sp.prox_window) if item["seq"] else False
        if not (ph or ah or sh):
            continue
        mtypes = [t for ok, t in ((ph, "phrase"), (ah, "acronym"), (sh, "seq_prox")) if ok]
        tier = audit._tier(ph, ah, sh, cn, wc)
        lex_tier = lex_hits_for_page.get(sp.concept_id, "")
        hits.append({
            "concept_id": sp.concept_id,
            "concept_label": sp.label,
            "kind": sp.kind,
            "mapped_families": ";".join(sp.mapped_families),
            "match_type": "+".join(mtypes),
            "phrase_hits": ph,
            "acronym_hits": ah,
            "seq_proximity_hit": int(sh),
            "rule_cue_groups": cstr,
            "rule_cue_count": cn,
            "evidence_tier": tier,
            "new_vs_lexical": int(sp.concept_id not in lex_hits_for_page),
            "lex_tier": lex_tier,
        })

    # Ensure no references to raw text linger.
    del rnorm, lnorm, starts
    return wc, cc, cstr, cn, hits


def _write_outputs(
    conn: sqlite3.Connection,
    out_dir: Path,
    baseline: LexicalBaseline,
    books_dir: Path,
    audit_dir: Path,
    catalog_path: Path,
) -> dict:
    pages_rows = conn.execute("SELECT * FROM pages ORDER BY priority_bucket, rel_path, page_num").fetchall()
    hits_rows = conn.execute("SELECT * FROM hits ORDER BY rel_path, page_num, concept_id").fetchall()

    hits_by_page: Dict[Tuple[str, int], List[sqlite3.Row]] = defaultdict(list)
    for h in hits_rows:
        hits_by_page[(h["rel_path"], int(h["page_num"]))].append(h)

    pe_rows: List[dict] = []
    for p in pages_rows:
        key = (p["rel_path"], int(p["page_num"]))
        ph_list = hits_by_page.get(key, [])
        if ph_list:
            for h in ph_list:
                pe_rows.append({
                    "filename": p["filename"],
                    "rel_path": p["rel_path"],
                    "is_duplicate": bool(p["is_duplicate"]),
                    "duplicate_of": p["duplicate_of"],
                    "page_num": int(p["page_num"]),
                    "priority_bucket": int(p["priority_bucket"]),
                    "lex_word_count": int(p["lex_word_count"]),
                    "lex_image_count": int(p["lex_image_count"]),
                    "lex_text_class": p["lex_text_class"],
                    "ocr_status": p["status"],
                    "error_type": p["error_type"],
                    "error_note": p["error_note"],
                    "ocr_word_count": int(p["ocr_word_count"]),
                    "ocr_char_count": int(p["ocr_char_count"]),
                    "ocr_line_count": int(p["ocr_line_count"]),
                    "engine_lang": p["engine_lang"],
                    "elapsed_ms": int(p["elapsed_ms"]),
                    "concept_id": h["concept_id"],
                    "concept_label": h["concept_label"],
                    "kind": h["kind"],
                    "mapped_families": h["mapped_families"],
                    "match_type": h["match_type"],
                    "phrase_hits": int(h["phrase_hits"]),
                    "acronym_hits": int(h["acronym_hits"]),
                    "seq_proximity_hit": bool(h["seq_proximity_hit"]),
                    "rule_cue_groups": h["rule_cue_groups"],
                    "rule_cue_count": int(h["rule_cue_count"]),
                    "evidence_tier": h["evidence_tier"],
                    "new_vs_lexical": bool(h["new_vs_lexical"]),
                    "lex_tier": h["lex_tier"],
                    "caveat": OCR_CAVEAT,
                })
        else:
            st_cid = "_ocr_ok_no_concept_hit" if p["status"] == "ok" else f"_ocr_{p['status']}"
            st_lbl = (
                "OCR completed without concept label hit"
                if p["status"] == "ok"
                else f"OCR page status: {p['status']}"
            )
            pe_rows.append({
                "filename": p["filename"],
                "rel_path": p["rel_path"],
                "is_duplicate": bool(p["is_duplicate"]),
                "duplicate_of": p["duplicate_of"],
                "page_num": int(p["page_num"]),
                "priority_bucket": int(p["priority_bucket"]),
                "lex_word_count": int(p["lex_word_count"]),
                "lex_image_count": int(p["lex_image_count"]),
                "lex_text_class": p["lex_text_class"],
                "ocr_status": p["status"],
                "error_type": p["error_type"],
                "error_note": p["error_note"],
                "ocr_word_count": int(p["ocr_word_count"]),
                "ocr_char_count": int(p["ocr_char_count"]),
                "ocr_line_count": int(p["ocr_line_count"]),
                "engine_lang": p["engine_lang"],
                "elapsed_ms": int(p["elapsed_ms"]),
                "concept_id": st_cid,
                "concept_label": st_lbl,
                "kind": "status",
                "mapped_families": "",
                "match_type": "none",
                "phrase_hits": 0,
                "acronym_hits": 0,
                "seq_proximity_hit": False,
                "rule_cue_groups": p["ocr_cue_groups"],
                "rule_cue_count": int(p["ocr_cue_count"]),
                "evidence_tier": p["status"],
                "new_vs_lexical": False,
                "lex_tier": "",
                "caveat": "status_row" if p["status"] in ("ok", "no_text") else "error_row",
            })

    _atomic_write_csv(out_dir / "ocr_page_evidence.csv", OCR_PE_FIELDS, pe_rows)

    # Build concept-level delta vs lexical audit.
    page_dup = {(p["rel_path"], int(p["page_num"])): bool(p["is_duplicate"]) for p in pages_rows}
    ocr_ub: Dict[str, Set[str]] = defaultdict(set)
    ocr_up: Dict[str, Set[Tuple[str, int]]] = defaultdict(set)
    ocr_tp: Counter[str] = Counter()
    ocr_new_rev: Counter[str] = Counter()
    ocr_poss: Counter[str] = Counter()
    ocr_seq: Counter[str] = Counter()
    book_new_hits: Counter[str] = Counter()
    book_ocr_pages: Counter[str] = Counter()
    book_ocr_concepts: Dict[str, Set[str]] = defaultdict(set)

    for p in pages_rows:
        book_ocr_pages[p["rel_path"]] += 1

    for h in hits_rows:
        cid = h["concept_id"]
        rel = h["rel_path"]
        key = (rel, int(h["page_num"]))
        is_dup = page_dup.get(key, False)
        ocr_tp[cid] += 1
        book_ocr_concepts[rel].add(cid)
        if h["new_vs_lexical"]:
            ocr_new_rev[cid] += 1
            book_new_hits[rel] += 1
        if h["evidence_tier"] == "possible_setup_rule":
            ocr_poss[cid] += 1
        if h["seq_proximity_hit"]:
            ocr_seq[cid] += 1
        if not is_dup:
            ocr_ub[cid].add(rel)
            ocr_up[cid].add(key)

    # Check catalog-linked PDFs gaining OCR hits for previously unverified families.
    cat_by_rel, cat_by_name = audit._load_catalog(catalog_path)
    fam_to_cids: Dict[str, List[str]] = defaultdict(list)
    for sp in audit.CONCEPT_SPECS:
        for slug in sp.mapped_families:
            fam_to_cids[slug].append(sp.concept_id)

    lex_book_cids: Dict[str, Set[str]] = defaultdict(set)
    for (rel, _pnum), cmap in baseline.page_lex_hits.items():
        lex_book_cids[rel].update(cmap.keys())

    catalog_recovered: List[Tuple[str, str]] = []
    for rel in sorted(book_ocr_concepts):
        crow = cat_by_rel.get(audit._norm_key(rel)) or cat_by_name.get(audit._norm_key(Path(rel).name)) or {}
        cat_fams = [x.strip() for x in (crow.get("families") or "").split(";") if x.strip()]
        for fam in cat_fams:
            if fam in audit.NON_ICT_CONTROLS:
                continue
            cids = fam_to_cids.get(fam, [])
            had_lex = any(c in lex_book_cids.get(rel, set()) for c in cids)
            has_ocr = any(c in book_ocr_concepts.get(rel, set()) for c in cids)
            if not had_lex and has_ocr:
                catalog_recovered.append((rel, fam))

    delta_rows: List[dict] = []
    zero_recovered: List[dict] = []
    for sp in audit.CONCEPT_SPECS:
        cid = sp.concept_id
        lex_ub = baseline.lex_concept_books.get(cid, set())
        lex_up = baseline.lex_concept_pages.get(cid, set())
        new_up = ocr_up[cid] - lex_up
        new_ub = ocr_ub[cid] - lex_ub
        from_zero = (len(lex_up) == 0 and len(ocr_up[cid]) > 0)
        cat_rec = any(fam in sp.mapped_families for _, fam in catalog_recovered)
        rec = {
            "concept_id": cid,
            "label": sp.label,
            "kind": sp.kind,
            "mapped_families": ";".join(sp.mapped_families),
            "data_bucket": sp.data_bucket,
            "lex_unique_books_hit": len(lex_ub),
            "lex_unique_pages_hit": len(lex_up),
            "lex_evidence_category": baseline.lex_evidence_cat.get(cid, "unknown"),
            "ocr_unique_books_hit": len(ocr_ub[cid]),
            "ocr_unique_pages_hit": len(ocr_up[cid]),
            "ocr_total_pages_hit": ocr_tp[cid],
            "ocr_new_pages_on_reviewed": ocr_new_rev[cid],
            "ocr_new_unique_pages": len(new_up),
            "ocr_new_unique_books": len(new_ub),
            "ocr_possible_rule_pages": ocr_poss[cid],
            "ocr_seq_prox_pages": ocr_seq[cid],
            "newly_recoverable_from_zero": from_zero,
            "newly_recoverable_for_catalog": cat_rec,
        }
        delta_rows.append(rec)
        if from_zero:
            zero_recovered.append(rec)

    _atomic_write_csv(out_dir / "ocr_concept_delta.csv", DELTA_FIELDS, delta_rows)

    status_c = Counter(p["status"] for p in pages_rows)
    bucket_c = Counter(int(p["priority_bucket"]) for p in pages_rows)
    err_c = Counter((p["status"], p["error_type"], p["error_note"]) for p in pages_rows if p["status"] not in ("ok", "no_text"))
    total_flagged = len(baseline.candidates)
    processed = len(pages_rows)
    remaining = max(0, total_flagged - processed)
    pages_with_hits = sum(1 for p in pages_rows if int(p["ocr_concept_count"]) > 0)
    pages_with_new = sum(1 for p in pages_rows if int(p["ocr_new_concept_count"]) > 0)
    new_page_concepts = sum(int(p["ocr_new_concept_count"]) for p in pages_rows)
    engine_lang = _get_meta(conn, "engine_lang", "")
    restarts = _parse_int(_get_meta(conn, "bridge_restarts", "0"), 0)

    summary = {
        "updated_utc": _utc_now_str(),
        "books_dir": books_dir.as_posix(),
        "audit_dir": audit_dir.as_posix(),
        "baseline_source": baseline.source,
        "engine_lang": engine_lang,
        "bridge_restarts": restarts,
        "total_flagged_pages": total_flagged,
        "processed_pages": processed,
        "remaining_pages": remaining,
        "status_counts": dict(status_c),
        "bucket_counts": {str(k): v for k, v in sorted(bucket_c.items())},
        "pages_with_ocr_hits": pages_with_hits,
        "pages_with_new_vs_lexical": pages_with_new,
        "total_ocr_page_concept_hits": len(hits_rows),
        "new_vs_lexical_page_concept_hits": new_page_concepts,
        "concepts_recovered_from_zero": len(zero_recovered),
        "catalog_book_families_recovered": len(catalog_recovered),
        "caveat": OCR_CAVEAT,
    }
    _atomic_write_text(out_dir / "status.json", json.dumps(summary, indent=2) + "\n")

    pct = lambda a, b: f"{(100.0 * a / b):.1f}%" if b else "0.0%"
    top_new = sorted(
        [r for r in delta_rows if r["ocr_new_pages_on_reviewed"] > 0],
        key=lambda r: (r["newly_recoverable_from_zero"], r["ocr_new_unique_pages"], r["ocr_new_pages_on_reviewed"]),
        reverse=True,
    )[:20]

    lines = [
        "# ICT_books Native Windows OCR Supplement Report",
        "",
        f"- **Updated (UTC)**: {summary['updated_utc']}",
        f"- **Books dir**: `{books_dir.as_posix()}` | **Baseline**: `{baseline.source}`",
        f"- **OCR engine**: `Windows.Media.Ocr.OcrEngine` (`{engine_lang or 'not_started'}`) via persistent `-NoProfile` PowerShell bridge (restarts: {restarts})",
        "- **Privacy / integrity**: Zero raw OCR text or book excerpts retained. Only source paths, page numbers, fixed concept/cue labels, counts, and status codes are stored.",
        "- **Interpretive caveat**: **Image-label OCR does not guarantee chart rule interpretation.** Chart arrows, zones, candles, and visual sequencing cannot be inferred reliably from OCR word labels alone.",
        "",
        "## 1. Progress Summary",
        "",
        "| Metric | Count | Share |",
        "|---|---:|---:|",
        f"| Total flagged `needs_image_review` pages | {total_flagged} | 100.0% |",
        f"| Processed pages | {processed} | {pct(processed, total_flagged)} |",
        f"| Remaining pages | {remaining} | {pct(remaining, total_flagged)} |",
        f"| Priority 0 (`<8` extracted words) processed | {bucket_c[0]} | {pct(bucket_c[0], processed)} |",
        f"| Priority 1 (short-text / chart-likely) processed | {bucket_c[1]} | {pct(bucket_c[1], processed)} |",
        f"| Priority 2 (medium-text with images) processed | {bucket_c[2]} | {pct(bucket_c[2], processed)} |",
        f"| Status `ok` | {status_c['ok']} | {pct(status_c['ok'], processed)} |",
        f"| Status `no_text` (empty OCR) | {status_c['no_text']} | {pct(status_c['no_text'], processed)} |",
        f"| Errors / timeouts | {sum(v for k, v in status_c.items() if k not in ('ok', 'no_text'))} | {pct(sum(v for k, v in status_c.items() if k not in ('ok', 'no_text')), processed)} |",
        f"| Pages with >=1 OCR concept hit | {pages_with_hits} | {pct(pages_with_hits, processed)} |",
        f"| Pages with >=1 **new** concept vs lexical audit | {pages_with_new} | {pct(pages_with_new, processed)} |",
        f"| Total OCR page-concept hits (new vs lexical) | {len(hits_rows)} ({new_page_concepts}) | - |",
        "",
        "## 2. Newly Recoverable Concepts vs Lexical Audit",
        "",
    ]
    if zero_recovered:
        lines.append(f"- **Recovered from 0 lexical hits** ({len(zero_recovered)}): " + ", ".join(f"`{r['concept_id']}`" for r in zero_recovered))
    else:
        lines.append("- **Recovered from 0 lexical hits**: None yet in processed pages.")
    if catalog_recovered:
        preview = "; ".join(f"`{audit._md_esc(rel)}` -> `{fam}`" for rel, fam in catalog_recovered[:12])
        suffix = f" (+{len(catalog_recovered) - 12} more in CSV)" if len(catalog_recovered) > 12 else ""
        lines.append(f"- **Catalog-linked PDF/family pairs gaining OCR hits** ({len(catalog_recovered)}): {preview}{suffix}")
    else:
        lines.append("- **Catalog-linked PDF/family pairs gaining OCR hits**: None yet in processed pages.")

    lines += [
        "",
        "| Concept | Kind | Lex Uniq (B/P) | OCR Uniq (B/P) | New Pages (All/Uniq) | OCR PossRule | From 0? |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    if top_new:
        for r in top_new:
            lines.append(
                f"| {audit._md_esc(r['label'])} (`{r['concept_id']}`) | {r['kind']} | "
                f"{r['lex_unique_books_hit']}/{r['lex_unique_pages_hit']} | "
                f"{r['ocr_unique_books_hit']}/{r['ocr_unique_pages_hit']} | "
                f"{r['ocr_new_pages_on_reviewed']}/{r['ocr_new_unique_pages']} | "
                f"{r['ocr_possible_rule_pages']} | {'YES' if r['newly_recoverable_from_zero'] else 'no'} |"
            )
    else:
        lines.append("| (no new OCR concept hits recorded yet) | - | - | - | - | - | - |")

    lines += [
        "",
        "## 3. Top Books Gaining New OCR Concept Hits",
        "",
        "| rel_path | OCR Pages Processed | New Page-Concept Hits |",
        "|---|---:|---:|",
    ]
    top_books = book_new_hits.most_common(15)
    if top_books:
        for rel, cnt in top_books:
            lines.append(f"| `{audit._md_esc(rel)}` | {book_ocr_pages[rel]} | {cnt} |")
    else:
        lines.append("| (none yet) | - | - |")

    if err_c:
        lines += [
            "",
            "## 4. Per-Page Error Summary",
            "",
            "| Status | Error Type | Error Note | Count |",
            "|---|---|---|---:|",
        ]
        for (st, et, en), cnt in err_c.most_common(20):
            lines.append(f"| `{st}` | `{audit._md_esc(et)}` | `{audit._md_esc(en)}` | {cnt} |")

    _atomic_write_text(out_dir / "ocr_audit_report.md", "\n".join(lines) + "\n")
    return summary


def _print_status(out_dir: Path, books_dir: Path, audit_dir: Path, catalog_path: Path) -> int:
    baseline = _load_lexical_baseline(books_dir, audit_dir, catalog_path)
    total_flagged = len(baseline.candidates)
    db_path = out_dir / "ocr_state.sqlite"
    if not db_path.exists():
        print(
            f"OCR status ({out_dir.as_posix()}): 0/{total_flagged} processed, "
            f"{total_flagged} remaining (no state DB yet)."
        )
        return 0
    conn = _init_db(db_path)
    try:
        rows = conn.execute("SELECT priority_bucket, status, ocr_concept_count, ocr_new_concept_count FROM pages").fetchall()
        hits_n = int(conn.execute("SELECT COUNT(*) FROM hits").fetchone()[0])
        b_c = Counter(int(r["priority_bucket"]) for r in rows)
        s_c = Counter(str(r["status"]) for r in rows)
        new_n = sum(int(r["ocr_new_concept_count"]) for r in rows)
        lang = _get_meta(conn, "engine_lang", "unknown")
        restarts = _get_meta(conn, "bridge_restarts", "0")
        updated = _get_meta(conn, "updated_utc", "never")
    finally:
        conn.close()

    done = len(rows)
    rem = max(0, total_flagged - done)
    errs = sum(v for k, v in s_c.items() if k not in ("ok", "no_text"))
    print(f"OCR status ({out_dir.as_posix()}): {done}/{total_flagged} processed, {rem} remaining")
    print(f"  Buckets: p0(<8w)={b_c[0]}, p1(chart_likely)={b_c[1]}, p2(medium_img)={b_c[2]}")
    print(f"  Statuses: ok={s_c['ok']}, no_text={s_c['no_text']}, errors={errs}")
    print(f"  Hits: {hits_n} total page-concept hits ({new_n} new vs lexical)")
    print(f"  Engine: {lang} | bridge_restarts={restarts} | updated_utc={updated}")
    return 0


def _record_page(
    conn: sqlite3.Connection,
    cand: CandidatePage,
    lex_concept_count: int,
    status: str,
    error_type: str,
    error_note: str,
    ocr_wc: int,
    ocr_cc: int,
    ocr_lc: int,
    cue_groups: str,
    cue_count: int,
    hits: Sequence[dict],
    engine_lang: str,
    elapsed_ms: int,
) -> None:
    new_count = sum(1 for h in hits if h["new_vs_lexical"])
    poss_count = sum(1 for h in hits if h["evidence_tier"] == "possible_setup_rule")
    now = _utc_now_str()
    with conn:
        conn.execute(
            """
            INSERT INTO pages (
                rel_path, page_num, filename, is_duplicate, duplicate_of,
                priority_bucket, lex_word_count, lex_image_count, lex_text_class,
                lex_had_hit, lex_concept_count, status, error_type, error_note,
                ocr_word_count, ocr_char_count, ocr_line_count, ocr_cue_groups,
                ocr_cue_count, ocr_concept_count, ocr_new_concept_count,
                ocr_poss_rule_count, engine_lang, elapsed_ms, processed_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(rel_path, page_num) DO UPDATE SET
                status=excluded.status,
                error_type=excluded.error_type,
                error_note=excluded.error_note,
                ocr_word_count=excluded.ocr_word_count,
                ocr_char_count=excluded.ocr_char_count,
                ocr_line_count=excluded.ocr_line_count,
                ocr_cue_groups=excluded.ocr_cue_groups,
                ocr_cue_count=excluded.ocr_cue_count,
                ocr_concept_count=excluded.ocr_concept_count,
                ocr_new_concept_count=excluded.ocr_new_concept_count,
                ocr_poss_rule_count=excluded.ocr_poss_rule_count,
                engine_lang=excluded.engine_lang,
                elapsed_ms=excluded.elapsed_ms,
                processed_utc=excluded.processed_utc
            """,
            (
                cand.rel_path, cand.page_num, cand.filename, int(cand.is_duplicate),
                cand.duplicate_of, cand.priority_bucket, cand.word_count, cand.image_count,
                cand.text_class, int(cand.lex_had_hit), lex_concept_count, status,
                error_type, error_note, ocr_wc, ocr_cc, ocr_lc, cue_groups, cue_count,
                len(hits), new_count, poss_count, engine_lang, elapsed_ms, now,
            ),
        )
        conn.execute(
            "DELETE FROM hits WHERE rel_path = ? AND page_num = ?",
            (cand.rel_path, cand.page_num),
        )
        if hits:
            conn.executemany(
                """
                INSERT INTO hits (
                    rel_path, page_num, concept_id, concept_label, kind,
                    mapped_families, match_type, phrase_hits, acronym_hits,
                    seq_proximity_hit, rule_cue_groups, rule_cue_count,
                    evidence_tier, new_vs_lexical, lex_tier
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        cand.rel_path, cand.page_num, h["concept_id"], h["concept_label"],
                        h["kind"], h["mapped_families"], h["match_type"], h["phrase_hits"],
                        h["acronym_hits"], h["seq_proximity_hit"], h["rule_cue_groups"],
                        h["rule_cue_count"], h["evidence_tier"], h["new_vs_lexical"],
                        h["lex_tier"],
                    )
                    for h in hits
                ],
            )
        _set_meta(conn, "updated_utc", now)


def run_ocr(args: argparse.Namespace) -> int:
    try:
        out_dir = _validate_out_dir(args.out)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.limit is not None and args.limit < 0:
        print("ERROR: --limit must be >= 0", file=sys.stderr)
        return 2

    try:
        deadline_dt = _parse_deadline_utc(args.deadline)
    except ValueError:
        print(f"ERROR: Invalid --deadline UTC timestamp: {args.deadline!r}", file=sys.stderr)
        return 2

    if args.status:
        return _print_status(out_dir, args.books_dir, args.audit_dir, args.catalog)

    try:
        import fitz  # type: ignore
    except ImportError:
        print("ERROR: PyMuPDF (fitz) is required.", file=sys.stderr)
        return 2
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass

    baseline = _load_lexical_baseline(args.books_dir, args.audit_dir, args.catalog)
    if not baseline.candidates:
        print(f"ERROR: No needs_image_review pages found from {baseline.source}", file=sys.stderr)
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "ocr_state.sqlite"
    tmp_png = out_dir / TMP_IMAGE_NAME
    conn = _init_db(db_path)

    doc_cache: Dict[str, object] = {}
    doc_order: List[str] = []
    bridge: Optional[PersistentOcrBridge] = None
    interrupted = False

    def _get_doc(rel_path: str) -> Tuple[Optional[object], str, str]:
        if rel_path in doc_cache:
            doc_order.remove(rel_path)
            doc_order.append(rel_path)
            return doc_cache[rel_path], "", ""
        pdf_path = args.books_dir.joinpath(*rel_path.split("/"))
        if not pdf_path.exists():
            return None, "FileNotFoundError", "missing_pdf"
        try:
            doc = fitz.open(str(pdf_path))
        except Exception as exc:
            return None, _safe_err_type(type(exc).__name__), "pdf_open_failed"
        doc_cache[rel_path] = doc
        doc_order.append(rel_path)
        while len(doc_order) > 3:
            evict = doc_order.pop(0)
            old_doc = doc_cache.pop(evict, None)
            if old_doc is not None:
                try:
                    old_doc.close()  # type: ignore[attr-defined]
                except Exception:
                    pass
        return doc, "", ""

    try:
        if not _get_meta(conn, "created_utc"):
            with conn:
                _set_meta(conn, "created_utc", _utc_now_str())
                _set_meta(conn, "books_dir", args.books_dir.as_posix())
                _set_meta(conn, "audit_dir", args.audit_dir.as_posix())

        done_keys: Set[Tuple[str, int]] = set()
        if args.retry_errors:
            q_rows = conn.execute("SELECT rel_path, page_num FROM pages WHERE status IN ('ok', 'no_text')").fetchall()
        else:
            placeholders = ",".join("?" for _ in DONE_STATUSES)
            q_rows = conn.execute(
                f"SELECT rel_path, page_num FROM pages WHERE status IN ({placeholders})",
                tuple(sorted(DONE_STATUSES)),
            ).fetchall()
        for r in q_rows:
            done_keys.add((str(r["rel_path"]), int(r["page_num"])))

        pending = [c for c in baseline.candidates if (c.rel_path, c.page_num) not in done_keys]
        if args.limit is not None:
            to_run = pending[: args.limit]
        else:
            to_run = pending

        if not to_run:
            summary = _write_outputs(conn, out_dir, baseline, args.books_dir, args.audit_dir, args.catalog)
            print(
                f"OCR complete/no-op: {summary['processed_pages']}/{summary['total_flagged_pages']} processed, "
                f"{summary['remaining_pages']} remaining -> {out_dir.as_posix()}"
            )
            return 0

        if deadline_dt is not None and datetime.now(timezone.utc) >= deadline_dt:
            summary = _write_outputs(conn, out_dir, baseline, args.books_dir, args.audit_dir, args.catalog)
            print(f"OCR stopped before start: UTC deadline already reached -> {out_dir.as_posix()}")
            return 0

        bridge = PersistentOcrBridge(BRIDGE_SCRIPT, preferred_lang=args.lang)
        try:
            bridge.start()
        except Exception as exc:
            print(f"ERROR: Failed to start PowerShell OCR bridge: {_safe_err_type(exc)}", file=sys.stderr)
            return 2

        with conn:
            _set_meta(conn, "engine_lang", bridge.engine_lang)
            if deadline_dt is not None:
                _set_meta(conn, "last_run_deadline", deadline_dt.strftime("%Y-%m-%dT%H:%M:%SZ"))

        effective_max_dim = min(args.max_dim, bridge.max_dim)
        compiled = audit._compile_specs(audit.CONCEPT_SPECS)
        verbose_pages = len(to_run) <= 10
        print(
            f"OCR run starting: queued={len(to_run)} (pending={len(pending)}/{len(baseline.candidates)}), "
            f"engine={bridge.engine_lang}, max_dim={effective_max_dim}, "
            f"deadline={args.deadline or 'none'} -> {out_dir.as_posix()}"
        )

        processed_this_run = 0
        consecutive_bridge_failures = 0
        last_log = time.monotonic()
        run_status = "ok"

        for idx, cand in enumerate(to_run, 1):
            if deadline_dt is not None and datetime.now(timezone.utc) >= deadline_dt:
                run_status = "deadline_reached"
                print(f"Deadline reached after {processed_this_run} pages; finalizing outputs.")
                break

            t0 = time.monotonic()
            lex_hits = baseline.page_lex_hits.get((cand.rel_path, cand.page_num), {})

            doc, err_t, err_n = _get_doc(cand.rel_path)
            if doc is None:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                _record_page(
                    conn, cand, len(lex_hits), "pdf_open_error", err_t, err_n,
                    0, 0, 0, "", 0, (), bridge.engine_lang, elapsed_ms,
                )
                processed_this_run += 1
                if verbose_pages:
                    print(f"  [{idx}/{len(to_run)}] {cand.rel_path}:p{cand.page_num} pdf_open_error ({err_n})")
                continue

            page_count = int(doc.page_count)  # type: ignore[attr-defined]
            if cand.page_num < 1 or cand.page_num > page_count:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                _record_page(
                    conn, cand, len(lex_hits), "render_error", "IndexError", "page_out_of_range",
                    0, 0, 0, "", 0, (), bridge.engine_lang, elapsed_ms,
                )
                processed_this_run += 1
                continue

            try:
                page = doc.load_page(cand.page_num - 1)  # type: ignore[attr-defined]
                ok_render, r_err_t, r_err_n = _render_page_png(page, tmp_png, args.dpi, effective_max_dim)
            except Exception as exc:
                ok_render, r_err_t, r_err_n = False, _safe_err_type(type(exc).__name__), "render_failed"

            if not ok_render:
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                _record_page(
                    conn, cand, len(lex_hits), "render_error", r_err_t, r_err_n,
                    0, 0, 0, "", 0, (), bridge.engine_lang, elapsed_ms,
                )
                processed_this_run += 1
                if verbose_pages:
                    print(f"  [{idx}/{len(to_run)}] {cand.rel_path}:p{cand.page_num} render_error ({r_err_n})")
                continue

            try:
                ok_ocr, raw_text, line_count, o_err_t, o_err_n = bridge.ocr_image(tmp_png, args.page_timeout)
            except Exception as exc:
                ok_ocr, raw_text, line_count = False, "", 0
                o_err_t, o_err_n = _safe_err_type(type(exc).__name__), "bridge_restart_failed"

            elapsed_ms = int((time.monotonic() - t0) * 1000)

            if not ok_ocr:
                status = "ocr_timeout" if (o_err_n in ("timeout", "bridge_hard_timeout") or "Timeout" in o_err_t) else "ocr_error"
                _record_page(
                    conn, cand, len(lex_hits), status, o_err_t, o_err_n,
                    0, 0, 0, "", 0, (), bridge.engine_lang, elapsed_ms,
                )
                processed_this_run += 1
                if o_err_n in ("bridge_eof", "bridge_write_failed", "bridge_hard_timeout", "bridge_restart_failed"):
                    consecutive_bridge_failures += 1
                    if consecutive_bridge_failures >= 3:
                        run_status = "bridge_abort"
                        print("ERROR: 3 consecutive OCR bridge failures; stopping cleanly.", file=sys.stderr)
                        break
                else:
                    consecutive_bridge_failures = 0
                if verbose_pages:
                    print(f"  [{idx}/{len(to_run)}] {cand.rel_path}:p{cand.page_num} {status} ({o_err_t}/{o_err_n}) {elapsed_ms}ms")
            else:
                consecutive_bridge_failures = 0
                ocr_wc, ocr_cc, cue_groups, cue_count, hits = _score_ocr_text(raw_text, compiled, lex_hits)
                raw_text = ""
                status = "ok" if ocr_wc > 0 else "no_text"
                _record_page(
                    conn, cand, len(lex_hits), status, "", "",
                    ocr_wc, ocr_cc, line_count, cue_groups, cue_count, hits,
                    bridge.engine_lang, elapsed_ms,
                )
                processed_this_run += 1
                if verbose_pages:
                    new_n = sum(1 for h in hits if h["new_vs_lexical"])
                    print(
                        f"  [{idx}/{len(to_run)}] {cand.rel_path}:p{cand.page_num} {status} "
                        f"ocr_w={ocr_wc} hits={len(hits)} new={new_n} {elapsed_ms}ms"
                    )
                elif processed_this_run % 25 == 0 or (time.monotonic() - last_log) >= 30.0:
                    last_log = time.monotonic()
                    print(f"  progress: {processed_this_run}/{len(to_run)} pages processed (restarts={bridge.restarts})")
                    with conn:
                        _set_meta(conn, "bridge_restarts", str(bridge.restarts))
                    _write_outputs(conn, out_dir, baseline, args.books_dir, args.audit_dir, args.catalog)

        with conn:
            _set_meta(conn, "bridge_restarts", str(bridge.restarts))
            _set_meta(conn, "last_run_status", run_status)
            _set_meta(conn, "last_run_processed", str(processed_this_run))

        summary = _write_outputs(conn, out_dir, baseline, args.books_dir, args.audit_dir, args.catalog)
        print(
            f"OCR run finished ({run_status}): run={processed_this_run}, "
            f"total={summary['processed_pages']}/{summary['total_flagged_pages']}, "
            f"new_page_concept_hits={summary['new_vs_lexical_page_concept_hits']}, "
            f"from_zero={summary['concepts_recovered_from_zero']} -> {out_dir.as_posix()}"
        )
        return 0 if run_status != "bridge_abort" else 1
    except KeyboardInterrupt:
        interrupted = True
        print("OCR interrupted; flushing atomic outputs...")
        try:
            if bridge is not None:
                with conn:
                    _set_meta(conn, "bridge_restarts", str(bridge.restarts))
                    _set_meta(conn, "last_run_status", "interrupted")
            _write_outputs(conn, out_dir, baseline, args.books_dir, args.audit_dir, args.catalog)
        except Exception:
            pass
        return 130
    finally:
        if bridge is not None:
            bridge.close()
        for doc in doc_cache.values():
            try:
                doc.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        doc_cache.clear()
        if tmp_png.exists():
            try:
                tmp_png.unlink()
            except OSError:
                pass
        conn.close()
        if interrupted:
            sys.stdout.flush()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Resumable native Windows OCR supplement for ICT_books pages flagged needs_image_review."
    )
    ap.add_argument("--books-dir", type=Path, default=DEFAULT_BOOKS_DIR)
    ap.add_argument("--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_CSV)
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OCR_ROOT,
        help="Output directory under output/indian_ict_overnight/book_audit/ocr",
    )
    ap.add_argument(
        "--deadline",
        type=str,
        default=None,
        help="Optional UTC stop deadline in ISO-8601 format (e.g. 2026-12-19T06:00:00Z)",
    )
    ap.add_argument("--limit", type=int, default=None, help="Max pending pages to process this run (e.g. --limit 3)")
    ap.add_argument("--status", action="store_true", help="Print compact progress status without running OCR")
    ap.add_argument("--retry-errors", action="store_true", help="Retry previously failed/timed-out pages")
    ap.add_argument("--page-timeout", type=float, default=20.0, help="Per-page OCR timeout in seconds")
    ap.add_argument("--dpi", type=int, default=180, help="Base render DPI for PyMuPDF")
    ap.add_argument("--max-dim", type=int, default=2200, help="Max rendered image edge in pixels")
    ap.add_argument("--lang", type=str, default="", help="Preferred OCR language tag (defaults to en-US then en-GB)")
    args = ap.parse_args(argv)
    return run_ocr(args)


if __name__ == "__main__":
    raise SystemExit(main())

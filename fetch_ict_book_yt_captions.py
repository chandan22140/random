#!/usr/bin/env python3
"""Download YouTube captions for every video link extracted from ICT_books PDFs.

Uses youtube-transcript-api first (fastest, clean JSON + plain text), with
yt-dlp fallback if a video fails via the transcript API. Resumable via
output/ict_books_yt/progress.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "output" / "ict_books_yt"
LINKS_JSON = OUT_DIR / "youtube_links.json"
CAPTIONS_DIR = OUT_DIR / "captions"
TXT_DIR = CAPTIONS_DIR / "txt"
JSON_DIR = CAPTIONS_DIR / "json"
TMP_DIR = CAPTIONS_DIR / "_tmp_ytdlp"
PROGRESS_JSON = OUT_DIR / "progress.json"


def slugify(text: str, max_len: int = 50) -> str:
    s = re.sub(r"\.pdf$", "", text, flags=re.IGNORECASE)
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s[:max_len] or "video"


def load_progress() -> dict[str, Any]:
    if PROGRESS_JSON.exists():
        try:
            return json.loads(PROGRESS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"videos": {}}


def save_progress(prog: dict[str, Any]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = PROGRESS_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(prog, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(PROGRESS_JSON)


def fetch_via_transcript_api(vid: str) -> tuple[list[dict[str, Any]], str]:
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    # Support both newer (instance .fetch/.list) and older static API shapes
    if hasattr(api, "list"):
        tlist = api.list(vid)
        try:
            tr = tlist.find_manually_created_transcript(["en", "en-US", "en-GB"])
            lang = f"manual:{tr.language_code}"
        except Exception:
            try:
                tr = tlist.find_generated_transcript(["en", "en-US", "en-GB"])
                lang = f"auto:{tr.language_code}"
            except Exception:
                tr = next(iter(tlist))
                lang = f"other:{tr.language_code}"
        fetched = tr.fetch()
        segs = []
        for s in fetched:
            if isinstance(s, dict):
                segs.append({"start": float(s["start"]), "duration": float(s.get("duration", 0.0)), "text": str(s["text"])})
            else:
                segs.append({"start": float(s.start), "duration": float(getattr(s, "duration", 0.0)), "text": str(s.text)})
        return segs, lang
    else:
        raw = YouTubeTranscriptApi.get_transcript(vid, languages=["en", "en-US", "en-GB"])
        return [{"start": float(s["start"]), "duration": float(s.get("duration", 0.0)), "text": str(s["text"])} for s in raw], "api:en"


def parse_vtt(vtt_path: Path) -> list[dict[str, Any]]:
    lines = vtt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    segs: list[dict[str, Any]] = []
    time_re = re.compile(r"(\d+:\d+:\d+\.\d+|\d+:\d+\.\d+)\s*-->\s*(\d+:\d+:\d+\.\d+|\d+:\d+\.\d+)")

    def to_sec(ts: str) -> float:
        parts = ts.split(":")
        if len(parts) == 3:
            return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
        return int(parts[0]) * 60 + float(parts[1])

    cur_start = None
    cur_end = None
    cur_text: list[str] = []
    seen_last = ""

    def flush() -> None:
        nonlocal seen_last, cur_text, cur_start, cur_end
        if cur_start is not None and cur_text:
            clean = re.sub(r"<[^>]+>", "", " ".join(cur_text))
            clean = re.sub(r"\s+", " ", clean).strip()
            if clean and clean != seen_last:
                segs.append({"start": cur_start, "duration": max(0.0, (cur_end or cur_start) - cur_start), "text": clean})
                seen_last = clean
        cur_start = None
        cur_end = None
        cur_text = []

    for line in lines:
        s = line.strip()
        if not s:
            flush()
            continue
        m = time_re.match(s)
        if m:
            flush()
            cur_start = to_sec(m.group(1))
            cur_end = to_sec(m.group(2))
            continue
        if s.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        if cur_start is not None:
            cur_text.append(s)
    flush()
    return segs


def fetch_via_ytdlp(vid: str) -> tuple[list[dict[str, Any]], str]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    for old in TMP_DIR.glob(f"{vid}*"):
        old.unlink(missing_ok=True)

    url = f"https://www.youtube.com/watch?v={vid}"
    cmd = [
        "yt-dlp",
        "--skip-download",
        "--write-sub",
        "--write-auto-sub",
        "--sub-lang",
        "en.*",
        "--sub-format",
        "vtt",
        "--no-warnings",
        "-o",
        str(TMP_DIR / "%(id)s.%(ext)s"),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    vtts = sorted(TMP_DIR.glob(f"{vid}*.vtt"))
    if not vtts:
        err = (res.stderr or res.stdout or "no subtitles found").strip()[:300]
        raise RuntimeError(f"yt-dlp found no vtt: {err}")
    segs = parse_vtt(vtts[0])
    lang = f"ytdlp:{vtts[0].name}"
    for old in TMP_DIR.glob(f"{vid}*"):
        old.unlink(missing_ok=True)
    if not segs:
        raise RuntimeError("yt-dlp vtt parsed empty")
    return segs, lang


def write_outputs(vid: str, pdf_slug: str, url: str, segs: list[dict[str, Any]], lang: str, source_pdfs: str) -> tuple[Path, Path, int]:
    TXT_DIR.mkdir(parents=True, exist_ok=True)
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    base = f"{vid}__{pdf_slug}"
    txt_path = TXT_DIR / f"{base}.txt"
    json_path = JSON_DIR / f"{base}.json"

    plain_lines = []
    for s in segs:
        t = re.sub(r"\s+", " ", s["text"]).strip()
        if t:
            plain_lines.append(t)
    full_text = "\n".join(plain_lines)
    words = len(full_text.split())

    header = f"# Video: {url}\n# Source PDF(s): {source_pdfs}\n# Caption source: {lang}\n# Words: {words}\n\n"
    txt_path.write_text(header + full_text + "\n", encoding="utf-8")
    json_path.write_text(
        json.dumps({"video_id": vid, "url": url, "source_pdfs": source_pdfs, "caption_source": lang, "words": words, "segments": segs}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return txt_path, json_path, words


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    data = json.loads(LINKS_JSON.read_text(encoding="utf-8"))
    videos = [it for it in data["items"] if it["kind"] == "video"]
    if args.limit > 0:
        videos = videos[: args.limit]

    prog = load_progress()
    vprog: dict[str, Any] = prog.setdefault("videos", {})

    ok = 0
    skipped = 0
    failed = 0
    total = len(videos)

    print(f"Downloading captions for {total} YouTube videos ...", flush=True)
    for i, it in enumerate(videos, start=1):
        vid = it["id"]
        url = it["url"]
        first_pdf = it["sources"][0]["pdf"] if it["sources"] else "unknown"
        pdf_slug = slugify(first_pdf)
        source_pdfs = "; ".join(f"{s['pdf']} [p.{','.join(str(p) for p in s['pages'])}]" for s in it["sources"])

        if not args.force and vprog.get(vid, {}).get("status") == "ok":
            skipped += 1
            continue

        segs = None
        lang = ""
        err_msgs = []
        try:
            segs, lang = fetch_via_transcript_api(vid)
        except Exception as exc1:
            err_msgs.append(f"transcript_api: {type(exc1).__name__}: {str(exc1)[:140]}")
            try:
                segs, lang = fetch_via_ytdlp(vid)
            except Exception as exc2:
                err_msgs.append(f"ytdlp: {type(exc2).__name__}: {str(exc2)[:140]}")

        if segs:
            txt_p, json_p, words = write_outputs(vid, pdf_slug, url, segs, lang, source_pdfs)
            vprog[vid] = {
                "status": "ok",
                "url": url,
                "source_pdfs": source_pdfs,
                "caption_source": lang,
                "segments": len(segs),
                "words": words,
                "txt_path": str(txt_p.relative_to(ROOT)),
                "json_path": str(json_p.relative_to(ROOT)),
            }
            ok += 1
            print(f"[{i}/{total}] OK   {vid} ({words} words, {lang}) <- {first_pdf}", flush=True)
        else:
            vprog[vid] = {
                "status": "error",
                "url": url,
                "source_pdfs": source_pdfs,
                "error": " | ".join(err_msgs),
            }
            failed += 1
            print(f"[{i}/{total}] FAIL {vid} <- {first_pdf} | {' | '.join(err_msgs)[:160]}", flush=True)

        save_progress(prog)
        if i < total and args.delay > 0:
            time.sleep(args.delay)

    # Write index CSV
    idx_csv = OUT_DIR / "captions_index.csv"
    with idx_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "status", "words", "caption_source", "url", "txt_path", "source_pdfs", "error"])
        for vid, info in sorted(vprog.items()):
            w.writerow([
                vid,
                info.get("status", ""),
                info.get("words", ""),
                info.get("caption_source", ""),
                info.get("url", ""),
                info.get("txt_path", ""),
                info.get("source_pdfs", ""),
                info.get("error", ""),
            ])

    print(f"DONE: ok={ok} skipped={skipped} failed={failed} total={total}", flush=True)
    print(f"Index: {idx_csv}", flush=True)


if __name__ == "__main__":
    main()

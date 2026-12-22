#!/usr/bin/env python3
"""Extract every YouTube URL (clickable annotations + plain text) from ICT_books PDFs."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent
BOOKS_DIR = ROOT / "ICT_books"
OUT_DIR = ROOT / "output" / "ict_books_yt"

YT_URL_RE = re.compile(
    r"(?:https?://)?(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/[^\s<>\"'\)\]\},;]+",
    re.IGNORECASE,
)

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
PLAYLIST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,}$")


def normalize_yt_url(raw: str) -> tuple[str, str, str] | None:
    """Return (kind, canonical_id, canonical_url) or None if not a valid YouTube link."""
    url = raw.strip().rstrip(".,;:)'>\"\\")
    if not url:
        return None
    if not url.lower().startswith(("http://", "https://")):
        url = "https://" + url

    try:
        parsed = urlparse(url)
    except Exception:
        return None

    host = (parsed.netloc or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host.startswith("m."):
        host = host[2:]

    if host not in ("youtube.com", "youtu.be", "youtube-nocookie.com"):
        return None

    path = parsed.path or ""
    qs = parse_qs(parsed.query)

    # youtu.be/<id>
    if host == "youtu.be":
        vid = path.strip("/").split("/")[0]
        if VIDEO_ID_RE.match(vid):
            return ("video", vid, f"https://www.youtube.com/watch?v={vid}")
        return None

    # /watch?v=<id>
    if path.startswith("/watch"):
        v = qs.get("v", [""])[0].strip()
        if VIDEO_ID_RE.match(v):
            return ("video", v, f"https://www.youtube.com/watch?v={v}")
        pl = qs.get("list", [""])[0].strip()
        if PLAYLIST_ID_RE.match(pl):
            return ("playlist", pl, f"https://www.youtube.com/playlist?list={pl}")
        return None

    # /shorts/<id>, /live/<id>, /embed/<id>, /v/<id>
    m = re.match(r"^/(?:shorts|live|embed|v)/([A-Za-z0-9_-]{11})", path)
    if m:
        vid = m.group(1)
        return ("video", vid, f"https://www.youtube.com/watch?v={vid}")

    # /playlist?list=<id>
    if path.startswith("/playlist"):
        pl = qs.get("list", [""])[0].strip()
        if PLAYLIST_ID_RE.match(pl):
            return ("playlist", pl, f"https://www.youtube.com/playlist?list={pl}")
        return None

    # Channel or handle or generic youtube URL
    clean = f"https://www.youtube.com{path}"
    if parsed.query:
        clean += f"?{parsed.query}"
    return ("other", clean, clean)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(BOOKS_DIR.rglob("*.pdf"))
    print(f"Scanning {len(pdfs)} PDFs in {BOOKS_DIR} ...", flush=True)

    found: dict[tuple[str, str], dict[str, Any]] = {}
    pdf_errors: list[dict[str, str]] = []
    raw_hits = 0

    for pdf_path in pdfs:
        rel = str(pdf_path.relative_to(BOOKS_DIR))
        try:
            doc = fitz.open(pdf_path)
        except Exception as exc:
            pdf_errors.append({"pdf": rel, "error": str(exc)})
            continue

        try:
            for pno in range(len(doc)):
                page = doc[pno]
                page_num = pno + 1

                # 1. Clickable links / annotations
                try:
                    for link in page.get_links():
                        uri = link.get("uri")
                        if not uri or ("youtu" not in uri.lower()):
                            continue
                        raw_hits += 1
                        norm = normalize_yt_url(uri)
                        if norm is None:
                            continue
                        key = (norm[0], norm[1])
                        entry = found.setdefault(
                            key,
                            {
                                "kind": norm[0],
                                "id": norm[1],
                                "url": norm[2],
                                "sources": defaultdict(set),
                                "found_in": set(),
                                "raw_samples": set(),
                            },
                        )
                        entry["sources"][rel].add(page_num)
                        entry["found_in"].add("annotation")
                        if len(entry["raw_samples"]) < 3:
                            entry["raw_samples"].add(uri[:160])
                except Exception:
                    pass

                # 2. Plain text URLs
                try:
                    text = page.get_text("text") or ""
                except Exception:
                    text = ""
                for m in YT_URL_RE.finditer(text):
                    raw_url = m.group(0)
                    raw_hits += 1
                    norm = normalize_yt_url(raw_url)
                    if norm is None:
                        continue
                    key = (norm[0], norm[1])
                    entry = found.setdefault(
                        key,
                        {
                            "kind": norm[0],
                            "id": norm[1],
                            "url": norm[2],
                            "sources": defaultdict(set),
                            "found_in": set(),
                            "raw_samples": set(),
                        },
                    )
                    entry["sources"][rel].add(page_num)
                    entry["found_in"].add("text")
                    if len(entry["raw_samples"]) < 3:
                        entry["raw_samples"].add(raw_url[:160])
        finally:
            doc.close()

    items = []
    for (_, _), entry in sorted(found.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        sources_list = [
            {"pdf": pdf, "pages": sorted(pages)}
            for pdf, pages in sorted(entry["sources"].items())
        ]
        items.append(
            {
                "kind": entry["kind"],
                "id": entry["id"],
                "url": entry["url"],
                "pdf_count": len(sources_list),
                "found_in": sorted(entry["found_in"]),
                "raw_samples": sorted(entry["raw_samples"]),
                "sources": sources_list,
            }
        )

    counts = defaultdict(int)
    for it in items:
        counts[it["kind"]] += 1

    summary = {
        "pdfs_scanned": len(pdfs),
        "pdf_errors": pdf_errors,
        "raw_hits": raw_hits,
        "unique_links": len(items),
        "counts_by_kind": dict(counts),
        "items": items,
    }

    json_path = OUT_DIR / "youtube_links.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = OUT_DIR / "youtube_links.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "id", "url", "pdf_count", "found_in", "pdfs_and_pages"])
        for it in items:
            src_str = "; ".join(
                f"{s['pdf']} [p.{','.join(str(p) for p in s['pages'])}]" for s in it["sources"]
            )
            w.writerow([it["kind"], it["id"], it["url"], it["pdf_count"], ",".join(it["found_in"]), src_str])

    print(f"PDFs scanned: {len(pdfs)} | errors: {len(pdf_errors)} | raw hits: {raw_hits}")
    print(f"Unique YouTube links: {len(items)} | by kind: {dict(counts)}")
    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")


if __name__ == "__main__":
    main()

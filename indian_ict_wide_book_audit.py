"""Streamed PyMuPDF content audit of local ICT_books PDFs vs implemented catalog.

Processes ALL pages of ALL local PDFs under --books-dir (including duplicates)
without persisting extracted book text, compares lexical + proximity-sequence
evidence against indian_ict_wide_signals.FAMILIES and
experiments/indian_ict_wide_catalog.csv, and emits UTF-8 reports under --out:
  book_content_audit.md, page_evidence.csv, book_coverage.csv, setup_gaps.csv.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

DEFAULT_BOOKS_DIR = Path("ICT_books")
DEFAULT_CATALOG_CSV = Path("experiments/indian_ict_wide_catalog.csv")
DEFAULT_OUT_DIR = Path("output/indian_ict_overnight/book_audit")
TESTABLE_NOW = "testable_now_1h_2h_1d_1w"
MISSING_INPUT = "missing_external_input"
NON_ICT_CONTROLS = frozenset(("ctrl_range_breakout", "ctrl_range_breakout_pullback"))

# Fixed rule-cue labels (never raw book text) distinguishing mentions vs rules.
RULE_CUES: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("entry_cue", re.compile(r"\b(?:entry|enter|limit order|buy stop|sell stop|market order|execute|trigger|fill(?:ed)?|retest)\b", re.I)),
    ("stop_cue", re.compile(r"\b(?:stop[- ]?loss|invalidation|invalidated|protect(?:ed)?|above the high|below the low|stop above|stop below|risk)\b", re.I)),
    ("target_cue", re.compile(r"\b(?:take[- ]?profit|target(?:ing|s)?|draw on liquidity|partials?|scale out|terminus|exit|low hanging fruit|[1-9]:[1-9]|[1-9]r|risk[- ]?reward)\b", re.I)),
    ("sequence_cue", re.compile(r"\b(?:step\s*[1-5]|then|after|once|wait for|followed by|confirm(?:ed|ation)?|when price|must|only if|checklist|criteria|first|before)\b", re.I)),
    ("time_htf_cue", re.compile(r"\b(?:kill ?zone|est|ny time|new york time|am session|pm session|midnight|htf|ltf|higher time ?frame|lower time ?frame|timeframe|bias)\b", re.I)),
)
_ACR_CS = re.compile(r"^[A-Z0-9:/\- ]+$")
_WS_RE, _WORD_RE, _TOK_RE = re.compile(r"\s+"), re.compile(r"[A-Za-z0-9]+"), re.compile(r"\S+")
PE_FIELDS = [
    "filename", "rel_path", "is_duplicate", "duplicate_of", "page_num", "word_count",
    "char_count", "image_count", "text_class", "needs_image_review", "concept_id",
    "concept_label", "kind", "mapped_families", "match_type", "phrase_hits",
    "acronym_hits", "seq_proximity_hit", "rule_cue_groups", "rule_cue_count",
    "evidence_tier", "header_repeat_flag",
]


@dataclass(frozen=True)
class ConceptSpec:
    concept_id: str
    label: str
    kind: str  # "catalog" | "gap"
    group: str
    mapped_families: Tuple[str, ...]
    data_bucket: str
    specificity: str  # "high" | "medium" | "broad"
    phrases: Tuple[str, ...]
    acronyms: Tuple[str, ...]
    seq_groups: Tuple[Tuple[str, ...], ...]
    prox_window: int
    local_proxy_note: str

    @property
    def search_method(self) -> str:
        parts = ["phrase_ci"] if self.phrases else []
        if self.acronyms:
            parts.append("acronym_cs")
        if self.seq_groups:
            parts.append(f"seq_prox_{len(self.seq_groups)}g_{self.prox_window}w")
        return "+".join(parts)

    @property
    def search_terms(self) -> str:
        toks = list(self.phrases) + [f"CS:{a}" for a in self.acronyms]
        if self.seq_groups:
            toks.append(f"SEQ[{self.prox_window}w]: " + " -> ".join("(" + "|".join(g) + ")" for g in self.seq_groups))
        return "; ".join(toks)


def _c(cid, lbl, grp, fams, spec, ph=(), ac=(), seq=(), pw=50, note=""):
    return ConceptSpec(cid, lbl, "catalog", grp, tuple(fams), TESTABLE_NOW, spec, tuple(ph), tuple(ac), tuple(map(tuple, seq)), pw, note)


def _cb(cid, lbl, grp, fams, spec, ph=(), ac=(), seq=(), pw=50, note=""):
    return ConceptSpec(cid, lbl, "catalog", grp, tuple(fams), MISSING_INPUT, spec, tuple(ph), tuple(ac), tuple(map(tuple, seq)), pw, note)


def _g(cid, lbl, grp, bkt, spec, ph=(), ac=(), seq=(), pw=55, note=""):
    return ConceptSpec(cid, lbl, "gap", grp, (), bkt, spec, tuple(ph), tuple(ac), tuple(map(tuple, seq)), pw, note)


CONCEPT_SPECS: Tuple[ConceptSpec, ...] = (
    # --- Implemented Catalog Families (49 ICT slugs + 2 non-ICT controls = 51) ---
    _c("cat_order_block", "Order Block (Filtered & Raw)", "blocks", ("order_block", "ctrl_raw_ob"), "high",
       (r"order ?blocks?", r"bullish ob", r"bearish ob"), (), ((r"last (?:down|up)[- ]?(?:close )?candle", r"opposite[- ]?color candle"), (r"order ?block", r"displacement"), (r"entry", r"mean threshold", r"open")), 55, "Covered by order_block + ctrl_raw_ob."),
    _c("cat_breaker_block", "Breaker Block", "blocks", ("breaker_block",), "high",
       (r"breaker ?blocks?", r"bullish breaker", r"bearish breaker"), (), ((r"sweep", r"stop run", r"lower low", r"higher high"), (r"breaker", r"failed order ?block"), (r"shift", r"break", r"retest")), 55, "Covered by breaker_block proxy (2L2R origin)."),
    _c("cat_mitigation_block", "Mitigation Block", "blocks", ("mitigation_block",), "high",
       (r"mitigation ?blocks?", r"failed swing"), (), ((r"higher low", r"lower high", r"failure swing"), (r"mitigation", r"no sweep", r"without sweep")), 50, "Covered by mitigation_block proxy."),
    _c("cat_rejection_block", "Rejection Block", "blocks", ("rejection_block",), "high",
       (r"rejection ?blocks?",), (), ((r"wick", r"shadow"), (r"rejection ?block", r"body")), 45, "Covered by rejection_block proxy."),
    _c("cat_propulsion_block", "Propulsion Block", "blocks", ("propulsion_block",), "high",
       (r"propulsion ?blocks?",), (), ((r"order ?block",), (r"propulsion", r"nested"), (r"mean threshold", r"sensitive")), 50, "Covered by propulsion_block proxy."),
    _c("cat_vacuum_block", "Vacuum Block", "blocks", ("vacuum_block",), "high",
       (r"vacuum ?blocks?", r"vacuum gaps?"), (), ((r"volatility", r"event", r"open"), (r"vacuum", r"gap")), 45, "Covered by vacuum_block gap proxy."),
    _c("cat_bpr", "Balanced Price Range (BPR)", "imbalance", ("balanced_price_range",), "high",
       (r"balanced price ranges?",), ("BPR",), ((r"fair value gap", r"fvg"), (r"overlap", r"opposing"), (r"balanced price range", r"bpr")), 50, "Covered by balanced_price_range proxy."),
    _c("cat_fvg", "Fair Value Gap (FVG/BISI/SIBI)", "imbalance", ("fvg_retest",), "high",
       (r"fair value gaps?", r"3[- ]candle gap", r"three[- ]candle gap", r"buyside imbalance", r"sellside imbalance"), ("FVG", "BISI", "SIBI"), ((r"first candle", r"candle 1"), (r"third candle", r"candle 3", r"wick"), (r"gap", r"imbalance", r"consequent encroachment")), 55, "Covered by fvg_retest (within-day intraday)."),
    _c("cat_ifvg", "Inversion Fair Value Gap (IFVG)", "imbalance", ("ifvg",), "high",
       (r"inversion fair value gaps?", r"inversion fvg", r"inverted fvg", r"inversion gap"), ("IFVG",), ((r"fvg", r"fair value gap"), (r"close through", r"violated", r"disrespected", r"inverse")), 50, "Covered by ifvg proxy (latest opposing FVG)."),
    _c("cat_implied_fvg", "Implied Fair Value Gap", "imbalance", ("implied_fvg",), "high",
       (r"implied fair value gaps?", r"implied fvg"), (), ((r"body gap", r"candle bodies"), (r"wicks? overlap", r"overlapping wicks?")), 50, "Covered by implied_fvg body-gap proxy."),
    _c("cat_liquidity_void", "Liquidity Void", "imbalance", ("liquidity_void",), "high",
       (r"liquidity voids?",), (), ((r"one[- ]sided", r"expansion", r"impulse"), (r"void", r"rebalance", r"fill")), 45, "Covered by liquidity_void proxy; full-fill target untested."),
    _c("cat_mss", "Market Structure Shift (MSS)", "structure", ("mss",), "high",
       (r"market structure shifts?", r"break of structure", r"change of character"), ("MSS", "BOS", "CHoCH"), ((r"swing high", r"swing low"), (r"displacement", r"body close"), (r"shift", r"mss", r"break")), 50, "Covered by mss (2L2R swing)."),
    _c("cat_cisd", "Change In State of Delivery (CISD)", "structure", ("cisd",), "high",
       (r"change in state of delivery", r"state of delivery"), ("CISD",), ((r"consecutive", r"series of", r"opposing"), (r"open(?:ing)? price", r"body close"), (r"cisd", r"delivery")), 55, "Covered by cisd single-TF proxy."),
    _c("cat_liq_sweep", "Liquidity Sweep / Stop Raid", "liquidity", ("liquidity_sweep",), "medium",
       (r"liquidity sweeps?", r"liquidity grab", r"liquidity raid", r"stop hunt", r"stop raid", r"sweep of liquidity", r"purge"), (), ((r"sweep", r"raid", r"purge"), (r"buyside", r"sellside", r"equal highs", r"equal lows", r"old high", r"old low")), 45, "Covered by liquidity_sweep (single-bar reclaim)."),
    _c("cat_liq_run", "Liquidity Run / LRLR", "liquidity", ("liquidity_run",), "high",
       (r"liquidity runs?", r"low[- ]resistance liquidity"), ("LRLR",), ((r"low[- ]resistance", r"lrlr"), (r"equal highs", r"equal lows", r"draw", r"run")), 45, "Covered by liquidity_run proxy."),
    _c("cat_turtle_soup", "Turtle Soup", "liquidity", ("turtle_soup",), "high",
       (r"turtle soup",), (), ((r"old high", r"old low", r"20[- ]?bar", r"prior high", r"prior low"), (r"raid", r"sweep", r"false break"), (r"close back", r"reclaim", r"reverse")), 55, "Covered by turtle_soup (N=20/30/12)."),
    _c("cat_ote", "Optimal Trade Entry (OTE)", "retracement", ("ote_retracement",), "high",
       (r"optimal trade entr(?:y|ies)", r"0\.705", r"0\.618", r"0\.786", r"62%.{0,25}79%"), ("OTE",), ((r"fibonacci", r"fib", r"retracement"), (r"0\.62", r"0\.705", r"0\.79", r"62", r"79")), 45, "Covered by ote_retracement; extensions external."),
    _c("cat_amd_po3", "Power of 3 / AMD / OHLC-OLHC", "time_amd", ("amd_session", "amd_swing"), "high",
       (r"power of 3", r"power of three", r"accumulation.{0,25}manipulation.{0,25}distribution"), ("PO3", "AMD", "OHLC", "OLHC"), ((r"accumulation",), (r"manipulation",), (r"distribution",)), 60, "Covered by amd_session (NSE open) & amd_swing."),
    _c("cat_judas", "Judas Swing", "time_amd", ("judas_swing_nse",), "high",
       (r"judas swing", r"judas move", r"false open"), (), ((r"midnight", r"open", r"london", r"9:30"), (r"judas", r"fake", r"false move"), (r"reverse", r"sweep")), 55, "NSE 09:15 IST proxy only; London/NY blocked."),
    _c("cat_silver_bullet", "Silver Bullet (NSE & Canonical)", "time_amd", ("silver_bullet_nse", "silver_bullet_canonical"), "high",
       (r"silver bullet", r"sb model"), (), ((r"silver bullet",), (r"10:00", r"10[- ]?11", r"3[- ]?4", r"2[- ]?3", r"14:00", r"15:00", r"fvg")), 55, "NSE hour proxy; canonical US EST 1m blocked."),
    _c("cat_london_rev", "London Reversal / Session", "time_amd", ("nse_early_reversal", "london_ny_reversal_canonical"), "high",
       (r"london reversal", r"london kill ?zone", r"london open", r"london manipulation"), (), ((r"asian range", r"asian high", r"asian low"), (r"london",), (r"sweep", r"reversal", r"expansion")), 55, "nse_early_reversal substitute; FX London blocked."),
    _c("cat_ny_rev", "NY Reversal / Manipulation", "time_amd", ("nse_late_reversal", "london_ny_reversal_canonical"), "high",
       (r"ny reversal", r"new york reversal", r"ny manipulation", r"new york manipulation", r"ny kill ?zone", r"new york kill ?zone"), (), ((r"london high", r"london low", r"ny open", r"new york"), (r"manipulation", r"reversal", r"sweep")), 55, "nse_late_reversal substitute; US NY/COMEX blocked."),
    _c("cat_weekly_profile", "Weekly Range Profiles", "time_amd", ("weekly_range_profile",), "high",
       (r"weekly range profile", r"weekly profile", r"classic buy week", r"classic sell week", r"midweek reversal", r"tuesday low of the week", r"tuesday high of the week"), (), ((r"monday", r"tuesday", r"wednesday"), (r"week(?:ly)? (?:open|low|high|profile)", r"midweek")), 55, "Prior-week sweep proxy; event templates need calendar."),
    _c("cat_unicorn", "Unicorn Model", "confluence", ("unicorn",), "high",
       (r"unicorn model", r"ict unicorn"), (), ((r"breaker",), (r"fvg", r"fair value gap"), (r"overlap", r"inside", r"confluen")), 45, "Covered by unicorn proxy."),
    _c("cat_mmxm", "MMXM / Market Maker Buy-Sell", "sequence", ("mmxm",), "high",
       (r"market maker buy model", r"market maker sell model", r"original consolidation", r"smart money reversal", r"low[- ]risk buy", r"low[- ]risk sell"), ("MMXM", "MMBM", "MMSM", "SMR"), ((r"consolidation",), (r"reversal", r"smr"), (r"accumulation", r"distribution", r"re[- ]?accumulation", r"re[- ]?distribution")), 70, "Compressed 4-stage mmxm proxy."),
    _c("cat_irl_erl", "IRL / ERL Range Transitions", "sequence", ("irl_to_erl", "erl_to_irl"), "high",
       (r"internal range liquidity", r"external range liquidity", r"irl to erl", r"erl to irl"), ("IRL", "ERL"), ((r"internal", r"irl"), (r"external", r"erl"), (r"draw", r"range", r"target")), 50, "Covered by irl_to_erl & erl_to_irl proxies."),
    _c("cat_sons", "SONS Model (Stop Cluster)", "liquidity", ("sons", "htf_sons"), "high",
       (r"sons model", r"htf sons", r"sweep of nearby stops"), ("SONS",), ((r"sweep", r"stop"), (r"htf", r"higher time ?frame", r"cisd", r"mss")), 45, "Covered by sons & htf_sons proxies."),
    _c("cat_broadening", "Broadening Formation (Megaphone)", "geometry", ("broadening_reversal",), "high",
       (r"broadening formation", r"megaphone"), (), ((r"higher highs?",), (r"lower lows?",), (r"broaden", r"expand")), 45, "Covered by broadening_reversal proxy."),
    _c("cat_smt_rs", "SMT Divergence & ES/NQ RS", "cross_market", ("smt_niftybees", "rs_nifty_proxy", "es_nq_smt_canonical"), "high",
       (r"smt divergence", r"smart money technique", r"crack in correlation", r"relative strength.{0,20}(?:es|nq|index)"), ("SMT",), ((r"higher high", r"lower low"), (r"correlated", r"es", r"nq", r"ym", r"diverg")), 55, "NIFTYBEES proxy only; ES/NQ/YM/FX blocked."),
    _c("cat_daily_bias", "Daily / Intraday Bias", "bias", ("daily_bias_two_session", "daily_bias_pullback"), "medium",
       (r"daily bias", r"intraday bias", r"next day bias", r"next[- ]day model", r"previous day(?:s|'s)? (?:high|low)"), ("PDH", "PDL"), ((r"prior day", r"previous day", r"yesterday"), (r"bias", r"draw on liquidity", r"sweep")), 50, "Two-session overlay+pullback; weekly/monthly bias not."),
    _c("cat_sd_proj", "Standard Deviation Projections", "overlay", ("sd_projection",), "high",
       (r"standard deviation projection", r"std dev projection", r"sd projection", r"-2\.0\b", r"-2\.5\b", r"-4\.0\b", r"-4\s*sd"), (), ((r"manipulation leg", r"dealing leg", r"fibonacci", r"fib"), (r"standard deviation", r"projection", r"target")), 50, "Overlay only; not tested as standalone exit rule."),
    _c("cat_ms_comp", "Market Structure STH/ITH/LTH", "overlay", ("market_structure_component",), "high",
       (r"short[- ]term high", r"intermediate[- ]term high", r"long[- ]term high", r"short[- ]term low", r"intermediate[- ]term low", r"long[- ]term low", r"advanced market structure", r"basic market structure"), ("STH", "ITH", "LTH", "STL", "ITL", "LTL"), (), 45, "Component/overlay only (2L2R pivots)."),
    _c("cat_hrlr", "High-/Low-Resistance Liquidity", "overlay", ("hl_resistance_liquidity",), "high",
       (r"high[- ]resistance liquidity", r"low[- ]resistance liquidity"), ("HRLR", "LRLR"), (), 45, "Component/overlay only; EQH/EQL proxy."),
    _c("cat_pd_arrays", "Premium / Discount / PD Arrays", "overlay", ("pd_arrays",), "high",
       (r"pd arrays?", r"premium and discount", r"discount and premium", r"dealing range"), ("PDA",), ((r"premium",), (r"discount",), (r"equilibrium", r"50%", r"dealing range")), 50, "Component/overlay only; single-TF range."),
    _cb("cat_killzones_time", "Killzones & Time Levels", "overlay", ("killzone_time_overlay", "london_ny_reversal_canonical"), "high",
        (r"kill ?zones?", r"time levels?", r"asian kill ?zone", r"london close kill ?zone"), (), ((r"time", r"est", r"utc", r"gmt"), (r"kill ?zone", r"session")), 45, "NSE IST buckets documented; FX killzones blocked."),
    _cb("cat_news_macro", "Economic News / High-Impact Events", "blocked", ("news_macro_events_canonical",), "high",
        (r"economic calendar", r"non[- ]?farm", r"red folder", r"high[- ]impact news", r"news driver", r"interest rate decision", r"forexfactory"), ("NFP", "CPI", "FOMC", "PPI"), ((r"news", r"event", r"release"), (r"avoid", r"wait", r"post[- ]news", r"8:30", r"volatility")), 50, "BLOCKED: NFP/CPI/FOMC/RBI/earnings timestamps missing."),
    _cb("cat_ipda_tick", "IPDA Tick / Orderflow / DOM", "blocked", ("ipda_tick_delivery_canonical",), "medium",
        (r"interbank price delivery", r"order ?flow", r"depth of market", r"level 2", r"tape reading", r"footprint"), ("IPDA", "DOM"), (), 45, "BLOCKED: no tick, L2/DOM, or queue data."),
    _cb("cat_subminute", "Sub-Minute / 1m Execution", "blocked", ("subminute_execution_canonical",), "high",
        (r"15[- ]?second", r"30[- ]?second", r"1[- ]?minute", r"one[- ]?minute", r"sub[- ]?minute"), ("15s", "30s"), ((r"ltf", r"lower time ?frame", r"entry"), (r"1[- ]?min", r"15[- ]?sec", r"30[- ]?sec", r"1m")), 45, "BLOCKED: sub-minute bars unavailable."),
    _cb("cat_intermarket", "Intermarket DXY / Yields / FX", "blocked", ("intermarket_dxy_yields_canonical",), "high",
        (r"dollar index", r"treasury yield", r"10[- ]?year yield", r"us10y", r"us30y", r"bond market", r"intermarket"), ("DXY", "ZN", "ZB"), (), 45, "BLOCKED: no DXY, yields, or FX cross series."),
    _cb("cat_cot", "COT / Institutional Positioning", "blocked", ("cot_fii_dii_canonical",), "high",
        (r"commitments? of traders", r"commercial hedgers?", r"large speculators?", r"open interest"), ("COT",), ((r"commercial", r"hedger"), (r"positioning", r"long", r"short", r"net")), 50, "BLOCKED: no COT or FII/DII positioning data."),
    # --- Setup Gaps / Variants NOT in Implemented Catalog ---
    _g("gap_ict_macro_windows", "ICT Algorithmic Macro Windows (:50-:10)", "time_price", MISSING_INPUT, "high",
       (r"ict macro", r"macro windows?", r"macro times?", r"am macro", r"pm macro", r"lunch macro", r"london macro", r"ny macro", r"final hour macro", r"20[- ]?minute macro", r"algorithmic macro", r"xx:50", r"xx:10"), (), ((r"macro",), (r"0?9:50|10:10|10:50|11:10|13:50|14:10|14:50|15:10|0?1:50|0?2:10|0?2:50|0?3:10|0?2:33|15:15|15:45",)), 45, "Needs 1m/5m bars + US EST/CME clocks; not testable on 1h/2h/1d/1w."),
    _g("gap_2022_mentorship_model", "2022 Mentorship Model (Sweep->MSS->FVG)", "setup_sequence", TESTABLE_NOW, "high",
       (r"2022 mentorship", r"2022 model", r"2022 youtube", r"ict 2022", r"youtube mentorship"), (), ((r"sweep", r"raid", r"purge", r"stop hunt", r"old high", r"old low"), (r"mss", r"market structure shift", r"displacement"), (r"fvg", r"fair value gap"), (r"entry", r"limit", r"target", r"draw")), 65, "Testable now as composed sweep->MSS->FVG sequence on 1h/2h/1d/1w."),
    _g("gap_nwog_ndog_opening_gaps", "Opening Gaps: NWOG / NDOG / ORG / RTH Gap", "opening_gaps", TESTABLE_NOW, "high",
       (r"new week opening gap", r"new day opening gap", r"opening range gap", r"weekend gap", r"rth gap", r"session open gap", r"gap fill"), ("NWOG", "NDOG", "ORG"), ((r"opening gap", r"nwog", r"ndog", r"friday close", r"prior close"), (r"consequent encroachment", r"midpoint", r"50%", r"fill", r"draw")), 55, "Testable now on NSE 1h/2h/1d/1w via prior-close to open gaps."),
    _g("gap_true_open_venue_clock", "True Open & Venue Timing (00:00/08:30/CBDR/Asian)", "venue_timing", MISSING_INPUT, "high",
       (r"true day open", r"true week open", r"true month open", r"midnight open", r"00:00", r"8:30 open", r"9:30 open", r"central bank dealers? range", r"asian range", r"flout", r"ny lunch", r"dead ?zone"), ("CBDR",), ((r"asian", r"cbdr", r"midnight", r"8:30"), (r"open", r"range", r"std", r"projection", r"sweep")), 55, "Needs 24h FX/CME venue clock; NSE has 09:15-15:30 IST cash only."),
    _g("gap_local_nse_session_timing", "Local Session Timing (AM/PM/Open/Close Drive)", "venue_timing", TESTABLE_NOW, "medium",
       (r"am session", r"pm session", r"last hour", r"power hour", r"first hour", r"opening drive", r"opening range", r"afternoon session", r"morning range", r"lunch hour"), ("ORB", "TGIF"), ((r"opening range", r"morning", r"afternoon", r"first hour", r"last hour"), (r"breakout", r"sweep", r"reversal", r"expansion")), 50, "Testable now as NSE IST buckets on 1h/2h (distinct from NY/London)."),
    _g("gap_mtf_bias_alignment", "Multi-Timeframe (MTF) Bias & Top-Down Alignment", "mtf_bias", TESTABLE_NOW, "high",
       (r"top[- ]?down", r"multi[- ]?time ?frame", r"htf bias", r"htf pd array", r"htf liquidity", r"monthly bias", r"weekly bias", r"4h bias", r"1h bias", r"htf alignment", r"daily to 1h", r"weekly to daily"), ("MTF", "HTF", "LTF"), ((r"higher time ?frame", r"htf", r"weekly", r"daily", r"monthly"), (r"bias", r"pd array", r"narrative", r"draw"), (r"lower time ?frame", r"ltf", r"entry", r"confirm")), 60, "Testable now via causal completed 1w->1d->2h/1h HTF gating."),
    _g("gap_dual_liquidity_behavior", "Dual Liquidity / Seek & Destroy / Inducement", "liquidity_variants", TESTABLE_NOW, "high",
       (r"dual liquidity", r"both sides", r"double purge", r"double sweep", r"seek and destroy", r"buyside and sellside", r"two[- ]sided", r"inducement", r"engineered liquidity", r"trendline liquidity", r"liquidity engineering", r"irl to erl to irl"), ("IDM", "BSL", "SSL"), ((r"inducement", r"bsl", r"buy ?side", r"both sides", r"double"), (r"ssl", r"sell ?side", r"sweep", r"purge", r"trap")), 55, "Testable now on 1h/2h/1d/1w (SND filter, inducement, two-sided sweep)."),
    _g("gap_ipda_lookback_ranges", "Time-Price IPDA Lookback (20/40/60d) & Cycles", "time_price", TESTABLE_NOW, "high",
       (r"time and price", r"time & price", r"time before price", r"ipda data range", r"20[- ]?day lookback", r"40[- ]?day lookback", r"60[- ]?day lookback", r"20/40/60", r"20, 40,? (?:and )?60", r"monthly range", r"quarterly shift"), (), ((r"20", r"40", r"60"), (r"lookback", r"range", r"ipda", r"days?")), 45, "Testable now on 1d/1w/1h/2h via causal 20/40/60-bar day ranges."),
    _g("gap_quarterly_90m_cycles", "Quarterly Theory 90m / AMDX / XAMD Cycles", "time_price", MISSING_INPUT, "high",
       (r"quarterly theory", r"90[- ]?minute cycle", r"90[- ]?min cycle", r"micro cycle", r"amdx", r"xamd", r"true open"), ("AMDX", "XAMD"), ((r"quarterly", r"90[- ]?min"), (r"q1", r"q2", r"q3", r"q4", r"accumulation", r"manipulation")), 55, "Canonical 90m/micro quarters need sub-1h bars + 24h futures clock."),
    _g("gap_gap_variants", "Gap Variants: Breakaway/Measuring/VI/RDRB", "technique_variants", TESTABLE_NOW, "high",
       (r"breakaway gap", r"measuring gap", r"runaway gap", r"exhaustion gap", r"volume imbalance", r"immediate rebalance", r"redelivered rebalanced", r"suspension block"), ("RDRB",), ((r"breakaway", r"measuring", r"volume imbalance", r"gap"), (r"fill", r"leave open", r"rebalance", r"midpoint", r"stay open")), 50, "Testable now on 1h/2h/1d/1w (body VI, breakaway vs measuring gap)."),
    _g("gap_block_ce_variants", "Block/FVG Variants: MT, CE, Reclaimed/Nested OB", "technique_variants", TESTABLE_NOW, "high",
       (r"mean threshold", r"consequent encroachment", r"reclaimed order ?block", r"nested order ?block", r"sensitive.{0,15}threshold", r"first presented fvg", r"high[- ]probability fvg"), ("FPFVG",), ((r"mean threshold", r"consequent encroachment", r"50%"), (r"order ?block", r"fvg", r"wick", r"gap", r"body close")), 45, "Testable now as controlled ablations (50% CE/MT vs open vs edge)."),
    _g("gap_candle_range_theory", "Candle Range Theory (CRT) / C2-C3-C4", "technique_variants", TESTABLE_NOW, "high",
       (r"candle range theory", r"c2 closure", r"c3 expansion", r"c4 continuation", r"sweep and close inside", r"inside bar.{0,15}sweep"), ("CRT",), ((r"candle 1", r"c1", r"range high", r"range low"), (r"candle 2", r"c2", r"sweep", r"raid"), (r"candle 3", r"c3", r"expansion", r"close inside")), 55, "Testable now directly on 1d/1w/2h/1h OHLC bars."),
    _g("gap_named_models_variants", "Named Models (OSOK/TGIF/Venom/2023/2024)", "technique_variants", TESTABLE_NOW, "high",
       (r"one shot one kill", r"thank god it'?s friday", r"venom model", r"2023 model", r"2024 model", r"bread and butter", r"atm method", r"scout sniper", r"fractal model", r"swing projection"), ("OSOK", "TGIF"), ((r"one shot", r"tgif", r"venom", r"2024", r"fractal"), (r"model", r"setup", r"entry", r"friday", r"weekly")), 50, "Price variants testable on 1d/1w/2h/1h; sub-5m/EST versions blocked."),
    _g("gap_entry_techniques", "Entry Techniques (Limit/CE/Stop/Market/Scaled)", "entry_exit", TESTABLE_NOW, "medium",
       (r"limit entry", r"market execution", r"stop entry", r"ce entry", r"consequent encroachment entry", r"inversion entry", r"cisd entry", r"scaled entry", r"second entry", r"confirmation entry", r"continuation entry", r"midpoint entry"), (), ((r"entry", r"enter"), (r"limit", r"market", r"stop order", r"open", r"50%", r"mean threshold", r"consequent encroachment", r"retest")), 40, "Testable now in backtest engine (no intrabar tick queue)."),
    _g("gap_exit_target_management", "Exit/Targets (DOL/Partials/BE/SD/Fib/FTA/Time)", "entry_exit", TESTABLE_NOW, "medium",
       (r"take partials?", r"scale out", r"break[- ]?even", r"trail(?:ing)? stop", r"first trouble area", r"low hanging fruit", r"fib(?:onacci)? extension", r"1\.27\b", r"-0\.27\b", r"-0\.62\b", r"time stop", r"end of day exit", r"opposing liquidity"), ("DOL", "FTA"), ((r"target", r"exit", r"partial", r"take profit"), (r"opposing", r"equal highs", r"equal lows", r"old high", r"old low", r"equilibrium", r"std", r"standard deviation", r"projection")), 45, "Testable now in engine (currently fixed R; DOL/SD/BE/partials untested)."),
    _g("gap_risk_sizing_rules", "Risk, Position Sizing & Drawdown Throttles", "entry_exit", TESTABLE_NOW, "medium",
       (r"position sizing", r"risk per trade", r"half risk", r"cut risk", r"max(?:imum)? drawdown", r"daily loss limit", r"weekly loss limit", r"compounding", r"expectancy", r"pyramiding", r"win rate"), (), ((r"risk", r"position size", r"drawdown"), (r"0\.5%", r"1%", r"2%", r"percent", r"half", r"reduce")), 45, "Quantitative sizing/throttle rules testable now; psychology non-systematic."),
    _g("gap_seasonality_local", "Seasonal Tendencies & Calendar Effects", "intermarket", TESTABLE_NOW, "high",
       (r"seasonal tendenc(?:y|ies)", r"seasonality", r"turn of the month", r"month[- ]?end", r"quarter[- ]?end", r"january effect", r"sell in may"), (), ((r"seasonal", r"month", r"quarter"), (r"bullish", r"bearish", r"tendency", r"rally", r"weakness")), 45, "Local equity calendar effects testable on 1d/1w; COT tables missing."),
)


def _norm_key(s: str) -> str:
    return unicodedata.normalize("NFC", s.strip().replace("\\", "/")).lower()


def _md_esc(val: object) -> str:
    return str(val).replace("|", "\\|").replace("\n", " ")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_catalog(path: Path) -> Tuple[Dict[str, dict], Dict[str, dict]]:
    by_rel, by_name = {}, {}
    if path.exists():
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                rel, fn = _norm_key(row.get("rel_path", "")), _norm_key(row.get("filename", ""))
                if rel:
                    by_rel[rel] = row
                if fn and fn not in by_name:
                    by_name[fn] = row
    return by_rel, by_name


def _compile_specs(specs: Sequence[ConceptSpec]) -> List[dict]:
    out = []
    for sp in specs:
        p_res = [re.compile(rf"(?<!\w)(?:{p})(?!\w)", re.I) for p in sp.phrases]
        a_res = [re.compile(rf"\b(?:{a})\b") for a in sp.acronyms]
        s_res = [
            re.compile(r"(?<!\w)(?:" + "|".join(g) + r")(?!\w)", 0 if all(_ACR_CS.match(t) and any(c.isupper() for c in t) for t in g) else re.I)
            for g in sp.seq_groups
        ]
        out.append({"spec": sp, "phrases": p_res, "acronyms": a_res, "seq": s_res})
    return out


def _has_prox_seq(seq_res: Sequence[re.Pattern[str]], text: str, starts: List[int], max_w: int) -> bool:
    if not seq_res or not starts:
        return False
    tagged: List[Tuple[int, int]] = []
    for gi, pat in enumerate(seq_res):
        pos: Set[int] = {max(0, bisect.bisect_right(starts, m.start()) - 1) for m in pat.finditer(text)}
        if not pos:
            return False
        tagged.extend((wi, gi) for wi in sorted(pos))
    tagged.sort()
    need, counts, left = len(seq_res), {}, 0
    for w_r, g_r in tagged:
        counts[g_r] = counts.get(g_r, 0) + 1
        while len(counts) == need:
            w_l, g_l = tagged[left]
            if w_r - w_l <= max_w:
                return True
            counts[g_l] -= 1
            if counts[g_l] == 0:
                del counts[g_l]
            left += 1
    return False


def _classify_page(wc: int, ic: int) -> Tuple[str, bool]:
    if wc < 8:
        return "empty_or_image_only", True
    if wc < 45:
        return "short_text_chart_likely", True
    if wc < 140:
        return "medium_text", ic > 0 and wc < 120
    return "dense_text", False


def _tier(p_h: int, a_h: int, seq_h: bool, cue_n: int, wc: int) -> str:
    if wc >= 35 and cue_n >= 2 and (seq_h or (p_h + a_h) >= 2):
        return "possible_setup_rule"
    return "contextual_rule_hint" if (seq_h or cue_n >= 1) else "broad_mention"


def _status_row(fn, rel, is_dup, dup_of, pnum, wc, cc, ic, tcls, cid, lbl, mtype, cues, cue_n) -> dict:
    return {
        "filename": fn, "rel_path": rel, "is_duplicate": is_dup, "duplicate_of": dup_of,
        "page_num": pnum, "word_count": wc, "char_count": cc, "image_count": ic,
        "text_class": tcls, "needs_image_review": True, "concept_id": cid, "concept_label": lbl,
        "kind": "status", "mapped_families": "", "match_type": mtype, "phrase_hits": 0,
        "acronym_hits": 0, "seq_proximity_hit": False, "rule_cue_groups": cues,
        "rule_cue_count": cue_n, "evidence_tier": "needs_image_review", "header_repeat_flag": False,
    }


def _book_cat(pc: int, img_p: int, poss: int, ctx: int, broad: int) -> str:
    if pc == 0:
        return "empty_or_unreadable"
    if poss > 0:
        return "possible_rule_evidence"
    if ctx > 0:
        return "contextual_mention_only"
    if broad > 0:
        return "broad_mention_only"
    return "no_text_needs_image_review" if (img_p / float(pc)) >= 0.40 else "absent_in_extracted_text"


def _concept_cat(sp: ConceptSpec, total: int, poss: int, ctx: int, seq: int, linked: int, hit: int, rich_ok: bool) -> str:
    if sp.mapped_families and all(f in NON_ICT_CONTROLS for f in sp.mapped_families):
        return "non_ict_benchmark_control"
    if poss >= 2 or (poss >= 1 and seq >= 1):
        return "possible_rule_evidence"
    if poss == 1 or ctx >= 2 or seq >= 1:
        return "contextual_rule_hint_only"
    if total > 0:
        return "broad_mention_only"
    if linked > 0 and hit == 0:
        return "cataloged_unverified_in_text"
    return "absent_in_extracted_text" if rich_ok else "no_text_hit_image_review_needed"


def _write_md(
    out: Path, books_dir: Path, cat_path: Path, fitz_ver: str, book_rows: List[dict],
    gap_rows: List[dict], families: Dict[str, dict], u_pages: int, a_pages: int,
) -> None:
    nb = len(book_rows)
    nd = sum(1 for r in book_rows if r["is_duplicate"])
    pct = lambda a, b: f"{(100.0 * a / b):.1f}%" if b else "0.0%"
    s = lambda k: sum(r[k] for r in book_rows)
    errs = sum(1 for r in book_rows if r["extract_status"] != "ok")
    cat_g = [r for r in gap_rows if r["kind"] == "catalog"]
    new_g = [r for r in gap_rows if r["kind"] == "gap"]
    rk = lambda r: (r["unique_pages_possible_rule"], r["unique_pages_seq_proximity"], r["unique_books_hit"])
    testable = sorted([r for r in new_g if r["data_bucket"] == TESTABLE_NOW], key=rk, reverse=True)
    blocked = sorted([r for r in new_g if r["data_bucket"] == MISSING_INPUT], key=rk, reverse=True)
    cov = {f for r in cat_g if (r["unique_pages_possible_rule"] or r["unique_pages_seq_proximity"]) for f in r["mapped_families"].split(";") if f}
    unver = [f for f in sorted(families) if f not in NON_ICT_CONTROLS and f not in cov]
    cat_miss_books = sum(1 for r in book_rows if r["catalog_families_missing_in_text"])

    lines = [
        "# ICT_books Substantive Content Audit", "",
        f"- **Generated (UTC)**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
        f"- **Books dir**: `{books_dir.as_posix()}` | **Catalog**: `{cat_path.as_posix()}` | **PyMuPDF**: `{fitz_ver}`",
        f"- **PDFs**: {nb} total ({nb - nd} unique, {nd} duplicates) | **Pages**: {a_pages} total ({u_pages} unique non-duplicate)",
        "- **No raw excerpts**: Only filenames/paths, page numbers, fixed concept/cue labels, counts, and conservative inferred categories.",
        "- **Guardrail**: Lexical/proximity hits never prove full semantic coverage; zero hits on image-heavy PDFs never prove absence.", "",
        "## 1. Text Extraction & Image-Review Summary", "",
        "| Metric | Count | Share |", "|---|---:|---:|",
        f"| Empty / image-only (<8 words) | {s('empty_or_image_pages')} | {pct(s('empty_or_image_pages'), a_pages)} |",
        f"| Short-text / chart-likely (8-44 words) | {s('short_text_pages')} | {pct(s('short_text_pages'), a_pages)} |",
        f"| Medium-text (45-139 words) | {s('medium_text_pages')} | {pct(s('medium_text_pages'), a_pages)} |",
        f"| Dense-text (>=140 words) | {s('dense_text_pages')} | {pct(s('dense_text_pages'), a_pages)} |",
        f"| **Flagged `needs_image_review`** | **{s('image_review_pages')}** | **{pct(s('image_review_pages'), a_pages)}** |",
        f"| PDFs with extraction errors | {errs} | {pct(errs, nb)} of PDFs |", "",
        "## 2. Implemented `FAMILIES` Content Coverage", "",
        "| Concept | Mapped Families | Status | Uniq Books | Uniq Pages (All/Poss/Seq) | Cat Linked (Hit/No) | Evidence Category |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in cat_g:
        lines.append(f"| {_md_esc(r['label'])} | `{r['mapped_families']}` | {r['catalog_status']} | {r['unique_books_hit']} | {r['unique_pages_hit']}/{r['unique_pages_possible_rule']}/{r['unique_pages_seq_proximity']} | {r['catalog_linked_books']} ({r['catalog_linked_with_hit']}/{r['catalog_linked_no_hit']}) | `{r['evidence_category']}` |")
    lines += [
        "", f"- **Non-ICT controls excluded from gap alarm**: `{', '.join(sorted(NON_ICT_CONTROLS))}`.",
        f"- **`FAMILIES` lacking `possible_setup_rule`/`seq_proximity` text evidence** ({len(unver)}): " + (f"`{', '.join(unver)}`" if unver else "None"),
        f"- **Catalog-linked PDFs with >=1 assigned family missing in extracted text**: {cat_miss_books} (see `book_coverage.csv`).", "",
        "## 3. Unimplemented Gaps — Testable Now (`1h/2h/1d/1w`)", "",
        "| Gap Concept | Spec | Uniq Books | Total/Uniq Pages | PossRule | SeqProx | Evidence Category | Note |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in testable:
        lines.append(f"| {_md_esc(r['label'])} | {r['specificity']} | {r['unique_books_hit']} | {r['total_pages_hit']}/{r['unique_pages_hit']} | {r['unique_pages_possible_rule']} | {r['unique_pages_seq_proximity']} | `{r['evidence_category']}` | {_md_esc(r['local_proxy_note'])} |")
    lines += ["", "## 4. Unimplemented Gaps — Missing External Inputs", "",
              "| Gap Concept | Spec | Uniq Books | Total/Uniq Pages | PossRule | SeqProx | Evidence Category | Missing Input Note |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for r in blocked:
        lines.append(f"| {_md_esc(r['label'])} | {r['specificity']} | {r['unique_books_hit']} | {r['total_pages_hit']}/{r['unique_pages_hit']} | {r['unique_pages_possible_rule']} | {r['unique_pages_seq_proximity']} | `{r['evidence_category']}` | {_md_esc(r['local_proxy_note'])} |")
    lines += [
        "", "## 5. Rubric & Search Method", "",
        "- **`possible_setup_rule`**: >=35 words, >=2 rule-cue groups, and proximity sequence hit or >=2 lexical hits (candidate rule, not verified completeness).",
        "- **`contextual_rule_hint`**: proximity sequence hit or >=1 rule-cue group. **`broad_mention`**: lexical hit only (`header_repeat_flag` marks broad hits on >=80% of a >=5-page PDF with 0 `possible_setup_rule` pages).",
        "- **`needs_image_review`**: <45 words or (<120 words with embedded images); never assumed absent.",
        "- **Methods**: `phrase_ci` (case-insensitive word-bounded phrases), `acronym_cs` (case-sensitive uppercase acronyms), `seq_prox_Kg_Ww` (K groups within W words). Totals include duplicates; `unique_*` exclude duplicates.", "",
        "## 6. Recommended Follow-Up Experiment Queue", "",
    ]
    top_next = [r for r in testable if r["unique_pages_hit"] > 0][:8]
    lines += [f"{i}. **{r['label']}** (`{r['concept_id']}`): {r['unique_books_hit']} uniq books, {r['unique_pages_possible_rule']} poss-rule pages — {r['local_proxy_note']}" for i, r in enumerate(top_next, 1)] or ["- Prioritize image review of chart-only PDFs."]
    lines += ["", "## 7. Per-Book Overview (All PDFs Including Duplicates)", "",
              "| rel_path | Dup? | Pages | ImgRev% | AnyHit | PossRule | Evidence Category | Catalog Missing |",
              "|---|---|---:|---:|---:|---:|---|---|"]
    for r in book_rows:
        dup_s = f"dup:{r['duplicate_of']}" if r["is_duplicate"] else "no"
        lines.append(f"| `{_md_esc(r['rel_path'])}` | {_md_esc(dup_s)} | {r['page_count']} | {r['image_review_pct']:.1f}% | {r['pages_with_any_hit']} | {r['pages_with_possible_rule']} | `{r['book_evidence_category']}` | `{_md_esc(r['catalog_families_missing_in_text'])}` |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_audit(books_dir: Path, catalog_path: Path, out_dir: Path) -> int:
    try:
        import fitz  # type: ignore
    except ImportError:
        print("ERROR: PyMuPDF (fitz) is required.", file=sys.stderr)
        return 2
    try:
        fitz.TOOLS.mupdf_display_errors(False)
    except Exception:
        pass
    fitz_ver = str(getattr(fitz, "VersionBind", getattr(fitz, "__version__", "unknown")))
    repo = str(Path(__file__).resolve().parent)
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from indian_ict_wide_signals import FAMILIES  # type: ignore

    cat_by_rel, cat_by_name = _load_catalog(catalog_path)
    compiled = _compile_specs(CONCEPT_SPECS)
    fam_to_cids: Dict[str, List[str]] = defaultdict(list)
    for sp in CONCEPT_SPECS:
        for slug in sp.mapped_families:
            if slug not in FAMILIES:
                raise ValueError(f"Concept {sp.concept_id!r} references unknown FAMILY {slug!r}")
            fam_to_cids[slug].append(sp.concept_id)

    pdfs = sorted(
        (p for p in books_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: (p.relative_to(books_dir).as_posix().lower(), len(p.stem)),
    ) if books_dir.exists() else []
    if not pdfs:
        print(f"ERROR: No PDFs found under {books_dir}", file=sys.stderr)
        return 1

    size_groups: Dict[int, List[Path]] = defaultdict(list)
    sizes = {}
    for p in pdfs:
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 0
        sizes[p] = sz
        if sz > 0:
            size_groups[sz].append(p)
    exact_dup_of, sha_prefix = {}, {}
    for grp in size_groups.values():
        if len(grp) < 2:
            continue
        seen: Dict[str, str] = {}
        for p in sorted(grp, key=lambda x: (len(x.stem), x.name.lower())):
            try:
                dig = _sha256_file(p)
            except OSError:
                continue
            sha_prefix[p] = dig[:12]
            if dig in seen:
                exact_dup_of[p] = seen[dig]
            else:
                seen[dig] = p.name

    out_dir.mkdir(parents=True, exist_ok=True)
    c_stats = {
        sp.concept_id: {"tb": set(), "ub": set(), "tp": 0, "up": 0, "b": 0, "c": 0, "p": 0, "s": 0, "uposs": 0, "useq": 0, "hb": 0, "cl": 0, "ch": 0, "cn": 0, "bh": Counter()}
        for sp in CONCEPT_SPECS
    }
    book_rows, a_pages, u_pages = [], 0, 0

    with (out_dir / "page_evidence.csv").open("w", encoding="utf-8", newline="") as pe_fh:
        pe_w = csv.DictWriter(pe_fh, fieldnames=PE_FIELDS)
        pe_w.writeheader()
        for p in pdfs:
            rel = p.relative_to(books_dir).as_posix()
            crow = cat_by_rel.get(_norm_key(rel)) or cat_by_name.get(_norm_key(p.name)) or {}
            dup_of = exact_dup_of.get(p) or (crow.get("duplicate_of") or "").strip()
            is_dup = bool(dup_of)
            cat_fams = [x.strip() for x in (crow.get("families") or "").split(";") if x.strip()]
            pc, estatus, t_words, img_p, p_any, p_poss, p_seq = 0, "ok", 0, 0, 0, 0, 0
            cls_c, bc_t, bc_b, bc_c, bc_p, bc_s = Counter(), Counter(), Counter(), Counter(), Counter(), Counter()
            buf: List[dict] = []

            try:
                with fitz.open(str(p)) as doc:
                    pc = int(doc.page_count)
                    for idx in range(pc):
                        pnum = idx + 1
                        try:
                            page = doc.load_page(idx)
                            raw = page.get_text("text") or ""
                            try:
                                ic = len(page.get_images(full=False))
                            except Exception:
                                ic = 0
                        except Exception:
                            estatus = "partial_page_error"
                            cls_c["extract_error"] += 1
                            img_p += 1
                            pe_w.writerow(_status_row(p.name, rel, is_dup, dup_of, pnum, 0, 0, 0, "extract_error", "_extract_error", "Page extraction error", "error", "", 0))
                            continue
                        rnorm = _WS_RE.sub(" ", raw).strip()
                        lnorm = rnorm.lower()
                        wc, cc = len(_WORD_RE.findall(lnorm)), len(rnorm)
                        t_words += wc
                        tcls, need_img = _classify_page(wc, ic)
                        cls_c[tcls] += 1
                        img_p += int(need_img)
                        starts = [m.start() for m in _TOK_RE.finditer(rnorm)] if rnorm else []
                        cues = [n for n, pat in RULE_CUES if pat.search(lnorm)]
                        cn, cstr = len(cues), ";".join(cues)
                        phit, pposs, pseq = False, False, False
                        for item in compiled:
                            sp = item["spec"]
                            ph = sum(len(pat.findall(lnorm)) for pat in item["phrases"])
                            ah = sum(len(pat.findall(rnorm)) for pat in item["acronyms"])
                            sh = _has_prox_seq(item["seq"], rnorm, starts, sp.prox_window) if item["seq"] else False
                            if not (ph or ah or sh):
                                continue
                            phit, pseq = True, (pseq or sh)
                            mtypes = [t for ok, t in ((ph, "phrase"), (ah, "acronym"), (sh, "seq_prox")) if ok]
                            tier = _tier(ph, ah, sh, cn, wc)
                            pposs = pposs or (tier == "possible_setup_rule")
                            cid = sp.concept_id
                            bc_t[cid] += 1
                            (bc_p if tier == "possible_setup_rule" else bc_c if tier == "contextual_rule_hint" else bc_b)[cid] += 1
                            if sh:
                                bc_s[cid] += 1
                            buf.append({
                                "filename": p.name, "rel_path": rel, "is_duplicate": is_dup, "duplicate_of": dup_of,
                                "page_num": pnum, "word_count": wc, "char_count": cc, "image_count": ic,
                                "text_class": tcls, "needs_image_review": need_img, "concept_id": cid,
                                "concept_label": sp.label, "kind": sp.kind, "mapped_families": ";".join(sp.mapped_families),
                                "match_type": "+".join(mtypes), "phrase_hits": ph, "acronym_hits": ah,
                                "seq_proximity_hit": sh, "rule_cue_groups": cstr, "rule_cue_count": cn,
                                "evidence_tier": tier, "header_repeat_flag": False,
                            })
                        if phit:
                            p_any += 1
                            p_poss += int(pposs)
                            p_seq += int(pseq)
                        elif need_img:
                            pe_w.writerow(_status_row(p.name, rel, is_dup, dup_of, pnum, wc, cc, ic, tcls, "_image_review", "Chart-only or short-text page without lexical hit", "none", cstr, cn))
            except Exception as exc:
                estatus = f"open_error:{type(exc).__name__}"

            hdr_cids = {cid for cid, bcnt in bc_b.items() if pc >= 5 and bc_p[cid] == 0 and (bcnt / float(pc)) >= 0.80}
            for rec in buf:
                if rec["concept_id"] in hdr_cids and rec["evidence_tier"] == "broad_mention":
                    rec["header_repeat_flag"] = True
                pe_w.writerow(rec)

            for sp in CONCEPT_SPECS:
                cid, st, hits = sp.concept_id, c_stats[sp.concept_id], bc_t[sp.concept_id]
                if any(f in cat_fams for f in sp.mapped_families):
                    st["cl"] += 1
                    st["ch" if hits else "cn"] += 1
                if hits:
                    st["tb"].add(rel); st["tp"] += hits; st["b"] += bc_b[cid]; st["c"] += bc_c[cid]
                    st["p"] += bc_p[cid]; st["s"] += bc_s[cid]; st["bh"][p.name] += hits
                    st["hb"] += int(cid in hdr_cids)
                    if not is_dup:
                        st["ub"].add(rel); st["up"] += hits; st["uposs"] += bc_p[cid]; st["useq"] += bc_s[cid]

            a_pages += pc
            u_pages += 0 if is_dup else pc
            cat_hit = [f for f in cat_fams if any(bc_t[c] > 0 for c in fam_to_cids.get(f, ()))]
            cat_miss = [f for f in cat_fams if f not in cat_hit and f not in NON_ICT_CONTROLS]
            top_fn = lambda kind: ";".join(f"{s.concept_id}:{bc_t[s.concept_id]}" for s in sorted((x for x in CONCEPT_SPECS if x.kind == kind and bc_t[x.concept_id]), key=lambda x: bc_t[x.concept_id], reverse=True)[:6])
            img_pct = (100.0 * img_p / pc) if pc else 0.0
            notes = [n for ok, n in ((img_pct >= 40.0, "high_image_review_share"), (hdr_cids, "possible_running_header_terms"), (cat_miss, "catalog_family_unverified_in_text"), (is_dup, "duplicate_counted_in_totals_excluded_in_unique")) if ok]
            book_rows.append({
                "filename": p.name, "rel_path": rel, "size_bytes": sizes[p], "sha256_prefix": sha_prefix.get(p, ""),
                "is_duplicate": is_dup, "duplicate_of": dup_of, "page_count": pc, "extract_status": estatus,
                "total_words": t_words, "empty_or_image_pages": cls_c["empty_or_image_only"],
                "short_text_pages": cls_c["short_text_chart_likely"], "medium_text_pages": cls_c["medium_text"],
                "dense_text_pages": cls_c["dense_text"], "image_review_pages": img_p, "image_review_pct": round(img_pct, 2),
                "pages_with_any_hit": p_any, "pages_with_possible_rule": p_poss, "pages_with_seq_proximity": p_seq,
                "catalog_disposition": crow.get("disposition", "unlisted"), "catalog_status": crow.get("status", "unlisted"),
                "catalog_primary_family": crow.get("primary_family", ""), "catalog_families": ";".join(cat_fams),
                "catalog_families_with_text_hit": ";".join(cat_hit), "catalog_families_missing_in_text": ";".join(cat_miss),
                "top_catalog_concepts_by_pages": top_fn("catalog"), "top_gap_concepts_by_pages": top_fn("gap"),
                "possible_rule_concepts": ";".join(sorted(c for c, v in bc_p.items() if v)),
                "header_repeat_concepts": ";".join(sorted(hdr_cids)),
                "book_evidence_category": _book_cat(pc, img_p, sum(bc_p.values()), sum(bc_c.values()), sum(bc_b.values())),
                "audit_note": ";".join(notes),
            })

    with (out_dir / "book_coverage.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(book_rows[0].keys())); w.writeheader(); w.writerows(book_rows)

    rich_ok = ((sum(r["image_review_pages"] for r in book_rows) / float(a_pages)) if a_pages else 1.0) < 0.25
    gap_rows = [{
        "concept_id": sp.concept_id, "label": sp.label, "kind": sp.kind, "group": sp.group,
        "mapped_families": ";".join(sp.mapped_families),
        "catalog_status": ";".join(sorted({FAMILIES[s]["status"] for s in sp.mapped_families if s in FAMILIES})) or "not_in_catalog",
        "data_bucket": sp.data_bucket, "specificity": sp.specificity,
        "search_method": sp.search_method, "search_terms": sp.search_terms, "local_proxy_note": sp.local_proxy_note,
        "total_books_hit": len(st["tb"]), "unique_books_hit": len(st["ub"]),
        "total_pages_hit": st["tp"], "unique_pages_hit": st["up"],
        "total_pages_broad": st["b"], "total_pages_contextual": st["c"],
        "total_pages_possible_rule": st["p"], "total_pages_seq_proximity": st["s"],
        "unique_pages_possible_rule": st["uposs"], "unique_pages_seq_proximity": st["useq"],
        "header_repeat_books": st["hb"], "catalog_linked_books": st["cl"],
        "catalog_linked_with_hit": st["ch"], "catalog_linked_no_hit": st["cn"],
        "evidence_category": _concept_cat(sp, st["tp"], st["p"], st["c"], st["s"], st["cl"], st["ch"], rich_ok),
        "top_books": ";".join(f"{fn}:{cnt}" for fn, cnt in st["bh"].most_common(6)),
    } for sp in CONCEPT_SPECS for st in (c_stats[sp.concept_id],)]

    with (out_dir / "setup_gaps.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(gap_rows[0].keys())); w.writeheader(); w.writerows(gap_rows)

    _write_md(out_dir / "book_content_audit.md", books_dir, catalog_path, fitz_ver, book_rows, gap_rows, FAMILIES, u_pages, a_pages)
    print(f"Audit complete: {len(book_rows)} PDFs, {a_pages} total pages ({u_pages} unique) -> {out_dir}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Streamed PyMuPDF content audit of ICT_books PDFs.")
    ap.add_argument("--books-dir", type=Path, default=DEFAULT_BOOKS_DIR)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG_CSV)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args(argv)
    return run_audit(args.books_dir, args.catalog, args.out)


if __name__ == "__main__":
    raise SystemExit(main())

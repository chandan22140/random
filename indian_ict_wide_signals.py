"""Causal NSE OHLCV signal and strategy catalog for ICT / SMC concepts.

Self-contained module implementing:
- ``FAMILIES``: canonical catalog of executable (``direct``/``proxy``),
  contextual/target (``overlay``), and data-unavailable (``blocked``) families.
- ``catalog_files(books_dir)``: filename keyword + duplicate-hash mapper linking
  every local PDF in ``ICT_books`` to catalog families or dispositions.
- ``build_features(panel, tf)``: compact ``float32``/``int16``/``int8``/``bool``
  causal feature cache sized for 8 GB RAM (up to ~2400 symbols x 3500 bars).
- ``strategy_signal(slug, features, profile)``: strictly causal signal
  generator returning ``(side int8, entry float32, stop_anchor float32,
  entry_policy int)``.

All logic runs on NSE OHLCV plus aligned NIFTYBEES benchmark OHLC only.
No external data, credentials, or future lookahead are used.
"""

from __future__ import annotations

import hashlib
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import date as _date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Catalog metadata
# ---------------------------------------------------------------------------

VALID_STATUSES = ("direct", "proxy", "blocked", "overlay")
VALID_STYLES = ("intraday", "delivery", "weekly")
VALID_PROFILES = (0, 1, 2)

# Exact required keys for each entry in FAMILIES:
# 'name', 'status', 'sources', 'styles', 'definition', 'limitations'.
# Extra strategy metadata (entry_policy, control flag, group) lives in
# FAMILY_META so FAMILIES[slug] stays strictly minimal and schema-exact.
FAMILIES: Dict[str, Dict[str, Any]] = {
    # --- Controls (3) -------------------------------------------------------
    "ctrl_raw_ob": {
        "name": "Control: Raw Original Order Block",
        "status": "direct",
        "sources": ("ICT Order Block PDF Download.pdf", "Orderblocks-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Unfiltered baseline OB: last opposite-color candle 1-3 bars prior "
            "to a single displacement candle closing past that candle's extreme "
            "with body >= k*ATR (profile 0/1/2: 1.0/1.5/0.7). Limit entry at OB "
            "open (mean threshold for profile 1); stop at OB wick extreme."
        ),
        "limitations": (
            "Baseline control with no liquidity sweep, FVG, or structure filter. "
            "NSE OHLCV cannot distinguish resting institutional orders from "
            "ordinary opposite-color candles."
        ),
    },
    "ctrl_range_breakout": {
        "name": "Control: Simple Range Breakout",
        "status": "direct",
        "sources": (),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Classic N-bar channel breakout (profile 0/1/2: N=20/35/12) where "
            "close breaks strictly past the prior N-bar high/low (excluding "
            "current bar) plus ATR buffer (0.10/0.25/0.0). Next-open entry; "
            "stop anchor at recent 2-bar opposite extreme."
        ),
        "limitations": (
            "Non-ICT momentum benchmark control. Vulnerable to stop runs and "
            "false breakouts in mean-reverting regimes; next-open gap risk on NSE."
        ),
    },
    "ctrl_range_breakout_pullback": {
        "name": "Control: Range Breakout & Pullback",
        "status": "direct",
        "sources": (),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "N-bar range breakout (profile 0/1/2: N=20/30/12) with displacement "
            "close >= buffer beyond the broken extreme; places a resting limit "
            "at the broken level waiting for a pullback retest. Stop anchor at "
            "the 3-bar breakout-leg extreme."
        ),
        "limitations": (
            "Non-ICT benchmark control. Limit fill depends on intraday/bar "
            "touch on subsequent bars; no order-book queue simulation."
        ),
    },
    # --- Core ICT Blocks (6) ------------------------------------------------
    "order_block": {
        "name": "Filtered Order Block (Displacement + FVG + Structure)",
        "status": "proxy",
        "sources": ("ICT Order Block PDF Download.pdf", "Orderblocks-TTrades_edu.pdf", "ICT-Block-LumiTraders-2.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "High-probability OB: last opposite-color candle before an impulse "
            "leg that both creates a 3-candle FVG (within-day for intraday) and "
            "closes past the last confirmed 2L2R swing with displacement. "
            "Profiles scale body/FVG ATR thresholds and open vs mean-threshold "
            "limit entry; stop anchor at OB wick extreme."
        ),
        "limitations": (
            "OHLCV proxy for institutional sponsorship. Cannot verify actual "
            "block order accumulation or interbank mitigation; uses 2L2R swing "
            "and FVG co-occurrence as observables."
        ),
    },
    "breaker_block": {
        "name": "Breaker Block (Failed OB with Prior Sweep)",
        "status": "proxy",
        "sources": ("BreakerBlocks-TTrades_edu (1).pdf", "ICT Breaker Block PDF Download.pdf", "ICT-Block-LumiTraders-2.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Bullish breaker: swing high forms after a prior swing low, price "
            "sweeps strictly below that prior swing low, then closes decisively "
            "above the swing high with displacement (bearish mirrored). Limit "
            "entry at the broken origin level/candle edge; stop anchor at the "
            "breaker origin zone extreme."
        ),
        "limitations": (
            "Approximates ICT breaker candle selection via the confirmed 2L2R "
            "swing origin bar before the stop-run leg. Exact LTF refined "
            "breaker body selection is unavailable on single-TF OHLCV."
        ),
    },
    "mitigation_block": {
        "name": "Mitigation Block (Failed Swing Without Sweep)",
        "status": "proxy",
        "sources": ("ICT Mitigation Block PDF Download.pdf", "Mitigation_Blocks-TTrades_edu (1).pdf", "ICT-Block-LumiTraders-2.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Distinguished from breaker by absence of a liquidity sweep: price "
            "prints a higher low above the prior confirmed swing low (bullish) "
            "or lower high below the prior swing high (bearish), then breaks "
            "the intervening opposite swing with displacement. Limit entry at "
            "the failed swing edge; stop anchor at the higher low / lower high."
        ),
        "limitations": (
            "Single-TF 2L2R swing proxy. True ICT mitigation theory attributes "
            "price return to underwater smart-money positions, which are "
            "unobservable in NSE OHLCV."
        ),
    },
    "rejection_block": {
        "name": "Rejection Block (Extreme Wick Body-Edge Limit)",
        "status": "proxy",
        "sources": ("ICT Rejection Block PDF Download (1).pdf", "ICT-Block-LumiTraders-2.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "At a fresh rolling 10-bar extreme (or confirmed swing extreme), a "
            "candle exhibits a dominant rejection wick (>= 55%/65%/45% of bar "
            "range for profiles 0/1/2) and range >= ATR threshold. Limit entry "
            "at the body edge (min(o,c) long / max(o,c) short); stop anchor at "
            "the wick extreme."
        ),
        "limitations": (
            "Cannot verify whether the wick represents stop absorption vs thin "
            "NSE order-book prints; ignores bid-ask bounce and auction ticks."
        ),
    },
    "propulsion_block": {
        "name": "Propulsion Block (Nested OB Continuation)",
        "status": "proxy",
        "sources": ("Propulsion_Block-TTrades_edu.pdf", "ICT-Block-LumiTraders-2.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "A recent opposite-color candle trades down into a prior active "
            "same-side OB zone within lookback (30/18/45 bars) without closing "
            "beyond the prior OB extreme, then launches away with a confirming "
            "displacement close. Limit entry at the propulsion candle's open / "
            "mean threshold; stop anchor at the propulsion candle extreme."
        ),
        "limitations": (
            "Proxy using single-TF candle overlap into a prior displacement "
            "origin. True ICT propulsion blocks require exact HTF/LTF OB "
            "nesting and sensitivity around mean threshold."
        ),
    },
    "vacuum_block": {
        "name": "Vacuum Block (True Inter-Bar / Open Gap)",
        "status": "proxy",
        "sources": ("ICT Vacuum Block PDF Download (1).pdf", "ICT-Block-LumiTraders-2.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "True non-overlapping gap between adjacent valid candles "
            "(l[t] > h[t-1] bull, h[t] < l[t-1] bear) including session-open "
            "gaps, >= ATR threshold (0.40/0.70/0.25), holding its breakout half "
            "on close. Limit entry at gap edge (or midpoint for profile 1); "
            "stop anchor at far edge of gap (h[t-1] / l[t-1])."
        ),
        "limitations": (
            "On NSE, inter-day opening gaps mix corporate actions, overnight "
            "global news, and pre-open auction discovery rather than pure "
            "volatility-event vacuum blocks. No news timestamps available."
        ),
    },
    # --- Imbalances & Delivery Arrays (5) -----------------------------------
    "balanced_price_range": {
        "name": "Balanced Price Range (Opposing FVG Overlap)",
        "status": "proxy",
        "sources": ("ICT Balanced Price Range PDF Download.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Two opposing 3-candle FVGs overlap within lookback (20/12/30 bars) "
            "with overlap height >= ATR threshold (0.15/0.30/0.08). Trade "
            "direction follows the second (controlling) FVG; limit entry at "
            "the overlap zone midpoint (near edge for profile 2). Stop anchor "
            "at the controlling FVG's far edge."
        ),
        "limitations": (
            "Single-TF wick-gap overlap approximation. Does not track partial "
            "mitigations across sub-bars inside the three-candle windows."
        ),
    },
    "fvg_retest": {
        "name": "Fair Value Gap Retest (3-Candle Wick Gap)",
        "status": "direct",
        "sources": ("Fair_Value_Gaps_-TTrades_edu.pdf", "ICT Fair Value Gap PDF Download.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Causal 3-candle wick gap (l[t] > h[t-2] bull, h[t] < l[t-2] bear; "
            "strictly within-day for intraday) with gap >= ATR threshold "
            "(0.20/0.40/0.10) and middle expansion body >= ATR threshold. "
            "Limit entry at consequent encroachment (0.50; 0.62 stricter "
            "profile 1; 0.30 looser profile 2). Stop anchor at candle-1 extreme."
        ),
        "limitations": (
            "Engine fills limit touches on subsequent OHLC bars only; intraday "
            "fills inside the gap cannot distinguish adverse-first vs "
            "target-first tick paths."
        ),
    },
    "ifvg": {
        "name": "Inversion Fair Value Gap (IFVG)",
        "status": "proxy",
        "sources": ("ICT Inversion Fair Value Gap PDF Download.pdf", "Inversion-TTrades_edu.pdf", "ICT Implied Fair value Gap \u2013 IFVG PDF Download.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "A previously formed opposing 3-candle FVG within lookback "
            "(25/15/40 bars) is decisively closed through beyond its far edge "
            "plus ATR buffer, flipping polarity from resistance to support (or "
            "vice versa). Limit entry at inverted gap midpoint; stop anchor at "
            "far edge of the inverted gap."
        ),
        "limitations": (
            "Only tracks the most recent opposing FVG state per symbol to "
            "preserve causal simplicity and 8 GB RAM budget; deeply nested "
            "multi-FVG stacks are not exhaustively enumerated."
        ),
    },
    "implied_fvg": {
        "name": "Implied Fair Value Gap (Body-to-Body Gap)",
        "status": "proxy",
        "sources": ("ICT Implied Fair value Gap \u2013 IFVG PDF Download.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Three-candle pattern where outer wicks overlap (not a standard "
            "FVG) yet candle bodies leave a clear gap between bar t-2 and bar t "
            "around a large expansion middle body (body/range >= 0.65/0.75/0.55). "
            "Limit entry at body-gap midpoint; stop anchor at middle candle "
            "extreme."
        ),
        "limitations": (
            "Approximates ICT implied FVG using OHLC body gaps and wick "
            "proportions. LTF sub-bar inefficiency inside the overlapping "
            "wicks cannot be observed on single-TF data."
        ),
    },
    "liquidity_void": {
        "name": "Liquidity Void (Multi-Bar Expansion Pocket)",
        "status": "proxy",
        "sources": ("ICT Liquidity Void PDF Download.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Directional air pocket of K consecutive same-side expansion "
            "candles (profile 0/1/2: K=3/4/2) with cumulative move >= ATR "
            "threshold (2.2/3.2/1.5) and low body-overlap ratio. Places a "
            "continuation rebalance limit at the void midpoint; stop anchor "
            "at the origin extreme of the void leg."
        ),
        "limitations": (
            "Operationalizes liquidity void as a continuation pullback into "
            "50% of a multi-bar run. Alternative mean-reversion target overlay "
            "(full void fill back to leg start) is noted for external engines."
        ),
    },
    # --- Structure & State of Delivery (2) ----------------------------------
    "mss": {
        "name": "Market Structure Shift (MSS)",
        "status": "direct",
        "sources": ("ICT Market Structure Shift PDF Download.pdf", "Market_Structure_Shift-TTrades_edu.pdf", "MSS_vs_CISD-TTrades_edu.pdf", "MSS_vs_Liquidity_Grab-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Causal break opposite prior 2L2R swing trend: close clears the "
            "last confirmed opposing swing high/low with displacement body "
            ">= ATR threshold (0.9/1.3/0.6) and close buffer (0.05/0.20/0.0). "
            "Next-open entry; stop anchor at recent opposing confirmed swing "
            "or 5-bar extreme."
        ),
        "limitations": (
            "Uses fixed 2L2R swing definition confirmed 2 bars after pivot; "
            "does not incorporate discretionary HTF narrative or news catalysts."
        ),
    },
    "cisd": {
        "name": "Change In State of Delivery (CISD)",
        "status": "proxy",
        "sources": ("CISD-TTrades_edu.pdf", "ICT CISD PDF Download.pdf", "MSS_vs_CISD-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Identifies the most recent consecutive opposing-color delivery leg "
            "(>= 2/3/1 bars for profiles 0/1/2) probing a rolling local extreme "
            "(10/20/6 bars); triggers when bar t closes decisively past the "
            "opening price of the FIRST candle of that opposing leg. Next-open "
            "entry; stop anchor at the delivery leg extreme."
        ),
        "limitations": (
            "Single-TF OHLCV candle-series proxy for ICT CISD. True delivery "
            "shifts are often timed on LTF charts right after HTF PD-array "
            "taps, which require multi-TF alignment."
        ),
    },
    # --- Liquidity & Retracement (4) ----------------------------------------
    "liquidity_sweep": {
        "name": "Liquidity Sweep (Stop Raid & Reclaim)",
        "status": "direct",
        "sources": ("ICT Liquidity Sweep and Liquidity Run PDF Download.pdf", "ICT Liquidity Pool PDF Download.pdf", "Important_Liquidity_Levels-TTrades_edu.pdf", "Liquidity-TTrades_edu.pdf", "Liquidity in Forex PDF Download.pdf", "MSS_vs_Liquidity_Grab-TTrades_edu.pdf", "Ict_Leaked_courses-Liquidity-Book (1).pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Wick raid strictly past an active confirmed 2L2R swing extreme or "
            "completed prior-session high/low, followed by a close back inside "
            "the level on the same bar with dominant rejection wick "
            "(>= 0.40/0.55/0.28 of range). Next-open entry; stop anchor at the "
            "raid bar extreme."
        ),
        "limitations": (
            "Single-bar reclaim captures classic wick sweeps; multi-bar raids "
            "are handled separately by Turtle Soup / HTF SONS. Actual resting "
            "stop volume cannot be observed on NSE OHLCV."
        ),
    },
    "liquidity_run": {
        "name": "Low-Resistance Liquidity Run (LRLR Continuation)",
        "status": "proxy",
        "sources": ("ICT Liquidity Sweep and Liquidity Run PDF Download.pdf", "ICT High & Low Resistance Liquidity Run PDF Download (1).pdf", "ICT Liquidity Pool PDF Download.pdf", "Liquidity-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Decisive expansion break and strong close location "
            "(CLV >= 0.70/0.80/0.60) through a clustered equal-highs / "
            "equal-lows pool (2+ matching 2L2R swings within ATR tolerance). "
            "Next-open continuation entry; stop anchor at signal-bar opposite "
            "extreme."
        ),
        "limitations": (
            "Approximates ICT LRLR momentum runs using equal-swing clusters "
            "and displacement close location. True resistance classification "
            "depends on HTF orderflow narrative."
        ),
    },
    "turtle_soup": {
        "name": "Turtle Soup (Aged N-Bar Range False Break)",
        "status": "direct",
        "sources": ("ICT Turtle Soup PDF Download.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Raid of a prior N-bar rolling extreme (N=20/30/12, excluding bar "
            "t) whose extreme was formed at least min_sep bars earlier "
            "(4/6/2) to avoid fresh trends, closing back strictly inside the "
            "prior range. Next-open entry; stop anchor at raid wick extreme."
        ),
        "limitations": (
            "Canonical 20-bar ICT/Raschke proxy on completed bars. Does not "
            "model tick-level penetration or intra-bar stop triggers; "
            "susceptible to strong trend-day continuation."
        ),
    },
    "ote_retracement": {
        "name": "Optimal Trade Entry (OTE 0.618-0.786)",
        "status": "direct",
        "sources": ("OTE-TTrades_edu.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Confirmed chronological 2L2R impulse leg (swing-low bar before "
            "swing-high bar for longs; mirrored for shorts) with leg height "
            ">= ATR threshold (2.5/3.5/1.8) and intact origin; places limit at "
            "Fib retracement (profile 0/1/2: 0.705/0.786/0.618) while close "
            "is pulling back inside the leg. Stop anchor at leg origin."
        ),
        "limitations": (
            "Single-TF swing leg Fib proxy without killzone/news gating. "
            "Note: canonical ICT pairs OTE with 1.27/-0.27 and -0.62 target "
            "extensions via the external SD/target overlay."
        ),
    },
    # --- Time-of-Day, Session, AMD & Weekly Proxies (7) ---------------------
    "amd_session": {
        "name": "Power of 3 / AMD (Intraday Session Proxy)",
        "status": "proxy",
        "sources": ("AMD_STD-TTrades_edu.pdf", "ICT Power of 3 PDF Download.pdf", "Power_Of_Three-TTrades_edu.pdf", "OHLC_OLHC_TTrades.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Ordered intraday sequence: (1) early NSE accumulation box "
            "(first 60/90/45 min from 09:15 IST) with tight range <= ATR "
            "threshold, (2) manipulation sweep strictly outside one box edge, "
            "(3) distribution close back across box midpoint (opposite edge "
            "for profile 1) before afternoon cutoff. Next-open entry; stop "
            "anchor at manipulation extreme."
        ),
        "limitations": (
            "Intraday-only NSE proxy (returns zero on daily/weekly). Replaces "
            "midnight-EST / London / NY true-open AMD with NSE 09:15 IST "
            "session open; no overnight futures auction data."
        ),
    },
    "amd_swing": {
        "name": "Power of 3 / AMD (Multi-Bar Swing Proxy)",
        "status": "proxy",
        "sources": ("AMD_STD-TTrades_edu.pdf", "ICT Power of 3 PDF Download.pdf", "Power_Of_Three-TTrades_edu.pdf", "OHLC_OLHC_TTrades.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Ordered multi-bar swing PO3: (1) tight W-bar consolidation "
            "(W=10/15/7) ending prior to the manipulation leg, (2) false sweep "
            "beyond one box edge within recent M bars (5/4/7), (3) expansion "
            "close back past midpoint (opposite edge for profile 1) with "
            "displacement. Next-open entry; stop anchor at manipulation extreme."
        ),
        "limitations": (
            "Pure price-structure swing PO3 proxy; omits calendar/quarterly "
            "shift narratives and economic release timing."
        ),
    },
    "judas_swing_nse": {
        "name": "Judas Swing (NSE Open Reversal Proxy)",
        "status": "proxy",
        "sources": ("ICT Judas Swing PDF Download.pdf",),
        "styles": ("intraday",),
        "definition": (
            "NSE opening false-drive proxy: between 09:15 and 10:00/09:45/10:15 "
            "IST price drives away from session open by >= ATR threshold "
            "(0.40/0.70/0.25) (clearing prior-session high/low for profile 1), "
            "then reverses back across session open with close confirmation "
            "by 10:30/10:15/11:00 IST. Next-open entry; stop at session extreme."
        ),
        "limitations": (
            "Intraday-only proxy substituting NSE 09:15 IST open for canonical "
            "London/NY midnight-EST Judas Swing. Pre-open equilibrium auction "
            "and news-driven gap opens distort initial direction."
        ),
    },
    "silver_bullet_nse": {
        "name": "Silver Bullet (Coarse NSE Local-Hour Proxy)",
        "status": "proxy",
        "sources": ("ICT Silver Bullet Strategy PDF Download.pdf", "Silver_Bullet_AM-TTrades_edu.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Coarse NSE local-hour proxy: inside designated active windows "
            "(profile 0: 10:00-11:00 or 13:30-14:30 IST; profile 1: 10:00-11:00 "
            "only; profile 2: 09:45-11:15 or 13:15-14:45 IST), requires a "
            "recent liquidity sweep (within last 6/4/10 bars of same session) "
            "followed chronologically by a 3-candle FVG. Limit entry at FVG CE; "
            "stop anchor at swept/candle-1 extreme."
        ),
        "limitations": (
            "NOT canonical ICT Silver Bullet (US EST 03-04/10-11/14-15 & 1m "
            "precision are blocked). NSE hour buckets are arbitrary coarse "
            "proxies; time-stop exit at window close is an external overlay."
        ),
    },
    "nse_early_reversal": {
        "name": "Early NSE Session Reversal (London Substitute Proxy)",
        "status": "proxy",
        "sources": ("London Reversal TTrades.pdf", "Killzones-TTrades_edu.pdf", "ICT Kill Zones Times PDF Download.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Alternative NSE early-session reversal proxy (NOT London venue "
            "timing): between 09:45-11:15 IST (profile 1: 10:00-11:00; profile "
            "2: 09:30-11:30), after raiding prior-session high/low (or printing "
            ">= 0.8 ATR session range), closes past an intraday 2L2R swing and "
            "session open. Next-open entry; stop anchor at session extreme."
        ),
        "limitations": (
            "Explicit alternative NSE substitute. Exact FX London Killzone "
            "venue, liquidity handoff, and CET/UTC timestamps are blocked."
        ),
    },
    "nse_late_reversal": {
        "name": "Late NSE Session Reversal (NY Substitute Proxy)",
        "status": "proxy",
        "sources": ("NY Reversal TTrades.pdf", "NY Manipulation TTrades.pdf", "Killzones-TTrades_edu.pdf", "ICT Kill Zones Times PDF Download.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Alternative NSE afternoon reversal proxy (NOT NY venue timing): "
            "between 13:15-14:45 IST (profile 1: 13:30-14:30; profile 2: "
            "13:00-15:00), price sweeps the completed morning range "
            "(09:15-12:30 IST) and closes back inside with displacement past "
            "the prior 3-bar extreme. Next-open entry; stop at afternoon extreme."
        ),
        "limitations": (
            "Explicit alternative NSE substitute. Exact US NY Killzone / COMEX "
            "open timing, bond-market opens, and US macro releases are blocked."
        ),
    },
    "weekly_range_profile": {
        "name": "Weekly Range Profile (Prior-Week Sweep & Expansion)",
        "status": "proxy",
        "sources": ("ICT Weekly Range Profiles PDF Download.pdf",),
        "styles": ("intraday", "delivery"),
        "definition": (
            "Uses strictly completed prior ISO week OHLC: early in the new "
            "week (days 1-2/1/1-3 since week start), price sweeps below "
            "prev_week_low (or midpoint for profile 2) and closes back above "
            "week_open and swept reference with displacement (mirrored short). "
            "Next-open entry; stop anchor at week-to-date extreme."
        ),
        "limitations": (
            "Simplified classic buy/sell week profile proxy. Cannot distinguish "
            "FOMC/CPI-week vs quiet-week templates due to missing economic "
            "calendar timestamps. Target overlay: opposite prior-week extreme."
        ),
    },
    # --- Confluence, Sequence & Range-Liquidity Models (6) ------------------
    "unicorn": {
        "name": "Unicorn (Breaker Block + Overlapping FVG)",
        "status": "proxy",
        "sources": ("Unicorn_Model-TTrades_edu.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Confluence setup requiring both a confirmed breaker block (sweep "
            "of prior swing followed by displacement break of opposing origin) "
            "AND a same-side 3-candle FVG created on the breaker impulse that "
            "overlaps the breaker level. Limit entry at the overlap midpoint; "
            "stop anchor at the breaker/impulse extreme."
        ),
        "limitations": (
            "Single-TF approximation of ICT Unicorn. Low event frequency on "
            "strict profile 1; exact overlapping zone boundary uses 2L2R "
            "origin bar rather than discretionary LTF refinement."
        ),
    },
    "mmxm": {
        "name": "MMXM (Market Maker Buy/Sell Model Sequence Proxy)",
        "status": "proxy",
        "sources": ("ICT Market Maker Sell Model PDF Download.pdf", "MMXM_Twitter_Model_TTrades.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Four-stage strictly causal sequence proxy: (1) original "
            "consolidation box (8 bars), (2) expansion leg away >= ATR "
            "threshold (2.0/2.8/1.4), (3) Smart Money Reversal (sweep of "
            "recent swing + opposing MSS displacement close), (4) reversal "
            "3-candle FVG formed in the SMR leg. Limit entry at SMR FVG CE; "
            "stop anchor at SMR sweep extreme."
        ),
        "limitations": (
            "Compressed single-TF sequence proxy for multi-TF MMBM/MMSM "
            "curves. Does not model inter-market SMT at SMR or HTF PDA "
            "terminus. External target overlay: original consolidation edge."
        ),
    },
    "irl_to_erl": {
        "name": "IRL to ERL (Internal FVG Tag to External Swing)",
        "status": "proxy",
        "sources": ("IRL-ERL-TTrades_edu.pdf", "ERL_IRL_Model_TTrades.pdf", "ICT Internal and External Range Liquidity PDF Download (1).pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Inside an established 2L2R dealing range (width >= 2.0/3.0/1.4 "
            "ATR), price first retraces into a recent internal 3-candle FVG "
            "(strictly before bar t, within last 5/3/8 bars), then fires a "
            "displacement close back toward the external swing extreme with "
            "sufficient room left (>= 0.5 ATR). Next-open entry; stop anchor "
            "at the internal FVG far edge."
        ),
        "limitations": (
            "Single-TF dealing range proxy. External target (last_sw_h / "
            "last_sw_l) is noted as an overlay for the external engine; final "
            "R is controlled externally."
        ),
    },
    "erl_to_irl": {
        "name": "ERL to IRL (External Sweep to Equilibrium/FVG)",
        "status": "proxy",
        "sources": ("ERL_IRL_Model_TTrades.pdf", "IRL-ERL-TTrades_edu.pdf", "ICT Internal and External Range Liquidity PDF Download (1).pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Price first sweeps an external 2L2R swing or prior-session extreme "
            "within the last 5/3/8 bars, then completes a reversal 3-candle "
            "FVG heading back toward dealing-range equilibrium with room >= "
            "1.0/1.5/0.6 ATR. Limit entry at reversal FVG CE; stop anchor at "
            "the external sweep extreme."
        ),
        "limitations": (
            "Single-TF ERL-to-IRL proxy. Natural target overlay is the 50% "
            "equilibrium or opposing internal FVG; engine applies fixed R."
        ),
    },
    "sons": {
        "name": "SONS (Sweep of Nearby Stops Cluster Proxy)",
        "status": "proxy",
        "sources": ("Sons_Model-TTrades_edu.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Operational proxy for SONS (nearby short-term stop cluster sweep "
            "and reclaim): detects 2+ matching local bar highs/lows within tight "
            "tolerance (0.20/0.12/0.30 ATR) across bars t-15..t-3, then bar t "
            "pierces through the cluster and closes back inside past bar t-1's "
            "body midpoint with rejection wick. Next-open entry; stop at wick."
        ),
        "limitations": (
            "SONS acronym phrasing varies across informal ICT study notes; "
            "this proxy specifically encodes a nearby equal-level stop-cluster "
            "raid distinct from 2L2R swing sweeps and 20-bar Turtle Soup."
        ),
    },
    "htf_sons": {
        "name": "HTF SONS (Higher-TF Stop Sweep + LTF Shift Proxy)",
        "status": "proxy",
        "sources": ("Sons_Model_HTF-TTrades_edu.pdf",),
        "styles": ("intraday", "delivery"),
        "definition": (
            "Higher-timeframe stop-sweep proxy: sweeps prior-week extreme "
            "(delivery/profile 1) or prior-session extreme (intraday profile "
            "0/2), followed chronologically within 8/5/12 bars by a current-TF "
            "displacement close back inside the HTF range past the prior "
            "3-bar extreme (or confirmed swing). Next-open entry; stop anchor "
            "at the HTF sweep extreme."
        ),
        "limitations": (
            "Uses calendar-derived prior-session / prior-week extremes rather "
            "than arbitrary higher-TF resampling bars. Requires completed "
            "prior session/week observations for the symbol."
        ),
    },
    # --- Geometry, Cross-Market (NIFTYBEES) & Daily Bias (4) ----------------
    "broadening_reversal": {
        "name": "Broadening Formation (Megaphone) Reversal",
        "status": "proxy",
        "sources": ("Broadening_Formations-TTrades.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Over the last four confirmed 2L2R swings within lookback "
            "(60/40/90 bars), swing highs expand upward (h2 > h1 + ATR buf) "
            "AND swing lows expand downward (l2 < l1 - ATR buf). Fires when "
            "bar t raids beyond the latest expanded extreme (h2 or l2) and "
            "closes back inside with reversal body. Next-open entry; stop "
            "anchor at raid bar extreme."
        ),
        "limitations": (
            "Uses discrete 2L2R swing pairs rather than fitted oblique trend "
            "lines; expanding volatility regimes can trigger consecutive whipsaws "
            "without HTF liquidity alignment."
        ),
    },
    "smt_niftybees": {
        "name": "SMT Divergence (Stock vs NIFTYBEES Synchronous Proxy)",
        "status": "proxy",
        "sources": ("SMT-TTrades_edu.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Cross-market SMT proxy using aligned NIFTYBEES only: bullish SMT "
            "requires the stock to make a lower low (or raid last_sw_l) while "
            "NIFTYBEES holds a higher low synchronously in the same window, "
            "followed by a bullish reclaim close above prior bar high (bearish "
            "mirrored). Next-open entry; stop anchor at stock sweep extreme."
        ),
        "limitations": (
            "Single-index proxy (NIFTYBEES only). Sector-index SMT (BANKNIFTY, "
            "CNXIT), futures basis, and ES/NQ/YM tick-synchronous SMT are "
            "unavailable; low-beta/uncorrelated stocks create noisy divergences."
        ),
    },
    "rs_nifty_proxy": {
        "name": "Relative Strength Proxy (ES/NQ Family vs NIFTYBEES)",
        "status": "proxy",
        "sources": ("Relative_Strength_ES.NQ-TTrades.pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "NSE substitute for the ICT ES-vs-NQ relative-strength leadership "
            "concept: computes causal excess log return of stock vs NIFTYBEES "
            "over L=20/30/10 bars plus rising/falling 5-bar RS slope. Triggers "
            "when NIFTYBEES holds/breaks its own swing in the same direction "
            "and the stock breaks its 10-bar range extreme. Next-open entry; "
            "stop anchor at stock 5-bar opposite extreme."
        ),
        "limitations": (
            "Equity-vs-ETF proxy rather than correlated index futures (ES/NQ/"
            "YM). Does not incorporate index constituent weight or beta "
            "neutralization."
        ),
    },
    "daily_bias_pullback": {
        "name": "Daily Bias Two-Session Context Pullback",
        "status": "proxy",
        "sources": ("Daily_Bias-TTrades_edu.pdf", "ICT Daily Bias PDF Download.pdf", "Intraday_Bias-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery"),
        "definition": (
            "Executable expression of the two-completed-session daily bias "
            "contextual model (daily_bias_two_session): when bias == +1, "
            "waits for a bullish FVG or strong bullish rejection bar closing "
            "above bar midpoint after dipping below prior-bar midpoint (short "
            "mirrored). Limit entry at FVG CE / signal midpoint; stop anchor "
            "at signal/FVG origin extreme."
        ),
        "limitations": (
            "Simple operationalization of a contextual bias overlay. Bias "
            "itself depends on completed sessions s-2 and s-1 only; ignores "
            "news gaps, earnings, and weekly/monthly HTF bias."
        ),
    },
    # --- Contextual Models, Overlays & Documented Components (6) ------------
    "daily_bias_two_session": {
        "name": "Daily Bias (Two-Completed-Session Context Overlay)",
        "status": "overlay",
        "sources": ("Daily_Bias-TTrades_edu.pdf", "ICT Daily Bias PDF Download.pdf", "Intraday_Bias-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery"),
        "definition": (
            "Contextual bias computed solely from completed sessions s-2 and "
            "s-1: +1 if s-1 swept s-2 low and closed back above it, or closed "
            "above s-2 high; -1 mirrored; 0 otherwise (outside-day conflicts "
            "resolved by s-1 close vs s-2 midpoint). Stored in "
            "features['daily_bias'] and consumed by daily_bias_pullback."
        ),
        "limitations": (
            "Contextual overlay rather than standalone order trigger. Requires "
            "valid OHLC in both s-2 and s-1 for the symbol."
        ),
    },
    "sd_projection": {
        "name": "Standard Deviation Projection (Target Overlay)",
        "status": "overlay",
        "sources": ("Standard_Deviation_Projections-TTrades_edu.pdf", "AMD_STD-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Target projection overlay computing -1.0, -2.0, -2.5, and -4.0 "
            "multiples of a causal manipulation/dealing leg via "
            "sd_projection_levels(leg_lo, leg_hi, side). Emits no entries."
        ),
        "limitations": (
            "Overlay only; final trade target R is configured externally by "
            "the backtest engine. Do not compute targets using future prices."
        ),
    },
    "market_structure_component": {
        "name": "Basic & Advanced Market Structure Component",
        "status": "overlay",
        "sources": ("Basic_Market_Structure-TTrades_edu.pdf", "Advanced_Market_Structure-TTrades_edu.pdf", "ICT_Advance_Market_Structure_\u2013_STH_ITH_&_LTH_PDF_Download.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Shared component computed in build_features: causal 2L2R short-"
            "term swings (STH/STL), confirmed intermediate-term swings "
            "(ITH/ITL), and BOS/MSS structural trend state (ms_trend int8)."
        ),
        "limitations": (
            "Component/overlay only. Fixed 2L2R swing lag of 2 bars trades "
            "timeliness for causality and noise suppression."
        ),
    },
    "hl_resistance_liquidity": {
        "name": "High- / Low-Resistance Liquidity Component",
        "status": "overlay",
        "sources": ("ICT High & Low Resistance Liquidity Run PDF Download (1).pdf",),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Shared liquidity-quality component in build_features: flags "
            "equal-high/equal-low pools (EQH/EQL) within 0.25*ATR across "
            "confirmed 2L2R swings and exposes helper classification for "
            "low-resistance runs vs stacked high-resistance barriers."
        ),
        "limitations": (
            "Component/overlay only. Uses swing-level geometry rather than "
            "order-book depth or resting stop-order distribution."
        ),
    },
    "pd_arrays": {
        "name": "Premium / Discount (PD) Arrays Component",
        "status": "overlay",
        "sources": ("ICT PD Array PDF Download.pdf", "Discount__Premium-TTrades_edu.pdf"),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Shared component exposing dealing-range boundaries (active "
            "confirmed swing low/high), 50% equilibrium, quadrant zones, and "
            "discount/premium masks via compute_pd_arrays(features)."
        ),
        "limitations": (
            "Component/overlay only. Single-TF dealing range fluctuates with "
            "2L2R swing updates; canonical ICT nests PD arrays across monthly/"
            "weekly/daily/intraday hierarchies."
        ),
    },
    "killzone_time_overlay": {
        "name": "Coarse NSE Time-of-Day Framing Overlay",
        "status": "overlay",
        "sources": ("ICT Kill Zones Times PDF Download.pdf", "Killzones-TTrades_edu.pdf", "Time_Levels_TTrades.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Documents NSE IST session buckets (open 09:15-10:00, early "
            "10:00-11:00, midday 11:15-13:15, late 13:15-14:45, close "
            "14:45-15:30) replacing unavailable London/NY/Asian FX killzones."
        ),
        "limitations": (
            "Overlay only; NSE hours reflect equity cash session (09:15-15:30 "
            "IST) with no overnight interbank session."
        ),
    },
    # --- Blocked Canonical Families (8) -------------------------------------
    "silver_bullet_canonical": {
        "name": "Canonical ICT Silver Bullet (US EST / 1m)",
        "status": "blocked",
        "sources": ("ICT Silver Bullet Strategy PDF Download.pdf", "Silver_Bullet_AM-TTrades_edu.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Canonical ICT Silver Bullet requiring US EST windows (03:00-04:00, "
            "10:00-11:00, 14:00-15:00 EST) and 1-minute / sub-minute sweep + "
            "FVG alignment targeting 10-20 handles on index futures or FX."
        ),
        "limitations": (
            "BLOCKED: exact US venue hours, DST-aligned EST clocks, US index "
            "futures liquidity, and reliable sub-minute timing are absent on "
            "NSE cash OHLCV. Use silver_bullet_nse as explicit coarse proxy."
        ),
    },
    "london_ny_reversal_canonical": {
        "name": "Canonical London / NY Killzone Reversal",
        "status": "blocked",
        "sources": ("London Reversal TTrades.pdf", "NY Reversal TTrades.pdf", "NY Manipulation TTrades.pdf", "ICT Kill Zones Times PDF Download.pdf", "Killzones-TTrades_edu.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Exact London Open / NY Open killzone reversals anchored to "
            "midnight-EST open, Asian session range, and London/COMEX cash "
            "liquidity handoffs."
        ),
        "limitations": (
            "BLOCKED: NSE equities do not trade continuous 24h FX/futures "
            "sessions; Asian/London/NY venue timestamps and ticks are missing. "
            "Use nse_early_reversal and nse_late_reversal as alternative proxies."
        ),
    },
    "es_nq_smt_canonical": {
        "name": "Canonical ES / NQ / YM Futures SMT",
        "status": "blocked",
        "sources": ("Relative_Strength_ES.NQ-TTrades.pdf", "SMT-TTrades_edu.pdf"),
        "styles": ("intraday",),
        "definition": (
            "Synchronous tick-aligned divergence across US equity index "
            "futures (ES, NQ, YM) at key killzone highs/lows."
        ),
        "limitations": (
            "BLOCKED: no ES/NQ/YM futures data or tick-level timestamps exist "
            "in NSE OHLCV workspace. Use smt_niftybees and rs_nifty_proxy."
        ),
    },
    "news_macro_events_canonical": {
        "name": "Macro / Economic News Event Recipes (NFP/CPI/FOMC/RBI)",
        "status": "blocked",
        "sources": ("Econ_Calendar_TTrades.pdf", "ICT Macro Times PDF Download.pdf"),
        "styles": ("intraday", "delivery"),
        "definition": (
            "ICT event-driven rules (avoid pre-news, trade post-release Judas "
            "or vacuum block, high-impact calendar week templates)."
        ),
        "limitations": (
            "BLOCKED: economic event release timestamps (NFP, CPI, FOMC, RBI, "
            "earnings, budget) are not present in NSE OHLCV input panel."
        ),
    },
    "ipda_tick_delivery_canonical": {
        "name": "IPDA Tick-Level Orderflow & DOM Concepts",
        "status": "blocked",
        "sources": (),
        "styles": ("intraday",),
        "definition": (
            "Interbank order-book liquidity resting sweeps, stop-cluster tape "
            "prints, delta/footprint confirmation, and exact fill priority."
        ),
        "limitations": (
            "BLOCKED: NSE OHLCV contains no Level-2/DOM, trade-by-trade ticks, "
            "aggressor side, or queue position data."
        ),
    },
    "subminute_execution_canonical": {
        "name": "Seconds / Sub-Minute LTF Entry Refinement",
        "status": "blocked",
        "sources": (),
        "styles": ("intraday",),
        "definition": (
            "Nested HTF-bias down to 15s/30s/1m execution refinements for "
            "tight stop placement and immediate displacement confirmation."
        ),
        "limitations": (
            "BLOCKED: sub-minute bars and synchronized multi-timeframe tick "
            "reconstruction are unavailable in the single-TF OHLCV panel."
        ),
    },
    "intermarket_dxy_yields_canonical": {
        "name": "Intermarket DXY / US Yields / FX Cross SMT",
        "status": "blocked",
        "sources": (),
        "styles": ("intraday", "delivery", "weekly"),
        "definition": (
            "Cross-asset correlation models linking US Dollar Index (DXY), "
            "US10Y/US30Y Treasury yields, commodities, and major FX pairs."
        ),
        "limitations": (
            "BLOCKED: no DXY, sovereign yield curves, or FX cross series are "
            "available in the NSE equity + NIFTYBEES panel."
        ),
    },
    "cot_fii_dii_canonical": {
        "name": "COT / Institutional Positioning Overlay",
        "status": "blocked",
        "sources": (),
        "styles": ("delivery", "weekly"),
        "definition": (
            "Commercial hedger / large-speculator positioning from weekly "
            "CFTC Commitments of Traders (or FII/DII derivatives positioning)."
        ),
        "limitations": (
            "BLOCKED: no COT, FII/DII flow, or open-interest positioning "
            "datasets are available in NSE OHLCV."
        ),
    },
}

# Auxiliary metadata kept separate from FAMILIES so FAMILIES dicts remain exact.
FAMILY_META: Dict[str, Dict[str, Any]] = {
    "ctrl_raw_ob": {"entry_policy": 0, "is_control": True, "group": "control"},
    "ctrl_range_breakout": {"entry_policy": 3, "is_control": True, "group": "control"},
    "ctrl_range_breakout_pullback": {"entry_policy": 0, "is_control": True, "group": "control"},
    "order_block": {"entry_policy": 0, "is_control": False, "group": "blocks"},
    "breaker_block": {"entry_policy": 0, "is_control": False, "group": "blocks"},
    "mitigation_block": {"entry_policy": 0, "is_control": False, "group": "blocks"},
    "rejection_block": {"entry_policy": 0, "is_control": False, "group": "blocks"},
    "propulsion_block": {"entry_policy": 0, "is_control": False, "group": "blocks"},
    "vacuum_block": {"entry_policy": 0, "is_control": False, "group": "blocks"},
    "balanced_price_range": {"entry_policy": 0, "is_control": False, "group": "imbalance"},
    "fvg_retest": {"entry_policy": 0, "is_control": False, "group": "imbalance"},
    "ifvg": {"entry_policy": 0, "is_control": False, "group": "imbalance"},
    "implied_fvg": {"entry_policy": 0, "is_control": False, "group": "imbalance"},
    "liquidity_void": {"entry_policy": 0, "is_control": False, "group": "imbalance"},
    "mss": {"entry_policy": 3, "is_control": False, "group": "structure"},
    "cisd": {"entry_policy": 3, "is_control": False, "group": "structure"},
    "liquidity_sweep": {"entry_policy": 3, "is_control": False, "group": "liquidity"},
    "liquidity_run": {"entry_policy": 3, "is_control": False, "group": "liquidity"},
    "turtle_soup": {"entry_policy": 3, "is_control": False, "group": "liquidity"},
    "ote_retracement": {"entry_policy": 0, "is_control": False, "group": "retracement"},
    "amd_session": {"entry_policy": 3, "is_control": False, "group": "time_amd"},
    "amd_swing": {"entry_policy": 3, "is_control": False, "group": "time_amd"},
    "judas_swing_nse": {"entry_policy": 3, "is_control": False, "group": "time_amd"},
    "silver_bullet_nse": {"entry_policy": 0, "is_control": False, "group": "time_amd"},
    "nse_early_reversal": {"entry_policy": 3, "is_control": False, "group": "time_amd"},
    "nse_late_reversal": {"entry_policy": 3, "is_control": False, "group": "time_amd"},
    "weekly_range_profile": {"entry_policy": 3, "is_control": False, "group": "time_amd"},
    "unicorn": {"entry_policy": 0, "is_control": False, "group": "confluence"},
    "mmxm": {"entry_policy": 0, "is_control": False, "group": "sequence"},
    "irl_to_erl": {"entry_policy": 3, "is_control": False, "group": "sequence"},
    "erl_to_irl": {"entry_policy": 0, "is_control": False, "group": "sequence"},
    "sons": {"entry_policy": 3, "is_control": False, "group": "liquidity"},
    "htf_sons": {"entry_policy": 3, "is_control": False, "group": "liquidity"},
    "broadening_reversal": {"entry_policy": 3, "is_control": False, "group": "geometry"},
    "smt_niftybees": {"entry_policy": 3, "is_control": False, "group": "cross_market"},
    "rs_nifty_proxy": {"entry_policy": 3, "is_control": False, "group": "cross_market"},
    "daily_bias_pullback": {"entry_policy": 0, "is_control": False, "group": "bias"},
}

EXECUTABLE_SLUGS: Tuple[str, ...] = tuple(
    k for k, v in FAMILIES.items() if v["status"] in ("direct", "proxy")
)

# Keyword rules for catalog_files(books_dir). Ordered from most specific to
# broadest; multiple matching rules combine their mapped family slugs.
_BOOK_KEYWORD_RULES: Tuple[Tuple[Tuple[str, ...], Tuple[str, ...], str, str], ...] = (
    # (whole-token phrases matched against space-normalized filename, family_slugs, disposition, note)
    (("silver bullet", "sb model"), ("silver_bullet_nse", "silver_bullet_canonical"), "strategy", "Coarse NSE local-hour proxy; US EST/1m canonical blocked"),
    (("unicorn",), ("unicorn", "breaker_block", "fvg_retest"), "strategy", "Breaker + overlapping FVG confluence"),
    (("mmxm", "mmbm", "mmsm", "market maker buy", "market maker sell", "market maker model"), ("mmxm",), "strategy", "4-stage sequence proxy (OC->Expansion->SMR->FVG)"),
    (("judas swing", "judas"), ("judas_swing_nse",), "strategy", "NSE 09:15 IST open false-drive proxy"),
    (("turtle soup", "turtlesoup"), ("turtle_soup",), "strategy", "Aged N-bar false breakout reclaim"),
    (("amd std",), ("amd_session", "amd_swing", "sd_projection"), "strategy", "Power of 3 / AMD paired with SD projection overlay"),
    (("power of 3", "power of three", "po3", "ohlc olhc", "amd", "accumulation manipulation"), ("amd_session", "amd_swing"), "strategy", "Session (intraday) and swing PO3/OHLC-OLHC proxies"),
    (("balanced price range", "bpr"), ("balanced_price_range",), "strategy", "Opposing FVG overlap"),
    (("implied fair value gap", "implied fvg"), ("implied_fvg",), "strategy", "Body-gap with overlapping wicks"),
    (("inversion fair value gap", "inversion fvg", "ifvg", "inverted fvg", "inversion"), ("ifvg",), "strategy", "Decisively violated FVG polarity flip"),
    (("fair value gap", "fair value gaps", "fvg", "bisi", "sibi", "imbalance"), ("fvg_retest",), "strategy", "3-candle wick gap (within-day for intraday)"),
    (("liquidity void",), ("liquidity_void",), "strategy", "Multi-bar directional expansion pocket"),
    (("vacuum block", "vacuum gap"), ("vacuum_block",), "strategy", "True inter-bar / opening gap proxy"),
    (("propulsion block", "propulsion"), ("propulsion_block",), "strategy", "Nested OB continuation"),
    (("rejection block",), ("rejection_block",), "strategy", "Dominant extreme wick body-edge limit"),
    (("mitigation block", "mitigation blocks", "mitigation"), ("mitigation_block",), "strategy", "Failed swing without sweep"),
    (("breaker block", "breakerblocks", "breaker"), ("breaker_block",), "strategy", "Failed OB after liquidity sweep"),
    (("ict block lumitraders",), ("order_block", "breaker_block", "mitigation_block", "rejection_block", "propulsion_block", "vacuum_block"), "course", "Multi-block compendium covering ICT block taxonomy"),
    (("order block", "orderblocks", "orderblock", "ob"), ("order_block", "ctrl_raw_ob"), "strategy", "Filtered OB + raw OB control"),
    (("mss vs cisd",), ("cisd", "mss", "market_structure_component"), "strategy", "Compares CISD delivery-leg shift vs 2L2R MSS"),
    (("mss vs liquidity grab",), ("mss", "liquidity_sweep", "market_structure_component"), "strategy", "Compares 2L2R MSS vs liquidity sweep/grab"),
    (("cisd", "state of delivery", "change in state"), ("cisd",), "strategy", "Opposing delivery-leg open break"),
    (("advanced market structure", "advance market structure", "basic market structure", "sth ith"), ("market_structure_component", "mss"), "overlay", "Basic & advanced STH/ITH/LTH structure component"),
    (("market structure shift", "mss", "bos", "choch"), ("mss", "market_structure_component"), "strategy", "2L2R swing shift & structure component"),
    (("sons model htf", "htf sons"), ("htf_sons",), "strategy", "HTF stop sweep + current-TF shift proxy"),
    (("sons model", "sons"), ("sons",), "strategy", "Nearby stop-cluster sweep proxy"),
    (("irl erl", "erl irl", "internal and external range", "internal range", "external range"), ("irl_to_erl", "erl_to_irl"), "strategy", "Internal/external range liquidity transitions"),
    (("high low resistance liquidity", "high resistance", "low resistance", "hrlr", "lrlr"), ("hl_resistance_liquidity", "liquidity_run"), "overlay", "HRLR/LRLR classification & continuation run"),
    (("liquidity book",), ("liquidity_sweep", "liquidity_run", "turtle_soup"), "course", "Multi-chapter liquidity course book"),
    (("liquidity sweep", "stop hunt", "liquidity raid", "liquidity pool", "liquidity levels", "liquidity in forex", "liquidity"), ("liquidity_sweep", "liquidity_run"), "strategy", "Liquidity sweep and run family"),
    (("ote", "optimal trade entry", "fibonacci", "fib"), ("ote_retracement",), "strategy", "0.618-0.786 retracement limit"),
    (("broadening formations", "broadening", "megaphone"), ("broadening_reversal",), "strategy", "Expanding swing megaphone reversal"),
    (("smt", "smart money technique", "divergence"), ("smt_niftybees", "es_nq_smt_canonical"), "strategy", "Synchronous NIFTYBEES proxy; ES/NQ blocked"),
    (("relative strength", "es nq"), ("rs_nifty_proxy", "es_nq_smt_canonical"), "strategy", "NSE vs NIFTYBEES proxy; US futures blocked"),
    (("london reversal",), ("nse_early_reversal", "london_ny_reversal_canonical", "killzone_time_overlay"), "strategy", "Early NSE substitute; exact London FX timing blocked"),
    (("ny reversal", "ny manipulation", "new york"), ("nse_late_reversal", "london_ny_reversal_canonical", "killzone_time_overlay"), "strategy", "Late NSE substitute; exact NY timing blocked"),
    (("kill zones", "killzones", "killzone", "kill zone", "time levels", "asian range"), ("killzone_time_overlay", "london_ny_reversal_canonical"), "overlay", "Coarse NSE IST window framing; FX killzones blocked"),
    (("weekly range profiles", "weekly profile", "weekly range", "week profile"), ("weekly_range_profile",), "strategy", "Prior-week sweep & expansion proxy"),
    (("daily bias", "intraday bias", "next day", "bias"), ("daily_bias_two_session", "daily_bias_pullback"), "overlay", "Two-completed-session contextual bias"),
    (("standard deviation", "std dev", "sd projection", "projections"), ("sd_projection",), "overlay", "Target projection overlay (-1/-2/-2.5/-4 SD)"),
    (("pd array", "discount premium", "premium discount", "equilibrium", "nwog", "ndog", "dealing range"), ("pd_arrays",), "overlay", "Premium/discount dealing-range overlay"),
    (("position sizing", "risk management"), (), "overlay", "External position sizing/risk overlay managed by engine"),
    (("econ calendar", "macro times", "news", "nfp", "cpi", "fomc", "macro", "economic", "calendar"), ("news_macro_events_canonical",), "blocked", "Economic event / macro timestamps missing from NSE OHLCV"),
    (("cot", "commitments of traders", "interbank", "ipda", "dxy", "bond", "yield"), ("cot_fii_dii_canonical", "intermarket_dxy_yields_canonical", "ipda_tick_delivery_canonical"), "blocked", "External positioning/intermarket/tick data unavailable"),
    (("mentorship", "core content", "2022 content", "lecture", "month 1 notes", "month 2 notes", "month 3 notes", "month 4 notes", "month 5 notes", "month 6 notes", "month 7 notes", "month 8 notes", "month 9 notes", "month 10 notes", "month 11 notes", "month 12 notes", "ict bible", "bootcamp", "charter", "course", "compendium", "playbook"), ("order_block", "fvg_retest", "mss", "liquidity_sweep", "ote_retracement", "market_structure_component", "pd_arrays"), "course", "Multi-topic ICT course/notes covering core concepts"),
)


def _normalize_pdf_text(name: str) -> str:
    stem = Path(name).stem.lower()
    # Replace punctuation (including en-dash / em-dash / ampersand) with spaces.
    stem = re.sub(r"[^a-z0-9]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    return f" {stem} "


def _canonical_dedup_key(name: str) -> str:
    stem = Path(name).stem.lower()
    # Strip trailing copy markers like "(1)", "(2)", "copy", "final", "v2".
    stem = re.sub(r"\(\s*\d+\s*\)$", "", stem)
    stem = re.sub(r"[\s_\-]+(copy|dup|duplicate|final)$", "", stem)
    stem = re.sub(r"[^a-z0-9]+", "", stem)
    return stem


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def catalog_files(books_dir: Any) -> List[Dict[str, Any]]:
    """Map every PDF inside ``books_dir`` to catalog families and dispositions.

    Uses deterministic filename keyword matching plus exact-file (same size +
    SHA-256) and normalized-stem duplicate detection. Every PDF encountered is
    emitted as a dict row suitable for ``csv.DictWriter``.
    """
    root = Path(books_dir)
    if not root.exists() or not root.is_dir():
        return []

    pdfs = sorted(
        (p for p in root.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"),
        key=lambda p: (len(p.stem), p.relative_to(root).as_posix().lower()),
    )

    # Identify exact byte duplicates only when file sizes collide (fast I/O).
    size_groups: Dict[int, List[Path]] = defaultdict(list)
    sizes: Dict[Path, int] = {}
    for p in pdfs:
        try:
            sz = p.stat().st_size
        except OSError:
            sz = 0
        sizes[p] = sz
        if sz > 0:
            size_groups[sz].append(p)

    exact_dup_of: Dict[Path, str] = {}
    for sz, group in size_groups.items():
        if len(group) < 2:
            continue
        seen_hashes: Dict[str, Path] = {}
        for p in group:
            try:
                digest = _sha256_file(p)
            except OSError:
                continue
            if digest in seen_hashes:
                exact_dup_of[p] = seen_hashes[digest].name
            else:
                seen_hashes[digest] = p

    seen_stems: Dict[str, str] = {}
    rows: List[Dict[str, Any]] = []

    for p in pdfs:
        rel_path = p.relative_to(root).as_posix()
        norm_text = _normalize_pdf_text(p.name)
        dedup_key = _canonical_dedup_key(p.name)

        matched_families: List[str] = []
        dispositions: List[str] = []
        notes: List[str] = []

        for keywords, fam_slugs, disp, note in _BOOK_KEYWORD_RULES:
            if any(f" {kw.strip()} " in norm_text for kw in keywords):
                for s in fam_slugs:
                    if s not in matched_families:
                        matched_families.append(s)
                if disp not in dispositions:
                    dispositions.append(disp)
                if note not in notes:
                    notes.append(note)

        dup_target = exact_dup_of.get(p)
        if dup_target is None and dedup_key and dedup_key in seen_stems:
            dup_target = seen_stems[dedup_key]
        elif dedup_key:
            seen_stems[dedup_key] = p.name

        if dup_target is not None:
            disposition = "duplicate"
            status = "duplicate"
            notes.insert(0, f"Duplicate of {dup_target}")
        elif not matched_families and "overlay" not in dispositions:
            disposition = "reference"
            status = "reference"
            notes.append("Unmatched filename keyword; review manually as course/reference PDF")
        else:
            # Prefer specific strategy/overlay/blocked over generic 'course' only
            # when specific rules hit; keep 'course' for broad compendiums.
            if "course" in dispositions and len(dispositions) == 1:
                disposition = "course"
            elif "strategy" in dispositions:
                disposition = "strategy"
            elif "overlay" in dispositions:
                disposition = "overlay"
            elif "blocked" in dispositions:
                disposition = "blocked"
            else:
                disposition = "course"
            if disposition == "course":
                status = "course"
            elif not matched_families:
                status = "overlay"
            else:
                status = FAMILIES[matched_families[0]]["status"]

        styles_set: List[str] = []
        for s in matched_families:
            for st in FAMILIES[s]["styles"]:
                if st not in styles_set:
                    styles_set.append(st)

        rows.append(
            {
                "filename": p.name,
                "rel_path": rel_path,
                "size_bytes": int(sizes[p]),
                "disposition": disposition,
                "status": status,
                "primary_family": matched_families[0] if matched_families else "",
                "families": ";".join(matched_families),
                "styles": ";".join(styles_set),
                "duplicate_of": dup_target or "",
                "notes": " | ".join(notes),
            }
        )

    rows.sort(key=lambda r: r["rel_path"].lower())
    return rows


# ---------------------------------------------------------------------------
# Timeframe, calendar & validation helpers
# ---------------------------------------------------------------------------

def _normalize_tf(tf: str) -> str:
    s = str(tf).strip().lower()
    if s in ("1w", "w", "wk", "week", "weekly"):
        return "weekly"
    if s in ("1d", "d", "day", "daily", "eod"):
        return "delivery"
    if any(tok in s for tok in ("m", "h", "min", "intraday")) and s not in ("1mo", "mo", "month", "monthly"):
        return "intraday"
    # Fallback by inspecting explicit numeric suffixes
    if s in ("1", "3", "5", "10", "15", "30", "45", "60", "75", "120"):
        return "intraday"
    return "delivery"


def _normalize_minutes(minutes: Optional[np.ndarray], tf_mode: str, T: int) -> np.ndarray:
    """Return minute-of-day IST as int32 [T] (or -1 for non-intraday)."""
    if tf_mode != "intraday" or minutes is None:
        return np.full(T, -1, dtype=np.int32)
    m = np.asarray(minutes, dtype=np.int32)
    if m.shape[0] != T:
        raise ValueError(f"minutes length {m.shape[0]} != T ({T})")
    valid_m = m[m >= 0]
    if valid_m.size == 0:
        return np.full(T, -1, dtype=np.int32)
    mn = int(valid_m.min())
    mx = int(valid_m.max())
    # Detect HHMM encoding (e.g. 915..1530) where minutes part is always < 60
    # and values exceed 960 (16:00 in minute-of-day is 960, whereas NSE ends 15:30).
    if mx > 960 and bool(np.all((valid_m % 100) < 60)):
        out = np.where(m >= 0, (m // 100) * 60 + (m % 100), -1).astype(np.int32)
        return out
    # Detect minutes-since-open (0..375)
    if mn == 0 and mx <= 420 and np.unique(valid_m).size > 1:
        return np.where(m >= 0, m + 555, -1).astype(np.int32)
    return m.copy()


def _compute_session_and_week_ids(dates: np.ndarray, tf_mode: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly monotonic session_id, week_id, and bar_in_session."""
    d = np.asarray(dates, dtype=np.int64)
    T = d.shape[0]
    if T == 0:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty

    session_id = np.zeros(T, dtype=np.int32)
    bar_in_session = np.zeros(T, dtype=np.int32)
    if T > 1:
        is_new = d[1:] != d[:-1]
        session_id[1:] = np.cumsum(is_new, dtype=np.int32)
        # bar_in_session resets at each new session
        cur = 0
        for t in range(1, T):
            if is_new[t - 1]:
                cur = 0
            else:
                cur += 1
            bar_in_session[t] = cur

    # Compute ISO week ids for YYYYMMDD ints; fallback to 5-session buckets.
    uniq_dates, inv = np.unique(d, return_inverse=True)
    if uniq_dates.size > 0 and int(uniq_dates.min()) >= 19000101 and int(uniq_dates.max()) <= 29991231:
        try:
            iso_keys = np.empty(uniq_dates.size, dtype=np.int32)
            for idx, ymd in enumerate(uniq_dates):
                y = int(ymd // 10000)
                mo = int((ymd // 100) % 100)
                dy = int(ymd % 100)
                iy, iw, _ = _date(y, mo, dy).isocalendar()
                iso_keys[idx] = iy * 100 + iw
            bar_iso = iso_keys[inv]
            week_id = np.zeros(T, dtype=np.int32)
            if T > 1:
                week_id[1:] = np.cumsum(bar_iso[1:] != bar_iso[:-1], dtype=np.int32)
            if tf_mode == "weekly":
                week_id = np.arange(T, dtype=np.int32)
            return session_id, week_id, bar_in_session
        except ValueError:
            pass

    if tf_mode == "weekly":
        week_id = np.arange(T, dtype=np.int32)
    else:
        week_id = (session_id // 5).astype(np.int32)
    return session_id, week_id, bar_in_session


def _build_trade_start_mask(trade_start: Any, dates: np.ndarray, T: int, N: int) -> np.ndarray:
    """Resolve flexible trade_start spec into a bool mask of shape [T] or [T, N]."""
    if trade_start is None:
        return np.ones(T, dtype=bool)
    arr = np.asarray(trade_start)
    if arr.ndim == 0:
        val = int(arr.item())
        if val >= 19000101:
            return np.asarray(dates, dtype=np.int64) >= val
        idx = max(0, min(T, val))
        mask = np.zeros(T, dtype=bool)
        mask[idx:] = True
        return mask
    if arr.ndim == 1 and arr.shape[0] == T and arr.dtype == bool:
        return arr.copy()
    if arr.ndim == 1 and arr.shape[0] == N:
        t_idx = np.arange(T, dtype=np.int32)[:, None]
        if np.any(arr >= 19000101):
            d_col = np.asarray(dates, dtype=np.int64)[:, None]
            return d_col >= arr.astype(np.int64)[None, :]
        return t_idx >= arr.astype(np.int32)[None, :]
    if arr.ndim == 2 and arr.shape == (T, N):
        return arr.astype(bool)
    return np.ones(T, dtype=bool)


def _as_f32_2d(x: Any, name: str) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D [T, N], got shape {arr.shape}")
    if arr.dtype == np.float32:
        return arr
    return arr.astype(np.float32, copy=False)


def _as_f32_1d(x: Any, T: int, name: str) -> np.ndarray:
    if x is None:
        return np.full(T, np.nan, dtype=np.float32)
    arr = np.asarray(x)
    if arr.ndim != 1 or arr.shape[0] != T:
        raise ValueError(f"{name} must be 1D [{T}], got shape {arr.shape}")
    if arr.dtype == np.float32:
        return arr
    return arr.astype(np.float32, copy=False)


def _valid_ohlc_mask(
    o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: Optional[np.ndarray] = None
) -> np.ndarray:
    """Strict validity mask so missing or corrupt candles never act as bars."""
    fin = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    pos = (o > 0.0) & (h > 0.0) & (l > 0.0) & (c > 0.0)
    tol = np.float32(1e-5) * np.maximum(np.where(np.isfinite(h), h, np.float32(1.0)), np.float32(1.0))
    geom = (h >= l) & (h + tol >= np.maximum(o, c)) & (l - tol <= np.minimum(o, c))
    mask = fin & pos & geom
    if v is not None:
        mask &= ~(np.isfinite(v) & (v < 0.0))
    return mask


# ---------------------------------------------------------------------------
# Fast causal rolling & swing primitives (compact memory, pure NumPy)
# ---------------------------------------------------------------------------

def _chunk_slices(N: int, chunk: int = 256) -> Iterable[slice]:
    step = max(1, int(chunk))
    for j in range(0, N, step):
        yield slice(j, min(N, j + step))


def _compute_atr14_2d(
    h: np.ndarray, l: np.ndarray, c: np.ndarray, valid: np.ndarray, period: int = 14
) -> np.ndarray:
    """Causal Wilder ATR ignoring missing candles; NaN on invalid/early bars."""
    T, N = h.shape
    atr = np.full((T, N), np.nan, dtype=np.float32)
    last_c = np.full(N, np.nan, dtype=np.float32)
    cur_atr = np.full(N, np.nan, dtype=np.float32)
    cnt = np.zeros(N, dtype=np.int32)
    min_bars = np.int32(5)
    inv_p = np.float32(1.0 / float(period))

    for t in range(T):
        vm = valid[t]
        if not np.any(vm):
            continue
        ht = h[t]
        lt = l[t]
        ct = c[t]
        hl = np.where(vm, ht - lt, np.float32(0.0))
        has_prev = vm & np.isfinite(last_c)
        tr = hl.copy()
        if np.any(has_prev):
            pc = last_c[has_prev]
            gap_up = np.abs(ht[has_prev] - pc)
            gap_dn = np.abs(lt[has_prev] - pc)
            tr[has_prev] = np.maximum(hl[has_prev], np.maximum(gap_up, gap_dn))

        # First valid observation initializes cur_atr
        first_m = vm & (cnt == 0)
        if np.any(first_m):
            cur_atr[first_m] = tr[first_m]
            cnt[first_m] = 1

        upd_m = vm & (~first_m)
        if np.any(upd_m):
            cnt[upd_m] += 1
            # Smooth warmup alpha = 1 / min(cnt, period)
            alpha = np.maximum(inv_p, np.float32(1.0) / cnt[upd_m].astype(np.float32))
            cur_atr[upd_m] = (np.float32(1.0) - alpha) * cur_atr[upd_m] + alpha * tr[upd_m]

        ready = vm & (cnt >= min_bars)
        if np.any(ready):
            atr[t, ready] = cur_atr[ready]
        last_c[vm] = ct[vm]
    return atr


def _compute_atr14_1d(h: np.ndarray, l: np.ndarray, c: np.ndarray, valid: np.ndarray, period: int = 14) -> np.ndarray:
    res = _compute_atr14_2d(h[:, None], l[:, None], c[:, None], valid[:, None], period=period)
    return res[:, 0]


def _rolling_prev_max_min_count(
    h: np.ndarray,
    l: np.ndarray,
    valid: np.ndarray,
    window: int,
    min_valid: Optional[int] = None,
    chunk: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling max(h) and min(l) over [t-window, t-1].

    Excludes bar t itself. Requires at least ``min_valid`` valid bars inside
    the window; otherwise returns NaN so sparse/missing data cannot masquerade
    as a full rolling range.
    """
    T, N = h.shape
    w = max(1, int(window))
    mv = max(1, w // 2) if min_valid is None else max(1, int(min_valid))
    out_hi = np.full((T, N), np.nan, dtype=np.float32)
    out_lo = np.full((T, N), np.nan, dtype=np.float32)
    if T <= 1:
        return out_hi, out_lo

    neg_inf = np.float32(-np.inf)
    pos_inf = np.float32(np.inf)

    for sl in _chunk_slices(N, chunk):
        hc = h[:, sl]
        lc = l[:, sl]
        vc = valid[:, sl]
        ncols = hc.shape[1]

        # Prefix count of valid bars for exact window validity count in O(1)
        csum = np.zeros((T + 1, ncols), dtype=np.int32)
        csum[1:] = np.cumsum(vc, axis=0, dtype=np.int32)

        h_safe = np.where(vc, hc, neg_inf)
        l_safe = np.where(vc, lc, pos_inf)

        # Warmup rows 1..min(w, T-1): expanding over [0, t-1]
        for t in range(1, min(w, T)):
            cnt_t = csum[t]
            ok = cnt_t >= mv
            if np.any(ok):
                out_hi[t, sl][ok] = np.max(h_safe[:t, ok], axis=0)
                out_lo[t, sl][ok] = np.min(l_safe[:t, ok], axis=0)

        # Full windows t in [w, T-1] using sliding_window_view over [0..T-2]
        if T > w:
            hi_win = np.lib.stride_tricks.sliding_window_view(h_safe[:-1], w, axis=0)
            lo_win = np.lib.stride_tricks.sliding_window_view(l_safe[:-1], w, axis=0)
            hi_v = np.max(hi_win, axis=-1)
            lo_v = np.min(lo_win, axis=-1)
            cnt_v = csum[w:T] - csum[: T - w]
            ok = cnt_v >= mv
            out_hi[w:, sl] = np.where(ok, hi_v, np.nan)
            out_lo[w:, sl] = np.where(ok, lo_v, np.nan)

    return out_hi, out_lo


def _rolling_prev_max_min_sep(
    h: np.ndarray,
    l: np.ndarray,
    valid: np.ndarray,
    window: int,
    min_sep: int,
    min_valid: Optional[int] = None,
    chunk: int = 256,
) -> Tuple[np.ndarray, np.ndarray]:
    """Causal max(h) and min(l) over [t-window, t-min_sep] for aged extremes."""
    T, N = h.shape
    w = max(2, int(window))
    sep = max(1, int(min_sep))
    if T <= sep:
        return np.full((T, N), np.nan, dtype=np.float32), np.full((T, N), np.nan, dtype=np.float32)
    eff_w = max(1, w - sep + 1)
    hi_base, lo_base = _rolling_prev_max_min_count(
        h, l, valid, window=eff_w, min_valid=min_valid, chunk=chunk
    )
    if sep == 1:
        return hi_base, lo_base
    out_hi = np.full((T, N), np.nan, dtype=np.float32)
    out_lo = np.full((T, N), np.nan, dtype=np.float32)
    out_hi[sep:] = hi_base[1 : T - sep + 1]
    out_lo[sep:] = lo_base[1 : T - sep + 1]
    # Note: hi_base[k] covers [k-eff_w, k-1]; shifting so t maps to k = t - sep + 1
    # covers [t - sep + 1 - (w - sep + 1), t - sep] = [t - w, t - sep]. Strictly causal!
    return out_hi, out_lo


def _compute_swings_and_structure(
    h: np.ndarray, l: np.ndarray, c: np.ndarray, valid: np.ndarray, atr14: np.ndarray
) -> Dict[str, np.ndarray]:
    """Compute strictly causal 2L2R swings, ITH/ITL, ms_trend, and EQH/EQL.

    A pivot at p = t - 2 is confirmed ONLY at bar t, requiring all 5 bars
    [t-4, t-3, t-2, t-1, t] to be valid so missing candles never fabricate
    fake pivots.
    """
    T, N = h.shape
    sw_h_conf = np.zeros((T, N), dtype=bool)
    sw_l_conf = np.zeros((T, N), dtype=bool)

    if T >= 5:
        v5 = valid[:-4] & valid[1:-3] & valid[2:-2] & valid[3:-1] & valid[4:]
        h0, h1, h2, h3, h4 = h[:-4], h[1:-3], h[2:-2], h[3:-1], h[4:]
        l0, l1, l2, l3, l4 = l[:-4], l[1:-3], l[2:-2], l[3:-1], l[4:]
        # >= left and > right fires once at the rightmost bar of a flat top/bottom.
        sw_h_conf[4:] = v5 & (h2 >= h0) & (h2 >= h1) & (h2 > h3) & (h2 > h4)
        sw_l_conf[4:] = v5 & (l2 <= l0) & (l2 <= l1) & (l2 < l3) & (l2 < l4)

    last_sw_h = np.full((T, N), np.nan, dtype=np.float32)
    prev_sw_h = np.full((T, N), np.nan, dtype=np.float32)
    last_sw_l = np.full((T, N), np.nan, dtype=np.float32)
    prev_sw_l = np.full((T, N), np.nan, dtype=np.float32)
    last_sw_h_bar = np.full((T, N), -1, dtype=np.int16)
    last_sw_l_bar = np.full((T, N), -1, dtype=np.int16)
    last_ith = np.full((T, N), np.nan, dtype=np.float32)
    last_itl = np.full((T, N), np.nan, dtype=np.float32)
    ms_trend = np.zeros((T, N), dtype=np.int8)
    eqh = np.zeros((T, N), dtype=bool)
    eql = np.zeros((T, N), dtype=bool)

    cur_lh = np.full(N, np.nan, dtype=np.float32)
    cur_ph = np.full(N, np.nan, dtype=np.float32)
    cur_ll = np.full(N, np.nan, dtype=np.float32)
    cur_pl = np.full(N, np.nan, dtype=np.float32)
    cur_lh_b = np.full(N, -1, dtype=np.int16)
    cur_ph_b = np.full(N, -1, dtype=np.int16)
    cur_ll_b = np.full(N, -1, dtype=np.int16)
    cur_pl_b = np.full(N, -1, dtype=np.int16)

    # Track 3 consecutive swing highs/lows for causal ITH / ITL confirmation.
    sh_2 = np.full(N, np.nan, dtype=np.float32)  # oldest of 3
    sh_1 = np.full(N, np.nan, dtype=np.float32)  # middle
    sh_0 = np.full(N, np.nan, dtype=np.float32)  # newest
    sl_2 = np.full(N, np.nan, dtype=np.float32)
    sl_1 = np.full(N, np.nan, dtype=np.float32)
    sl_0 = np.full(N, np.nan, dtype=np.float32)
    cur_ith = np.full(N, np.nan, dtype=np.float32)
    cur_itl = np.full(N, np.nan, dtype=np.float32)
    cur_tr = np.zeros(N, dtype=np.int8)
    cur_eqh = np.zeros(N, dtype=bool)
    cur_eql = np.zeros(N, dtype=bool)

    eq_mult = np.float32(0.25)

    for t in range(T):
        nh = sw_h_conf[t]
        if np.any(nh):
            piv_val = h[t - 2, nh]
            piv_b = np.int16(min(t - 2, 32767))
            cur_ph[nh] = cur_lh[nh]
            cur_ph_b[nh] = cur_lh_b[nh]
            cur_lh[nh] = piv_val
            cur_lh_b[nh] = piv_b
            sh_2[nh] = sh_1[nh]
            sh_1[nh] = sh_0[nh]
            sh_0[nh] = piv_val
            is_ith = (
                np.isfinite(sh_2[nh])
                & np.isfinite(sh_1[nh])
                & (sh_1[nh] >= sh_2[nh])
                & (sh_1[nh] > sh_0[nh])
            )
            if np.any(is_ith):
                idx_ith = np.flatnonzero(nh)[is_ith]
                cur_ith[idx_ith] = sh_1[idx_ith]

        nl = sw_l_conf[t]
        if np.any(nl):
            piv_val = l[t - 2, nl]
            piv_b = np.int16(min(t - 2, 32767))
            cur_pl[nl] = cur_ll[nl]
            cur_pl_b[nl] = cur_ll_b[nl]
            cur_ll[nl] = piv_val
            cur_ll_b[nl] = piv_b
            sl_2[nl] = sl_1[nl]
            sl_1[nl] = sl_0[nl]
            sl_0[nl] = piv_val
            is_itl = (
                np.isfinite(sl_2[nl])
                & np.isfinite(sl_1[nl])
                & (sl_1[nl] <= sl_2[nl])
                & (sl_1[nl] < sl_0[nl])
            )
            if np.any(is_itl):
                idx_itl = np.flatnonzero(nl)[is_itl]
                cur_itl[idx_itl] = sl_1[idx_itl]

        # Update EQH / EQL flags using current causal ATR14
        at = atr14[t]
        has_at = np.isfinite(at) & (at > 0.0)
        if np.any(nh):
            cur_eqh[nh] = (
                has_at[nh]
                & np.isfinite(cur_ph[nh])
                & ((cur_lh_b[nh] - cur_ph_b[nh]) >= 3)
                & (np.abs(cur_lh[nh] - cur_ph[nh]) <= eq_mult * at[nh])
            )
        if np.any(nl):
            cur_eql[nl] = (
                has_at[nl]
                & np.isfinite(cur_pl[nl])
                & ((cur_ll_b[nl] - cur_pl_b[nl]) >= 3)
                & (np.abs(cur_ll[nl] - cur_pl[nl]) <= eq_mult * at[nl])
            )

        # Update BOS/MSS structural trend on valid closes strictly past confirmed swings
        vm = valid[t]
        if np.any(vm):
            ct = c[t]
            brk_up = vm & np.isfinite(cur_lh) & (ct > cur_lh)
            brk_dn = vm & np.isfinite(cur_ll) & (ct < cur_ll)
            # If both somehow broken on massive outside bar, use bar direction
            both = brk_up & brk_dn
            if np.any(both):
                mid = np.float32(0.5) * (h[t] + l[t])
                brk_up = brk_up & (~both | (ct >= mid))
                brk_dn = brk_dn & (~both | (ct < mid))
            cur_tr[brk_up] = 1
            cur_tr[brk_dn] = -1

        last_sw_h[t] = cur_lh
        prev_sw_h[t] = cur_ph
        last_sw_l[t] = cur_ll
        prev_sw_l[t] = cur_pl
        last_sw_h_bar[t] = cur_lh_b
        last_sw_l_bar[t] = cur_ll_b
        last_ith[t] = cur_ith
        last_itl[t] = cur_itl
        ms_trend[t] = cur_tr
        eqh[t] = cur_eqh
        eql[t] = cur_eql

    return {
        "sw_h_conf": sw_h_conf,
        "sw_l_conf": sw_l_conf,
        "last_sw_h": last_sw_h,
        "prev_sw_h": prev_sw_h,
        "last_sw_l": last_sw_l,
        "prev_sw_l": prev_sw_l,
        "last_sw_h_bar": last_sw_h_bar,
        "last_sw_l_bar": last_sw_l_bar,
        "last_ith": last_ith,
        "last_itl": last_itl,
        "ms_trend": ms_trend,
        "eqh": eqh,
        "eql": eql,
    }


def _compute_group_ohlc(
    o: np.ndarray,
    h: np.ndarray,
    l: np.ndarray,
    c: np.ndarray,
    valid: np.ndarray,
    group_id: np.ndarray,
    need_running: bool = False,
    need_prev2_bias: bool = False,
) -> Dict[str, np.ndarray]:
    """Strictly causal running & immediately-prior completed group OHLC.

    If a symbol had NO valid candle in group ``g - 1``, ``prev_h/l/c`` stay
    NaN during group ``g`` (older groups never masquerade as the prior one).
    """
    T, N = h.shape
    prev_h = np.full((T, N), np.nan, dtype=np.float32)
    prev_l = np.full((T, N), np.nan, dtype=np.float32)
    prev_c = np.full((T, N), np.nan, dtype=np.float32)
    run_o = np.full((T, N), np.nan, dtype=np.float32) if need_running else None
    run_h = np.full((T, N), np.nan, dtype=np.float32) if need_running else None
    run_l = np.full((T, N), np.nan, dtype=np.float32) if need_running else None
    daily_bias = np.zeros((T, N), dtype=np.int8) if need_prev2_bias else None

    cur_g = -1
    cur_o = np.full(N, np.nan, dtype=np.float32)
    cur_h = np.full(N, np.nan, dtype=np.float32)
    cur_l = np.full(N, np.nan, dtype=np.float32)
    cur_c = np.full(N, np.nan, dtype=np.float32)
    cur_has = np.zeros(N, dtype=bool)

    p1_g = np.full(N, -999, dtype=np.int32)
    p1_h = np.full(N, np.nan, dtype=np.float32)
    p1_l = np.full(N, np.nan, dtype=np.float32)
    p1_c = np.full(N, np.nan, dtype=np.float32)

    p2_g = np.full(N, -999, dtype=np.int32)
    p2_h = np.full(N, np.nan, dtype=np.float32)
    p2_l = np.full(N, np.nan, dtype=np.float32)

    cur_ph = np.full(N, np.nan, dtype=np.float32)
    cur_pl = np.full(N, np.nan, dtype=np.float32)
    cur_pc = np.full(N, np.nan, dtype=np.float32)
    cur_bias = np.zeros(N, dtype=np.int8)

    for t in range(T):
        g = int(group_id[t])
        if g != cur_g:
            if cur_g >= 0:
                # Shift completed group cur_g into p1, and old p1 into p2
                if np.any(cur_has):
                    p2_g[cur_has] = p1_g[cur_has]
                    p2_h[cur_has] = p1_h[cur_has]
                    p2_l[cur_has] = p1_l[cur_has]

                    p1_g[cur_has] = cur_g
                    p1_h[cur_has] = cur_h[cur_has]
                    p1_l[cur_has] = cur_l[cur_has]
                    p1_c[cur_has] = cur_c[cur_has]

                cur_o.fill(np.nan)
                cur_h.fill(np.nan)
                cur_l.fill(np.nan)
                cur_c.fill(np.nan)
                cur_has.fill(False)

            # Strictly require immediately prior group (g - 1)
            ok_p1 = p1_g == (g - 1)
            cur_ph = np.where(ok_p1, p1_h, np.nan).astype(np.float32)
            cur_pl = np.where(ok_p1, p1_l, np.nan).astype(np.float32)
            cur_pc = np.where(ok_p1, p1_c, np.nan).astype(np.float32)

            if need_prev2_bias:
                cur_bias.fill(0)
                ok_both = ok_p1 & (p2_g == (g - 2))
                if np.any(ok_both):
                    h1, l1, c1 = p1_h[ok_both], p1_l[ok_both], p1_c[ok_both]
                    h2, l2 = p2_h[ok_both], p2_l[ok_both]
                    mid2 = np.float32(0.5) * (h2 + l2)
                    bull = ((l1 < l2) & (c1 > l2)) | (c1 > h2)
                    bear = ((h1 > h2) & (c1 < h2)) | (c1 < l2)
                    both_b = bull & bear
                    b_val = np.zeros(h1.shape, dtype=np.int8)
                    b_val[bull & ~both_b] = 1
                    b_val[bear & ~both_b] = -1
                    b_val[both_b & (c1 > mid2)] = 1
                    b_val[both_b & (c1 < mid2)] = -1
                    cur_bias[ok_both] = b_val

            cur_g = g

        # Update running group stats strictly up to bar t
        vm = valid[t]
        if np.any(vm):
            first = vm & (~cur_has)
            if np.any(first):
                cur_o[first] = o[t, first]
                cur_h[first] = h[t, first]
                cur_l[first] = l[t, first]
                cur_c[first] = c[t, first]
                cur_has[first] = True
            upd = vm & (~first)
            if np.any(upd):
                cur_h[upd] = np.maximum(cur_h[upd], h[t, upd])
                cur_l[upd] = np.minimum(cur_l[upd], l[t, upd])
                cur_c[upd] = c[t, upd]

        prev_h[t] = cur_ph
        prev_l[t] = cur_pl
        prev_c[t] = cur_pc
        if need_running:
            run_o[t] = cur_o
            run_h[t] = cur_h
            run_l[t] = cur_l
        if need_prev2_bias:
            daily_bias[t] = cur_bias

    out: Dict[str, np.ndarray] = {
        "prev_h": prev_h,
        "prev_l": prev_l,
        "prev_c": prev_c,
    }
    if need_running:
        out["run_o"] = run_o
        out["run_h"] = run_h
        out["run_l"] = run_l
    if need_prev2_bias:
        out["daily_bias"] = daily_bias
    return out


# ---------------------------------------------------------------------------
# Public overlay helpers
# ---------------------------------------------------------------------------

def sd_projection_levels(
    leg_lo: np.ndarray, leg_hi: np.ndarray, direction: np.ndarray
) -> Dict[str, np.ndarray]:
    """Compute causal ICT standard-deviation target projections from a leg.

    Returns dict keyed by ``'-1.0'``, ``'-2.0'``, ``'-2.5'``, ``'-4.0'``.
    Uses no future prices: callers supply the completed manipulation/dealing leg
    ``(leg_lo, leg_hi)`` and direction (``+1`` long, ``-1`` short).
    """
    lo = np.asarray(leg_lo, dtype=np.float32)
    hi = np.asarray(leg_hi, dtype=np.float32)
    d = np.asarray(direction, dtype=np.int8)
    span = np.where((hi > lo) & np.isfinite(hi) & np.isfinite(lo), hi - lo, np.nan).astype(np.float32)
    out: Dict[str, np.ndarray] = {}
    for mult in (1.0, 2.0, 2.5, 4.0):
        m = np.float32(mult)
        lvl = np.full(span.shape, np.nan, dtype=np.float32)
        lvl = np.where(d == 1, hi + m * span, lvl)
        lvl = np.where(d == -1, lo - m * span, lvl)
        out[f"-{mult:.1f}"] = lvl.astype(np.float32)
    return out


def compute_pd_arrays(features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Derive causal dealing-range PD array components on demand."""
    c = features["c"]
    sw_l = features["last_sw_l"]
    sw_h = features["last_sw_h"]
    ok = features["valid"] & np.isfinite(sw_l) & np.isfinite(sw_h) & (sw_h > sw_l)
    eq = np.where(ok, np.float32(0.5) * (sw_l + sw_h), np.nan).astype(np.float32)
    pos = np.where(ok, (c - sw_l) / np.where(ok, sw_h - sw_l, np.float32(1.0)), np.nan).astype(np.float32)
    return {
        "dr_lo": np.where(ok, sw_l, np.nan).astype(np.float32),
        "dr_hi": np.where(ok, sw_h, np.nan).astype(np.float32),
        "equilibrium": eq,
        "dr_position": pos,
        "in_discount": ok & (c < eq),
        "in_premium": ok & (c > eq),
    }


def classify_liquidity_resistance(features: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Classify low-resistance pools (EQH/EQL) vs high-resistance barriers."""
    eqh = features["eqh"]
    eql = features["eql"]
    trend = features["ms_trend"]
    lrlr_bull = eqh & (trend == 1)
    lrlr_bear = eql & (trend == -1)
    hrlr_bull = (trend == 1) & (~eqh)
    hrlr_bear = (trend == -1) & (~eql)
    return {
        "lrlr_bull": lrlr_bull,
        "lrlr_bear": lrlr_bear,
        "hrlr_bull": hrlr_bull,
        "hrlr_bear": hrlr_bear,
    }


# ---------------------------------------------------------------------------
# Feature builder
# ---------------------------------------------------------------------------

def build_features(panel: Dict[str, Any], tf: str) -> Dict[str, Any]:
    """Precalculate compact causal features for all strategies.

    Expected ``panel`` keys: ``o, h, l, c, v`` ([T, N] float32), ``dates`` ([T]
    int), ``minutes`` ([T] int), ``trade_start``, ``symbols``,
    ``prior_turnover``, ``age``, and aligned ``bench_o, bench_h, bench_l,
    bench_c`` ([T] NIFTYBEES).
    """
    required = ("o", "h", "l", "c", "v", "dates", "minutes", "bench_o", "bench_h", "bench_l", "bench_c")
    for k in required:
        if k not in panel:
            raise KeyError(f"panel missing required key: {k!r}")

    o = _as_f32_2d(panel["o"], "o")
    h = _as_f32_2d(panel["h"], "h")
    l = _as_f32_2d(panel["l"], "l")
    c = _as_f32_2d(panel["c"], "c")
    v = _as_f32_2d(panel["v"], "v")
    T, N = c.shape
    if o.shape != (T, N) or h.shape != (T, N) or l.shape != (T, N) or v.shape != (T, N):
        raise ValueError("o, h, l, c, v must all share shape [T, N]")

    dates = np.asarray(panel["dates"], dtype=np.int64)
    if dates.shape[0] != T:
        raise ValueError(f"dates length {dates.shape[0]} != T ({T})")

    tf_mode = _normalize_tf(tf)
    is_intraday = tf_mode == "intraday"
    minute_of_day = _normalize_minutes(panel["minutes"], tf_mode, T)
    session_id, week_id, bar_in_session = _compute_session_and_week_ids(dates, tf_mode)
    trade_start_mask = _build_trade_start_mask(panel.get("trade_start"), dates, T, N)

    valid = _valid_ohlc_mask(o, h, l, c, v)

    # Same-session continuity masks (intraday FVGs stay strictly within-day).
    same_day_prev1 = np.zeros(T, dtype=bool)
    same_day_prev2 = np.zeros(T, dtype=bool)
    if T >= 2:
        same_day_prev1[1:] = (session_id[1:] == session_id[:-1]) if is_intraday else True
    if T >= 3:
        same_day_prev2[2:] = (session_id[2:] == session_id[:-2]) if is_intraday else True

    # Compact causal ATR14
    atr14 = _compute_atr14_2d(h, l, c, valid, period=14)

    # Strictly causal 2L2R swings + ITH/ITL + ms_trend + EQH/EQL
    sw = _compute_swings_and_structure(h, l, c, valid, atr14)

    # 3-candle wick-gap FVG (within-day for intraday; bull/bear mutually exclusive)
    bull_fvg = np.zeros((T, N), dtype=bool)
    bear_fvg = np.zeros((T, N), dtype=bool)
    fvg_lo = np.full((T, N), np.nan, dtype=np.float32)
    fvg_hi = np.full((T, N), np.nan, dtype=np.float32)
    if T >= 3:
        v3 = valid[:-2] & valid[1:-1] & valid[2:] & same_day_prev2[2:, None]
        bf = v3 & (l[2:] > h[:-2])
        sf = v3 & (h[2:] < l[:-2])
        bull_fvg[2:] = bf
        bear_fvg[2:] = sf
        # Populate shared float32 arrays (bull & bear cannot coincide at same bar)
        lo_slice = fvg_lo[2:]
        hi_slice = fvg_hi[2:]
        np.copyto(lo_slice, h[:-2], where=bf)
        np.copyto(hi_slice, l[2:], where=bf)
        np.copyto(lo_slice, h[2:], where=sf)
        np.copyto(hi_slice, l[:-2], where=sf)

    # Prior-session OHLC + 2-completed-session daily bias (+ running session OHLC for intraday)
    sess_stats = _compute_group_ohlc(
        o, h, l, c, valid, session_id, need_running=is_intraday, need_prev2_bias=True
    )

    # Prior-week OHLC (skip duplicate computation when tf_mode == 'weekly')
    if tf_mode == "weekly":
        prev_week_h = sess_stats["prev_h"]
        prev_week_l = sess_stats["prev_l"]
        prev_week_c = sess_stats["prev_c"]
    else:
        wk_stats = _compute_group_ohlc(
            o, h, l, c, valid, week_id, need_running=False, need_prev2_bias=False
        )
        prev_week_h = wk_stats["prev_h"]
        prev_week_l = wk_stats["prev_l"]
        prev_week_c = wk_stats["prev_c"]

    # Aligned NIFTYBEES benchmark features (1D [T], negligible RAM)
    bo = _as_f32_1d(panel["bench_o"], T, "bench_o")
    bh = _as_f32_1d(panel["bench_h"], T, "bench_h")
    bl = _as_f32_1d(panel["bench_l"], T, "bench_l")
    bc = _as_f32_1d(panel["bench_c"], T, "bench_c")
    b_valid = _valid_ohlc_mask(bo, bh, bl, bc)
    b_atr14 = _compute_atr14_1d(bh, bl, bc, b_valid, period=14)
    b_sw = _compute_swings_and_structure(
        bh[:, None], bl[:, None], bc[:, None], b_valid[:, None], b_atr14[:, None]
    )

    features: Dict[str, Any] = {
        # Metadata
        "tf": str(tf),
        "tf_mode": tf_mode,
        "is_intraday": is_intraday,
        "shape": (T, N),
        "dates": dates,
        "minute_of_day": minute_of_day,
        "session_id": session_id,
        "week_id": week_id,
        "bar_in_session": bar_in_session,
        "same_day_prev1": same_day_prev1,
        "same_day_prev2": same_day_prev2,
        "trade_start_mask": trade_start_mask,
        "symbols": panel.get("symbols"),
        # Referenced raw OHLCV (no copy if already float32)
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "valid": valid,
        "atr14": atr14,
        # Swings & structure
        "sw_h_conf": sw["sw_h_conf"],
        "sw_l_conf": sw["sw_l_conf"],
        "last_sw_h": sw["last_sw_h"],
        "prev_sw_h": sw["prev_sw_h"],
        "last_sw_l": sw["last_sw_l"],
        "prev_sw_l": sw["prev_sw_l"],
        "last_sw_h_bar": sw["last_sw_h_bar"],
        "last_sw_l_bar": sw["last_sw_l_bar"],
        "last_ith": sw["last_ith"],
        "last_itl": sw["last_itl"],
        "ms_trend": sw["ms_trend"],
        "eqh": sw["eqh"],
        "eql": sw["eql"],
        # FVG
        "bull_fvg": bull_fvg,
        "bear_fvg": bear_fvg,
        "fvg_lo": fvg_lo,
        "fvg_hi": fvg_hi,
        # Sessions & bias
        "prev_sess_h": sess_stats["prev_h"],
        "prev_sess_l": sess_stats["prev_l"],
        "prev_sess_c": sess_stats["prev_c"],
        "daily_bias": sess_stats["daily_bias"],
        "prev_week_h": prev_week_h,
        "prev_week_l": prev_week_l,
        "prev_week_c": prev_week_c,
        # Benchmark NIFTYBEES 1D
        "bench_o": bo,
        "bench_h": bh,
        "bench_l": bl,
        "bench_c": bc,
        "bench_valid": b_valid,
        "bench_atr14": b_atr14,
        "bench_last_sw_h": b_sw["last_sw_h"][:, 0],
        "bench_prev_sw_h": b_sw["prev_sw_h"][:, 0],
        "bench_last_sw_l": b_sw["last_sw_l"][:, 0],
        "bench_prev_sw_l": b_sw["prev_sw_l"][:, 0],
        "bench_sw_h_conf": b_sw["sw_h_conf"][:, 0],
        "bench_sw_l_conf": b_sw["sw_l_conf"][:, 0],
    }
    if is_intraday:
        features["sess_o"] = sess_stats["run_o"]
        features["sess_h"] = sess_stats["run_h"]
        features["sess_l"] = sess_stats["run_l"]
    return features


# ---------------------------------------------------------------------------
# Signal post-processing & shared causal helpers
# ---------------------------------------------------------------------------

def _empty_signal(T: int, N: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.zeros((T, N), dtype=np.int8),
        np.full((T, N), np.nan, dtype=np.float32),
        np.full((T, N), np.nan, dtype=np.float32),
    )


def _finalize_signal(
    side: np.ndarray,
    entry: np.ndarray,
    stop_anchor: np.ndarray,
    features: Dict[str, Any],
    entry_policy: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Enforce validity, trade_start, strict stop ordering, and compact dtypes."""
    valid = features["valid"]
    tsm = features["trade_start_mask"]
    s = np.asarray(side, dtype=np.int8)
    e = np.asarray(entry, dtype=np.float32)
    st = np.asarray(stop_anchor, dtype=np.float32)

    allowed = valid & (tsm[:, None] if tsm.ndim == 1 else tsm)
    s = np.where(allowed, s, np.int8(0)).astype(np.int8)

    ok_nums = np.isfinite(e) & np.isfinite(st) & (e > 0.0) & (st > 0.0)
    eps = np.float32(1e-6) * np.maximum(np.where(np.isfinite(e), e, np.float32(1.0)), np.float32(1.0))
    long_ok = (s == 1) & ok_nums & (st + eps < e)
    short_ok = (s == -1) & ok_nums & (st > e + eps)

    # For resting limit orders (entry_policy == 0), ensure pullback limit lies on
    # the resting side of current close (<= c for long, >= c for short).
    if entry_policy == 0:
        c = features["c"]
        c_tol = np.float32(1e-5) * np.maximum(c, np.float32(1.0))
        long_ok &= e <= c + c_tol
        short_ok &= e >= c - c_tol

    s_out = np.zeros(s.shape, dtype=np.int8)
    s_out[long_ok] = 1
    s_out[short_ok] = -1

    active = s_out != 0
    e_out = np.where(active, e, np.nan).astype(np.float32)
    st_out = np.where(active, st, np.nan).astype(np.float32)
    return s_out, e_out, st_out, int(entry_policy)


def _body_metrics(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    body = np.abs(c - o).astype(np.float32)
    rng = np.maximum(h - l, np.float32(0.0)).astype(np.float32)
    bull = c > o
    bear = c < o
    return body, rng, bull, bear


def _resolve_conflict(
    long_cond: np.ndarray,
    short_cond: np.ndarray,
    long_e: np.ndarray,
    short_e: np.ndarray,
    long_st: np.ndarray,
    short_st: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Emit unambiguous non-overlapping sides (suppress rare simultaneous hits)."""
    only_l = long_cond & (~short_cond)
    only_s = short_cond & (~long_cond)
    side = np.zeros(long_cond.shape, dtype=np.int8)
    side[only_l] = 1
    side[only_s] = -1
    entry = np.full(long_cond.shape, np.nan, dtype=np.float32)
    stop = np.full(long_cond.shape, np.nan, dtype=np.float32)
    entry[only_l] = long_e[only_l]
    entry[only_s] = short_e[only_s]
    stop[only_l] = long_st[only_l]
    stop[only_s] = short_st[only_s]
    return side, entry, stop


def _compute_week_open_running(features: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute week-to-date running (week_o, week_h, week_l, day_in_week)."""
    o, h, l, valid = features["o"], features["h"], features["l"], features["valid"]
    week_id = features["week_id"]
    sess_id = features["session_id"]
    T, N = h.shape
    wo = np.full((T, N), np.nan, dtype=np.float32)
    wh = np.full((T, N), np.nan, dtype=np.float32)
    wl = np.full((T, N), np.nan, dtype=np.float32)
    diw = np.zeros(T, dtype=np.int32)

    cur_w = -1
    cur_s = -1
    d_cnt = -1
    co = np.full(N, np.nan, dtype=np.float32)
    ch = np.full(N, np.nan, dtype=np.float32)
    cl = np.full(N, np.nan, dtype=np.float32)
    has = np.zeros(N, dtype=bool)
    for t in range(T):
        w = int(week_id[t])
        s = int(sess_id[t])
        if w != cur_w:
            cur_w = w
            cur_s = s
            d_cnt = 0
            co.fill(np.nan)
            ch.fill(np.nan)
            cl.fill(np.nan)
            has.fill(False)
        elif s != cur_s:
            cur_s = s
            d_cnt += 1
        diw[t] = d_cnt
        vm = valid[t]
        if np.any(vm):
            f = vm & (~has)
            if np.any(f):
                co[f] = o[t, f]
                ch[f] = h[t, f]
                cl[f] = l[t, f]
                has[f] = True
            u = vm & (~f)
            if np.any(u):
                ch[u] = np.maximum(ch[u], h[t, u])
                cl[u] = np.minimum(cl[u], l[t, u])
        wo[t] = co
        wh[t] = ch
        wl[t] = cl
    return wo, wh, wl, diw


# ---------------------------------------------------------------------------
# Strategy implementations (37 executable families)
# ---------------------------------------------------------------------------

def _sig_ctrl_raw_ob(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    k_disp = (1.0, 1.5, 0.7)[profile]
    use_mt = profile == 1
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    body = np.abs(c - o)
    is_bull_disp = v & np.isfinite(atr) & (c > o) & (body >= np.float32(k_disp) * atr)
    is_bear_disp = v & np.isfinite(atr) & (c < o) & (body >= np.float32(k_disp) * atr)

    # Last opposite candle 1-3 bars back (all bars between valid)
    for t in range(3, T):
        bd = is_bull_disp[t]
        if np.any(bd):
            idx = np.flatnonzero(bd)
            for lag in (1, 2, 3):
                if idx.size == 0:
                    break
                p = t - lag
                ok_p = v[p, idx] & (c[p, idx] < o[p, idx]) & (c[t, idx] > h[p, idx])
                hit = idx[ok_p]
                if hit.size:
                    side[t, hit] = 1
                    e_px = np.float32(0.5) * (o[p, hit] + c[p, hit]) if use_mt else o[p, hit]
                    entry[t, hit] = e_px
                    stop[t, hit] = l[p, hit]
                idx = idx[~ok_p]
        sd = is_bear_disp[t]
        if np.any(sd):
            idx = np.flatnonzero(sd)
            for lag in (1, 2, 3):
                if idx.size == 0:
                    break
                p = t - lag
                ok_p = v[p, idx] & (c[p, idx] > o[p, idx]) & (c[t, idx] < l[p, idx])
                hit = idx[ok_p]
                if hit.size:
                    # Do not overwrite rare conflict
                    free = side[t, hit] == 0
                    h2 = hit[free]
                    if h2.size:
                        side[t, h2] = -1
                        e_px = np.float32(0.5) * (o[p, h2] + c[p, h2]) if use_mt else o[p, h2]
                        entry[t, h2] = e_px
                        stop[t, h2] = h[p, h2]
                idx = idx[~ok_p]
    return side, entry, stop


def _sig_ctrl_range_breakout(f: Dict[str, Any], profile: int):
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    win = (20, 35, 12)[profile]
    buf = np.float32((0.10, 0.25, 0.0)[profile])
    r_hi, r_lo = _rolling_prev_max_min_count(h, l, v, win)
    T, N = c.shape
    long_c = np.zeros((T, N), dtype=bool)
    short_c = np.zeros((T, N), dtype=bool)
    long_st = np.full((T, N), np.nan, dtype=np.float32)
    short_st = np.full((T, N), np.nan, dtype=np.float32)

    if T >= 2:
        ok = v[1:] & np.isfinite(atr[1:]) & np.isfinite(r_hi[1:]) & np.isfinite(r_lo[1:])
        raw_l = ok & (c[1:] > r_hi[1:] + buf * atr[1:])
        raw_s = ok & (c[1:] < r_lo[1:] - buf * atr[1:])
        # Edge-triggered breakout transitions (previous bar was inside prior range)
        prev_in_hi = (~v[:-1]) | (~np.isfinite(r_hi[:-1])) | (c[:-1] <= r_hi[:-1] + buf * np.where(np.isfinite(atr[:-1]), atr[:-1], np.float32(0.0)))
        prev_in_lo = (~v[:-1]) | (~np.isfinite(r_lo[:-1])) | (c[:-1] >= r_lo[:-1] - buf * np.where(np.isfinite(atr[:-1]), atr[:-1], np.float32(0.0)))
        long_c[1:] = raw_l & prev_in_hi
        short_c[1:] = raw_s & prev_in_lo
        long_st[1:] = np.where(v[:-1], np.minimum(l[1:], l[:-1]), l[1:])
        short_st[1:] = np.where(v[:-1], np.maximum(h[1:], h[:-1]), h[1:])
    return _resolve_conflict(long_c, short_c, c, c, long_st, short_st)


def _sig_ctrl_range_breakout_pullback(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    win = (20, 30, 12)[profile]
    ext = np.float32((0.20, 0.40, 0.08)[profile])
    k_body = np.float32((0.60, 1.00, 0.35)[profile])
    r_hi, r_lo = _rolling_prev_max_min_count(h, l, v, win)
    T, N = c.shape
    long_c = np.zeros((T, N), dtype=bool)
    short_c = np.zeros((T, N), dtype=bool)
    long_st = np.full((T, N), np.nan, dtype=np.float32)
    short_st = np.full((T, N), np.nan, dtype=np.float32)
    body = np.abs(c - o)
    if T >= 3:
        ok = v[2:] & v[1:-1] & np.isfinite(atr[2:]) & np.isfinite(r_hi[2:]) & np.isfinite(r_lo[2:])
        raw_l = ok & (c[2:] > r_hi[2:] + ext * atr[2:]) & (c[1:-1] <= r_hi[2:]) & (body[2:] >= k_body * atr[2:])
        raw_s = ok & (c[2:] < r_lo[2:] - ext * atr[2:]) & (c[1:-1] >= r_lo[2:]) & (body[2:] >= k_body * atr[2:])
        long_c[2:] = raw_l
        short_c[2:] = raw_s
        l3 = np.minimum(l[2:], np.where(v[1:-1], l[1:-1], l[2:]))
        l3 = np.minimum(l3, np.where(v[:-2], l[:-2], l3))
        h3 = np.maximum(h[2:], np.where(v[1:-1], h[1:-1], h[2:]))
        h3 = np.maximum(h3, np.where(v[:-2], h[:-2], h3))
        long_st[2:] = l3
        short_st[2:] = h3
    return _resolve_conflict(long_c, short_c, r_hi, r_lo, long_st, short_st)


def _sig_order_block(f: Dict[str, Any], profile: int):
    """Filtered OB: displacement + FVG created + confirmed swing break."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    f_lo, f_hi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    k_disp = np.float32((1.20, 1.60, 0.85)[profile])
    min_fvg = np.float32((0.15, 0.30, 0.05)[profile])
    use_mt = profile == 1
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T < 5:
        return side, entry, stop

    body = np.abs(c - o)
    gap = f_hi - f_lo
    for t in range(4, T):
        # FVG completes at t; middle displacement candle is t-1; OB origin in [t-2, t-3, t-4]
        vm = v[t] & np.isfinite(atr[t]) & np.isfinite(atr[t - 1])
        b_ok = vm & bf[t] & (gap[t] >= min_fvg * atr[t]) & (c[t - 1] > o[t - 1]) & (body[t - 1] >= k_disp * atr[t - 1])
        b_ok &= np.isfinite(lsh[t - 1]) & (c[t] > lsh[t - 1])
        if np.any(b_ok):
            idx = np.flatnonzero(b_ok)
            for lag in (2, 3, 4):
                if idx.size == 0:
                    break
                p = t - lag
                hit_m = v[p, idx] & (c[p, idx] < o[p, idx]) & (h[p, idx] < c[t, idx])
                hit = idx[hit_m]
                if hit.size:
                    side[t, hit] = 1
                    e_px = np.float32(0.5) * (o[p, hit] + c[p, hit]) if use_mt else o[p, hit]
                    entry[t, hit] = e_px
                    stop[t, hit] = l[p, hit]
                idx = idx[~hit_m]

        s_ok = vm & sf[t] & (gap[t] >= min_fvg * atr[t]) & (c[t - 1] < o[t - 1]) & (body[t - 1] >= k_disp * atr[t - 1])
        s_ok &= np.isfinite(lsl[t - 1]) & (c[t] < lsl[t - 1])
        if np.any(s_ok):
            idx = np.flatnonzero(s_ok)
            for lag in (2, 3, 4):
                if idx.size == 0:
                    break
                p = t - lag
                hit_m = v[p, idx] & (c[p, idx] > o[p, idx]) & (l[p, idx] > c[t, idx])
                hit = idx[hit_m]
                if hit.size:
                    free = side[t, hit] == 0
                    h2 = hit[free]
                    if h2.size:
                        side[t, h2] = -1
                        e_px = np.float32(0.5) * (o[p, h2] + c[p, h2]) if use_mt else o[p, h2]
                        entry[t, h2] = e_px
                        stop[t, h2] = h[p, h2]
                idx = idx[~hit_m]
    return side, entry, stop


def _detect_breaker_events(f: Dict[str, Any], profile: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shared causal detector for Breaker Block and Unicorn."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    sw_hc, sw_lc = f["sw_h_conf"], f["sw_l_conf"]
    lsh, psh = f["last_sw_h"], f["prev_sw_h"]
    lsl, psl = f["last_sw_l"], f["prev_sw_l"]
    k_disp = np.float32((1.00, 1.40, 0.70)[profile])
    max_age = (40, 25, 60)[profile]
    sweep_buf = np.float32((0.0, 0.10, 0.0)[profile])

    T, N = c.shape
    bull_ev = np.zeros((T, N), dtype=bool)
    bear_ev = np.zeros((T, N), dtype=bool)
    b_lo = np.full((T, N), np.nan, dtype=np.float32)
    b_hi = np.full((T, N), np.nan, dtype=np.float32)
    s_lo = np.full((T, N), np.nan, dtype=np.float32)
    s_hi = np.full((T, N), np.nan, dtype=np.float32)

    # Active candidate state per symbol:
    # Bullish breaker candidate: swept below prev_sw_l, awaiting break above intermediate swing high.
    cand_b_lvl = np.full(N, np.nan, dtype=np.float32)
    cand_b_orig_lo = np.full(N, np.nan, dtype=np.float32)
    cand_b_age = np.full(N, 9999, dtype=np.int32)
    cand_b_active = np.zeros(N, dtype=bool)

    cand_s_lvl = np.full(N, np.nan, dtype=np.float32)
    cand_s_orig_hi = np.full(N, np.nan, dtype=np.float32)
    cand_s_age = np.full(N, 9999, dtype=np.int32)
    cand_s_active = np.zeros(N, dtype=bool)

    body = np.abs(c - o)
    for t in range(4, T):
        cand_b_age += 1
        cand_s_age += 1
        cand_b_active &= cand_b_age <= max_age
        cand_s_active &= cand_s_age <= max_age

        vm = v[t] & np.isfinite(atr[t])
        # Register confirmed sweep-low (bullish breaker setup)
        new_bl = sw_lc[t] & vm & np.isfinite(psl[t]) & np.isfinite(lsh[t]) & (lsl[t] < psl[t] - sweep_buf * atr[t])
        if np.any(new_bl):
            cand_b_lvl[new_bl] = lsh[t, new_bl]
            # Origin bar low at the intermediate swing high pivot if known
            pb = np.clip(f["last_sw_h_bar"][t, new_bl], 0, t - 1)
            idx_n = np.flatnonzero(new_bl)
            cand_b_orig_lo[idx_n] = np.minimum(l[pb, idx_n], lsh[t, idx_n] - np.float32(0.5) * atr[t, idx_n])
            cand_b_age[new_bl] = 0
            cand_b_active[new_bl] = True

        # Register confirmed sweep-high (bearish breaker setup)
        new_sh = sw_hc[t] & vm & np.isfinite(psh[t]) & np.isfinite(lsl[t]) & (lsh[t] > psh[t] + sweep_buf * atr[t])
        if np.any(new_sh):
            cand_s_lvl[new_sh] = lsl[t, new_sh]
            pb = np.clip(f["last_sw_l_bar"][t, new_sh], 0, t - 1)
            idx_n = np.flatnonzero(new_sh)
            cand_s_orig_hi[idx_n] = np.maximum(h[pb, idx_n], lsl[t, idx_n] + np.float32(0.5) * atr[t, idx_n])
            cand_s_age[new_sh] = 0
            cand_s_active[new_sh] = True

        # Trigger breaker break with displacement
        trig_b = cand_b_active & vm & (c[t] > cand_b_lvl) & (c[t] > o[t]) & (body[t] >= k_disp * atr[t])
        if np.any(trig_b):
            bull_ev[t, trig_b] = True
            b_hi[t, trig_b] = cand_b_lvl[trig_b]
            b_lo[t, trig_b] = cand_b_orig_lo[trig_b]
            cand_b_active[trig_b] = False

        trig_s = cand_s_active & vm & (c[t] < cand_s_lvl) & (c[t] < o[t]) & (body[t] >= k_disp * atr[t])
        if np.any(trig_s):
            bear_ev[t, trig_s] = True
            s_lo[t, trig_s] = cand_s_lvl[trig_s]
            s_hi[t, trig_s] = cand_s_orig_hi[trig_s]
            cand_s_active[trig_s] = False

    return bull_ev, bear_ev, b_lo, b_hi, s_lo, s_hi


def _sig_breaker_block(f: Dict[str, Any], profile: int):
    bull_ev, bear_ev, b_lo, b_hi, s_lo, s_hi = _detect_breaker_events(f, profile)
    return _resolve_conflict(bull_ev, bear_ev, b_hi, s_lo, b_lo, s_hi)


def _sig_mitigation_block(f: Dict[str, Any], profile: int):
    """Failed swing WITHOUT liquidity sweep (HL then BOS up / LH then BOS down)."""
    o, c, v, atr = f["o"], f["c"], f["valid"], f["atr14"]
    sw_hc, sw_lc = f["sw_h_conf"], f["sw_l_conf"]
    lsh, psh = f["last_sw_h"], f["prev_sw_h"]
    lsl, psl = f["last_sw_l"], f["prev_sw_l"]
    k_disp = np.float32((1.00, 1.40, 0.70)[profile])
    max_age = (50, 30, 70)[profile]
    min_hl_gap = np.float32((0.05, 0.20, 0.0)[profile])

    T, N = c.shape
    bull_ev = np.zeros((T, N), dtype=bool)
    bear_ev = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)

    cb_lvl = np.full(N, np.nan, dtype=np.float32)
    cb_st = np.full(N, np.nan, dtype=np.float32)
    cb_age = np.full(N, 9999, dtype=np.int32)
    cb_on = np.zeros(N, dtype=bool)

    cs_lvl = np.full(N, np.nan, dtype=np.float32)
    cs_st = np.full(N, np.nan, dtype=np.float32)
    cs_age = np.full(N, 9999, dtype=np.int32)
    cs_on = np.zeros(N, dtype=bool)

    body = np.abs(c - o)
    for t in range(4, T):
        cb_age += 1
        cs_age += 1
        cb_on &= cb_age <= max_age
        cs_on &= cs_age <= max_age

        vm = v[t] & np.isfinite(atr[t])
        # Higher low (explicitly did NOT sweep psl!)
        hl = sw_lc[t] & vm & np.isfinite(psl[t]) & np.isfinite(lsh[t]) & (lsl[t] > psl[t] + min_hl_gap * atr[t]) & (lsh[t] > lsl[t])
        if np.any(hl):
            cb_lvl[hl] = lsh[t, hl]
            cb_st[hl] = lsl[t, hl]
            cb_age[hl] = 0
            cb_on[hl] = True

        lh = sw_hc[t] & vm & np.isfinite(psh[t]) & np.isfinite(lsl[t]) & (lsh[t] < psh[t] - min_hl_gap * atr[t]) & (lsl[t] < lsh[t])
        if np.any(lh):
            cs_lvl[lh] = lsl[t, lh]
            cs_st[lh] = lsh[t, lh]
            cs_age[lh] = 0
            cs_on[lh] = True

        # Cancel if higher low / lower high subsequently fails
        cb_on &= ~(vm & (c[t] < cb_st))
        cs_on &= ~(vm & (c[t] > cs_st))

        tb = cb_on & vm & (c[t] > cb_lvl) & (c[t] > o[t]) & (body[t] >= k_disp * atr[t])
        if np.any(tb):
            bull_ev[t, tb] = True
            b_e[t, tb] = cb_lvl[tb]
            b_st[t, tb] = cb_st[tb]
            cb_on[tb] = False

        ts = cs_on & vm & (c[t] < cs_lvl) & (c[t] < o[t]) & (body[t] >= k_disp * atr[t])
        if np.any(ts):
            bear_ev[t, ts] = True
            s_e[t, ts] = cs_lvl[ts]
            s_st[t, ts] = cs_st[ts]
            cs_on[ts] = False

    return _resolve_conflict(bull_ev, bear_ev, b_e, s_e, b_st, s_st)


def _sig_rejection_block(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    wick_ratio = np.float32((0.55, 0.65, 0.45)[profile])
    min_rng = np.float32((1.00, 1.25, 0.75)[profile])
    win = (10, 16, 7)[profile]
    r_hi, r_lo = _rolling_prev_max_min_count(h, l, v, win)
    rng = np.maximum(h - l, np.float32(0.0))
    body_lo = np.minimum(o, c)
    body_hi = np.maximum(o, c)
    dn_wick = body_lo - l
    up_wick = h - body_hi
    ok = v & np.isfinite(atr) & np.isfinite(r_hi) & np.isfinite(r_lo) & (rng >= min_rng * atr) & (rng > 0.0)
    bull = ok & (l <= r_lo) & (dn_wick >= wick_ratio * rng) & (c >= l + np.float32(0.55) * rng)
    bear = ok & (h >= r_hi) & (up_wick >= wick_ratio * rng) & (c <= h - np.float32(0.55) * rng)
    return _resolve_conflict(bull, bear, body_lo, body_hi, l, h)


def _sig_propulsion_block(f: Dict[str, Any], profile: int):
    """Nested OB: recent opposite candle tags a prior active OB and launches."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lb = (30, 18, 45)[profile]
    k_disp = np.float32((0.90, 1.30, 0.65)[profile])
    use_mt = profile == 1
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T < 6:
        return side, entry, stop

    # Track last prior bullish/bearish OB zone per symbol
    ob_b_lo = np.full(N, np.nan, dtype=np.float32)
    ob_b_hi = np.full(N, np.nan, dtype=np.float32)
    ob_b_age = np.full(N, 9999, dtype=np.int32)
    ob_s_lo = np.full(N, np.nan, dtype=np.float32)
    ob_s_hi = np.full(N, np.nan, dtype=np.float32)
    ob_s_age = np.full(N, 9999, dtype=np.int32)

    body = np.abs(c - o)
    for t in range(3, T):
        ob_b_age += 1
        ob_s_age += 1
        vm = v[t] & v[t - 1] & np.isfinite(atr[t])
        # Check propulsion trigger against prior OB before registering new OB on bar t
        b_tag = (
            vm
            & (ob_b_age >= 3)
            & (ob_b_age <= lb)
            & np.isfinite(ob_b_lo)
            & (c[t - 1] < o[t - 1])
            & (l[t - 1] <= ob_b_hi)
            & (c[t - 1] >= ob_b_lo)
            & (c[t] > o[t])
            & (c[t] > h[t - 1])
            & (body[t] >= k_disp * atr[t])
        )
        s_tag = (
            vm
            & (ob_s_age >= 3)
            & (ob_s_age <= lb)
            & np.isfinite(ob_s_hi)
            & (c[t - 1] > o[t - 1])
            & (h[t - 1] >= ob_s_lo)
            & (c[t - 1] <= ob_s_hi)
            & (c[t] < o[t])
            & (c[t] < l[t - 1])
            & (body[t] >= k_disp * atr[t])
        )
        only_b = b_tag & (~s_tag)
        only_s = s_tag & (~b_tag)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = (
                np.float32(0.5) * (o[t - 1, only_b] + c[t - 1, only_b]) if use_mt else o[t - 1, only_b]
            )
            stop[t, only_b] = l[t - 1, only_b]
            ob_b_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = (
                np.float32(0.5) * (o[t - 1, only_s] + c[t - 1, only_s]) if use_mt else o[t - 1, only_s]
            )
            stop[t, only_s] = h[t - 1, only_s]
            ob_s_age[only_s] = 9999

        # Invalidate violated prior OBs
        ob_b_age[vm & np.isfinite(ob_b_lo) & (c[t] < ob_b_lo)] = 9999
        ob_s_age[vm & np.isfinite(ob_s_hi) & (c[t] > ob_s_hi)] = 9999

        # Register fresh base OBs (last opposite bar t-1 before displacement t)
        new_b = vm & (c[t - 1] < o[t - 1]) & (c[t] > o[t]) & (c[t] > h[t - 1]) & (body[t] >= np.float32(1.0) * atr[t])
        if np.any(new_b):
            ob_b_lo[new_b] = l[t - 1, new_b]
            ob_b_hi[new_b] = o[t - 1, new_b]
            ob_b_age[new_b] = 0
        new_s = vm & (c[t - 1] > o[t - 1]) & (c[t] < o[t]) & (c[t] < l[t - 1]) & (body[t] >= np.float32(1.0) * atr[t])
        if np.any(new_s):
            ob_s_lo[new_s] = o[t - 1, new_s]
            ob_s_hi[new_s] = h[t - 1, new_s]
            ob_s_age[new_s] = 0
    return side, entry, stop


def _sig_vacuum_block(f: Dict[str, Any], profile: int):
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    gap_atr = np.float32((0.40, 0.70, 0.25)[profile])
    use_ce = profile == 1
    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    if T >= 2:
        ok = v[1:] & v[:-1] & np.isfinite(atr[1:])
        mid = np.float32(0.5) * (h[1:] + l[1:])
        up_gap = l[1:] - h[:-1]
        dn_gap = l[:-1] - h[1:]
        bull[1:] = ok & (up_gap >= gap_atr * atr[1:]) & (c[1:] >= mid)
        bear[1:] = ok & (dn_gap >= gap_atr * atr[1:]) & (c[1:] <= mid)
        b_e[1:] = (np.float32(0.5) * (h[:-1] + l[1:])) if use_ce else l[1:]
        b_st[1:] = h[:-1]
        s_e[1:] = (np.float32(0.5) * (l[:-1] + h[1:])) if use_ce else h[1:]
        s_st[1:] = l[:-1]
    return _resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)


def _sig_balanced_price_range(f: Dict[str, Any], profile: int):
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    v, atr = f["valid"], f["atr14"]
    lb = (20, 12, 30)[profile]
    min_ov = np.float32((0.15, 0.30, 0.08)[profile])
    near_edge = profile == 2
    T, N = v.shape
    side, entry, stop = _empty_signal(T, N)

    prev_bf_lo = np.full(N, np.nan, dtype=np.float32)
    prev_bf_hi = np.full(N, np.nan, dtype=np.float32)
    prev_bf_age = np.full(N, 9999, dtype=np.int32)
    prev_sf_lo = np.full(N, np.nan, dtype=np.float32)
    prev_sf_hi = np.full(N, np.nan, dtype=np.float32)
    prev_sf_age = np.full(N, 9999, dtype=np.int32)

    for t in range(2, T):
        prev_bf_age += 1
        prev_sf_age += 1
        vm = v[t] & np.isfinite(atr[t])

        # New bullish FVG overlapping a recent bearish FVG -> bullish BPR
        nb = bf[t] & vm
        if np.any(nb):
            ov_lo = np.maximum(flo[t], prev_sf_lo)
            ov_hi = np.minimum(fhi[t], prev_sf_hi)
            hit = nb & (prev_sf_age <= lb) & np.isfinite(ov_lo) & ((ov_hi - ov_lo) >= min_ov * atr[t])
            if np.any(hit):
                side[t, hit] = 1
                entry[t, hit] = ov_hi[hit] if near_edge else np.float32(0.5) * (ov_lo[hit] + ov_hi[hit])
                stop[t, hit] = np.minimum(flo[t, hit], ov_lo[hit])
            prev_bf_lo[nb] = flo[t, nb]
            prev_bf_hi[nb] = fhi[t, nb]
            prev_bf_age[nb] = 0

        ns = sf[t] & vm
        if np.any(ns):
            ov_lo = np.maximum(flo[t], prev_bf_lo)
            ov_hi = np.minimum(fhi[t], prev_bf_hi)
            hit = ns & (prev_bf_age <= lb) & np.isfinite(ov_lo) & ((ov_hi - ov_lo) >= min_ov * atr[t])
            if np.any(hit):
                side[t, hit] = -1
                entry[t, hit] = ov_lo[hit] if near_edge else np.float32(0.5) * (ov_lo[hit] + ov_hi[hit])
                stop[t, hit] = np.maximum(fhi[t, hit], ov_hi[hit])
            prev_sf_lo[ns] = flo[t, ns]
            prev_sf_hi[ns] = fhi[t, ns]
            prev_sf_age[ns] = 0
    return side, entry, stop


def _sig_fvg_retest(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    min_gap = np.float32((0.20, 0.40, 0.10)[profile])
    mid_body = np.float32((0.80, 1.20, 0.50)[profile])
    fill_frac = np.float32((0.50, 0.62, 0.30)[profile])  # fraction deeper from near edge
    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    if T >= 3:
        gap = fhi - flo
        mbody = np.abs(c[1:-1] - o[1:-1])
        ok = v[2:] & np.isfinite(atr[2:]) & np.isfinite(atr[1:-1]) & (gap[2:] >= min_gap * atr[2:]) & (mbody >= mid_body * atr[1:-1])
        bull[2:] = ok & bf[2:]
        bear[2:] = ok & sf[2:]
        b_e[2:] = fhi[2:] - fill_frac * gap[2:]
        b_st[2:] = l[:-2]
        s_e[2:] = flo[2:] + fill_frac * gap[2:]
        s_st[2:] = h[:-2]
    return _resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)


def _sig_ifvg(f: Dict[str, Any], profile: int):
    c, v, atr = f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lb = (25, 15, 40)[profile]
    min_gap = np.float32((0.15, 0.30, 0.08)[profile])
    inv_buf = np.float32((0.05, 0.20, 0.0)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)

    # Track most recent un-inverted opposing FVG
    sb_lo = np.full(N, np.nan, dtype=np.float32)
    sb_hi = np.full(N, np.nan, dtype=np.float32)
    sb_age = np.full(N, 9999, dtype=np.int32)
    bb_lo = np.full(N, np.nan, dtype=np.float32)
    bb_hi = np.full(N, np.nan, dtype=np.float32)
    bb_age = np.full(N, 9999, dtype=np.int32)

    for t in range(2, T):
        sb_age += 1
        bb_age += 1
        vm = v[t] & np.isfinite(atr[t])

        # Bearish FVG inverted upward -> bullish IFVG
        inv_b = vm & (sb_age >= 1) & (sb_age <= lb) & np.isfinite(sb_hi) & (c[t] > sb_hi + inv_buf * atr[t])
        # Bullish FVG inverted downward -> bearish IFVG
        inv_s = vm & (bb_age >= 1) & (bb_age <= lb) & np.isfinite(bb_lo) & (c[t] < bb_lo - inv_buf * atr[t])
        only_b = inv_b & (~inv_s)
        only_s = inv_s & (~inv_b)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = np.float32(0.5) * (sb_lo[only_b] + sb_hi[only_b])
            stop[t, only_b] = sb_lo[only_b]
            sb_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = np.float32(0.5) * (bb_lo[only_s] + bb_hi[only_s])
            stop[t, only_s] = bb_hi[only_s]
            bb_age[only_s] = 9999

        # Register fresh sufficiently large FVGs
        ok_gap = vm & ((fhi[t] - flo[t]) >= min_gap * atr[t])
        nb = ok_gap & bf[t]
        ns = ok_gap & sf[t]
        if np.any(nb):
            bb_lo[nb] = flo[t, nb]
            bb_hi[nb] = fhi[t, nb]
            bb_age[nb] = 0
        if np.any(ns):
            sb_lo[ns] = flo[t, ns]
            sb_hi[ns] = fhi[t, ns]
            sb_age[ns] = 0
    return side, entry, stop


def _sig_implied_fvg(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    same2 = f["same_day_prev2"]
    min_br = np.float32((0.65, 0.75, 0.55)[profile])
    min_mb = np.float32((1.00, 1.40, 0.75)[profile])
    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    if T >= 3:
        v3 = v[:-2] & v[1:-1] & v[2:] & same2[2:, None] & np.isfinite(atr[1:-1])
        body_lo = np.minimum(o, c)
        body_hi = np.maximum(o, c)
        m_body = body_hi[1:-1] - body_lo[1:-1]
        m_rng = np.maximum(h[1:-1] - l[1:-1], np.float32(1e-9))
        m_ok = v3 & (m_body >= min_mb * atr[1:-1]) & ((m_body / m_rng) >= min_br)
        # Outer wicks DO overlap (not a regular FVG), yet bodies leave a gap!
        bull[2:] = m_ok & (c[1:-1] > o[1:-1]) & (l[2:] <= h[:-2]) & (body_lo[2:] > body_hi[:-2])
        bear[2:] = m_ok & (c[1:-1] < o[1:-1]) & (h[2:] >= l[:-2]) & (body_hi[2:] < body_lo[:-2])
        b_e[2:] = np.float32(0.5) * (body_hi[:-2] + body_lo[2:])
        b_st[2:] = l[1:-1]
        s_e[2:] = np.float32(0.5) * (body_lo[:-2] + body_hi[2:])
        s_st[2:] = h[1:-1]
    return _resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)


def _sig_liquidity_void(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    k = (3, 4, 2)[profile]
    k_body = np.float32((0.70, 0.90, 0.50)[profile])
    cum_atr = np.float32((2.20, 3.20, 1.50)[profile])
    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    if T <= k:
        return _resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)

    same_sess = f["session_id"] if f["is_intraday"] else None
    body = np.abs(c - o)
    bull_bar = v & np.isfinite(atr) & (c > o) & (body >= k_body * atr)
    bear_bar = v & np.isfinite(atr) & (c < o) & (body >= k_body * atr)

    for t in range(k, T):
        if same_sess is not None and same_sess[t] != same_sess[t - k + 1]:
            continue
        all_b = np.all(bull_bar[t - k + 1 : t + 1], axis=0) & (~bull_bar[t - k])
        all_s = np.all(bear_bar[t - k + 1 : t + 1], axis=0) & (~bear_bar[t - k])
        if np.any(all_b):
            lo0 = l[t - k + 1]
            mv = c[t] - o[t - k + 1]
            hit = all_b & (mv >= cum_atr * atr[t])
            bull[t, hit] = True
            b_e[t, hit] = np.float32(0.5) * (o[t - k + 1, hit] + c[t, hit])
            b_st[t, hit] = lo0[hit]
        if np.any(all_s):
            hi0 = h[t - k + 1]
            mv = o[t - k + 1] - c[t]
            hit = all_s & (mv >= cum_atr * atr[t])
            bear[t, hit] = True
            s_e[t, hit] = np.float32(0.5) * (o[t - k + 1, hit] + c[t, hit])
            s_st[t, hit] = hi0[hit]
    return _resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)


def _sig_mss(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, lsl, tr = f["last_sw_h"], f["last_sw_l"], f["ms_trend"]
    k_disp = np.float32((0.90, 1.30, 0.60)[profile])
    buf = np.float32((0.05, 0.20, 0.0)[profile])
    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)
    if T >= 5:
        r5_hi, r5_lo = _rolling_prev_max_min_count(h, l, v, 5, min_valid=2)
        body = np.abs(c - o)
        # Transition from bearish prior trend (-1) to close above last_sw_h (or reverse)
        ok = v[1:] & np.isfinite(atr[1:]) & np.isfinite(lsh[1:]) & np.isfinite(lsl[1:])
        bull[1:] = ok & (tr[:-1] == -1) & (c[1:] > lsh[1:] + buf * atr[1:]) & (c[1:] > o[1:]) & (body[1:] >= k_disp * atr[1:])
        bear[1:] = ok & (tr[:-1] == 1) & (c[1:] < lsl[1:] - buf * atr[1:]) & (c[1:] < o[1:]) & (body[1:] >= k_disp * atr[1:])
        b_st[1:] = np.where(np.isfinite(r5_lo[1:]), np.minimum(l[1:], r5_lo[1:]), l[1:])
        s_st[1:] = np.where(np.isfinite(r5_hi[1:]), np.maximum(h[1:], r5_hi[1:]), h[1:])
    return _resolve_conflict(bull, bear, c, c, b_st, s_st)


def _sig_cisd(f: Dict[str, Any], profile: int):
    """Change In State of Delivery: close past open of first bar in opposing run."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    min_run = (2, 3, 1)[profile]
    ext_win = (10, 20, 6)[profile]
    k_body = np.float32((0.50, 0.80, 0.30)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T < 6:
        return side, entry, stop

    r_hi, r_lo = _rolling_prev_max_min_count(h, l, v, ext_win, min_valid=max(2, ext_win // 2))
    # Running opposing delivery leg stats per symbol
    dn_len = np.zeros(N, dtype=np.int32)
    dn_open = np.full(N, np.nan, dtype=np.float32)
    dn_low = np.full(N, np.nan, dtype=np.float32)
    dn_swept = np.zeros(N, dtype=bool)
    dn_last_age = np.full(N, 9999, dtype=np.int32)

    up_len = np.zeros(N, dtype=np.int32)
    up_open = np.full(N, np.nan, dtype=np.float32)
    up_high = np.full(N, np.nan, dtype=np.float32)
    up_swept = np.zeros(N, dtype=bool)
    up_last_age = np.full(N, 9999, dtype=np.int32)

    body = np.abs(c - o)
    for t in range(2, T):
        dn_last_age += 1
        up_last_age += 1
        vm = v[t] & np.isfinite(atr[t])
        is_dn = vm & (c[t] < o[t])
        is_up = vm & (c[t] > o[t])

        # Check bullish CISD against most recent down delivery leg before updating runs
        b_hit = (
            is_up
            & (dn_len >= min_run)
            & dn_swept
            & (dn_last_age <= 3)
            & np.isfinite(dn_open)
            & (c[t] > dn_open)
            & (body[t] >= k_body * atr[t])
        )
        s_hit = (
            is_dn
            & (up_len >= min_run)
            & up_swept
            & (up_last_age <= 3)
            & np.isfinite(up_open)
            & (c[t] < up_open)
            & (body[t] >= k_body * atr[t])
        )
        only_b = b_hit & (~s_hit)
        only_s = s_hit & (~b_hit)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = np.minimum(dn_low[only_b], l[t, only_b])
            dn_len[only_b] = 0
            dn_swept[only_b] = False
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = np.maximum(up_high[only_s], h[t, only_s])
            up_len[only_s] = 0
            up_swept[only_s] = False

        # Update consecutive down-run state
        start_dn = is_dn & (dn_last_age > 1)
        cont_dn = is_dn & (dn_last_age == 1)
        if np.any(start_dn):
            dn_len[start_dn] = 1
            dn_open[start_dn] = o[t, start_dn]
            dn_low[start_dn] = l[t, start_dn]
            dn_swept[start_dn] = np.isfinite(r_lo[t, start_dn]) & (l[t, start_dn] <= r_lo[t, start_dn])
            dn_last_age[start_dn] = 0
        if np.any(cont_dn):
            dn_len[cont_dn] += 1
            dn_low[cont_dn] = np.minimum(dn_low[cont_dn], l[t, cont_dn])
            dn_swept[cont_dn] |= np.isfinite(r_lo[t, cont_dn]) & (l[t, cont_dn] <= r_lo[t, cont_dn])
            dn_last_age[cont_dn] = 0

        # Update consecutive up-run state
        start_up = is_up & (up_last_age > 1)
        cont_up = is_up & (up_last_age == 1)
        if np.any(start_up):
            up_len[start_up] = 1
            up_open[start_up] = o[t, start_up]
            up_high[start_up] = h[t, start_up]
            up_swept[start_up] = np.isfinite(r_hi[t, start_up]) & (h[t, start_up] >= r_hi[t, start_up])
            up_last_age[start_up] = 0
        if np.any(cont_up):
            up_len[cont_up] += 1
            up_high[cont_up] = np.maximum(up_high[cont_up], h[t, cont_up])
            up_swept[cont_up] |= np.isfinite(r_hi[t, cont_up]) & (h[t, cont_up] >= r_hi[t, cont_up])
            up_last_age[cont_up] = 0

    return side, entry, stop


def _sig_liquidity_sweep(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    min_pen = np.float32((0.02, 0.12, 0.0)[profile])
    wick_frac = np.float32((0.40, 0.55, 0.28)[profile])
    rng = np.maximum(h - l, np.float32(1e-9))
    dn_w = np.minimum(o, c) - l
    up_w = h - np.maximum(o, c)
    ok = v & np.isfinite(atr) & ((h - l) > 0.0)
    # Sweep prior swing OR completed prior session extreme, close back inside
    sw_l = (np.isfinite(lsl) & (l < lsl - min_pen * atr) & (c > lsl)) | (
        np.isfinite(pdl) & (l < pdl - min_pen * atr) & (c > pdl)
    )
    sw_h = (np.isfinite(lsh) & (h > lsh + min_pen * atr) & (c < lsh)) | (
        np.isfinite(pdh) & (h > pdh + min_pen * atr) & (c < pdh)
    )
    bull = ok & sw_l & (dn_w >= wick_frac * rng)
    bear = ok & sw_h & (up_w >= wick_frac * rng)
    return _resolve_conflict(bull, bear, c, c, l, h)


def _sig_liquidity_run(f: Dict[str, Any], profile: int):
    """LRLR continuation: decisive close through equal-highs / equal-lows pool."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, psh, lsl, psl = f["last_sw_h"], f["prev_sw_h"], f["last_sw_l"], f["prev_sw_l"]
    eq_tol = np.float32((0.30, 0.18, 0.45)[profile])
    clv_min = np.float32((0.70, 0.80, 0.60)[profile])
    k_disp = np.float32((0.80, 1.20, 0.55)[profile])

    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    if T >= 5:
        rng = np.maximum(h - l, np.float32(1e-9))
        clv = (c - l) / rng
        body = np.abs(c - o)
        has_eqh = np.isfinite(lsh) & np.isfinite(psh) & np.isfinite(atr) & (np.abs(lsh - psh) <= eq_tol * atr)
        has_eql = np.isfinite(lsl) & np.isfinite(psl) & np.isfinite(atr) & (np.abs(lsl - psl) <= eq_tol * atr)
        pool_h = np.maximum(lsh, psh)
        pool_l = np.minimum(lsl, psl)
        ok = v[1:] & v[:-1] & np.isfinite(atr[1:]) & (body[1:] >= k_disp * atr[1:])
        bull[1:] = ok & has_eqh[1:] & (c[1:] > pool_h[1:]) & (c[:-1] <= pool_h[1:]) & (clv[1:] >= clv_min)
        bear[1:] = ok & has_eql[1:] & (c[1:] < pool_l[1:]) & (c[:-1] >= pool_l[1:]) & ((np.float32(1.0) - clv[1:]) >= clv_min)
    return _resolve_conflict(bull, bear, c, c, l, h)


def _sig_turtle_soup(f: Dict[str, Any], profile: int):
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    win = (20, 30, 12)[profile]
    min_sep = (4, 6, 2)[profile]
    reclaim_atr = np.float32((0.0, 0.15, 0.0)[profile])
    # Aged extreme from [t-win, t-min_sep] must also hold as the overall prior win-bar extreme!
    aged_hi, aged_lo = _rolling_prev_max_min_sep(h, l, v, win, min_sep, min_valid=max(2, (win - min_sep) // 2))
    full_hi, full_lo = _rolling_prev_max_min_count(h, l, v, win, min_valid=max(2, win // 2))
    ok = v & np.isfinite(atr) & np.isfinite(aged_hi) & np.isfinite(full_hi) & np.isfinite(aged_lo) & np.isfinite(full_lo)
    # Aged high equals full prior high (no fresh breakout in last min_sep-1 bars!)
    tol = np.float32(1e-5)
    is_aged_hi = ok & (aged_hi >= full_hi - tol * np.maximum(full_hi, np.float32(1.0)))
    is_aged_lo = ok & (aged_lo <= full_lo + tol * np.maximum(full_lo, np.float32(1.0)))
    bull = is_aged_lo & (l < aged_lo) & (c > aged_lo + reclaim_atr * atr)
    bear = is_aged_hi & (h > aged_hi) & (c < aged_hi - reclaim_atr * atr)
    return _resolve_conflict(bull, bear, c, c, l, h)


def _sig_ote_retracement(f: Dict[str, Any], profile: int):
    l, h, c, v, atr = f["l"], f["h"], f["c"], f["valid"], f["atr14"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    lsh_b, lsl_b = f["last_sw_h_bar"], f["last_sw_l_bar"]
    sw_hc, sw_lc = f["sw_h_conf"], f["sw_l_conf"]
    min_leg = np.float32((2.50, 3.50, 1.80)[profile])
    fib = np.float32((0.705, 0.786, 0.618)[profile])
    T, N = c.shape
    span = lsh - lsl
    ok = v & np.isfinite(atr) & np.isfinite(lsh) & np.isfinite(lsl) & (span >= min_leg * atr)
    # Emit once when the confirming leg endpoint locks in (and price is pulling back above/below OTE)
    ote_b = lsh - fib * span
    ote_s = lsl + fib * span
    bull = ok & sw_hc & (lsl_b >= 0) & (lsl_b < lsh_b) & (c > ote_b) & (c < lsh)
    bear = ok & sw_lc & (lsh_b >= 0) & (lsh_b < lsl_b) & (c < ote_s) & (c > lsl)
    return _resolve_conflict(bull, bear, ote_b, ote_s, lsl, lsh)


def _sig_amd_session(f: Dict[str, Any], profile: int):
    if not f["is_intraday"]:
        return _empty_signal(*f["shape"])
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    if np.all(mod < 0):
        return _empty_signal(*f["shape"])

    acc_end = (615, 645, 600)[profile]       # 10:15, 10:45, 10:00 IST
    cutoff = (840, 810, 870)[profile]        # 14:00, 13:30, 14:30 IST
    max_rng = np.float32((2.60, 2.00, 3.40)[profile])
    use_opp_edge = profile == 1

    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)

    cur_s = -1
    acc_hi = np.full(N, np.nan, dtype=np.float32)
    acc_lo = np.full(N, np.nan, dtype=np.float32)
    acc_ok = np.zeros(N, dtype=bool)
    swept_lo = np.zeros(N, dtype=bool)
    swept_hi = np.zeros(N, dtype=bool)
    man_lo = np.full(N, np.nan, dtype=np.float32)
    man_hi = np.full(N, np.nan, dtype=np.float32)
    fired = np.zeros(N, dtype=bool)

    for t in range(T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            acc_hi.fill(np.nan)
            acc_lo.fill(np.nan)
            acc_ok.fill(False)
            swept_lo.fill(False)
            swept_hi.fill(False)
            man_lo.fill(np.nan)
            man_hi.fill(np.nan)
            fired.fill(False)
        vm = v[t]
        if not np.any(vm):
            continue
        if m <= acc_end:
            first = vm & (~acc_ok)
            if np.any(first):
                acc_hi[first] = h[t, first]
                acc_lo[first] = l[t, first]
                acc_ok[first] = True
            upd = vm & (~first)
            if np.any(upd):
                acc_hi[upd] = np.maximum(acc_hi[upd], h[t, upd])
                acc_lo[upd] = np.minimum(acc_lo[upd], l[t, upd])
            continue

        if m > cutoff:
            continue
        box_rng = acc_hi - acc_lo
        tight = acc_ok & vm & np.isfinite(atr[t]) & (box_rng > 0.0) & (box_rng <= max_rng * atr[t]) & (~fired)
        if not np.any(tight):
            continue

        # Track manipulation sweep strictly AFTER accumulation window
        new_sl = tight & (l[t] < acc_lo)
        if np.any(new_sl):
            man_lo[new_sl] = np.where(swept_lo[new_sl], np.minimum(man_lo[new_sl], l[t, new_sl]), l[t, new_sl])
            swept_lo[new_sl] = True
        new_sh = tight & (h[t] > acc_hi)
        if np.any(new_sh):
            man_hi[new_sh] = np.where(swept_hi[new_sh], np.maximum(man_hi[new_sh], h[t, new_sh]), h[t, new_sh])
            swept_hi[new_sh] = True

        mid = np.float32(0.5) * (acc_hi + acc_lo)
        b_tgt = acc_hi if use_opp_edge else mid
        s_tgt = acc_lo if use_opp_edge else mid
        bull = tight & swept_lo & (~swept_hi) & (c[t] > b_tgt)
        bear = tight & swept_hi & (~swept_lo) & (c[t] < s_tgt)
        if np.any(bull):
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = man_lo[bull]
            fired[bull] = True
        if np.any(bear):
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = man_hi[bear]
            fired[bear] = True
    return side, entry, stop


def _sig_amd_swing(f: Dict[str, Any], profile: int):
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    box_w = (10, 15, 7)[profile]
    man_w = (5, 4, 7)[profile]
    max_rng = np.float32((3.00, 2.30, 3.80)[profile])
    k_disp = np.float32((0.70, 1.00, 0.50)[profile])
    use_opp = profile == 1
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T <= box_w + man_w + 2:
        return side, entry, stop

    # Consolidation box strictly prior to manipulation leg: shifted back by man_w bars
    box_hi_raw, box_lo_raw = _rolling_prev_max_min_count(h, l, v, box_w, min_valid=max(3, box_w // 2))
    box_hi = np.full((T, N), np.nan, dtype=np.float32)
    box_lo = np.full((T, N), np.nan, dtype=np.float32)
    box_hi[man_w:] = box_hi_raw[:-man_w]
    box_lo[man_w:] = box_lo_raw[:-man_w]
    # Recent manipulation extremes over [t - man_w, t - 1]
    rec_hi, rec_lo = _rolling_prev_max_min_count(h, l, v, man_w, min_valid=max(2, man_w // 2))

    rng = box_hi - box_lo
    mid = np.float32(0.5) * (box_hi + box_lo)
    body = np.abs(c - o)
    ok = v & np.isfinite(atr) & np.isfinite(box_hi) & np.isfinite(rec_hi) & (rng > 0.0) & (rng <= max_rng * atr)
    b_tgt = box_hi if use_opp else mid
    s_tgt = box_lo if use_opp else mid
    sw_l = rec_lo < box_lo
    sw_h = rec_hi > box_hi
    raw_b = ok & sw_l & (~sw_h) & (c > b_tgt) & (c > o) & (body >= k_disp * atr)
    raw_s = ok & sw_h & (~sw_l) & (c < s_tgt) & (c < o) & (body >= k_disp * atr)
    # Edge trigger so each expansion shift fires once
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    bull[1:] = raw_b[1:] & (~raw_b[:-1])
    bear[1:] = raw_s[1:] & (~raw_s[:-1])
    return _resolve_conflict(bull, bear, c, c, rec_lo, rec_hi)


def _sig_judas_swing_nse(f: Dict[str, Any], profile: int):
    if not f["is_intraday"]:
        return _empty_signal(*f["shape"])
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    sess_o, sess_h, sess_l = f["sess_o"], f["sess_h"], f["sess_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    if np.all(mod < 0):
        return _empty_signal(*f["shape"])

    drive_end = (600, 585, 615)[profile]    # 10:00, 09:45, 10:15 IST
    rev_end = (630, 615, 660)[profile]      # 10:30, 10:15, 11:00 IST
    drive_atr = np.float32((0.40, 0.70, 0.25)[profile])
    req_pd = profile == 1

    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    cur_s = -1
    fired = np.zeros(N, dtype=bool)
    first_drive = np.zeros(N, dtype=np.int8)  # -1 initial downside drive, +1 initial upside drive

    for t in range(T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            fired.fill(False)
            first_drive.fill(0)
        if m > rev_end:
            continue
        vm = v[t] & np.isfinite(atr[t]) & np.isfinite(sess_o[t]) & (~fired)
        if not np.any(vm):
            continue
        if m <= drive_end:
            need_fd = vm & (first_drive == 0)
            dn_d = need_fd & ((sess_o[t] - sess_l[t]) >= drive_atr * atr[t])
            up_d = need_fd & ((sess_h[t] - sess_o[t]) >= drive_atr * atr[t])
            if req_pd:
                dn_d &= np.isfinite(pdl[t]) & (sess_l[t] < pdl[t])
                up_d &= np.isfinite(pdh[t]) & (sess_h[t] > pdh[t])
            # Latch first unambiguous initial drive direction so reversal does not erase it.
            first_drive[dn_d & (~up_d)] = -1
            first_drive[up_d & (~dn_d)] = 1
        bull = vm & (first_drive == -1) & (c[t] > sess_o[t]) & (m >= 560)
        bear = vm & (first_drive == 1) & (c[t] < sess_o[t]) & (m >= 560)
        if np.any(bull):
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = sess_l[t, bull]
            fired[bull] = True
        if np.any(bear):
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = sess_h[t, bear]
            fired[bear] = True
    return side, entry, stop


def _sig_silver_bullet_nse(f: Dict[str, Any], profile: int):
    """Coarse NSE local-hour proxy: timed liquidity sweep followed by FVG."""
    if not f["is_intraday"]:
        return _empty_signal(*f["shape"])
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    if np.all(mod < 0):
        return _empty_signal(*f["shape"])

    if profile == 0:
        in_win = ((mod >= 600) & (mod <= 660)) | ((mod >= 810) & (mod <= 870))
        sw_lb, min_gap = 6, np.float32(0.15)
    elif profile == 1:
        in_win = (mod >= 600) & (mod <= 660)
        sw_lb, min_gap = 4, np.float32(0.25)
    else:
        in_win = ((mod >= 585) & (mod <= 675)) | ((mod >= 795) & (mod <= 885))
        sw_lb, min_gap = 10, np.float32(0.08)

    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    # Track recent same-session sweep ages and swept extremes
    bl_age = np.full(N, 9999, dtype=np.int32)
    bl_ext = np.full(N, np.nan, dtype=np.float32)
    sh_age = np.full(N, 9999, dtype=np.int32)
    sh_ext = np.full(N, np.nan, dtype=np.float32)
    cur_s = -1

    for t in range(2, T):
        s = int(sid[t])
        if s != cur_s:
            cur_s = s
            bl_age.fill(9999)
            sh_age.fill(9999)
            bl_ext.fill(np.nan)
            sh_ext.fill(np.nan)
        else:
            bl_age += 1
            sh_age += 1

        vm = v[t] & np.isfinite(atr[t])
        sw_l_hit = vm & np.isfinite(lsl[t]) & (l[t] < lsl[t])
        sw_h_hit = vm & np.isfinite(lsh[t]) & (h[t] > lsh[t])
        if np.any(sw_l_hit):
            bl_age[sw_l_hit] = 0
            bl_ext[sw_l_hit] = l[t, sw_l_hit]
        if np.any(sw_h_hit):
            sh_age[sw_h_hit] = 0
            sh_ext[sw_h_hit] = h[t, sw_h_hit]

        if not in_win[t]:
            continue
        ok_g = vm & ((fhi[t] - flo[t]) >= min_gap * atr[t])
        bull = ok_g & bf[t] & (bl_age >= 1) & (bl_age <= sw_lb) & np.isfinite(bl_ext)
        bear = ok_g & sf[t] & (sh_age >= 1) & (sh_age <= sw_lb) & np.isfinite(sh_ext)
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = np.float32(0.5) * (flo[t, only_b] + fhi[t, only_b])
            stop[t, only_b] = np.minimum(l[t - 2, only_b], bl_ext[only_b])
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = np.float32(0.5) * (flo[t, only_s] + fhi[t, only_s])
            stop[t, only_s] = np.maximum(h[t - 2, only_s], sh_ext[only_s])
    return side, entry, stop


def _sig_nse_early_reversal(f: Dict[str, Any], profile: int):
    if not f["is_intraday"]:
        return _empty_signal(*f["shape"])
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    sess_o, sess_h, sess_l = f["sess_o"], f["sess_h"], f["sess_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    if np.all(mod < 0):
        return _empty_signal(*f["shape"])

    w_lo, w_hi = ((585, 675), (600, 660), (570, 690))[profile]  # 09:45-11:15 / 10:00-11:00 / 09:30-11:30
    min_rng_atr = np.float32((0.80, 1.20, 0.50)[profile])
    req_pd = profile == 1
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    cur_s = -1
    fired = np.zeros(N, dtype=bool)
    for t in range(4, T):
        s = int(sid[t])
        if s != cur_s:
            cur_s = s
            fired.fill(False)
        m = int(mod[t])
        if m < w_lo or m > w_hi:
            continue
        vm = v[t] & np.isfinite(atr[t]) & np.isfinite(sess_o[t]) & (~fired) & ((sess_h[t] - sess_l[t]) >= min_rng_atr * atr[t])
        if not np.any(vm):
            continue
        raid_l = np.isfinite(pdl[t]) & (sess_l[t] < pdl[t]) if req_pd else ((sess_l[t] < pdl[t]) | (sess_o[t] - sess_l[t] >= np.float32(0.45) * (sess_h[t] - sess_l[t])))
        raid_h = np.isfinite(pdh[t]) & (sess_h[t] > pdh[t]) if req_pd else ((sess_h[t] > pdh[t]) | (sess_h[t] - sess_o[t] >= np.float32(0.45) * (sess_h[t] - sess_l[t])))
        bull = vm & raid_l & np.isfinite(lsh[t]) & (c[t] > lsh[t]) & (c[t] > sess_o[t])
        bear = vm & raid_h & np.isfinite(lsl[t]) & (c[t] < lsl[t]) & (c[t] < sess_o[t])
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = sess_l[t, only_b]
            fired[only_b] = True
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = sess_h[t, only_s]
            fired[only_s] = True
    return side, entry, stop


def _sig_nse_late_reversal(f: Dict[str, Any], profile: int):
    if not f["is_intraday"]:
        return _empty_signal(*f["shape"])
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    mod = f["minute_of_day"]
    sid = f["session_id"]
    if np.all(mod < 0):
        return _empty_signal(*f["shape"])

    w_lo, w_hi = ((795, 885), (810, 870), (780, 900))[profile]  # 13:15-14:45 / 13:30-14:30 / 13:00-15:00
    morn_end = 750  # 12:30 IST
    disp_atr = np.float32((0.30, 0.60, 0.0)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    cur_s = -1
    m_hi = np.full(N, np.nan, dtype=np.float32)
    m_lo = np.full(N, np.nan, dtype=np.float32)
    m_ok = np.zeros(N, dtype=bool)
    aft_sw_l = np.zeros(N, dtype=bool)
    aft_sw_h = np.zeros(N, dtype=bool)
    aft_lo = np.full(N, np.nan, dtype=np.float32)
    aft_hi = np.full(N, np.nan, dtype=np.float32)
    fired = np.zeros(N, dtype=bool)

    for t in range(3, T):
        s = int(sid[t])
        m = int(mod[t])
        if s != cur_s:
            cur_s = s
            m_hi.fill(np.nan)
            m_lo.fill(np.nan)
            m_ok.fill(False)
            aft_sw_l.fill(False)
            aft_sw_h.fill(False)
            aft_lo.fill(np.nan)
            aft_hi.fill(np.nan)
            fired.fill(False)
        vm = v[t]
        if m <= morn_end:
            first = vm & (~m_ok)
            if np.any(first):
                m_hi[first] = h[t, first]
                m_lo[first] = l[t, first]
                m_ok[first] = True
            upd = vm & (~first)
            if np.any(upd):
                m_hi[upd] = np.maximum(m_hi[upd], h[t, upd])
                m_lo[upd] = np.minimum(m_lo[upd], l[t, upd])
            continue
        if m < w_lo or m > w_hi:
            continue
        ok = vm & m_ok & np.isfinite(atr[t]) & (~fired)
        if not np.any(ok):
            continue
        sl_hit = ok & (l[t] < m_lo)
        sh_hit = ok & (h[t] > m_hi)
        if np.any(sl_hit):
            aft_lo[sl_hit] = np.where(aft_sw_l[sl_hit], np.minimum(aft_lo[sl_hit], l[t, sl_hit]), l[t, sl_hit])
            aft_sw_l[sl_hit] = True
        if np.any(sh_hit):
            aft_hi[sh_hit] = np.where(aft_sw_h[sh_hit], np.maximum(aft_hi[sh_hit], h[t, sh_hit]), h[t, sh_hit])
            aft_sw_h[sh_hit] = True

        # Prior 3-bar highs/lows without All-NaN warnings
        v3w = v[t - 3 : t]
        has3 = np.any(v3w, axis=0)
        p3_hi = np.where(has3, np.max(np.where(v3w, h[t - 3 : t], np.float32(-np.inf)), axis=0), np.nan).astype(np.float32)
        p3_lo = np.where(has3, np.min(np.where(v3w, l[t - 3 : t], np.float32(np.inf)), axis=0), np.nan).astype(np.float32)
        bull = ok & aft_sw_l & (~aft_sw_h) & (c[t] > m_lo + disp_atr * atr[t]) & np.isfinite(p3_hi) & (c[t] > p3_hi)
        bear = ok & aft_sw_h & (~aft_sw_l) & (c[t] < m_hi - disp_atr * atr[t]) & np.isfinite(p3_lo) & (c[t] < p3_lo)
        if np.any(bull):
            side[t, bull] = 1
            entry[t, bull] = c[t, bull]
            stop[t, bull] = aft_lo[bull]
            fired[bull] = True
        if np.any(bear):
            side[t, bear] = -1
            entry[t, bear] = c[t, bear]
            stop[t, bear] = aft_hi[bear]
            fired[bear] = True
    return side, entry, stop


def _sig_weekly_range_profile(f: Dict[str, Any], profile: int):
    if f["tf_mode"] == "weekly":
        return _empty_signal(*f["shape"])
    o, c, v, atr = f["o"], f["c"], f["valid"], f["atr14"]
    pwh, pwl = f["prev_week_h"], f["prev_week_l"]
    wo, wh, wl, diw = _compute_week_open_running(f)
    max_diw = (2, 1, 3)[profile]
    k_disp = np.float32((0.70, 1.10, 0.45)[profile])
    use_mid = profile == 2
    T, N = c.shape
    body = np.abs(c - o)
    pw_mid = np.float32(0.5) * (pwh + pwl)
    ref_lo = pw_mid if use_mid else pwl
    ref_hi = pw_mid if use_mid else pwh
    ok = v & np.isfinite(atr) & np.isfinite(pwh) & np.isfinite(pwl) & np.isfinite(wo) & (diw >= 1)[:, None] & (diw <= max_diw)[:, None]
    raw_b = ok & (wl < ref_lo) & (c > wo) & (c > ref_lo) & (c > o) & (body >= k_disp * atr)
    raw_s = ok & (wh > ref_hi) & (c < wo) & (c < ref_hi) & (c < o) & (body >= k_disp * atr)
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    bull[1:] = raw_b[1:] & (~raw_b[:-1])
    bear[1:] = raw_s[1:] & (~raw_s[:-1])
    return _resolve_conflict(bull, bear, c, c, wl, wh)


def _sig_unicorn(f: Dict[str, Any], profile: int):
    """Breaker block + overlapping same-side 3-candle FVG."""
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    v, atr = f["valid"], f["atr14"]
    min_ov = np.float32((0.05, 0.15, 0.0)[profile])
    bull_ev, bear_ev, b_lo, b_hi, s_lo, s_hi = _detect_breaker_events(f, profile)
    T, N = v.shape
    side, entry, stop = _empty_signal(T, N)

    # Track recent same-side FVGs (created within last 5 bars of breaker completion)
    lb_fvg = (5, 3, 8)[profile]
    rbf_lo = np.full(N, np.nan, dtype=np.float32)
    rbf_hi = np.full(N, np.nan, dtype=np.float32)
    rbf_age = np.full(N, 9999, dtype=np.int32)
    rsf_lo = np.full(N, np.nan, dtype=np.float32)
    rsf_hi = np.full(N, np.nan, dtype=np.float32)
    rsf_age = np.full(N, 9999, dtype=np.int32)

    for t in range(4, T):
        rbf_age += 1
        rsf_age += 1
        nb = bf[t] & v[t]
        ns = sf[t] & v[t]
        if np.any(nb):
            rbf_lo[nb] = flo[t, nb]
            rbf_hi[nb] = fhi[t, nb]
            rbf_age[nb] = 0
        if np.any(ns):
            rsf_lo[ns] = flo[t, ns]
            rsf_hi[ns] = fhi[t, ns]
            rsf_age[ns] = 0

        if np.any(bull_ev[t]):
            ov_lo = np.maximum(b_lo[t], rbf_lo)
            ov_hi = np.minimum(b_hi[t], rbf_hi)
            hit = bull_ev[t] & (rbf_age <= lb_fvg) & np.isfinite(ov_lo) & np.isfinite(atr[t]) & ((ov_hi - ov_lo) >= min_ov * atr[t])
            if np.any(hit):
                side[t, hit] = 1
                entry[t, hit] = np.float32(0.5) * (ov_lo[hit] + ov_hi[hit])
                stop[t, hit] = np.minimum(b_lo[t, hit], rbf_lo[hit])

        if np.any(bear_ev[t]):
            ov_lo = np.maximum(s_lo[t], rsf_lo)
            ov_hi = np.minimum(s_hi[t], rsf_hi)
            hit = bear_ev[t] & (rsf_age <= lb_fvg) & np.isfinite(ov_lo) & np.isfinite(atr[t]) & ((ov_hi - ov_lo) >= min_ov * atr[t])
            if np.any(hit):
                free = side[t, hit] == 0
                h2 = np.flatnonzero(hit)[free]
                if h2.size:
                    side[t, h2] = -1
                    entry[t, h2] = np.float32(0.5) * (ov_lo[h2] + ov_hi[h2])
                    stop[t, h2] = np.maximum(s_hi[t, h2], rsf_hi[h2])
    return side, entry, stop


def _sig_mmxm(f: Dict[str, Any], profile: int):
    """4-stage MMBM/MMSM sequence proxy: OC -> Expansion -> SMR(sweep+MSS) -> FVG."""
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    exp_atr = np.float32((2.00, 2.80, 1.40)[profile])
    smr_lb = (12, 8, 18)[profile]
    oc_rng_max = np.float32((2.60, 2.00, 3.40)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T < 30:
        return side, entry, stop

    # OC box ending 10..18 bars ago (simplified causal rolling snapshot shifted by 10)
    oc_raw_hi, oc_raw_lo = _rolling_prev_max_min_count(h, l, v, 8, min_valid=5)
    oc_shift = 10
    oc_hi = np.full((T, N), np.nan, dtype=np.float32)
    oc_lo = np.full((T, N), np.nan, dtype=np.float32)
    oc_hi[oc_shift:] = oc_raw_hi[:-oc_shift]
    oc_lo[oc_shift:] = oc_raw_lo[:-oc_shift]

    # Rolling recent extreme of last 10 bars (expansion away from OC)
    exp_hi, exp_lo = _rolling_prev_max_min_count(h, l, v, 10, min_valid=5)

    # Track active SMR state
    smr_b_age = np.full(N, 9999, dtype=np.int32)
    smr_b_ext = np.full(N, np.nan, dtype=np.float32)
    smr_s_age = np.full(N, 9999, dtype=np.int32)
    smr_s_ext = np.full(N, np.nan, dtype=np.float32)

    for t in range(20, T):
        smr_b_age += 1
        smr_s_age += 1
        vm = v[t] & np.isfinite(atr[t])
        oc_ok = vm & np.isfinite(oc_hi[t]) & np.isfinite(oc_lo[t]) & ((oc_hi[t] - oc_lo[t]) <= oc_rng_max * atr[t])

        # MMBM SMR: dropped >= exp_atr below OC, then closes back above last_sw_h
        new_smr_b = oc_ok & np.isfinite(exp_lo[t]) & ((oc_lo[t] - exp_lo[t]) >= exp_atr * atr[t]) & np.isfinite(lsh[t]) & (c[t] > lsh[t])
        if np.any(new_smr_b):
            smr_b_age[new_smr_b] = 0
            smr_b_ext[new_smr_b] = exp_lo[t, new_smr_b]

        # MMSM SMR: rallied >= exp_atr above OC, then closes back below last_sw_l
        new_smr_s = oc_ok & np.isfinite(exp_hi[t]) & ((exp_hi[t] - oc_hi[t]) >= exp_atr * atr[t]) & np.isfinite(lsl[t]) & (c[t] < lsl[t])
        if np.any(new_smr_s):
            smr_s_age[new_smr_s] = 0
            smr_s_ext[new_smr_s] = exp_hi[t, new_smr_s]

        # Stage 4: reversal 3-candle FVG in SMR direction
        bull = vm & bf[t] & (smr_b_age <= smr_lb) & np.isfinite(smr_b_ext)
        bear = vm & sf[t] & (smr_s_age <= smr_lb) & np.isfinite(smr_s_ext)
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = np.float32(0.5) * (flo[t, only_b] + fhi[t, only_b])
            stop[t, only_b] = np.minimum(l[t - 2, only_b], smr_b_ext[only_b])
            smr_b_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = np.float32(0.5) * (flo[t, only_s] + fhi[t, only_s])
            stop[t, only_s] = np.maximum(h[t - 2, only_s], smr_s_ext[only_s])
            smr_s_age[only_s] = 9999
    return side, entry, stop


def _sig_irl_to_erl(f: Dict[str, Any], profile: int):
    """Tag internal FVG first, then displace toward external swing extreme."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    min_dr = np.float32((2.00, 3.00, 1.40)[profile])
    tag_lb = (5, 3, 8)[profile]
    k_disp = np.float32((0.80, 1.20, 0.50)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)

    ib_lo = np.full(N, np.nan, dtype=np.float32)
    ib_hi = np.full(N, np.nan, dtype=np.float32)
    ib_age = np.full(N, 9999, dtype=np.int32)
    ib_tag = np.full(N, 9999, dtype=np.int32)
    is_lo = np.full(N, np.nan, dtype=np.float32)
    is_hi = np.full(N, np.nan, dtype=np.float32)
    is_age = np.full(N, 9999, dtype=np.int32)
    is_tag = np.full(N, 9999, dtype=np.int32)

    body = np.abs(c - o)
    for t in range(4, T):
        ib_age += 1
        is_age += 1
        ib_tag += 1
        is_tag += 1
        vm = v[t] & np.isfinite(atr[t])
        dr_ok = vm & np.isfinite(lsh[t]) & np.isfinite(lsl[t]) & ((lsh[t] - lsl[t]) >= min_dr * atr[t])

        # Stage 2: displacement toward ERL after tagging internal FVG strictly earlier
        bull = dr_ok & (ib_tag >= 1) & (ib_tag <= tag_lb) & (c[t] > o[t]) & (body[t] >= k_disp * atr[t]) & ((lsh[t] - c[t]) >= np.float32(0.5) * atr[t])
        bear = dr_ok & (is_tag >= 1) & (is_tag <= tag_lb) & (c[t] < o[t]) & (body[t] >= k_disp * atr[t]) & ((c[t] - lsl[t]) >= np.float32(0.5) * atr[t])
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = ib_lo[only_b]
            ib_tag[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = is_hi[only_s]
            is_tag[only_s] = 9999

        # Stage 1: record tag of existing internal FVG inside dealing range
        tb = vm & (ib_age >= 1) & (ib_age <= 25) & (l[t] <= ib_hi) & (c[t] >= ib_lo)
        ts = vm & (is_age >= 1) & (is_age <= 25) & (h[t] >= is_lo) & (c[t] <= is_hi)
        ib_tag[tb] = 0
        is_tag[ts] = 0

        # Register new internal FVGs strictly inside current dealing range
        nb = dr_ok & bf[t] & (flo[t] > lsl[t]) & (fhi[t] < lsh[t])
        ns = dr_ok & sf[t] & (flo[t] > lsl[t]) & (fhi[t] < lsh[t])
        if np.any(nb):
            ib_lo[nb] = flo[t, nb]
            ib_hi[nb] = fhi[t, nb]
            ib_age[nb] = 0
            ib_tag[nb] = 9999
        if np.any(ns):
            is_lo[ns] = flo[t, ns]
            is_hi[ns] = fhi[t, ns]
            is_age[ns] = 0
            is_tag[ns] = 9999
    return side, entry, stop


def _sig_erl_to_irl(f: Dict[str, Any], profile: int):
    """External swing/PDH-PDL sweep followed by reversal FVG toward equilibrium."""
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    pdh, pdl = f["prev_sess_h"], f["prev_sess_l"]
    sw_lb = (5, 3, 8)[profile]
    min_room = np.float32((1.00, 1.50, 0.60)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)

    el_age = np.full(N, 9999, dtype=np.int32)
    el_ext = np.full(N, np.nan, dtype=np.float32)
    eh_age = np.full(N, 9999, dtype=np.int32)
    eh_ext = np.full(N, np.nan, dtype=np.float32)

    for t in range(4, T):
        el_age += 1
        eh_age += 1
        vm = v[t] & np.isfinite(atr[t])
        eq = np.float32(0.5) * (lsh[t] + lsl[t])
        ok_eq = vm & np.isfinite(eq)
        bull = ok_eq & bf[t] & (el_age >= 1) & (el_age <= sw_lb) & np.isfinite(el_ext) & ((eq - c[t]) >= min_room * atr[t])
        bear = ok_eq & sf[t] & (eh_age >= 1) & (eh_age <= sw_lb) & np.isfinite(eh_ext) & ((c[t] - eq) >= min_room * atr[t])
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = np.float32(0.5) * (flo[t, only_b] + fhi[t, only_b])
            stop[t, only_b] = np.minimum(l[t - 2, only_b], el_ext[only_b])
            el_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = np.float32(0.5) * (flo[t, only_s] + fhi[t, only_s])
            stop[t, only_s] = np.maximum(h[t - 2, only_s], eh_ext[only_s])
            eh_age[only_s] = 9999

        sw_l = vm & ((np.isfinite(lsl[t]) & (l[t] < lsl[t])) | (np.isfinite(pdl[t]) & (l[t] < pdl[t])))
        sw_h = vm & ((np.isfinite(lsh[t]) & (h[t] > lsh[t])) | (np.isfinite(pdh[t]) & (h[t] > pdh[t])))
        if np.any(sw_l):
            el_age[sw_l] = 0
            el_ext[sw_l] = l[t, sw_l]
        if np.any(sw_h):
            eh_age[sw_h] = 0
            eh_ext[sw_h] = h[t, sw_h]
    return side, entry, stop


def _sig_sons(f: Dict[str, Any], profile: int):
    """SONS proxy: sweep of tight nearby equal-bar stop cluster + sharp reclaim."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    tol_atr = np.float32((0.20, 0.12, 0.30)[profile])
    pen_atr = np.float32((0.10, 0.20, 0.05)[profile])
    wick_frac = np.float32((0.35, 0.50, 0.25)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T < 16:
        return side, entry, stop

    for sl in _chunk_slices(N, 256):
        hc, lc, oc, cc, vc, ac = h[:, sl], l[:, sl], o[:, sl], c[:, sl], v[:, sl], atr[:, sl]
        # Window [t-15 .. t-3] (13 bars) of local highs/lows
        w_len = 13
        h_win = np.lib.stride_tricks.sliding_window_view(hc[:-3], w_len, axis=0)  # [T-15, cols, 13]
        l_win = np.lib.stride_tricks.sliding_window_view(lc[:-3], w_len, axis=0)
        v_win = np.lib.stride_tricks.sliding_window_view(vc[:-3], w_len, axis=0)

        # Anchor cluster at min(l_win) / max(h_win) and require >= 2 valid bars inside tol_atr
        h_safe = np.where(v_win, h_win, np.float32(-np.inf))
        l_safe = np.where(v_win, l_win, np.float32(np.inf))
        c_hi = np.max(h_safe, axis=-1)
        c_lo = np.min(l_safe, axis=-1)
        at_s = ac[15:]
        tol = tol_atr * np.where(np.isfinite(at_s), at_s, np.float32(0.0))
        cnt_hi = np.sum(v_win & (c_hi[..., None] - h_win <= tol[..., None]), axis=-1)
        cnt_lo = np.sum(v_win & (l_win - c_lo[..., None] <= tol[..., None]), axis=-1)

        ht, lt, ct, vt = hc[15:], lc[15:], cc[15:], vc[15:]
        ot = oc[15:]
        pmid = np.float32(0.5) * (oc[14:-1] + cc[14:-1])
        rng = np.maximum(ht - lt, np.float32(1e-9))
        dn_w = np.minimum(ot, ct) - lt
        up_w = ht - np.maximum(ot, ct)
        ok = vt & vc[14:-1] & np.isfinite(at_s) & ((ht - lt) > 0.0)
        bull = ok & np.isfinite(c_lo) & (cnt_lo >= 2) & (lt < c_lo - pen_atr * at_s) & (ct > c_lo) & (ct > pmid) & (dn_w >= wick_frac * rng)
        bear = ok & np.isfinite(c_hi) & (cnt_hi >= 2) & (ht > c_hi + pen_atr * at_s) & (ct < c_hi) & (ct < pmid) & (up_w >= wick_frac * rng)
        s_blk, e_blk, st_blk = _resolve_conflict(bull, bear, ct, ct, lt, ht)
        side[15:, sl] = s_blk
        entry[15:, sl] = e_blk
        stop[15:, sl] = st_blk
    return side, entry, stop


def _sig_htf_sons(f: Dict[str, Any], profile: int):
    """HTF SONS proxy: sweep prior-week / prior-session extreme then LTF shift."""
    if f["tf_mode"] == "weekly":
        return _empty_signal(*f["shape"])
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    use_weekly_ref = (f["tf_mode"] == "delivery") or (profile == 1)
    ref_h = f["prev_week_h"] if use_weekly_ref else f["prev_sess_h"]
    ref_l = f["prev_week_l"] if use_weekly_ref else f["prev_sess_l"]
    lb = (8, 5, 12)[profile]
    k_disp = np.float32((0.80, 1.20, 0.55)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    p3_hi, p3_lo = _rolling_prev_max_min_count(h, l, v, 3, min_valid=2)

    sl_age = np.full(N, 9999, dtype=np.int32)
    sl_ext = np.full(N, np.nan, dtype=np.float32)
    sh_age = np.full(N, 9999, dtype=np.int32)
    sh_ext = np.full(N, np.nan, dtype=np.float32)

    body = np.abs(c - o)
    for t in range(4, T):
        sl_age += 1
        sh_age += 1
        vm = v[t] & np.isfinite(atr[t]) & np.isfinite(ref_h[t]) & np.isfinite(ref_l[t])
        # Shift confirmation strictly after sweep
        bull = vm & (sl_age >= 1) & (sl_age <= lb) & np.isfinite(p3_hi[t]) & (c[t] > ref_l[t]) & (c[t] > p3_hi[t]) & (c[t] > o[t]) & (body[t] >= k_disp * atr[t])
        bear = vm & (sh_age >= 1) & (sh_age <= lb) & np.isfinite(p3_lo[t]) & (c[t] < ref_h[t]) & (c[t] < p3_lo[t]) & (c[t] < o[t]) & (body[t] >= k_disp * atr[t])
        only_b = bull & (~bear)
        only_s = bear & (~bull)
        if np.any(only_b):
            side[t, only_b] = 1
            entry[t, only_b] = c[t, only_b]
            stop[t, only_b] = np.minimum(sl_ext[only_b], l[t, only_b])
            sl_age[only_b] = 9999
        if np.any(only_s):
            side[t, only_s] = -1
            entry[t, only_s] = c[t, only_s]
            stop[t, only_s] = np.maximum(sh_ext[only_s], h[t, only_s])
            sh_age[only_s] = 9999

        new_l = vm & (l[t] < ref_l[t])
        new_h = vm & (h[t] > ref_h[t])
        if np.any(new_l):
            sl_ext[new_l] = np.where(sl_age[new_l] <= lb, np.minimum(sl_ext[new_l], l[t, new_l]), l[t, new_l])
            sl_age[new_l] = 0
        if np.any(new_h):
            sh_ext[new_h] = np.where(sh_age[new_h] <= lb, np.maximum(sh_ext[new_h], h[t, new_h]), h[t, new_h])
            sh_age[new_h] = 0
    return side, entry, stop


def _sig_broadening_reversal(f: Dict[str, Any], profile: int):
    """Megaphone reversal: expanding HH & LL confirmed swings + sweep reclaim."""
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, psh, lsl, psl = f["last_sw_h"], f["prev_sw_h"], f["last_sw_l"], f["prev_sw_l"]
    lsh_b, lsl_b = f["last_sw_h_bar"], f["last_sw_l_bar"]
    max_age = (60, 40, 90)[profile]
    exp_atr = np.float32((0.30, 0.60, 0.10)[profile])
    ok = (
        v
        & np.isfinite(atr)
        & np.isfinite(lsh)
        & np.isfinite(psh)
        & np.isfinite(lsl)
        & np.isfinite(psl)
        & (lsh > psh + exp_atr * atr)
        & (lsl < psl - exp_atr * atr)
    )
    t_idx = np.arange(c.shape[0], dtype=np.int32)[:, None]
    fresh = (lsh_b >= 0) & (lsl_b >= 0) & ((t_idx - np.minimum(lsh_b, lsl_b)) <= max_age)
    bull = ok & fresh & (l < lsl) & (c > lsl) & (c > o)
    bear = ok & fresh & (h > lsh) & (c < lsh) & (c < o)
    return _resolve_conflict(bull, bear, c, c, l, h)


def _sig_smt_niftybees(f: Dict[str, Any], profile: int):
    """Synchronous cross-market SMT divergence against NIFTYBEES only."""
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    lsh, lsl = f["last_sw_h"], f["last_sw_l"]
    bl, bh, bv, bat = f["bench_l"], f["bench_h"], f["bench_valid"], f["bench_atr14"]
    blsh, blsl = f["bench_last_sw_h"], f["bench_last_sw_l"]
    div_atr = np.float32((0.0, 0.15, -0.05)[profile])
    sync_w = (3, 4, 2)[profile]
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T < 6:
        return side, entry, stop

    # Rolling benchmark extremes over [t-sync_w+1 .. t] strictly causal
    b_rec_l = np.full(T, np.nan, dtype=np.float32)
    b_rec_h = np.full(T, np.nan, dtype=np.float32)
    for t in range(sync_w - 1, T):
        bv_s = bv[t - sync_w + 1 : t + 1]
        if np.any(bv_s):
            b_rec_l[t] = float(np.min(bl[t - sync_w + 1 : t + 1][bv_s]))
            b_rec_h[t] = float(np.max(bh[t - sync_w + 1 : t + 1][bv_s]))

    for t in range(sync_w, T):
        if not (bv[t] and np.isfinite(bat[t])):
            continue
        vm = v[t] & v[t - 1] & np.isfinite(atr[t])
        # Bullish SMT: stock sweeps below last_sw_l while NIFTYBEES holds higher low above bench_last_sw_l
        b_holds_hl = np.isfinite(blsl[t]) and np.isfinite(b_rec_l[t]) and (b_rec_l[t] > blsl[t] + div_atr * bat[t])
        b_holds_lh = np.isfinite(blsh[t]) and np.isfinite(b_rec_h[t]) and (b_rec_h[t] < blsh[t] - div_atr * bat[t])
        bull = vm & b_holds_hl & np.isfinite(lsl[t]) & (l[t] < lsl[t]) & (c[t] > lsl[t]) & (c[t] > h[t - 1])
        bear = vm & b_holds_lh & np.isfinite(lsh[t]) & (h[t] > lsh[t]) & (c[t] < lsh[t]) & (c[t] < l[t - 1])
        s_t, e_t, st_t = _resolve_conflict(bull, bear, c[t], c[t], l[t], h[t])
        side[t] = s_t
        entry[t] = e_t
        stop[t] = st_t
    return side, entry, stop


def _sig_rs_nifty_proxy(f: Dict[str, Any], profile: int):
    """Relative-strength ES/NQ family proxy: stock vs NIFTYBEES leadership."""
    h, l, c, v, atr = f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bc, bv = f["bench_c"], f["bench_valid"]
    blsh, blsl = f["bench_last_sw_h"], f["bench_last_sw_l"]
    look = (20, 30, 10)[profile]
    rs_thr = np.float32((0.02, 0.04, 0.01)[profile])
    T, N = c.shape
    side, entry, stop = _empty_signal(T, N)
    if T <= look + 5:
        return side, entry, stop

    r10_hi, r10_lo = _rolling_prev_max_min_count(h, l, v, 10, min_valid=5)
    r5_hi, r5_lo = _rolling_prev_max_min_count(h, l, v, 5, min_valid=3)

    # Excess log return vs NIFTYBEES over lookback + positive/negative 5-bar slope
    b_ok = bv[look:] & bv[:-look] & (bc[look:] > 0) & (bc[:-look] > 0)
    b_ret = np.where(b_ok, np.log(bc[look:] / np.where(bc[:-look] > 0, bc[:-look], np.float32(1.0))), np.nan).astype(np.float32)

    s_ok = v[look:] & v[:-look] & np.isfinite(atr[look:])
    s_ret = np.where(s_ok, np.log(c[look:] / np.where(c[:-look] > 0, c[:-look], np.float32(1.0))), np.nan).astype(np.float32)
    rs = s_ret - b_ret[:, None]

    # 5-bar RS slope
    rs_slope = np.full(rs.shape, np.nan, dtype=np.float32)
    if rs.shape[0] > 5:
        rs_slope[5:] = rs[5:] - rs[:-5]

    b_bull_ctx = bv[look:] & np.isfinite(blsl[look:]) & (bc[look:] > blsl[look:])
    b_bear_ctx = bv[look:] & np.isfinite(blsh[look:]) & (bc[look:] < blsh[look:])

    raw_b = s_ok & b_bull_ctx[:, None] & np.isfinite(rs) & np.isfinite(rs_slope) & (rs >= rs_thr) & (rs_slope > 0.0) & np.isfinite(r10_hi[look:]) & (c[look:] > r10_hi[look:])
    raw_s = s_ok & b_bear_ctx[:, None] & np.isfinite(rs) & np.isfinite(rs_slope) & (rs <= -rs_thr) & (rs_slope < 0.0) & np.isfinite(r10_lo[look:]) & (c[look:] < r10_lo[look:])

    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    bull[look + 1 :] = raw_b[1:] & (~raw_b[:-1])
    bear[look + 1 :] = raw_s[1:] & (~raw_s[:-1])
    b_st = np.where(np.isfinite(r5_lo), np.minimum(l, r5_lo), l)
    s_st = np.where(np.isfinite(r5_hi), np.maximum(h, r5_hi), h)
    return _resolve_conflict(bull, bear, c, c, b_st, s_st)


def _sig_daily_bias_pullback(f: Dict[str, Any], profile: int):
    """Executable proxy driven by 2-completed-session daily bias overlay."""
    if f["tf_mode"] == "weekly":
        return _empty_signal(*f["shape"])
    o, h, l, c, v, atr = f["o"], f["h"], f["l"], f["c"], f["valid"], f["atr14"]
    bf, sf = f["bull_fvg"], f["bear_fvg"]
    flo, fhi = f["fvg_lo"], f["fvg_hi"]
    bias = f["daily_bias"]
    min_gap = np.float32((0.15, 0.30, 0.05)[profile])
    req_fvg_only = profile == 1
    wick_thr = np.float32((0.45, 0.55, 0.30)[profile])
    T, N = c.shape
    bull = np.zeros((T, N), dtype=bool)
    bear = np.zeros((T, N), dtype=bool)
    b_e = np.full((T, N), np.nan, dtype=np.float32)
    b_st = np.full((T, N), np.nan, dtype=np.float32)
    s_e = np.full((T, N), np.nan, dtype=np.float32)
    s_st = np.full((T, N), np.nan, dtype=np.float32)

    if T >= 3:
        ok = v[2:] & v[1:-1] & np.isfinite(atr[2:])
        gap = fhi[2:] - flo[2:]
        b_fvg = bf[2:] & (gap >= min_gap * atr[2:])
        s_fvg = sf[2:] & (gap >= min_gap * atr[2:])
        pmid = np.float32(0.5) * (o[1:-1] + c[1:-1])
        rng = np.maximum(h[2:] - l[2:], np.float32(1e-9))
        clv = (c[2:] - l[2:]) / rng
        b_rej = (l[2:] < pmid) & (c[2:] > o[2:]) & (clv >= np.float32(0.65)) & ((np.minimum(o[2:], c[2:]) - l[2:]) >= wick_thr * rng)
        s_rej = (h[2:] > pmid) & (c[2:] < o[2:]) & (clv <= np.float32(0.35)) & ((h[2:] - np.maximum(o[2:], c[2:])) >= wick_thr * rng)
        if req_fvg_only:
            b_trig, s_trig = b_fvg, s_fvg
        else:
            b_trig, s_trig = b_fvg | b_rej, s_fvg | s_rej
        bull[2:] = ok & (bias[2:] == 1) & b_trig
        bear[2:] = ok & (bias[2:] == -1) & s_trig

        ce = np.float32(0.5) * (flo[2:] + fhi[2:])
        mid = np.float32(0.5) * (o[2:] + c[2:])
        b_e[2:] = np.where(b_fvg, ce, mid)
        b_st[2:] = np.where(b_fvg, l[:-2], l[2:])
        s_e[2:] = np.where(s_fvg, ce, mid)
        s_st[2:] = np.where(s_fvg, h[:-2], h[2:])
    return _resolve_conflict(bull, bear, b_e, s_e, b_st, s_st)


_STRATEGY_DISPATCH = {
    "ctrl_raw_ob": _sig_ctrl_raw_ob,
    "ctrl_range_breakout": _sig_ctrl_range_breakout,
    "ctrl_range_breakout_pullback": _sig_ctrl_range_breakout_pullback,
    "order_block": _sig_order_block,
    "breaker_block": _sig_breaker_block,
    "mitigation_block": _sig_mitigation_block,
    "rejection_block": _sig_rejection_block,
    "propulsion_block": _sig_propulsion_block,
    "vacuum_block": _sig_vacuum_block,
    "balanced_price_range": _sig_balanced_price_range,
    "fvg_retest": _sig_fvg_retest,
    "ifvg": _sig_ifvg,
    "implied_fvg": _sig_implied_fvg,
    "liquidity_void": _sig_liquidity_void,
    "mss": _sig_mss,
    "cisd": _sig_cisd,
    "liquidity_sweep": _sig_liquidity_sweep,
    "liquidity_run": _sig_liquidity_run,
    "turtle_soup": _sig_turtle_soup,
    "ote_retracement": _sig_ote_retracement,
    "amd_session": _sig_amd_session,
    "amd_swing": _sig_amd_swing,
    "judas_swing_nse": _sig_judas_swing_nse,
    "silver_bullet_nse": _sig_silver_bullet_nse,
    "nse_early_reversal": _sig_nse_early_reversal,
    "nse_late_reversal": _sig_nse_late_reversal,
    "weekly_range_profile": _sig_weekly_range_profile,
    "unicorn": _sig_unicorn,
    "mmxm": _sig_mmxm,
    "irl_to_erl": _sig_irl_to_erl,
    "erl_to_irl": _sig_erl_to_irl,
    "sons": _sig_sons,
    "htf_sons": _sig_htf_sons,
    "broadening_reversal": _sig_broadening_reversal,
    "smt_niftybees": _sig_smt_niftybees,
    "rs_nifty_proxy": _sig_rs_nifty_proxy,
    "daily_bias_pullback": _sig_daily_bias_pullback,
}


def strategy_signal(
    slug: str, features: Dict[str, Any], profile: int = 0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Generate causal strategy signals from cached ``features``.

    Returns ``(side int8 [T,N], entry float32 [T,N], stop_anchor float32 [T,N],
    entry_policy int)`` where ``entry_policy == 0`` denotes limit touch and
    ``entry_policy == 3`` denotes buy/sell at next available open.
    """
    if slug not in FAMILIES:
        raise ValueError(f"Unknown strategy slug: {slug!r}")
    status = FAMILIES[slug]["status"]
    if status not in ("direct", "proxy"):
        raise ValueError(f"Strategy {slug!r} has status {status!r} and is not executable")
    if isinstance(profile, bool) or int(profile) not in VALID_PROFILES:
        raise ValueError(f"profile must be in {VALID_PROFILES}, got {profile!r}")
    p = int(profile)
    fn = _STRATEGY_DISPATCH[slug]
    entry_policy = int(FAMILY_META[slug]["entry_policy"])
    side, entry, stop_anchor = fn(features, p)
    return _finalize_signal(side, entry, stop_anchor, features, entry_policy)


# ---------------------------------------------------------------------------
# Self-test (--self-test)
# ---------------------------------------------------------------------------

def _make_synthetic_panel(T: int = 420, N: int = 24, tf: str = "5m", seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    if tf in ("1d", "d", "daily"):
        base = _date(2024, 1, 1).toordinal()
        # Skip weekends
        d_list: List[int] = []
        ord_cur = base
        while len(d_list) < T:
            dt = _date.fromordinal(ord_cur)
            if dt.weekday() < 5:
                d_list.append(dt.year * 10000 + dt.month * 100 + dt.day)
            ord_cur += 1
        dates = np.array(d_list, dtype=np.int64)
        minutes = np.zeros(T, dtype=np.int32)
    elif tf in ("1w", "w", "weekly"):
        base = _date(2020, 1, 6).toordinal()
        d_list = []
        for t in range(T):
            dt = _date.fromordinal(base + 7 * t)
            d_list.append(dt.year * 10000 + dt.month * 100 + dt.day)
        dates = np.array(d_list, dtype=np.int64)
        minutes = np.zeros(T, dtype=np.int32)
    else:
        # 5m/15m intraday NSE sessions (09:15..15:15 = 25 bars per day at 15m, or 36 bars at 10m)
        bars_per_day = 25
        start_ord = _date(2024, 1, 2).toordinal()
        d_list = []
        m_list: List[int] = []
        ord_cur = start_ord
        while len(d_list) < T:
            dt = _date.fromordinal(ord_cur)
            if dt.weekday() < 5:
                ymd = dt.year * 10000 + dt.month * 100 + dt.day
                for b in range(bars_per_day):
                    if len(d_list) >= T:
                        break
                    d_list.append(ymd)
                    m_list.append(555 + 15 * b)  # 09:15 .. 15:15 IST
            ord_cur += 1
        dates = np.array(d_list, dtype=np.int64)
        minutes = np.array(m_list, dtype=np.int32)

    # Generate realistic alternating impulse/range waves so all patterns occur
    t_ax = np.arange(T, dtype=np.float32)[:, None]
    phases = rng.uniform(0, 2 * np.pi, size=(1, N)).astype(np.float32)
    freqs = rng.uniform(0.08, 0.25, size=(1, N)).astype(np.float32)
    wave = 0.012 * np.sin(t_ax * freqs + phases) + 0.006 * np.sin(t_ax * 0.03 + 2.0 * phases)
    noise = rng.normal(0.0, 0.012, size=(T, N)).astype(np.float32)
    # Inject periodic spikes/displacement bars
    spikes = (rng.random((T, N)) < 0.08).astype(np.float32) * rng.choice(
        np.array([-1.0, 1.0], dtype=np.float32), size=(T, N)
    ) * rng.uniform(0.02, 0.05, size=(T, N)).astype(np.float32)

    rets = wave + noise + spikes
    c = (100.0 * np.exp(np.cumsum(rets, axis=0))).astype(np.float32)
    o = np.empty_like(c)
    o[0] = c[0] * np.float32(0.998)
    o[1:] = c[:-1] * (1.0 + rng.normal(0.0, 0.004, size=(T - 1, N)).astype(np.float32))
    wick_up = np.abs(rng.normal(0.005, 0.007, size=(T, N))).astype(np.float32)
    wick_dn = np.abs(rng.normal(0.005, 0.007, size=(T, N))).astype(np.float32)
    h = (np.maximum(o, c) * (1.0 + wick_up)).astype(np.float32)
    l = (np.minimum(o, c) * np.maximum(0.5, 1.0 - wick_dn)).astype(np.float32)
    v = rng.integers(1000, 100000, size=(T, N)).astype(np.float32)

    # Inject missing candles (~4% random + one halted symbol day block)
    miss = rng.random((T, N)) < 0.04
    miss[30:45, 0] = True
    o[miss] = np.nan
    h[miss] = np.nan
    l[miss] = np.nan
    c[miss] = np.nan
    v[miss] = np.nan

    # Benchmark NIFTYBEES
    b_ret = (0.008 * np.sin(np.arange(T, dtype=np.float32) * 0.11) + rng.normal(0.0, 0.008, size=T)).astype(np.float32)
    bc = (220.0 * np.exp(np.cumsum(b_ret))).astype(np.float32)
    bo = np.empty_like(bc)
    bo[0] = bc[0]
    bo[1:] = bc[:-1]
    bh = (np.maximum(bo, bc) * (1.0 + np.abs(rng.normal(0.004, 0.004, size=T)).astype(np.float32))).astype(np.float32)
    bl = (np.minimum(bo, bc) * np.maximum(0.5, 1.0 - np.abs(rng.normal(0.004, 0.004, size=T)).astype(np.float32))).astype(np.float32)

    return {
        "o": o,
        "h": h,
        "l": l,
        "c": c,
        "v": v,
        "dates": dates,
        "minutes": minutes,
        "trade_start": 30,
        "symbols": [f"SYM{i:03d}" for i in range(N)],
        "prior_turnover": np.full((T, N), 5e7, dtype=np.float32),
        "age": np.full((T, N), 250, dtype=np.int32),
        "bench_o": bo,
        "bench_h": bh,
        "bench_l": bl,
        "bench_c": bc,
    }


def _mutate_panel_future(panel: Dict[str, Any], cut: int) -> Dict[str, Any]:
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in panel.items()}
    s = slice(cut + 1, None)
    # Drastic price scaling, flipped candles, NaN holes, and benchmark crash
    out["o"][s] = out["o"][s] * np.float32(3.7)
    out["h"][s] = out["h"][s] * np.float32(5.1)
    out["l"][s] = out["l"][s] * np.float32(0.4)
    out["c"][s] = out["c"][s] * np.float32(2.2)
    out["v"][s] = out["v"][s] * np.float32(9.0)
    out["o"][cut + 1 : min(cut + 6, out["o"].shape[0]), ::2] = np.nan
    out["h"][cut + 1 : min(cut + 6, out["o"].shape[0]), ::2] = np.nan
    out["l"][cut + 1 : min(cut + 6, out["o"].shape[0]), ::2] = np.nan
    out["c"][cut + 1 : min(cut + 6, out["o"].shape[0]), ::2] = np.nan
    out["bench_o"][s] *= np.float32(0.25)
    out["bench_h"][s] *= np.float32(0.25)
    out["bench_l"][s] *= np.float32(0.25)
    out["bench_c"][s] *= np.float32(0.25)
    return out


def _assert_signal_invariants(slug: str, profile: int, out: Tuple[np.ndarray, np.ndarray, np.ndarray, int], feat: Dict[str, Any]) -> int:
    side, entry, stop, policy = out
    T, N = feat["shape"]
    assert isinstance(policy, int) and policy in (0, 3), f"{slug}[p{profile}]: bad entry_policy {policy!r}"
    assert side.shape == (T, N) and side.dtype == np.int8, f"{slug}[p{profile}]: bad side shape/dtype"
    assert entry.shape == (T, N) and entry.dtype == np.float32, f"{slug}[p{profile}]: bad entry shape/dtype"
    assert stop.shape == (T, N) and stop.dtype == np.float32, f"{slug}[p{profile}]: bad stop shape/dtype"
    assert set(np.unique(side)).issubset({-1, 0, 1}), f"{slug}[p{profile}]: invalid side values"
    active = side != 0
    assert np.all(np.isnan(entry[~active])), f"{slug}[p{profile}]: non-NaN entry on inactive bar"
    assert np.all(np.isnan(stop[~active])), f"{slug}[p{profile}]: non-NaN stop on inactive bar"
    assert np.all(np.isfinite(entry[active]) & (entry[active] > 0)), f"{slug}[p{profile}]: invalid active entry"
    assert np.all(np.isfinite(stop[active]) & (stop[active] > 0)), f"{slug}[p{profile}]: invalid active stop"
    lm = side == 1
    sm = side == -1
    assert np.all(stop[lm] < entry[lm]), f"{slug}[p{profile}]: long stop >= entry"
    assert np.all(stop[sm] > entry[sm]), f"{slug}[p{profile}]: short stop <= entry"
    assert not np.any(active & (~feat["valid"])), f"{slug}[p{profile}]: signal on invalid/missing candle"
    tsm = feat["trade_start_mask"]
    allowed = tsm[:, None] if tsm.ndim == 1 else tsm
    assert not np.any(active & (~allowed)), f"{slug}[p{profile}]: signal before trade_start"
    return int(np.sum(active))


def _test_missing_candle_isolation() -> None:
    """Verify missing bars never create phantom 3-candle FVGs or 2L2R swings,
    and crafted true gaps trigger vacuum_block cleanly."""
    T, N = 12, 2
    dates = np.full(T, 20240201, dtype=np.int64)
    minutes = 555 + 15 * np.arange(T, dtype=np.int32)
    o = np.full((T, N), 100.0, dtype=np.float32)
    h = np.full((T, N), 101.0, dtype=np.float32)
    l = np.full((T, N), 99.0, dtype=np.float32)
    c = np.full((T, N), 100.5, dtype=np.float32)
    v = np.full((T, N), 1000.0, dtype=np.float32)
    # Create apparent bull FVG across bars 4, 5, 6 in BOTH cols, then erase bar 5 in col 1
    h[4, :] = 101.0
    l[6, :] = 105.0
    o[6, :] = 105.5
    c[6, :] = 106.0
    h[6, :] = 106.5
    o[5, :] = 101.0
    h[5, :] = 105.5
    l[5, :] = 100.5
    c[5, :] = 105.2
    o[5, 1] = h[5, 1] = l[5, 1] = c[5, 1] = v[5, 1] = np.nan
    # Create apparent 2L2R peak at bar 8, then erase bar 9 in col 1
    h[8, :] = 112.0
    c[8, :] = 111.0
    o[8, :] = 109.0
    l[8, :] = 108.5
    o[9, 1] = h[9, 1] = l[9, 1] = c[9, 1] = v[9, 1] = np.nan

    panel = {
        "o": o, "h": h, "l": l, "c": c, "v": v,
        "dates": dates, "minutes": minutes, "trade_start": 0,
        "symbols": ["A", "B"], "prior_turnover": np.full((T, N), 1e7, dtype=np.float32),
        "age": np.full((T, N), 100, dtype=np.int32),
        "bench_o": o[:, 0], "bench_h": h[:, 0], "bench_l": l[:, 0], "bench_c": c[:, 0],
    }
    feat = build_features(panel, "15m")
    assert feat["bull_fvg"][6, 0], "Valid 3-candle FVG in col 0 should be detected"
    assert not feat["bull_fvg"][6, 1], "Missing middle candle must suppress FVG"
    assert feat["sw_h_conf"][10, 0], "Valid 2L2R swing high in col 0 should confirm at bar 10"
    assert not feat["sw_h_conf"][10, 1], "Missing right candle must suppress 2L2R swing"
    assert not np.any(feat["sw_h_conf"][:10, 0] & (feat["last_sw_h_bar"][:10, 0] == 8)), "Swing must not confirm early"

    # Cross-day FVG suppression for intraday
    dates2 = dates.copy()
    dates2[6:] = 20240202
    panel2 = dict(panel, dates=dates2)
    feat2 = build_features(panel2, "15m")
    assert not feat2["bull_fvg"][6, 0], "Intraday FVG must not cross session boundary"

    # Crafted true gap for vacuum_block positive check (bar 6 gaps cleanly above bar 5)
    o3 = np.full((T, N), 100.0, dtype=np.float32)
    h3 = np.full((T, N), 101.0, dtype=np.float32)
    l3 = np.full((T, N), 99.0, dtype=np.float32)
    c3 = np.full((T, N), 100.5, dtype=np.float32)
    l3[6, 0] = 104.0
    o3[6, 0] = 104.2
    c3[6, 0] = 105.0
    h3[6, 0] = 105.2
    panel3 = dict(panel, o=o3, h=h3, l=l3, c=c3, dates=dates2)
    f3 = build_features(panel3, "15m")
    sv, ev, stv, polv = strategy_signal("vacuum_block", f3, 0)
    assert polv == 0 and sv[6, 0] == 1 and np.isclose(ev[6, 0], 104.0) and np.isclose(stv[6, 0], 101.0), (
        f"Expected bullish vacuum_block at (6,0), got side={sv[6,0]}, e={ev[6,0]}, st={stv[6,0]}"
    )


def _run_self_test() -> int:
    print("=== indian_ict_wide_signals.py self-test ===")
    req_keys = {"name", "status", "sources", "styles", "definition", "limitations"}
    for slug, meta in FAMILIES.items():
        assert set(meta.keys()) == req_keys, f"{slug}: keys mismatch {set(meta.keys())}"
        assert meta["status"] in VALID_STATUSES, f"{slug}: invalid status {meta['status']}"
        assert isinstance(meta["styles"], tuple) and len(meta["styles"]) > 0, f"{slug}: styles must be non-empty tuple"
        assert all(st in VALID_STYLES for st in meta["styles"]), f"{slug}: invalid style"
    non_ctrl_exec = [s for s in EXECUTABLE_SLUGS if not FAMILY_META[s]["is_control"]]
    ctrl_exec = [s for s in EXECUTABLE_SLUGS if FAMILY_META[s]["is_control"]]
    print(f"FAMILIES total={len(FAMILIES)} | exec={len(EXECUTABLE_SLUGS)} (strategies={len(non_ctrl_exec)}, controls={len(ctrl_exec)}) | overlay={sum(v['status']=='overlay' for v in FAMILIES.values())} | blocked={sum(v['status']=='blocked' for v in FAMILIES.values())}")
    assert len(non_ctrl_exec) >= 25, "Must expose >= 25 non-control executable strategies"

    # Non-executable guard
    p_intra = _make_synthetic_panel(T=500, N=32, tf="15m", seed=7)
    p_daily = _make_synthetic_panel(T=360, N=24, tf="1d", seed=13)
    p_weekly = _make_synthetic_panel(T=220, N=16, tf="1w", seed=23)

    t0 = time.perf_counter()
    f_intra = build_features(p_intra, "15m")
    dt_intra = time.perf_counter() - t0
    f_daily = build_features(p_daily, "1d")
    f_weekly = build_features(p_weekly, "1w")
    print(f"build_features(500x32 intraday) = {dt_intra:.3f}s")

    for bad_slug in ("silver_bullet_canonical", "sd_projection", "daily_bias_two_session", "nonexistent_slug"):
        try:
            strategy_signal(bad_slug, f_intra, 0)
            raise AssertionError(f"Expected ValueError for non-executable slug {bad_slug}")
        except ValueError:
            pass

    # Overlay helper sanity checks
    pd_arr = compute_pd_arrays(f_daily)
    assert pd_arr["equilibrium"].shape == f_daily["shape"]
    lr_cls = classify_liquidity_resistance(f_daily)
    assert lr_cls["lrlr_bull"].shape == f_daily["shape"]
    sdp = sd_projection_levels(np.array([100.0]), np.array([110.0]), np.array([1], dtype=np.int8))
    assert np.isclose(sdp["-1.0"][0], 120.0) and np.isclose(sdp["-2.0"][0], 130.0)

    # Missing-candle and cross-day FVG unit test
    _test_missing_candle_isolation()
    print("Missing-candle & cross-day FVG isolation: PASS")

    # Full matrix: all executable slugs x 3 profiles across intraday & daily (+ weekly check)
    counts_intra: Dict[str, Tuple[int, int, int]] = {}
    counts_daily: Dict[str, Tuple[int, int, int]] = {}
    active_sets: Dict[str, np.ndarray] = {}

    for slug in EXECUTABLE_SLUGS:
        ci = []
        cd = []
        for prof in VALID_PROFILES:
            out_i = strategy_signal(slug, f_intra, prof)
            n_i = _assert_signal_invariants(slug, prof, out_i, f_intra)
            ci.append(n_i)
            if prof == 0:
                active_sets[slug] = out_i[0].ravel()

            out_d = strategy_signal(slug, f_daily, prof)
            n_d = _assert_signal_invariants(slug, prof, out_d, f_daily)
            cd.append(n_d)

            out_w = strategy_signal(slug, f_weekly, prof)
            _assert_signal_invariants(slug, prof, out_w, f_weekly)
        counts_intra[slug] = tuple(ci)
        counts_daily[slug] = tuple(cd)

    print("Counts (intraday 500x32, daily 360x24) for profiles (0/1/2):")
    for slug in EXECUTABLE_SLUGS:
        print(f"  {slug:30s}  intra={counts_intra[slug]}  daily={counts_daily[slug]}")

    # Check pairwise distinctness (no accidental identical clone strategies)
    max_jacc = 0.0
    max_pair = ("", "")
    slugs_with_sig = [s for s in EXECUTABLE_SLUGS if np.any(active_sets[s] != 0)]
    for i in range(len(slugs_with_sig)):
        a = active_sets[slugs_with_sig[i]]
        for j in range(i + 1, len(slugs_with_sig)):
            b = active_sets[slugs_with_sig[j]]
            inter = int(np.sum((a != 0) & (a == b)))
            union = int(np.sum((a != 0) | (b != 0)))
            if union > 0:
                jacc = inter / union
                if jacc > max_jacc:
                    max_jacc = jacc
                    max_pair = (slugs_with_sig[i], slugs_with_sig[j])
    print(f"Distinctness check: {len(slugs_with_sig)}/{len(EXECUTABLE_SLUGS)} active on intraday | max pairwise Jaccard={max_jacc:.3f} {max_pair}")
    assert max_jacc < 0.99, f"Clone detected between {max_pair}: Jaccard={max_jacc:.3f}"

    # Mutated-future strict causality test across ALL executable families!
    cut = 300
    p_mut = _mutate_panel_future(p_intra, cut)
    f_mut = build_features(p_mut, "15m")
    for slug in EXECUTABLE_SLUGS:
        s1, e1, st1, pol1 = strategy_signal(slug, f_intra, 0)
        s2, e2, st2, pol2 = strategy_signal(slug, f_mut, 0)
        assert pol1 == pol2
        assert np.array_equal(s1[: cut + 1], s2[: cut + 1]), f"Causality leak in side for {slug}"
        assert np.array_equal(e1[: cut + 1], e2[: cut + 1], equal_nan=True), f"Causality leak in entry for {slug}"
        assert np.array_equal(st1[: cut + 1], st2[: cut + 1], equal_nan=True), f"Causality leak in stop for {slug}"
    print(f"Mutated-future causality test (cut={cut}, all {len(EXECUTABLE_SLUGS)} strategies): PASS")

    # Test catalog_files on synthetic temp directory
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        (tp / "ICT Order Block Guide.pdf").write_bytes(b"%PDF-1.4 order block")
        (tp / "ICT Order Block Guide (1).pdf").write_bytes(b"%PDF-1.4 order block")
        (tp / "Silver Bullet Notes.pdf").write_bytes(b"%PDF-1.4 sb")
        (tp / "Random Appendix.pdf").write_bytes(b"%PDF-1.4 other")
        crows = catalog_files(tp)
        assert len(crows) == 4
        by_name = {r["filename"]: r for r in crows}
        assert by_name["ICT Order Block Guide (1).pdf"]["disposition"] == "duplicate"
        assert "silver_bullet_nse" in by_name["Silver Bullet Notes.pdf"]["families"]
        assert by_name["Random Appendix.pdf"]["disposition"] == "reference"
    print("catalog_files synthetic test: PASS")

    # Memory estimate for 3500 x 2400
    est_bytes = 0
    for k, val in f_intra.items():
        if isinstance(val, np.ndarray) and val.ndim == 2:
            if k in ("o", "h", "l", "c", "v"):
                continue  # referenced from panel
            est_bytes += val.nbytes
    scale = (3500.0 * 2400.0) / float(f_intra["shape"][0] * f_intra["shape"][1])
    est_mb = (est_bytes * scale) / (1024.0 * 1024.0)
    print(f"Estimated extra RAM for features at 3500x2400 (intraday): {est_mb:.1f} MB (excluding panel OHLCV)")

    # Medium performance smoke check (no large allocs)
    p_med = _make_synthetic_panel(T=600, N=200, tf="15m", seed=99)
    tm0 = time.perf_counter()
    f_med = build_features(p_med, "15m")
    tm1 = time.perf_counter()
    _ = strategy_signal("order_block", f_med, 0)
    _ = strategy_signal("sons", f_med, 0)
    _ = strategy_signal("mmxm", f_med, 0)
    tm2 = time.perf_counter()
    print(f"Perf smoke (600x200): build_features={tm1-tm0:.3f}s, 3 strategies={tm2-tm1:.3f}s")

    # Read-only inspection of local ICT_books directory if present
    books_path = Path("ICT_books")
    if books_path.exists() and books_path.is_dir():
        real_rows = catalog_files(books_path)
        unmatched = [r["rel_path"] for r in real_rows if r["disposition"] == "reference"]
        print(f"Local ICT_books detected: {len(real_rows)} PDFs | unmatched={len(unmatched)}")
        for r in real_rows:
            print(f"  [{r['disposition']:9s}|{r['status']:9s}] {r['rel_path']} -> {r['families']}")
        assert len(unmatched) == 0, f"Unmapped ICT_books PDFs remain: {unmatched}"
        # Verify every basename referenced in FAMILIES['sources'] exists in ICT_books
        known_basenames = {r["filename"] for r in real_rows}
        for slug, meta in FAMILIES.items():
            for src in meta["sources"]:
                assert src in known_basenames, f"FAMILIES[{slug!r}] source missing from ICT_books: {src!r}"
        print("FAMILIES sources <-> ICT_books cross-check: PASS")
    else:
        print("Local ICT_books directory not found in CWD (skipped real-folder listing).")

    print("=== ALL SELF-TESTS PASSED ===")
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv[1:]:
        raise SystemExit(_run_self_test())
    print(
        f"indian_ict_wide_signals loaded: {len(FAMILIES)} families "
        f"({len(EXECUTABLE_SLUGS)} executable). Run with --self-test to verify."
    )

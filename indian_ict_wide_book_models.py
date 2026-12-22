"""OHLC adaptations of follow-up setups identified in the local PDF content audit."""

import numpy as np
from numba import njit

import indian_ict_wide_signals as base


MENTORSHIP = "2022 mentorship ict.pdf"
AUDIT = "NSE OHLC adaptation. Uses confirmed bars and modeled execution at a later bar."
INTRADAY_OR_DELIVERY = ("intraday", "delivery", "weekly")


def _family(name, definition, timeframes=("1h", "2h", "1d", "1w"), sources=(MENTORSHIP,)):
    return {
        "name": name, "definition": definition, "status": "proxy",
        "sources": sources, "styles": INTRADAY_OR_DELIVERY, "timeframes": timeframes,
        "limitations": AUDIT,
    }


FAMILIES = {
    "ict22_edge": _family("2022 sequence, gap edge", "Sweep, later structure break, then a new FVG limit at its nearer edge."),
    "ict22_mid": _family("2022 sequence, gap midpoint", "The same ordered sweep, break and FVG with a 50% midpoint limit."),
    "ict22_market": _family("2022 sequence, next open", "The same ordered setup with a market order at the next eligible open."),
    "ict22_break_fvg": _family("Break and FVG without sweep", "Confirmed displacement break, then a new FVG midpoint limit."),
    "ict22_mid_htf": _family("2022 sequence with completed-period bias", "Midpoint setup with aligned completed week and session bias."),
    "ict22_mid_room": _family("2022 sequence with clearance", "Midpoint setup requiring at least 1.5R of clearance to the prior range boundary."),
    "ndog_fade": _family("Daily opening gap reversal", "First session bar starts retracing a material daily gap. Enter toward the prior close.", ("1h", "2h", "1d"), ()),
    "ndog_continue": _family("Daily opening gap continuation", "First session bar extends a material daily gap. Enter in the gap direction.", ("1h", "2h", "1d"), ()),
    "nwog_fade": _family("Weekly opening gap reversal", "Fade a material prior-week-close to new-week-open gap after the first bar confirms.", sources=()),
    "nwog_continue": _family("Weekly opening gap continuation", "Trade continuation after the first bar extends a material weekly opening gap.", sources=()),
    "dual_raid": _family("Two-sided liquidity raid", "The opposite side of the fixed prior range is raided on a later bar. Trade its rejection."),
    "single_raid": _family("Single range raid control", "Trade rejection of the same prior range on its first raid."),
    "ipda_range_fade": _family("20/40/60-session range rejection", "Fade a wick through the prior 20, 40 or 60 completed daily sessions.", ("1d",), ()),
    "ipda_range_continue": _family("20/40/60-session range break", "Trade a close through the prior 20, 40 or 60 completed daily sessions.", ("1d",), ()),
}


def catalog_files(books_dir):
    return base.catalog_files(books_dir)


def build_features(panel, tf):
    features = base.build_features(panel, tf)
    periods = base._compute_group_ohlc(
        features["o"], features["h"], features["l"], features["c"], features["valid"],
        features["week_id"], need_running=False, need_prev2_bias=True,
    )
    features["completed_week_bias"] = periods["daily_bias"]
    return features


@njit(cache=True, nogil=True)
def _sequence(o, h, l, c, valid, atr, swing_hi, swing_lo, bull, bear, gap_lo, gap_hi,
              require_sweep, width, displacement):
    n_bars, n_stocks = c.shape
    side = np.zeros(c.shape, np.int8)
    entry = np.full(c.shape, np.nan, np.float32)
    stops = np.full(c.shape, np.nan, np.float32)
    for j in range(n_stocks):
        direction, raid_bar, break_bar = 0, -100, -100
        anchor = np.nan
        for t in range(1, n_bars):
            if not valid[t, j]:
                direction, raid_bar, break_bar = 0, -100, -100
                continue
            high, low = swing_hi[t - 1, j], swing_lo[t - 1, j]
            price = c[t, j]
            if 1 <= t - break_bar <= 3 and direction != 0:
                if (direction == 1 and bull[t, j]) or (direction == -1 and bear[t, j]):
                    edge = gap_hi[t, j] if direction == 1 else gap_lo[t, j]
                    midpoint = (gap_hi[t, j] + gap_lo[t, j]) / 2.0
                    side[t, j] = direction
                    entry[t, j] = edge * (1.0 - width) + midpoint * width
                    stops[t, j] = anchor
                    direction, raid_bar, break_bar = 0, -100, -100
                    continue
            body = price - o[t, j]
            shift = 0
            if c[t - 1, j] <= high < price and body >= displacement * atr[t, j]:
                shift = 1
            elif c[t - 1, j] >= low > price and -body >= displacement * atr[t, j]:
                shift = -1
            if shift != 0 and (not require_sweep or (shift == direction and 1 <= t - raid_bar <= 8)):
                if not require_sweep:
                    anchor = l[t, j] if shift == 1 else h[t, j]
                direction, break_bar = shift, t
                if require_sweep:
                    raid_bar = -100
                continue
            if require_sweep:
                raid_long = l[t, j] < low < price
                raid_short = h[t, j] > high > price
                if raid_long != raid_short:
                    direction = 1 if raid_long else -1
                    anchor = l[t, j] if raid_long else h[t, j]
                    raid_bar, break_bar = t, -100
    return side, entry, stops


@njit(cache=True, nogil=True)
def _range_raids(h, l, c, valid, prior_hi, prior_lo, dual, horizon):
    n_bars, n_stocks = c.shape
    side = np.zeros(c.shape, np.int8)
    for j in range(n_stocks):
        last_side, first_t = 0, -100
        bound_hi, bound_lo = np.nan, np.nan
        for t in range(n_bars):
            if not valid[t, j]:
                last_side = 0
                continue
            close = c[t, j]
            if dual and last_side != 0 and t - first_t <= horizon:
                if last_side == 1 and h[t, j] > bound_hi > close >= bound_lo:
                    side[t, j], last_side = -1, 0
                elif last_side == -1 and l[t, j] < bound_lo < close <= bound_hi:
                    side[t, j], last_side = 1, 0
                continue
            hi, lo = prior_hi[t, j], prior_lo[t, j]
            long = l[t, j] < lo < close <= hi
            short = h[t, j] > hi > close >= lo
            last_side = 0
            if long != short:
                last_side = 1 if long else -1
                first_t, bound_hi, bound_lo = t, hi, lo
                if not dual:
                    side[t, j] = last_side
    return side


def _gap(f, weekly, fade, profile):
    groups = f["week_id"] if weekly else f["session_id"]
    new_group = np.r_[False, groups[1:] != groups[:-1]][:, None]
    previous = f["prev_week_c"] if weekly else f["prev_sess_c"]
    start, close = f["o"], f["c"]
    atr = f["atr14"]
    opening_gap = start - previous
    threshold = (0.30, 0.15, 0.60)[profile]
    direction = np.where(opening_gap > 0, 1, -1)
    substantial = new_group & (abs(opening_gap) >= threshold * atr) & (atr > 0)
    move = direction * (close - start)
    if fade:
        confirms = (move < 0) & (direction * (close - previous) >= 0.10 * atr)
        return np.where(substantial & confirms, -direction, 0)
    return np.where(substantial & (move > 0), direction, 0)


def strategy_signal(slug, f, profile=0):
    policy = 3
    close, high, low = f["c"], f["h"], f["l"]
    if slug.startswith("ict22_"):
        side, entry, stop = _sequence(
            f["o"], high, low, close, f["valid"], f["atr14"], f["last_sw_h"], f["last_sw_l"],
            f["bull_fvg"], f["bear_fvg"], f["fvg_lo"], f["fvg_hi"], slug != "ict22_break_fvg",
            0.0 if slug == "ict22_edge" else 1.0, (0.80, 0.55, 1.15)[profile],
        )
        if slug == "ict22_market":
            entry = close
        else:
            policy = 0
        if slug == "ict22_mid_htf":
            side = np.where((side == f["completed_week_bias"]) & (side == f["daily_bias"]), side, 0)
        if slug == "ict22_mid_room":
            boundary = np.where(side > 0, f["prev_week_h"], f["prev_week_l"])
            side = np.where(side * (boundary - entry) >= 1.5 * abs(entry - stop), side, 0)
        return base._finalize_signal(side, entry, stop, f, policy)

    if slug.startswith(("ndog_", "nwog_")):
        side = _gap(f, slug.startswith("nwog_"), slug.endswith("_fade"), profile)
    elif slug in ("dual_raid", "single_raid"):
        window = (10, 5, 20)[profile]
        hi, lo = base._rolling_prev_max_min_count(high, low, f["valid"], window, min_valid=window)
        side = _range_raids(high, low, close, f["valid"], hi, lo, slug == "dual_raid", 6)
    else:
        window = (40, 20, 60)[profile]
        hi, lo = base._rolling_prev_max_min_count(high, low, f["valid"], window, min_valid=window)
        if slug.endswith("_fade"):
            side = _range_raids(high, low, close, f["valid"], hi, lo, False, 0)
        else:
            body = close - f["o"]
            side = np.where((close > hi) & (body > 0), 1, np.where((close < lo) & (body < 0), -1, 0))
    stop = np.where(side > 0, low, high)
    return base._finalize_signal(side, close, stop, f, policy)

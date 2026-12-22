"""Standalone Numba portfolio simulation kernel for the NSE Order Block study."""

import math
import numpy as np
from numba import njit


INITIAL_CAPITAL = 1_000_000.0
NSE_FEE_SWITCH_DATE = 20260301
INTRADAY_SQUAREOFF_MINUTE = 915

PARAM_NAMES = (
    "side_mode",
    "swing_idx",
    "atr_idx",
    "atr_buffer",
    "stop_buffer_pct",
    "min_stop",
    "max_stop",
    "tp1",
    "tp2",
    "entry_expiry",
    "timeout",
    "be_mode",
    "be_speed",
    "be_volume",
    "be_offset",
    "be_candle",
    "partial",
    "trail_mode",
    "trail_atr",
    "sma",
    "polarity",
    "room",
    "mkt_trend",
    "max_mkt_dd",
    "min_breadth",
    "max_breadth",
    "slots",
    "max_weight",
    "risk",
    "max_new_day",
    "universe",
)

P_SIDE_MODE = 0
P_SWING_IDX = 1
P_ATR_IDX = 2
P_ATR_BUFFER = 3
P_STOP_BUFFER_PCT = 4
P_MIN_STOP = 5
P_MAX_STOP = 6
P_TP1 = 7
P_TP2 = 8
P_ENTRY_EXPIRY = 9
P_TIMEOUT = 10
P_BE_MODE = 11
P_BE_SPEED = 12
P_BE_VOLUME = 13
P_BE_OFFSET = 14
P_BE_CANDLE = 15
P_PARTIAL = 16
P_TRAIL_MODE = 17
P_TRAIL_ATR = 18
P_SMA = 19
P_POLARITY = 20
P_ROOM = 21
P_MKT_TREND = 22
P_MAX_MKT_DD = 23
P_MIN_BREADTH = 24
P_MAX_BREADTH = 25
P_SLOTS = 26
P_MAX_WEIGHT = 27
P_RISK = 28
P_MAX_NEW_DAY = 29
P_UNIVERSE = 30

METRIC_NAMES = (
    "NET_RETURN_PCT",
    "MAX_DRAWDOWN_PCT",
    "TRADES",
    "WIN_RATE_PCT",
    "PROFIT_FACTOR",
    "TOTAL_FEES",
    "LONG_TRADES",
    "SHORT_TRADES",
    "ANNUALIZED_SHARPE",
)

M_NET_RETURN_PCT = 0
M_MAX_DRAWDOWN_PCT = 1
M_TRADES = 2
M_WIN_RATE_PCT = 3
M_PROFIT_FACTOR = 4
M_TOTAL_FEES = 5
M_LONG_TRADES = 6
M_SHORT_TRADES = 7
M_ANNUALIZED_SHARPE = 8


@njit(cache=True, nogil=True)
def _is_finite(x):
    return math.isfinite(float(x))


@njit(cache=True, nogil=True)
def _apply_slippage(raw_px, side, is_entry, bps):
    is_buy = (side > 0) if is_entry else (side < 0)
    slip = bps / 10000.0
    if is_buy:
        return raw_px * (1.0 + slip)
    return raw_px * (1.0 - slip)


@njit(cache=True, nogil=True)
def is_institutional_candle(o_val, h_val, l_val, c_val, side):
    """Match the directional 60%-body rule in the legacy detector."""
    rng = h_val - l_val
    if rng <= 0.0:
        return False
    return side * (c_val - o_val) >= 0.60 * rng


@njit(cache=True, nogil=True)
def calc_exec_fee(turnover, is_buy, intraday_flag, date_int, charge_dp):
    """Indian equity execution fee model (NSE delivery and intraday)."""
    if turnover <= 0.0:
        return 0.0

    # NSE transaction charge and IPFT switch on 2026-03-01 (IPFT bundled thereafter).
    if date_int < NSE_FEE_SWITCH_DATE:
        nse_txn_rate = 0.0000297
        ipft_rate = 0.000001
    else:
        nse_txn_rate = 0.0000307
        ipft_rate = 0.0

    exchange_txn = turnover * nse_txn_rate
    sebi = turnover * 0.000001
    ipft = turnover * ipft_rate

    if intraday_flag:
        brokerage = turnover * 0.001
        if brokerage > 20.0:
            brokerage = 20.0
        stt = 0.0 if is_buy else turnover * 0.00025
        stamp = turnover * 0.00003 if is_buy else 0.0
        dp = 0.0
    else:
        brokerage = 20.0
        stt = turnover * 0.001
        stamp = turnover * 0.00015 if is_buy else 0.0
        dp = 20.0 if ((not is_buy) and charge_dp) else 0.0

    gst = 0.18 * (exchange_txn + brokerage + ipft + dp)
    return brokerage + exchange_txn + sebi + ipft + dp + gst + stt + stamp


@njit(cache=True, nogil=True)
def _calc_exit_leg(
    side,
    qty,
    raw_exit_px,
    entry_exec_px,
    collat_ps,
    bps,
    intraday_flag,
    date_int,
    dp_last_date,
    fee_scale,
):
    is_buy = side < 0
    exit_px = _apply_slippage(raw_exit_px, side, False, bps)
    if exit_px < 0.0:
        exit_px = 0.0
    turnover = qty * exit_px

    charge_dp = False
    new_dp_date = dp_last_date
    if (not intraday_flag) and (not is_buy) and (dp_last_date != date_int):
        charge_dp = True
        new_dp_date = date_int

    exit_fee = fee_scale * calc_exec_fee(turnover, is_buy, intraday_flag, date_int, charge_dp)
    if side > 0:
        leg_pnl = qty * (exit_px - entry_exec_px) - exit_fee
        cash_delta = turnover - exit_fee
    else:
        leg_pnl = qty * (entry_exec_px - exit_px) - exit_fee
        cash_delta = qty * collat_ps + leg_pnl

    return exit_fee, cash_delta, leg_pnl, new_dp_date


@njit(cache=True, nogil=True)
def _compute_equity(
    cash,
    has_pos,
    pos_side,
    pos_qty,
    pos_collat_ps,
    pos_entry_exec,
    last_mark,
    univ_n,
):
    eq = cash
    for j in range(univ_n):
        if has_pos[j] != 0:
            q = pos_qty[j]
            mk = last_mark[j]
            if pos_side[j] > 0:
                eq += q * mk
            else:
                eq += q * (pos_collat_ps[j] + (pos_entry_exec[j] - mk))
    return eq


@njit(cache=True, nogil=True)
def _record_closed_trade(
    side,
    trade_pnl,
    total_trades,
    win_trades,
    long_trades,
    short_trades,
    gross_profit,
    gross_loss,
):
    total_trades += 1
    if side > 0:
        long_trades += 1
    else:
        short_trades += 1
    if trade_pnl > 0.0:
        win_trades += 1
        gross_profit += trade_pnl
    elif trade_pnl < 0.0:
        gross_loss -= trade_pnl
    return (
        total_trades,
        win_trades,
        long_trades,
        short_trades,
        gross_profit,
        gross_loss,
    )


@njit(cache=True, nogil=True)
def _write_exit_audit(
    audit, row, bar, symbol, side, qty, raw_exit, entry_exec, raw_entry,
    bps, reason, risk, recorded_entry, fee,
):
    if row >= len(audit):
        raise ValueError("The exit audit buffer is full")
    audit[row, 0] = bar
    audit[row, 1] = symbol
    audit[row, 2] = recorded_entry[0]
    audit[row, 3] = recorded_entry[1]
    audit[row, 4] = side
    audit[row, 5] = qty
    audit[row, 6] = raw_entry
    audit[row, 7] = entry_exec
    audit[row, 8] = raw_exit
    audit[row, 9] = _apply_slippage(raw_exit, side, False, bps)
    audit[row, 10] = recorded_entry[2]
    audit[row, 11] = fee
    audit[row, 12] = reason
    audit[row, 13] = risk


@njit(cache=True, nogil=True)
def simulate(
    o,
    h,
    l,
    c,
    v,
    vavg,
    atr,
    trend,
    ob,
    ob_high,
    ob_low,
    polarity,
    sma,
    room_long,
    room_short,
    market,
    dates,
    minutes,
    p,
    intraday,
    bps,
    fee_scale=1.0,
    audit=None,
    entry_policy=0,
    adverse_market_sessions=0,
    max_cost_r=0.0,
    max_volume_fraction=0.0,
    lots=None,
    target_exit_mode=0,
    entry_cutoffs=None,
    break_even_r=0.0,
):
    """Replay limits (0), delayed touches (1), confirmed retests (2), or next opens (3).

    target_exit_mode:
      0: legacy execution (identical to prior behavior).
      1: absolute structural target from room_long/room_short frozen at signal bar
         (one full exit, tp2 off; requires finite positive profit-side target;
         discards fills at/through target).
      2: original fixed tp1*R reference with tp2 off and full exit, applying the
         exact same room_long/room_short target validity, eligibility, and
         fill-through-target checks as mode 1.

    entry_cutoffs optionally gives each signal bar's exclusive minute-of-day
    deadline for fills. A nonpositive value leaves the usual expiry in force.
    break_even_r optionally moves the stop to raw entry from the next bar
    after a completed post-fill bar touches that multiple of initial risk.
    """
    if p.shape[0] < 31:
        raise ValueError("p must contain 31 parameters in PARAM_NAMES order")

    t_len = o.shape[0]
    n_sym = o.shape[1]

    if t_len == 0:
        return np.zeros(9, dtype=np.float64), np.zeros(0, dtype=np.float64)

    # Unpack parameter vector in exact PARAM_NAMES order.
    side_mode = int(p[P_SIDE_MODE])
    swing_idx = int(p[P_SWING_IDX])
    atr_idx = int(p[P_ATR_IDX])
    atr_buffer = float(p[P_ATR_BUFFER])
    stop_buffer_pct = float(p[P_STOP_BUFFER_PCT])
    min_stop = float(p[P_MIN_STOP])
    max_stop = float(p[P_MAX_STOP])
    tp1_r = float(p[P_TP1])
    tp2_r = float(p[P_TP2])
    entry_expiry = int(p[P_ENTRY_EXPIRY])
    timeout_bars = int(p[P_TIMEOUT])
    be_mode = int(p[P_BE_MODE])
    be_speed = float(p[P_BE_SPEED])
    be_volume = float(p[P_BE_VOLUME])
    be_offset = float(p[P_BE_OFFSET])
    be_candle = int(p[P_BE_CANDLE]) != 0
    partial_frac = float(p[P_PARTIAL])
    trail_mode = int(p[P_TRAIL_MODE])
    trail_atr = float(p[P_TRAIL_ATR])
    sma_on = int(p[P_SMA]) != 0
    pol_mode = int(p[P_POLARITY])
    room_req = float(p[P_ROOM])
    mkt_trend_mode = int(p[P_MKT_TREND])
    max_mkt_dd = float(p[P_MAX_MKT_DD])
    min_breadth = float(p[P_MIN_BREADTH])
    max_breadth = float(p[P_MAX_BREADTH])
    max_slots = int(p[P_SLOTS])
    max_weight = float(p[P_MAX_WEIGHT])
    risk_frac = float(p[P_RISK])
    max_new_day = int(p[P_MAX_NEW_DAY])
    universe_count = int(p[P_UNIVERSE])

    if swing_idx < 0 or swing_idx >= trend.shape[0]:
        raise ValueError("swing_idx out of bounds for trend array")
    if atr_idx < 0 or atr_idx >= atr.shape[0]:
        raise ValueError("atr_idx out of bounds for atr array")

    intraday_flag = intraday != 0
    bps_f = float(bps)
    adverse_market_sessions = int(adverse_market_sessions)
    target_exit_mode = int(target_exit_mode)
    if target_exit_mode < 0 or target_exit_mode > 2:
        raise ValueError("target_exit_mode must be 0, 1, or 2")
    use_target_gate = target_exit_mode != 0
    eff_tp2_on = (tp2_r > 0.0) and (not use_target_gate)
    eff_partial_full = use_target_gate
    tp1_enabled = (target_exit_mode == 1) or (tp1_r > 0.0)

    univ_n = min(max(universe_count, 0), n_sym)

    # Pre-count unique consecutive calendar sessions.
    n_days = 1
    prev_dt = np.int64(dates[0])
    for t in range(1, t_len):
        cur_dt = np.int64(dates[t])
        if cur_dt != prev_dt:
            n_days += 1
            prev_dt = cur_dt

    equity_daily = np.empty(n_days, dtype=np.float64)
    day_idx = 0

    audit_row = 0
    trace_entry = np.zeros((n_sym, 3), dtype=np.float64)
    trace_signal = np.zeros(n_sym, dtype=np.int64)
    trace_last_bar = np.zeros(n_sym, dtype=np.int64)
    if audit is not None and audit.shape[1] != 14:
        raise ValueError("The exit audit buffer must have 14 columns")

    # Per-symbol open position state.
    has_pos = np.zeros(n_sym, dtype=np.int8)
    pos_side = np.zeros(n_sym, dtype=np.int8)
    pos_qty = np.zeros(n_sym, dtype=np.int64)
    pos_entry_raw = np.zeros(n_sym, dtype=np.float64)
    pos_entry_exec = np.zeros(n_sym, dtype=np.float64)
    pos_collat_ps = np.zeros(n_sym, dtype=np.float64)
    pos_stop = np.zeros(n_sym, dtype=np.float64)
    pos_risk_r = np.zeros(n_sym, dtype=np.float64)
    pos_tp1_px = np.zeros(n_sym, dtype=np.float64)
    pos_tp2_px = np.zeros(n_sym, dtype=np.float64)
    pos_tp1_hit = np.zeros(n_sym, dtype=np.int8)
    pos_tp1_touch_age = np.zeros(n_sym, dtype=np.int64)
    pos_be_applied = np.zeros(n_sym, dtype=np.int8)
    pos_trail_exit = np.zeros(n_sym, dtype=np.int8)
    pos_age = np.zeros(n_sym, dtype=np.int64)
    pos_prev_h = np.zeros(n_sym, dtype=np.float64)
    pos_prev_l = np.zeros(n_sym, dtype=np.float64)
    pos_prev_atr = np.full(n_sym, np.nan, dtype=np.float64)
    pos_trade_pnl = np.zeros(n_sym, dtype=np.float64)

    # Per-symbol pending limit order state.
    has_pend = np.zeros(n_sym, dtype=np.int8)
    pend_side = np.zeros(n_sym, dtype=np.int8)
    pend_entry = np.zeros(n_sym, dtype=np.float64)
    pend_stop = np.zeros(n_sym, dtype=np.float64)
    pend_risk_r = np.zeros(n_sym, dtype=np.float64)
    pend_age = np.zeros(n_sym, dtype=np.int64)
    pend_ready = np.zeros(n_sym, dtype=np.int8)
    pend_target = np.zeros(n_sym, dtype=np.float64)
    pend_cutoff = np.zeros(n_sym, dtype=np.int64)

    # Per-symbol market tracking and DP sell-day guard.
    last_mark = np.full(n_sym, np.nan, dtype=np.float64)
    last_valid_date = np.full(n_sym, -1, dtype=np.int64)
    dp_last_date = np.full(n_sym, -1, dtype=np.int64)

    # Portfolio counters and accumulators.
    cash = INITIAL_CAPITAL
    open_count = 0
    new_today = 0
    total_fees = 0.0
    total_trades = 0
    win_trades = 0
    long_trades = 0
    short_trades = 0
    gross_profit = 0.0
    gross_loss = 0.0
    market_streak = 0

    for t in range(t_len):
        cur_date = np.int64(dates[t])
        cur_min = np.int64(minutes[t])
        is_new_day = (t == 0) or (cur_date != np.int64(dates[t - 1]))
        if is_new_day:
            new_today = 0
            if intraday_flag:
                has_pend.fill(0)
            if adverse_market_sessions > 0:
                market_sign = np.sign(market[t, 0])
                if market_sign > 0:
                    market_streak = max(0, market_streak) + 1
                elif market_sign < 0:
                    market_streak = min(0, market_streak) - 1
                else:
                    market_streak = 0
        is_last_bar_of_day = (t == t_len - 1) or (np.int64(dates[t + 1]) != cur_date)
        is_sqoff_bar = intraday_flag and (cur_min >= INTRADAY_SQUAREOFF_MINUTE)

        # Snapshot pre-bar equity, cash, slots, and daily entry budget so entries
        # never consume same-bar proceeds or same-bar freed slots.
        prebar_equity = _compute_equity(
            cash,
            has_pos,
            pos_side,
            pos_qty,
            pos_collat_ps,
            pos_entry_exec,
            last_mark,
            univ_n,
        )
        prebar_cash = cash
        avail_slots = max_slots - open_count
        if avail_slots < 0:
            avail_slots = 0
        avail_daily = max_new_day - new_today
        if avail_daily < 0:
            avail_daily = 0
        cash_committed = 0.0

        # ------------------------------------------------------------------
        # Phase 1: Manage existing open positions
        # ------------------------------------------------------------------
        for j in range(univ_n):
            if has_pos[j] == 0:
                continue

            oj_raw = o[t, j]
            hj_raw = h[t, j]
            lj_raw = l[t, j]
            cj_raw = c[t, j]
            if not (
                _is_finite(oj_raw)
                and _is_finite(hj_raw)
                and _is_finite(lj_raw)
                and _is_finite(cj_raw)
            ):
                continue

            oj = float(oj_raw)
            hj = float(hj_raw)
            lj = float(lj_raw)
            cj = float(cj_raw)

            side = int(pos_side[j])
            pos_age[j] += 1

            # 1) Scheduled intraday square-off at 15:15 open.
            if is_sqoff_bar:
                fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                    side,
                    pos_qty[j],
                    oj,
                    pos_entry_exec[j],
                    pos_collat_ps[j],
                    bps_f,
                    intraday_flag,
                    cur_date,
                    dp_last_date[j],
                    fee_scale,
                )
                if audit is not None:
                    _write_exit_audit(
                        audit, audit_row, t, j, side, pos_qty[j],
                        oj, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                        1, pos_risk_r[j], trace_entry[j], fee,
                    )
                    audit_row += 1
                dp_last_date[j] = new_dp
                cash += cdelta
                total_fees += fee
                pos_trade_pnl[j] += lpnl
                (
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                ) = _record_closed_trade(
                    side,
                    pos_trade_pnl[j],
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                )
                has_pos[j] = 0
                pos_qty[j] = 0
                open_count -= 1
                continue

            # 2) Pending trailing exit triggered on prior close executes at open.
            market_exit = adverse_market_sessions > 0 and side * market_streak <= -adverse_market_sessions
            if pos_trail_exit[j] != 0 or market_exit:
                fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                    side,
                    pos_qty[j],
                    oj,
                    pos_entry_exec[j],
                    pos_collat_ps[j],
                    bps_f,
                    intraday_flag,
                    cur_date,
                    dp_last_date[j],
                    fee_scale,
                )
                if audit is not None:
                    _write_exit_audit(
                        audit, audit_row, t, j, side, pos_qty[j],
                        oj, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                        12 if market_exit else 2, pos_risk_r[j], trace_entry[j], fee,
                    )
                    audit_row += 1
                dp_last_date[j] = new_dp
                cash += cdelta
                total_fees += fee
                pos_trade_pnl[j] += lpnl
                (
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                ) = _record_closed_trade(
                    side,
                    pos_trade_pnl[j],
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                )
                has_pos[j] = 0
                pos_qty[j] = 0
                pos_trail_exit[j] = 0
                open_count -= 1
                continue

            # 3) Gap-open stop-loss (stop-first).
            stop_px = pos_stop[j]
            if (side > 0 and oj <= stop_px) or (side < 0 and oj >= stop_px):
                fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                    side,
                    pos_qty[j],
                    oj,
                    pos_entry_exec[j],
                    pos_collat_ps[j],
                    bps_f,
                    intraday_flag,
                    cur_date,
                    dp_last_date[j],
                    fee_scale,
                )
                if audit is not None:
                    _write_exit_audit(
                        audit, audit_row, t, j, side, pos_qty[j],
                        oj, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                        3, pos_risk_r[j], trace_entry[j], fee,
                    )
                    audit_row += 1
                dp_last_date[j] = new_dp
                cash += cdelta
                total_fees += fee
                pos_trade_pnl[j] += lpnl
                (
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                ) = _record_closed_trade(
                    side,
                    pos_trade_pnl[j],
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                )
                has_pos[j] = 0
                pos_qty[j] = 0
                open_count -= 1
                continue

            # 4) Intrabar stop-loss (stop-first over intrabar TPs).
            if (side > 0 and lj <= stop_px) or (side < 0 and hj >= stop_px):
                fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                    side,
                    pos_qty[j],
                    stop_px,
                    pos_entry_exec[j],
                    pos_collat_ps[j],
                    bps_f,
                    intraday_flag,
                    cur_date,
                    dp_last_date[j],
                    fee_scale,
                )
                if audit is not None:
                    _write_exit_audit(
                        audit, audit_row, t, j, side, pos_qty[j],
                        stop_px, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                        4, pos_risk_r[j], trace_entry[j], fee,
                    )
                    audit_row += 1
                dp_last_date[j] = new_dp
                cash += cdelta
                total_fees += fee
                pos_trade_pnl[j] += lpnl
                (
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                ) = _record_closed_trade(
                    side,
                    pos_trade_pnl[j],
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                )
                has_pos[j] = 0
                pos_qty[j] = 0
                open_count -= 1
                continue

            # 5) Profit targets with opening improvement after the stop check.
            if pos_tp1_hit[j] == 0 and tp1_enabled:
                tp1_px = pos_tp1_px[j]
                if (side > 0 and hj >= tp1_px) or (side < 0 and lj <= tp1_px):
                    pos_tp1_hit[j] = 1
                    pos_tp1_touch_age[j] = pos_age[j]

                    exit_qty = 0
                    if eff_partial_full or partial_frac >= 1.0:
                        exit_qty = pos_qty[j]
                    elif partial_frac > 0.0:
                        exit_qty = int(math.floor(pos_qty[j] * partial_frac))
                        if lots is not None:
                            lot = max(1, int(lots[j]))
                            exit_qty = (exit_qty // lot) * lot
                        if exit_qty > pos_qty[j]:
                            exit_qty = pos_qty[j]

                    if exit_qty > 0:
                        fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                            side,
                            exit_qty,
                            oj if side * (oj - tp1_px) >= 0.0 else tp1_px,
                            pos_entry_exec[j],
                            pos_collat_ps[j],
                            bps_f,
                            intraday_flag,
                            cur_date,
                            dp_last_date[j],
                            fee_scale,
                        )
                        if audit is not None:
                            _write_exit_audit(
                                audit, audit_row, t, j, side, exit_qty,
                                oj if side * (oj - tp1_px) >= 0.0 else tp1_px, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                                5, pos_risk_r[j], trace_entry[j], fee,
                            )
                            audit_row += 1
                        dp_last_date[j] = new_dp
                        cash += cdelta
                        total_fees += fee
                        pos_trade_pnl[j] += lpnl
                        pos_qty[j] -= exit_qty
                        if pos_qty[j] == 0:
                            (
                                total_trades,
                                win_trades,
                                long_trades,
                                short_trades,
                                gross_profit,
                                gross_loss,
                            ) = _record_closed_trade(
                                side,
                                pos_trade_pnl[j],
                                total_trades,
                                win_trades,
                                long_trades,
                                short_trades,
                                gross_profit,
                                gross_loss,
                            )
                            has_pos[j] = 0
                            open_count -= 1
                            continue

            if has_pos[j] != 0 and eff_tp2_on and (tp1_r <= 0.0 or pos_tp1_hit[j] != 0):
                tp2_px = pos_tp2_px[j]
                if (side > 0 and hj >= tp2_px) or (side < 0 and lj <= tp2_px):
                    fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                        side,
                        pos_qty[j],
                        oj if side * (oj - tp2_px) >= 0.0 else tp2_px,
                        pos_entry_exec[j],
                        pos_collat_ps[j],
                        bps_f,
                        intraday_flag,
                        cur_date,
                        dp_last_date[j],
                        fee_scale,
                    )
                    if audit is not None:
                        _write_exit_audit(
                            audit, audit_row, t, j, side, pos_qty[j],
                            oj if side * (oj - tp2_px) >= 0.0 else tp2_px, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                            6, pos_risk_r[j], trace_entry[j], fee,
                        )
                        audit_row += 1
                    dp_last_date[j] = new_dp
                    cash += cdelta
                    total_fees += fee
                    pos_trade_pnl[j] += lpnl
                    (
                        total_trades,
                        win_trades,
                        long_trades,
                        short_trades,
                        gross_profit,
                        gross_loss,
                    ) = _record_closed_trade(
                        side,
                        pos_trade_pnl[j],
                        total_trades,
                        win_trades,
                        long_trades,
                        short_trades,
                        gross_profit,
                        gross_loss,
                    )
                    has_pos[j] = 0
                    pos_qty[j] = 0
                    open_count -= 1
                    continue

            # 7) End-of-day intraday safety square-off (e.g. shortened sessions) or timeout.
            if (intraday_flag and is_last_bar_of_day) or (
                timeout_bars > 0 and pos_age[j] >= timeout_bars
            ):
                fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                    side,
                    pos_qty[j],
                    cj,
                    pos_entry_exec[j],
                    pos_collat_ps[j],
                    bps_f,
                    intraday_flag,
                    cur_date,
                    dp_last_date[j],
                    fee_scale,
                )
                if audit is not None:
                    _write_exit_audit(
                        audit, audit_row, t, j, side, pos_qty[j],
                        cj, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                        8 if intraday_flag and is_last_bar_of_day else 7, pos_risk_r[j], trace_entry[j], fee,
                    )
                    audit_row += 1
                dp_last_date[j] = new_dp
                cash += cdelta
                total_fees += fee
                pos_trade_pnl[j] += lpnl
                (
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                ) = _record_closed_trade(
                    side,
                    pos_trade_pnl[j],
                    total_trades,
                    win_trades,
                    long_trades,
                    short_trades,
                    gross_profit,
                    gross_loss,
                )
                has_pos[j] = 0
                pos_qty[j] = 0
                open_count -= 1
                continue

            # 8) Trailing exit check on close (scheduled to execute on next real bar open).
            trail_active = (trail_mode == 2) or (
                trail_mode == 1 and pos_tp1_hit[j] != 0
            )
            if trail_active:
                prev_atr_raw = pos_prev_atr[j]
                if trail_atr > 0.0:
                    atr_ok = _is_finite(prev_atr_raw) and (float(prev_atr_raw) > 0.0)
                    thresh = trail_atr * float(prev_atr_raw) if atr_ok else 0.0
                else:
                    atr_ok = True
                    thresh = 0.0

                if atr_ok:
                    if side > 0:
                        if (cj < pos_prev_l[j]) and (
                            (pos_prev_l[j] - stop_px) > thresh
                        ):
                            pos_trail_exit[j] = 1
                    else:
                        if (cj > pos_prev_h[j]) and (
                            (stop_px - pos_prev_h[j]) > thresh
                        ):
                            pos_trail_exit[j] = 1

            # 9) Break-even stop update on close (takes effect starting next real bar).
            if be_mode != 0 and pos_be_applied[j] == 0 and pos_tp1_hit[j] != 0:
                trigger_be = False
                if be_mode == 1:
                    trigger_be = True
                elif be_mode == 2 and side * (cj - pos_tp1_px[j]) >= 0.0:
                    speed_ok = (be_speed <= 0.0) or (
                        pos_tp1_touch_age[j] <= be_speed
                    )
                    if be_volume <= 0.0:
                        vol_ok = True
                    else:
                        vr = v[t, j]
                        var = vavg[t, j]
                        vol_ok = (
                            _is_finite(vr)
                            and _is_finite(var)
                            and (float(var) > 0.0)
                            and (float(vr) >= be_volume * float(var))
                        )
                    candle_ok = (not be_candle) or is_institutional_candle(
                        oj, hj, lj, cj, side
                    )
                    if speed_ok and vol_ok and candle_ok:
                        trigger_be = True

                if trigger_be:
                    if side > 0:
                        cand_stop = pos_entry_raw[j] + be_offset * pos_risk_r[j]
                        if cand_stop > pos_stop[j]:
                            pos_stop[j] = cand_stop
                    else:
                        cand_stop = pos_entry_raw[j] - be_offset * pos_risk_r[j]
                        if cand_stop < pos_stop[j]:
                            pos_stop[j] = cand_stop
                    pos_be_applied[j] = 1

            if break_even_r > 0.0 and pos_be_applied[j] == 0:
                raw_entry = pos_entry_raw[j]
                favorable = (hj - raw_entry) if side > 0 else (raw_entry - lj)
                initial_risk = side * (raw_entry - pos_stop[j])
                if initial_risk > 0.0 and favorable >= break_even_r * initial_risk:
                    pos_stop[j] = raw_entry
                    pos_be_applied[j] = 1

            # 10) Advance prior-bar trailing references using current completed bar.
            pos_prev_h[j] = hj
            pos_prev_l[j] = lj
            pos_prev_atr[j] = float(atr[atr_idx, t, j])

        # ------------------------------------------------------------------
        # Phase 2: Process pending order entries in fixed turnover column order
        # ------------------------------------------------------------------
        for j in range(univ_n):
            if has_pend[j] == 0:
                continue
            if pend_cutoff[j] > 0 and cur_min >= pend_cutoff[j]:
                has_pend[j] = 0
                continue

            oj_raw = o[t, j]
            hj_raw = h[t, j]
            lj_raw = l[t, j]
            cj_raw = c[t, j]
            if not (
                _is_finite(oj_raw)
                and _is_finite(hj_raw)
                and _is_finite(lj_raw)
                and _is_finite(cj_raw)
            ):
                continue

            pend_age[j] += 1
            if pend_age[j] > entry_expiry and not pend_ready[j]:
                has_pend[j] = 0
                continue

            # Do not open new intraday entries on the 15:15 square-off bar.
            if is_sqoff_bar:
                if pend_age[j] >= entry_expiry:
                    has_pend[j] = 0
                continue

            oj = float(oj_raw)
            hj = float(hj_raw)
            lj = float(lj_raw)
            cj = float(cj_raw)

            side = int(pend_side[j])
            entry_lim = pend_entry[j]
            stop_px = pend_stop[j]
            risk_r = pend_risk_r[j]

            if max_cost_r > 0.0:
                # Budget the order from the known limit and pre-bar cash.
                reference_qty = int(min(
                    max_weight * prebar_equity / entry_lim,
                    risk_frac * prebar_equity / risk_r,
                    (prebar_cash - cash_committed) / entry_lim,
                ))
                if reference_qty <= 0:
                    continue
                notional = reference_qty * entry_lim
                expected_fees = (
                    calc_exec_fee(notional, side > 0, intraday_flag, cur_date, False)
                    + calc_exec_fee(notional, side < 0, intraday_flag, cur_date, not intraday_flag)
                )
                if (not eff_partial_full) and 0.0 < partial_frac < 1.0:
                    expected_fees += 23.60 if intraday_flag else 47.20
                # Keep the order budget fixed at 5 bps per side under stress.
                expected_cost = fee_scale * expected_fees + 0.001 * notional
                if expected_cost > max_cost_r * reference_qty * risk_r:
                    if pend_age[j] >= entry_expiry:
                        has_pend[j] = 0
                    continue

            triggered = False
            raw_fill = 0.0
            through_stop_gap = False
            fill_bar_stop = False

            if entry_policy != 0:
                extreme = lj if side > 0 else hj
                if not pend_ready[j]:
                    if side * (extreme - entry_lim) <= 0.0:
                        if entry_policy == 1 or (
                            side * (extreme - stop_px) > 0.0
                            and side * (cj - entry_lim) >= 0.0
                        ):
                            pend_ready[j] = 1
                        elif side * (extreme - stop_px) <= 0.0:
                            has_pend[j] = 0
                    if not pend_ready[j] and pend_age[j] >= entry_expiry:
                        has_pend[j] = 0
                    continue
                triggered = True
                raw_fill = oj
                through_stop_gap = side * (oj - stop_px) <= 0.0
                fill_bar_stop = side * (extreme - stop_px) <= 0.0
                has_pend[j] = 0
            elif side > 0:
                if oj <= entry_lim:
                    triggered = True
                    raw_fill = oj
                    if oj <= stop_px:
                        through_stop_gap = True
                    elif lj <= stop_px:
                        fill_bar_stop = True
                elif lj <= entry_lim:
                    triggered = True
                    raw_fill = entry_lim
                    if lj <= stop_px:
                        fill_bar_stop = True
            else:
                if oj >= entry_lim:
                    triggered = True
                    raw_fill = oj
                    if oj >= stop_px:
                        through_stop_gap = True
                    elif hj >= stop_px:
                        fill_bar_stop = True
                elif hj >= entry_lim:
                    triggered = True
                    raw_fill = entry_lim
                    if hj >= stop_px:
                        fill_bar_stop = True

            if (
                use_target_gate
                and triggered
                and side * (pend_target[j] - raw_fill) <= 0.0
            ):
                triggered = False
                has_pend[j] = 0

            filled = False
            if (
                triggered
                and has_pos[j] == 0
                and avail_slots > 0
                and avail_daily > 0
                and prebar_equity > 0.0
                and max_weight > 0.0
                and risk_frac > 0.0
                and raw_fill > 0.0
            ):
                avail_cash = prebar_cash - cash_committed
                entry_exec_px = _apply_slippage(raw_fill, side, True, bps_f)
                if avail_cash > 0.0 and entry_exec_px > 0.0:
                    # For shorts reserve >= full entry notional; do not spend short proceeds.
                    if side > 0:
                        reserve_ps = entry_exec_px
                    else:
                        reserve_ps = raw_fill if raw_fill >= entry_exec_px else entry_exec_px

                    qty_weight = int(
                        math.floor((max_weight * prebar_equity) / reserve_ps)
                    )
                    sizing_risk = max(risk_r, side * (entry_exec_px - stop_px))
                    qty_risk = int(math.floor((risk_frac * prebar_equity) / sizing_risk))
                    qty_cash = int(math.floor(avail_cash / reserve_ps))

                    qty = qty_weight
                    if qty_risk < qty:
                        qty = qty_risk
                    if qty_cash < qty:
                        qty = qty_cash
                    if max_volume_fraction > 0.0:
                        observed_volume = vavg[t, j]
                        qty_volume = int(observed_volume * max_volume_fraction) if observed_volume > 0.0 else 0
                        qty = min(qty, qty_volume)
                    lot = 1 if lots is None else max(1, int(lots[j]))
                    qty = (qty // lot) * lot

                    while qty > 0:
                        entry_turn = qty * entry_exec_px
                        entry_fee = fee_scale * calc_exec_fee(
                            entry_turn, side > 0, intraday_flag, cur_date, False
                        )
                        req_cash = qty * reserve_ps + entry_fee
                        if req_cash <= avail_cash:
                            break
                        deficit = req_cash - avail_cash
                        step = int(math.ceil(deficit / reserve_ps))
                        if step < 1:
                            step = 1
                        qty -= ((step + lot - 1) // lot) * lot

                    if qty > 0:
                        filled = True
                        entry_turn = qty * entry_exec_px
                        entry_fee = fee_scale * calc_exec_fee(
                            entry_turn, side > 0, intraday_flag, cur_date, False
                        )
                        req_cash = qty * reserve_ps + entry_fee

                        cash -= req_cash
                        total_fees += entry_fee
                        cash_committed += req_cash
                        avail_slots -= 1
                        avail_daily -= 1
                        new_today += 1
                        open_count += 1
                        has_pend[j] = 0

                        collat_ps = reserve_ps if side < 0 else 0.0
                        has_pos[j] = 1
                        pos_side[j] = side
                        pos_qty[j] = qty
                        pos_entry_raw[j] = raw_fill
                        pos_entry_exec[j] = entry_exec_px
                        pos_collat_ps[j] = collat_ps
                        pos_stop[j] = stop_px
                        pos_risk_r[j] = risk_r
                        if target_exit_mode == 1:
                            pos_tp1_px[j] = pend_target[j]
                            pos_tp2_px[j] = 0.0
                        elif side > 0:
                            pos_tp1_px[j] = entry_lim + tp1_r * risk_r
                            pos_tp2_px[j] = 0.0 if use_target_gate else (entry_lim + tp2_r * risk_r)
                        else:
                            pos_tp1_px[j] = entry_lim - tp1_r * risk_r
                            pos_tp2_px[j] = 0.0 if use_target_gate else (entry_lim - tp2_r * risk_r)
                        pos_tp1_hit[j] = 0
                        pos_tp1_touch_age[j] = 0
                        pos_be_applied[j] = 0
                        pos_trail_exit[j] = 0
                        pos_age[j] = 0
                        pos_trade_pnl[j] = -entry_fee
                        if audit is not None:
                            trace_entry[j, 0] = t
                            trace_entry[j, 1] = trace_signal[j]
                            trace_entry[j, 2] = entry_fee

                        # No TP allowed on fill bar; handle gap-through stop, fill-bar stop,
                        # and shortened-session intraday EOD safety close.
                        if through_stop_gap or fill_bar_stop or (
                            intraday_flag and is_last_bar_of_day
                        ):
                            if through_stop_gap:
                                raw_exit_px = oj
                            elif fill_bar_stop:
                                raw_exit_px = stop_px
                            else:
                                raw_exit_px = cj

                            fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                                side,
                                qty,
                                raw_exit_px,
                                entry_exec_px,
                                collat_ps,
                                bps_f,
                                intraday_flag,
                                cur_date,
                                dp_last_date[j],
                                fee_scale,
                            )
                            if audit is not None:
                                _write_exit_audit(
                                    audit, audit_row, t, j, side, qty,
                                    raw_exit_px, entry_exec_px, pos_entry_raw[j], bps_f,
                                    9 if through_stop_gap else (10 if fill_bar_stop else 8), pos_risk_r[j], trace_entry[j], fee,
                                )
                                audit_row += 1
                            dp_last_date[j] = new_dp
                            cash += cdelta
                            total_fees += fee
                            pos_trade_pnl[j] += lpnl
                            (
                                total_trades,
                                win_trades,
                                long_trades,
                                short_trades,
                                gross_profit,
                                gross_loss,
                            ) = _record_closed_trade(
                                side,
                                pos_trade_pnl[j],
                                total_trades,
                                win_trades,
                                long_trades,
                                short_trades,
                                gross_profit,
                                gross_loss,
                            )
                            has_pos[j] = 0
                            pos_qty[j] = 0
                            open_count -= 1
                        else:
                            pos_prev_h[j] = hj
                            pos_prev_l[j] = lj
                            pos_prev_atr[j] = float(atr[atr_idx, t, j])

            if (not filled) and (pend_age[j] >= entry_expiry):
                has_pend[j] = 0

        # ------------------------------------------------------------------
        # Phase 3: Update last marks and scan bar-close signals for next bar
        # ------------------------------------------------------------------
        mkt_tr = market[t, 0]
        mkt_dd = market[t, 1]
        mkt_br = market[t, 2]

        mkt_tr_ok_long = True
        mkt_tr_ok_short = True
        if mkt_trend_mode == 1:
            mkt_tr_ok_long = _is_finite(mkt_tr) and (float(mkt_tr) > 0.0)
            mkt_tr_ok_short = _is_finite(mkt_tr) and (float(mkt_tr) < 0.0)
        elif mkt_trend_mode == 2:
            ok_up = _is_finite(mkt_tr) and (float(mkt_tr) > 0.0)
            mkt_tr_ok_long = ok_up
            mkt_tr_ok_short = ok_up
        elif mkt_trend_mode == 3:
            ok_dn = _is_finite(mkt_tr) and (float(mkt_tr) < 0.0)
            mkt_tr_ok_long = ok_dn
            mkt_tr_ok_short = ok_dn

        mkt_dd_ok = True
        if max_mkt_dd > 0.0:
            mkt_dd_ok = _is_finite(mkt_dd) and (abs(float(mkt_dd)) <= max_mkt_dd)

        mkt_br_ok = True
        if min_breadth > 0.0:
            if (not _is_finite(mkt_br)) or (float(mkt_br) < min_breadth):
                mkt_br_ok = False
        if max_breadth > 0.0 and max_breadth < 1.0:
            if (not _is_finite(mkt_br)) or (float(mkt_br) > max_breadth):
                mkt_br_ok = False

        mkt_ok_long = mkt_tr_ok_long and mkt_dd_ok and mkt_br_ok
        mkt_ok_short = mkt_tr_ok_short and mkt_dd_ok and mkt_br_ok

        allow_long_side = side_mode == 0 or side_mode == 2
        allow_short_side = intraday_flag and (side_mode == 1 or side_mode == 2)

        for j in range(univ_n):
            oj_raw = o[t, j]
            hj_raw = h[t, j]
            lj_raw = l[t, j]
            cj_raw = c[t, j]
            if not (
                _is_finite(oj_raw)
                and _is_finite(hj_raw)
                and _is_finite(lj_raw)
                and _is_finite(cj_raw)
            ):
                continue

            last_mark[j] = float(cj_raw)
            last_valid_date[j] = cur_date
            if audit is not None:
                trace_last_bar[j] = t

            if (
                has_pos[j] != 0
                or has_pend[j] != 0
                or (intraday_flag and is_last_bar_of_day)
                or entry_expiry <= 0
                or not (mkt_ok_long or mkt_ok_short)
            ):
                continue

            ob_raw = ob[t, j]
            if not _is_finite(ob_raw):
                continue
            ob_mask = int(ob_raw)

            want_long = allow_long_side and mkt_ok_long and ((ob_mask & 1) != 0)
            want_short = allow_short_side and mkt_ok_short and ((ob_mask & 2) != 0)
            if not (want_long or want_short):
                continue

            ob_h_raw = ob_high[t, j]
            ob_l_raw = ob_low[t, j]
            if not (_is_finite(ob_h_raw) and _is_finite(ob_l_raw)):
                continue
            ob_h = float(ob_h_raw)
            ob_l = float(ob_l_raw)
            if ob_h <= 0.0 or ob_l <= 0.0 or ob_h < ob_l:
                continue

            tr_raw = trend[swing_idx, t, j]
            if not _is_finite(tr_raw):
                continue
            tr_val = float(tr_raw)
            if want_long and not (tr_val > 0.0):
                want_long = False
            if want_short and not (tr_val < 0.0):
                want_short = False
            if not (want_long or want_short):
                continue

            if sma_on:
                sma_raw = sma[t, j]
                if not _is_finite(sma_raw):
                    continue
                sma_val = float(sma_raw)
                if want_long and not (sma_val > 0.0):
                    want_long = False
                if want_short and not (sma_val < 0.0):
                    want_short = False
                if not (want_long or want_short):
                    continue

            if pol_mode == 1 or pol_mode == 2:
                pol_raw = polarity[t, j]
                if not _is_finite(pol_raw):
                    continue
                pol_val = float(pol_raw)
                if pol_mode == 1:
                    # 1: long requires down candle (< 0), short requires up candle (> 0).
                    if want_long and not (pol_val < 0.0):
                        want_long = False
                    if want_short and not (pol_val > 0.0):
                        want_short = False
                else:
                    # 2: opposite (long up candle > 0, short down candle < 0).
                    if want_long and not (pol_val > 0.0):
                        want_long = False
                    if want_short and not (pol_val < 0.0):
                        want_short = False
                if not (want_long or want_short):
                    continue

            sig_side = 1 if want_long else -1

            if atr_buffer > 0.0:
                atr_raw = atr[atr_idx, t, j]
                if (not _is_finite(atr_raw)) or (float(atr_raw) <= 0.0):
                    continue
                buf = atr_buffer * float(atr_raw)
            else:
                if stop_buffer_pct < 0.0:
                    continue
                buf = (ob_l * stop_buffer_pct) if sig_side > 0 else (ob_h * stop_buffer_pct)

            if sig_side > 0:
                entry_lim = ob_h
                stop_px = ob_l - buf
                risk_r = entry_lim - stop_px
            else:
                entry_lim = ob_l
                stop_px = ob_h + buf
                risk_r = stop_px - entry_lim

            if entry_lim <= 0.0 or stop_px <= 0.0 or risk_r <= 0.0:
                continue

            stop_frac = risk_r / entry_lim
            if min_stop > 0.0 and stop_frac < min_stop:
                continue
            if max_stop > 0.0 and stop_frac > max_stop:
                continue

            if room_req > 0.0:
                if sig_side > 0:
                    rm_raw = room_long[t, j]
                    if _is_finite(rm_raw) and ((float(rm_raw) - entry_lim) < (room_req * risk_r)):
                        continue
                else:
                    rm_raw = room_short[t, j]
                    if _is_finite(rm_raw) and ((entry_lim - float(rm_raw)) < (room_req * risk_r)):
                        continue

            tgt_px = 0.0
            if use_target_gate:
                tgt_raw = room_long[t, j] if sig_side > 0 else room_short[t, j]
                if not _is_finite(tgt_raw):
                    continue
                tgt_px = float(tgt_raw)
                if tgt_px <= 0.0:
                    continue
                if sig_side * (tgt_px - entry_lim) <= 0.0:
                    continue

            has_pend[j] = 1
            pend_side[j] = sig_side
            pend_entry[j] = entry_lim
            pend_stop[j] = stop_px
            pend_risk_r[j] = risk_r
            pend_age[j] = 0
            pend_ready[j] = 1 if entry_policy == 3 else 0
            pend_target[j] = tgt_px
            if entry_cutoffs is not None:
                pend_cutoff[j] = entry_cutoffs[t]
            if audit is not None:
                trace_signal[j] = t

        # ------------------------------------------------------------------
        # Phase 4: Record daily MTM equity at the close of each session
        # ------------------------------------------------------------------
        if is_last_bar_of_day:
            equity_daily[day_idx] = _compute_equity(
                cash,
                has_pos,
                pos_side,
                pos_qty,
                pos_collat_ps,
                pos_entry_exec,
                last_mark,
                univ_n,
            )
            day_idx += 1

    # ----------------------------------------------------------------------
    # Final liquidation at last recorded mark using per-symbol last date
    # ----------------------------------------------------------------------
    for j in range(univ_n):
        if has_pos[j] != 0:
            side = int(pos_side[j])
            liq_date = last_valid_date[j]
            liq_px = last_mark[j]
            fee, cdelta, lpnl, new_dp = _calc_exit_leg(
                side,
                pos_qty[j],
                liq_px,
                pos_entry_exec[j],
                pos_collat_ps[j],
                bps_f,
                intraday_flag,
                liq_date,
                dp_last_date[j],
                fee_scale,
            )
            if audit is not None:
                _write_exit_audit(
                    audit, audit_row, trace_last_bar[j], j, side, pos_qty[j],
                    liq_px, pos_entry_exec[j], pos_entry_raw[j], bps_f,
                    11, pos_risk_r[j], trace_entry[j], fee,
                )
                audit_row += 1
            dp_last_date[j] = new_dp
            cash += cdelta
            total_fees += fee
            pos_trade_pnl[j] += lpnl
            (
                total_trades,
                win_trades,
                long_trades,
                short_trades,
                gross_profit,
                gross_loss,
            ) = _record_closed_trade(
                side,
                pos_trade_pnl[j],
                total_trades,
                win_trades,
                long_trades,
                short_trades,
                gross_profit,
                gross_loss,
            )
            has_pos[j] = 0
            pos_qty[j] = 0
            open_count -= 1

    if n_days > 0:
        equity_daily[n_days - 1] = cash

    # ----------------------------------------------------------------------
    # Portfolio summary metrics
    # ----------------------------------------------------------------------
    metrics = np.zeros(9, dtype=np.float64)
    final_eq = equity_daily[n_days - 1] if n_days > 0 else INITIAL_CAPITAL
    metrics[M_NET_RETURN_PCT] = ((final_eq / INITIAL_CAPITAL) - 1.0) * 100.0

    peak = INITIAL_CAPITAL
    max_dd = 0.0
    mean_r = 0.0
    m2 = 0.0
    prev_eq = INITIAL_CAPITAL
    for d in range(n_days):
        eq = equity_daily[d]
        if eq > peak:
            peak = eq
        if peak > 0.0:
            dd = (peak - eq) / peak
            if dd > max_dd:
                max_dd = dd

        r = (eq - prev_eq) / prev_eq if prev_eq > 0.0 else 0.0
        prev_eq = eq
        cnt = d + 1
        delta = r - mean_r
        mean_r += delta / cnt
        delta2 = r - mean_r
        m2 += delta * delta2

    metrics[M_MAX_DRAWDOWN_PCT] = max_dd * 100.0
    metrics[M_TRADES] = float(total_trades)
    if total_trades > 0:
        metrics[M_WIN_RATE_PCT] = (float(win_trades) / float(total_trades)) * 100.0
    else:
        metrics[M_WIN_RATE_PCT] = 0.0

    if gross_loss > 0.0:
        metrics[M_PROFIT_FACTOR] = gross_profit / gross_loss
    elif gross_profit > 0.0:
        metrics[M_PROFIT_FACTOR] = np.inf
    else:
        metrics[M_PROFIT_FACTOR] = 0.0

    metrics[M_TOTAL_FEES] = total_fees
    metrics[M_LONG_TRADES] = float(long_trades)
    metrics[M_SHORT_TRADES] = float(short_trades)

    if n_days >= 2:
        var_r = m2 / (n_days - 1)
        if var_r > 1e-24:
            metrics[M_ANNUALIZED_SHARPE] = (mean_r / math.sqrt(var_r)) * math.sqrt(252.0)
        else:
            metrics[M_ANNUALIZED_SHARPE] = 0.0
    else:
        metrics[M_ANNUALIZED_SHARPE] = 0.0

    return metrics, equity_daily


def params_from_dict(values):
    """Pack a mapping of parameter names into a float64 vector in PARAM_NAMES order."""
    missing = [name for name in PARAM_NAMES if name not in values]
    if missing:
        raise KeyError("Missing parameters: " + ", ".join(missing))
    extra = [name for name in values if name not in PARAM_NAMES]
    if extra:
        raise KeyError("Unknown parameters: " + ", ".join(extra))
    return np.array([float(values[name]) for name in PARAM_NAMES], dtype=np.float64)


def metrics_to_dict(metrics):
    """Convert the length-9 metrics vector into a dict keyed by METRIC_NAMES."""
    if len(metrics) != len(METRIC_NAMES):
        raise ValueError("metrics must have length 9")
    return {name: float(metrics[i]) for i, name in enumerate(METRIC_NAMES)}

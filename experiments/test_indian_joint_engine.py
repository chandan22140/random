"""Execution regression tests for the NSE joint search."""

import unittest

import numpy as np

from indian_joint_engine import PARAM_NAMES, simulate
from indian_ob_ablation import calc_charges


def market(symbols=1):
    shape = (7, symbols)
    open_price = np.full(shape, 102.0)
    high = np.full(shape, 104.0)
    low = np.full(shape, 101.0)
    close = np.full(shape, 102.0)
    ob = np.zeros(shape, dtype=np.int8)
    return (
        open_price, high, low, close,
        np.full(shape, 120_000.0), np.full(shape, 100_000.0),
        np.ones((4, *shape)), np.ones((5, *shape), dtype=np.int8),
        ob, np.full(shape, 100.0), np.full(shape, 97.0),
        np.ones(shape, dtype=np.int8), np.ones(shape, dtype=np.int8),
        np.full(shape, np.nan), np.full(shape, np.nan),
        np.tile([1.0, 0.0, 0.8], (7, 1)),
        np.full(7, 20240102, dtype=np.int32),
        np.arange(555, 916, 60, dtype=np.int32),
    )


def params(**overrides):
    defaults = dict(
        side_mode=0, swing_idx=1, atr_idx=1, atr_buffer=0,
        stop_buffer_pct=0.01, min_stop=0, max_stop=0, tp1=1.5, tp2=3,
        entry_expiry=5, timeout=20, be_mode=0, be_speed=7, be_volume=1.2,
        be_offset=0, be_candle=0, partial=0, trail_mode=0, trail_atr=0,
        sma=0, polarity=0, room=0, mkt_trend=0, max_mkt_dd=0,
        min_breadth=0, max_breadth=1, slots=5, max_weight=0.2, risk=0.05,
        max_new_day=99, universe=160,
    )
    defaults.update(overrides)
    return np.array([defaults[name] for name in PARAM_NAMES], dtype=np.float64)


class IntradayExecutionTests(unittest.TestCase):
    def test_fill_bar_stop_has_priority_over_target(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[1][1, 0] = 120.0
        bars[2][1, 0] = 95.0
        metrics, equity = simulate(*bars, params(), True, 0.0)
        stop = 97.0 * 0.99
        fees = calc_charges(2000 * 100.0, "buy", False, 20240102, False)[0]
        fees += calc_charges(2000 * stop, "sell", False, 20240102, False)[0]
        self.assertEqual(metrics[2], 1)
        self.assertAlmostEqual(equity[-1], 1_000_000 + 2000 * (stop - 100.0) - fees, places=5)

    def test_short_uses_sell_stt_and_covers_at_squareoff_open(self):
        bars = market()
        bars[8][0, 0] = 2
        bars[7][:] = -1
        bars[9][:] = 103.0
        bars[10][:] = 100.0
        bars[0][1:6, 0] = 99.0
        bars[1][1:6, 0] = 101.0
        bars[2][1:6, 0] = 98.0
        bars[3][1:6, 0] = 100.0
        bars[0][6, 0] = 96.0
        bars[2][6, 0] = 94.0
        bars[3][6, 0] = 102.0
        metrics, equity = simulate(*bars, params(side_mode=1), True, 0.0)
        fees = calc_charges(2000 * 100.0, "sell", False, 20240102, False)[0]
        fees += calc_charges(2000 * 96.0, "buy", False, 20240102, False)[0]
        self.assertEqual(metrics[2], 1)
        self.assertEqual(metrics[6], 0)
        self.assertEqual(metrics[7], 1)
        self.assertAlmostEqual(equity[-1], 1_008_000 - fees, places=5)

    def test_signal_candle_cannot_fill_and_expiry_changes_later_fill(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][0, 0] = 99.0
        bars[2][3, 0] = 99.0
        early, _ = simulate(*bars, params(entry_expiry=1), True, 0.0)
        late, _ = simulate(*bars, params(entry_expiry=3), True, 0.0)
        self.assertEqual(early[2], 0)
        self.assertEqual(late[2], 1)

    def test_overnight_short_signal_cannot_fill(self):
        bars = market()
        bars[8][5, 0] = 2
        bars[7][:] = -1
        timeseries = tuple(
            np.concatenate([array, array], axis=1 if index in (6, 7) else 0)
            for index, array in enumerate(bars)
        )
        timeseries[16][7:] = 20240103
        timeseries[8][7:] = 0
        metrics, _ = simulate(*timeseries, params(side_mode=1), True, 0.0)
        self.assertEqual(metrics[2], 0)

    def test_limit_order_cutoff_excludes_first_bar_at_window_close(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][2, 0] = 99.0
        cutoffs = np.zeros(7, dtype=np.int64)
        cutoffs[0] = bars[17][2]
        cancelled, _ = simulate(*bars, params(), True, 0.0, entry_cutoffs=cutoffs)
        cutoffs[0] += 1
        filled, _ = simulate(*bars, params(), True, 0.0, entry_cutoffs=cutoffs)
        self.assertEqual(cancelled[2], 0)
        self.assertEqual(filled[2], 1)

    def test_three_r_break_even_starts_on_the_bar_after_the_touch(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1:4, 0] = 99.0
        bars[1][2, 0] = 109.5
        audit = np.full((8, 14), np.nan)
        p = params(stop_buffer_pct=0.0, tp1=10.0, tp2=0.0, partial=1.0)
        simulate(*bars, p, True, 0.0, audit=audit, break_even_r=3.0)
        self.assertEqual(audit[0, 0], 3)
        self.assertEqual(audit[0, 8], 100.0)

    def test_structural_and_fixed_targets_use_the_same_trade_eligibility(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        bars[13][0, 0] = 103.5
        bars[1][3, 0] = 108.0
        p = params(stop_buffer_pct=0.0, tp1=2.0, tp2=0.0, partial=1.0)
        native = np.full((8, 14), np.nan)
        matched = native.copy()
        simulate(*bars, p, True, 0.0, audit=native, target_exit_mode=1)
        simulate(*bars, p, True, 0.0, audit=matched, target_exit_mode=2)
        self.assertEqual(native[0, 2], matched[0, 2])
        self.assertEqual((native[0, 0], native[0, 8]), (2, 103.5))
        self.assertEqual((matched[0, 0], matched[0, 8]), (3, 106.0))

    def test_ambiguous_gap_target_and_stop_uses_stop(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        bars[0][2, 0] = 115.0
        bars[1][2, 0] = 117.0
        bars[2][2, 0] = 95.0
        metrics, equity = simulate(*bars, params(), True, 0.0)
        self.assertEqual(metrics[2], 1)
        self.assertLess(equity[-1], 1_000_000)

    def test_same_bar_exit_does_not_release_a_slot(self):
        bars = market(symbols=2)
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        bars[2][2, 0] = 95.0
        bars[8][1, 1] = 1
        bars[2][2, 1] = 99.0
        metrics, _ = simulate(*bars, params(slots=1), True, 0.0)
        self.assertEqual(metrics[2], 1)

    def test_audit_reconciles_costs_and_preserves_existing_execution(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        bars[2][2, 0] = 95.0
        p = params()
        original, original_equity = simulate(*bars, p, True, 5.0)
        audit = np.full((8, 14), np.nan)
        metrics, equity = simulate(*bars, p, True, 5.0, 1.0, audit)
        np.testing.assert_array_equal(metrics, original)
        np.testing.assert_array_equal(equity, original_equity)
        exit_bar, _, entry_bar, signal_bar, side, qty, _, buy, _, sell, fee1, fee2, reason, _ = audit[0]
        self.assertEqual((signal_bar, entry_bar, exit_bar, reason), (0, 1, 2, 4))
        self.assertAlmostEqual(equity[-1] - 1_000_000, side * qty * (sell - buy) - fee1 - fee2)
        no_fees, _ = simulate(*bars, p, True, 5.0, 0.0, None)
        self.assertEqual(no_fees[5], 0)

    def test_retest_entry_waits_for_the_next_open(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        bars[3][1, 0] = 101.0
        p = params(entry_expiry=1)
        audit = np.full((8, 14), np.nan)
        result, _ = simulate(*bars, p, True, 0.0, 1.0, audit, 2)
        self.assertEqual(result[2], 1)
        self.assertEqual(audit[0, 2], 2)
        self.assertEqual(audit[0, 6], bars[0][2, 0])

    def test_retest_requires_a_reclaimed_level(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1, 0] = 98.0
        bars[3][1, 0] = 99.0
        p = params(entry_expiry=1)
        delayed, _ = simulate(*bars, p, True, 0.0, 1.0, None, 1)
        reclaimed, _ = simulate(*bars, p, True, 0.0, 1.0, None, 2)
        self.assertEqual(delayed[2], 1)
        self.assertEqual(reclaimed[2], 0)

    def test_adverse_market_exit_uses_the_open(self):
        bars = market()
        bars[16][:] = np.arange(20240102, 20240109, dtype=np.int32)
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        bars[15][2:, 0] = -1
        audit = np.full((8, 14), np.nan)
        for sessions, exit_bar in ((1, 2), (2, 3)):
            result, _ = simulate(*bars, params(), False, 5.0, 1.0, audit, 0, sessions, 0.0)
            self.assertEqual(result[2], 1)
            self.assertEqual((audit[0, 0], audit[0, 12]), (exit_bar, 12))
            self.assertEqual(audit[0, 8], bars[0][exit_bar, 0])

    def test_cost_budget_blocks_an_expensive_order(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[2][1, 0] = 99.0
        base, _ = simulate(*bars, params(), True, 5.0, 1.0, None, 0, False, 0.0)
        gated, _ = simulate(*bars, params(), True, 5.0, 1.0, None, 0, False, 0.001)
        self.assertEqual(base[2], 1)
        self.assertEqual(gated[2], 0)

    def test_market_entry_and_volume_capped_board_lots(self):
        bars = market()
        bars[8][0, 0] = 1
        bars[5][:] = 85_000.0
        audit = np.full((8, 14), np.nan)
        baseline, _ = simulate(*bars, params(), True, 0.0, 1.0, None, 0, 0, 0.0)
        result, _ = simulate(
            *bars, params(), True, 0.0, 1.0, audit, 3, 0, 0.0, 0.001, np.array([25]),
        )
        self.assertEqual(baseline[2], 0)
        self.assertEqual(result[2], 1)
        self.assertEqual((audit[0, 2], audit[0, 3], audit[0, 5]), (1, 0, 75))
        self.assertEqual(audit[0, 6], bars[0][1, 0])


if __name__ == "__main__":
    unittest.main()

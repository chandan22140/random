"""Matched cash-equity gap experiments. Run with python -m experiments.vacuum_hourly."""
from contextlib import closing
import argparse
from pathlib import Path
import gc
import sqlite3

import numpy as np
import pandas as pd

import indian_ict_wide_data as data
import indian_ict_wide_run as wide
import indian_ict_wide_signals as signals
import indian_joint_engine as engine


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'output/indian_ict_overnight'
OUT = ROOT / 'output/vacuum_research'
COHORTS = ('cap_small', 'hist_seasoned')
YEARS = (2023, 2024, 2025, 2026)
COSTS = (10, 15, 20)
RESTORED = ('partial','partial_no_flat','partial_cap','strict','quarantine')


class GapFeatures:
    """Build just the features consumed by the existing vacuum block implementation."""

    @staticmethod
    def build_features(panel, tf):
        assert tf == '1h'
        f = {k: panel[k] for k in ('o', 'h', 'l', 'c', 'v')}
        f['valid'] = signals._valid_ohlc_mask(f['o'], f['h'], f['l'], f['c'], f['v'])
        f['atr14'] = signals._compute_atr14_2d(f['h'], f['l'], f['c'], f['valid'], period=14)
        f['trade_start_mask'] = signals._build_trade_start_mask(
            panel['trade_start'], panel['dates'], *f['c'].shape)
        return f


def make_context(year, mode):
    caps, available, _ = wide._load_cap_csv(STUDY / 'metadata/cap.csv')
    assert available
    panel = data.load_panel(ROOT / 'indian_data', STUDY / 'cache', year, '1h',
                            cohort='all', min_etf_sessions=0)
    if mode in RESTORED:
        from experiments.vacuum_partial import restore
        restore(panel)
    ctx = wide.PanelContext(year, '1h', panel, GapFeatures, caps, available, {}, False, max_cache_bytes=0)
    return ctx, panel


def variants(ctx, panel, idx, bars, high, low):
    # high is the long entry at the upper edge of the gap, low is its invalidation.
    gap = high - low
    opening = ctx.minutes[:, None] == 555
    liquid = panel['prior_turnover'][idx][None, :] >= 5e7
    day_end = np.r_[np.flatnonzero(np.diff(panel['dates'])), len(panel['dates']) - 1]
    close = pd.Series(panel['bench_c'][day_end], dtype=float)
    vol = close.pct_change(fill_method=None).rolling(20).std().shift(1) * np.sqrt(252)
    session = np.searchsorted(day_end, np.arange(ctx.trade_start, len(panel['dates'])))
    calm = vol.to_numpy()[session, None] <= 0.20
    prior_high = np.maximum.reduceat(np.where(np.isfinite(panel['h']), panel['h'], -np.inf),
                                     np.r_[0, day_end[:-1] + 1], axis=0)[:, idx]
    prev = np.full_like(prior_high, np.nan)
    prev[1:] = prior_high[:-1]
    prev[~np.isfinite(prev)] = np.nan
    breakout = opening & (high > prev[session])
    strong = bars['c'] >= bars['l'] + 0.75 * (bars['h'] - bars['l'])
    bounded = gap <= 0.03 * high
    # id, signal condition, parameter changes, retracement fraction, policy, volume cap
    yield 'baseline', True, {}, 0, 0, .01
    yield 'opening_only', opening, {}, 0, 0, .01
    yield 'later_only', ~opening, {}, 0, 0, .01
    yield 'prior_day_break', breakout, {}, 0, 0, .01
    yield 'liquid', liquid, {}, 0, 0, .01
    yield 'calm', calm, {}, 0, 0, .01
    yield 'strong_close', strong, {}, 0, 0, .01
    yield 'bounded_gap', bounded, {}, 0, 0, .01
    yield 'half_risk', True, {'risk': .0025, 'max_weight': .075}, 0, 0, .01
    yield 'half_capacity', True, {}, 0, 0, .005
    yield 'expiry_1', True, {'entry_expiry': 1}, 0, 0, .01
    yield 'expiry_3', True, {'entry_expiry': 3}, 0, 0, .01
    yield 'quarter_gap', True, {}, .25, 0, .01
    yield 'mid_gap', True, {}, .50, 0, .01
    yield 'close_reclaim', True, {}, 0, 2, .01
    yield 'trend', True, {'mkt_trend': 1}, 0, 0, .01
    yield 'breadth', True, {'min_breadth': .50}, 0, 0, .01
    yield 'timeout_14', True, {'timeout': 14}, 0, 0, .01
    yield 'timeout_70', True, {'timeout': 70}, 0, 0, .01
    yield 'target_3r', True, {'tp1': 3.0}, 0, 0, .01
    yield 'breadth_liquid', liquid, {'min_breadth': .50}, 0, 0, .01
    yield 'breadth_expiry_1', True, {'min_breadth': .50, 'entry_expiry': 1}, 0, 0, .01
    yield 'liquid_expiry_1', liquid, {'entry_expiry': 1}, 0, 0, .01
    yield 'calm_breadth', calm, {'min_breadth': .50}, 0, 0, .01
    yield 'strong_expiry_1', strong, {'entry_expiry': 1}, 0, 0, .01
    # Second exploratory tranche, evaluated under the strict scenario only.
    # Range and close of the *completed signal bar* are known at decision time.
    ranged = bars['h'] > bars['l']
    yield 'ranged_limit', ranged, {}, 0, 0, .01
    yield 'ranged_fast', ranged & strong, {'entry_expiry': 1}, 0, 0, .01
    yield 'ranged_reclaim', ranged, {}, 0, 2, .01
    yield 'next_open', True, {}, 0, 3, .01
    yield 'ranged_open', ranged, {}, 0, 3, .01
    yield 'ranged_strong_open', ranged & strong, {}, 0, 3, .01
    yield 'ranged_liquid_open', ranged & liquid, {}, 0, 3, .01
    yield 'ranged_break_open', ranged & breakout, {}, 0, 3, .01


def simulate_year(year, mode, ctx, panel, signal, thinning=None):
    assert signal.entry_policy == 0
    daily_dates = np.unique(ctx.dates)
    stats, returns, trades = [], [], []
    for category in COHORTS:
        idx = ctx.cohorts[category].indices
        symbols = np.asarray(panel['symbols'])[idx]
        bars = ctx.get_cohort_base(category, 2600)
        # Realized range and volume define execution sensitivities only.
        # Breakeven volume rules are disabled for this strategy.
        available = bars['vavg']
        if mode in ('bar_cap', 'strict','partial_cap','quarantine'):
            available = np.minimum(available, bars['v'])
        if thinning is not None:
            assert mode == 'partial_cap'
            probability, seed = thinning
            # Independent of future returns. Identical uniform draws across probability levels.
            flat = bars['h']==bars['l']
            rng = np.random.default_rng([year, seed])
            available = available.copy()
            available[flat] *= rng.random(flat.sum()) < probability
        elif mode in ('no_flat', 'partial_no_flat', 'strict','quarantine'):
            available = np.where(bars['h'] > bars['l'], available, 0.)
        trend = np.ascontiguousarray(signal.trend[:, :, idx])
        ob, high, low = (np.ascontiguousarray(arr[:, idx]) for arr in (signal.ob, signal.ob_high, signal.ob_low))
        if mode == 'quarantine':
            # Retrospective data-quality sensitivity, unsuitable for model selection.
            flagged = pd.read_csv(OUT/'discontinuities.csv')['isin'].unique()
            ob = ob.copy()
            ob[:,np.isin(np.asarray(panel['isin'])[idx], flagged)] = 0
        blank, empty = bars['zeros_i8'], bars['nans_f32']
        for name, condition, changes, depth, policy, capacity in variants(ctx, panel, idx, bars, high, low):
            if thinning is not None and name != 'strong_expiry_1':
                continue
            if mode not in ('strict','quarantine') and (name.startswith('ranged_') or policy == 3):
                continue
            if mode in ('bar_cap', 'partial', 'partial_no_flat','partial_cap') and name not in ('baseline','strong_expiry_1'):
                continue
            selected = np.where(condition, ob, np.int8(0))
            limit = high - depth * (high - low) if depth else high
            if policy == 3:
                # Next open fill, size and target relative to signal close and original stop.
                limit = bars['c']
            params = wide._core_params_for('delivery', '1h', 0, policy)
            params.update(changes)
            vector = wide._pack_param_vec(params, len(idx))
            for cost in (COSTS if thinning is None else (10,20)):
                audit = np.full((len(daily_dates) * int(params['max_new_day']) + 32, 14), np.nan)
                metrics, equity = engine.simulate(
                    bars['o'], bars['h'], bars['l'], bars['c'], bars['v'], available, bars['atr'],
                    trend, selected, limit, low, blank, blank, empty, empty, ctx.market, ctx.dates,
                    ctx.minutes, vector, 0, float(cost), 1.0, audit, policy, 0, 0.0, capacity, bars['lots'], 0)
                key = dict(year=year, cohort=category, variant=name, bps=cost)
                used = audit[np.isfinite(audit[:, 0])]
                pnl = used[:, 5] * (used[:, 9] - used[:, 7]) - used[:, 10] - used[:, 11]
                assert len(used) == metrics[2] and abs(pnl.sum() - equity[-1] + engine.INITIAL_CAPITAL) < .01, key
                out_bar, col, entry, origin = used[:, :4].astype(int).T
                assert np.all(entry > origin)
                stats.append(dict(**key, net=metrics[0], dd=metrics[1], trades=int(metrics[2]),
                                  sharpe=metrics[8], fees=metrics[5], win_rate=metrics[3],
                                  start=daily_dates[0], end=daily_dates[-1], stocks=len(idx)))
                returns.append(pd.DataFrame(dict(**key, date=daily_dates,
                    ret=equity / np.r_[engine.INITIAL_CAPITAL, equity[:-1]] - 1)))
                if cost == 10 and len(used):
                    trades.append(pd.DataFrame(dict(**key, symbol=symbols[col], pnl=pnl, reason=used[:, 12],
                        signal_minute=ctx.minutes[origin], entry_minute=ctx.minutes[entry],
                        exit_minute=ctx.minutes[out_bar], entry_bar=entry, exit_bar=out_bar,
                        entry_date=ctx.dates[entry], exit_date=ctx.dates[out_bar],
                        raw_entry=used[:, 6], raw_exit=used[:, 8], qty=used[:, 5],
                        entry_volume=bars['v'][entry, col], exit_volume=bars['v'][out_bar, col],
                        flat_entry=bars['h'][entry, col] == bars['l'][entry, col],
                        flat_exit=bars['h'][out_bar, col] == bars['l'][out_bar, col])))
        if thinning is None:
            print(year, category, 'done', flush=True)
    return pd.DataFrame(stats), pd.concat(returns), pd.concat(trades)


def check_reference(results):
    path = STUDY / 'caption_revision/hourly/results.sqlite'
    with closing(sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True)) as db:
        for row in results.query("variant == 'baseline' and bps == 10").itertuples():
            old = db.execute("""SELECT net_return_pct, max_drawdown_pct, trades, annualized_sharpe
                FROM evaluations WHERE strategy='vacuum_block' AND year=? AND category=? AND tf='1h'
                AND sleeve='delivery' AND cost_bps=10 AND profile=0 AND stage='B_categories'""",
                (row.year, row.cohort)).fetchone()
            np.testing.assert_allclose([row.net, row.dd, row.trades, row.sharpe], old, atol=1e-7, rtol=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--modes', nargs='+', default=['legacy'],
                        choices=['legacy','no_flat','bar_cap',*RESTORED])
    args = parser.parse_args()
    for restored in [False, True]:
        modes = [m for m in args.modes if (m in RESTORED)==restored]
        if not modes:
            continue
        for year in YEARS:
            ctx,panel = make_context(year, modes[0])
            signal = ctx.build_signal(signals, 'vacuum_block', 0)
            for mode in modes:
                dest = OUT if mode == 'legacy' else OUT / mode
                dest.mkdir(exist_ok=True, parents=True)
                print(mode,year,flush=True)
                stats, daily, trades = simulate_year(year, mode, ctx, panel, signal)
                if mode == 'legacy':
                    check_reference(stats)
                for name, df in [('annual', stats), ('daily', daily), ('trades', trades)]:
                    df.to_csv(dest / f'{name}_{year}.csv', index=False)
                del stats,daily,trades
            del ctx,panel,signal
            gc.collect()


if __name__ == '__main__':
    main()

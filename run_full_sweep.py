from pathlib import Path
import csv
import time
import math
import numpy as np

from backtester import load_csv, run_backtest_single, BacktestParams

CSV_DIR = Path('csvs')
OUTPUT_DIR = Path('output')
OUTPUT_DIR.mkdir(exist_ok=True)

STRATEGIES = ['OB_Base','OB_BE','OB_Part','OB_Mom','OB_WideSL']


def sym_from_path(p: Path):
    s = p.stem
    if '_table' in s:
        return s.split('_table')[0]
    return s


def trades_to_pnls(trades):
    rs = []
    for t in trades:
        r = getattr(t, 'pnl_r', None)
        if r is None:
            r = getattr(t, 'pnl', None)
        if r is None:
            continue
        try:
            rs.append(float(r))
        except Exception:
            continue
    return rs


def run_params_grid(atr_vals, be_delays):
    files = sorted(CSV_DIR.glob('*.csv'))
    results = []
    total_runs = len(atr_vals) * len(be_delays)
    run_i = 0
    for atr in atr_vals:
        for delay in be_delays:
            run_i += 1
            start = time.time()
            agg_rs = []
            params = BacktestParams()
            params.trailing_atr_multiplier = atr
            params.be_move_delay_bars = delay
            params.trailing_only_after_tp1 = True
            # run across all symbols
            for p in files:
                try:
                    df = load_csv(p)
                    if df is None or df.empty: continue
                    sym = sym_from_path(p)
                    trades = run_backtest_single(df, sym, STRATEGIES, params)
                    rs = trades_to_pnls(trades)
                    agg_rs.extend(rs)
                except Exception:
                    continue
            agg_total = float(np.sum(agg_rs)) if len(agg_rs)>0 else 0.0
            agg_mean = float(np.mean(agg_rs)) if len(agg_rs)>0 else 0.0
            agg_std = float(np.std(agg_rs, ddof=1)) if len(agg_rs)>1 else 0.0
            agg_sharpe = float((agg_mean/agg_std)*math.sqrt(252)) if agg_std>0 else 0.0
            agg_equity = np.cumsum(agg_rs) if len(agg_rs)>0 else np.array([])
            agg_maxdd = float((np.maximum.accumulate(agg_equity) - agg_equity).max()) if len(agg_equity)>0 else 0.0
            duration = time.time() - start
            results.append({'atr_mult': atr, 'be_delay': delay, 'total_r': round(agg_total,3), 'trades': len(agg_rs), 'mean_r': round(agg_mean,6), 'std_r': round(agg_std,6), 'sharpe': round(agg_sharpe,3), 'max_dd': round(agg_maxdd,3), 'time_s': round(duration,1)})
            print(f'Run {run_i}/{total_runs} atr={atr} delay={delay} -> total_r={agg_total:.3f} trades={len(agg_rs)} time={duration:.1f}s')
    # write CSV
    out = OUTPUT_DIR / 'full_sweep_results.csv'
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['atr_mult','be_delay','total_r','trades','mean_r','std_r','sharpe','max_dd','time_s'])
        w.writeheader()
        for r in results:
            w.writerow(r)
    print('Wrote', out)
    return out


if __name__ == '__main__':
    # modest grid to limit runtime
    atr_vals = [0.0, 0.5, 1.0, 1.5]
    be_delays = [0,1,2]
    run_params_grid(atr_vals, be_delays)

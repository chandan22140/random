from pathlib import Path
import csv
import math
import numpy as np
import pandas as pd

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


def max_drawdown(equity):
    if len(equity) == 0:
        return 0.0
    peaks = np.maximum.accumulate(equity)
    dd = (peaks - equity).max()
    return float(dd)


def run_all():
    rows = []
    agg_rs = []
    files = sorted(CSV_DIR.glob('*.csv'))
    default = BacktestParams()
    for p in files:
        sym = sym_from_path(p)
        try:
            df = load_csv(p)
            if df is None or df.empty:
                continue
            trades = run_backtest_single(df, sym, STRATEGIES, default)
            rs = trades_to_pnls(trades)
            total_r = float(np.sum(rs)) if len(rs)>0 else 0.0
            mean_r = float(np.mean(rs)) if len(rs)>0 else 0.0
            std_r = float(np.std(rs, ddof=1)) if len(rs)>1 else 0.0
            sharpe = float((mean_r / std_r) * math.sqrt(252)) if std_r > 0 else 0.0
            equity = np.cumsum(rs) if len(rs)>0 else np.array([])
            max_dd = max_drawdown(equity)
            rows.append({'symbol': sym, 'total_r': round(total_r,3), 'trades': len(rs),
                         'mean_r': round(mean_r,5), 'std_r': round(std_r,5), 'sharpe': round(sharpe,3),
                         'max_dd': round(max_dd,3)})
            agg_rs.extend(rs)
        except Exception as e:
            # skip problematic symbols but continue
            print('Error', sym, e)
            continue

    # aggregate
    agg_total = float(np.sum(agg_rs)) if len(agg_rs)>0 else 0.0
    agg_mean = float(np.mean(agg_rs)) if len(agg_rs)>0 else 0.0
    agg_std = float(np.std(agg_rs, ddof=1)) if len(agg_rs)>1 else 0.0
    agg_sharpe = float((agg_mean/agg_std)*math.sqrt(252)) if agg_std>0 else 0.0
    agg_equity = np.cumsum(agg_rs) if len(agg_rs)>0 else np.array([])
    agg_maxdd = max_drawdown(agg_equity)

    # write per-symbol
    with open(OUTPUT_DIR / 'full_universe_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['symbol','total_r','trades','mean_r','std_r','sharpe','max_dd'])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # write aggregate
    with open(OUTPUT_DIR / 'full_universe_aggregate.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['agg_total_r','agg_trades','agg_mean_r','agg_std_r','agg_sharpe','agg_max_dd'])
        w.writeheader()
        w.writerow({'agg_total_r': round(agg_total,3), 'agg_trades': len(agg_rs),
                    'agg_mean_r': round(agg_mean,5), 'agg_std_r': round(agg_std,5),
                    'agg_sharpe': round(agg_sharpe,3), 'agg_max_dd': round(agg_maxdd,3)})

    print('Wrote', OUTPUT_DIR / 'full_universe_summary.csv', 'and', OUTPUT_DIR / 'full_universe_aggregate.csv')


if __name__ == '__main__':
    run_all()

from pathlib import Path
import csv
from copy import deepcopy
import os

from backtester import load_csv, run_backtest_single, compute_metrics, export_trades_csv, BacktestParams

CSV_DIR = Path('csvs')
OUTPUT_DIR = Path('output')
SNAPSHOT_DIR = OUTPUT_DIR / 'snapshots'
OUTPUT_DIR.mkdir(exist_ok=True)
SNAPSHOT_DIR.mkdir(exist_ok=True)

SAMPLE = ['PMHPL','BPCL','BANDIPUR','GILB','GBBL','BHPL','CIZBD86','DDBL','EBLD86','GBIME']
STRATEGIES = ['OB_Base','OB_BE','OB_Part','OB_Mom','OB_WideSL']


def find_csv(sym):
    for p in CSV_DIR.glob('*.csv'):
        if p.stem.upper().startswith(sym.upper()):
            return p
    return None


def run_variant(name, params):
    total_r = 0.0
    filled = 0
    for sym in SAMPLE:
        fp = find_csv(sym)
        if not fp: continue
        df = load_csv(fp)
        if df is None: continue
        df = df.drop_duplicates(subset=['Date']).reset_index(drop=True)
        trades = run_backtest_single(df, sym, STRATEGIES, params)
        # export per-symbol
        try:
            export_trades_csv(trades, OUTPUT_DIR / f'exp_{name}_{sym}.csv')
        except Exception:
            pass
        m = compute_metrics(trades, f'{sym}_{name}')
        total_r += m.get('total_r', 0)
        filled += m.get('filled', 0)
    return total_r, filled


def capture_snapshots(symbols, params):
    saved = []
    for sym in symbols:
        fp = find_csv(sym)
        if not fp: continue
        df = load_csv(fp)
        if df is None: continue
        df = df.drop_duplicates(subset=['Date']).reset_index(drop=True)
        trades = run_backtest_single(df, sym, STRATEGIES, params)
        for i, t in enumerate(trades):
            try:
                sl_bar = getattr(t, 'sl_moved_bar', -1)
                if sl_bar is None or sl_bar < 0: continue
                start = max(0, sl_bar - 5)
                end = min(len(df) - 1, sl_bar + 5)
                snippet = df.iloc[start:end+1].copy()
                outp = SNAPSHOT_DIR / f'{sym}_trade{i}_snapshot.csv'
                snippet.to_csv(outp, index=False)
                saved.append(str(outp))
            except Exception:
                continue
    return saved


if __name__ == '__main__':
    default = BacktestParams()
    # A: BE_loose
    be_loose = deepcopy(default)
    be_loose.require_institutional_candle = False
    be_loose.only_BE_if_tp1_fast = False
    be_loose.vol_mult_over_avg = 0.0
    be_loose.require_close_above_tp1 = False

    # B: Trailing_loose
    trail_loose = deepcopy(default)
    trail_loose.trailing_on_close_below_low = True
    trail_loose.trailing_only_after_tp1 = False
    trail_loose.trailing_atr_multiplier = 0.8

    summary = []
    for name, params in [('base', default), ('BE_loose', be_loose), ('Trailing_loose', trail_loose)]:
        print('Running', name)
        total_r, filled = run_variant(name, params)
        summary.append({'experiment': name, 'total_r': round(total_r,2), 'filled': int(filled)})
    # snapshots for worst symbols
    snapshots = capture_snapshots(['CIZBD86','GBIME'], be_loose)

    with open(OUTPUT_DIR / 'three_experiments_summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['experiment','total_r','filled'])
        w.writeheader()
        for r in summary: w.writerow(r)

    print('Wrote summary and', len(snapshots), 'snapshots')

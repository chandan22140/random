from pathlib import Path
import csv
import pandas as pd

OUTPUT_DIR = Path('output')
SNAPSHOT_DIR = OUTPUT_DIR / 'snapshots'


def load_trade_file(path):
    df = pd.read_csv(path)
    for col in ['sl_before_move', 'sl_after_move', 'sl_moved_bar', 'trailing_bar', 'tp1_reached_at', 'fill_bar', 'exit_bar', 'pnl_r']:
        if col not in df.columns:
            df[col] = pd.NA
    return df


def snapshot_stats(path):
    df = pd.read_csv(path)
    if df.empty:
        return None
    return {
        'bars': len(df),
        'start_date': str(df.iloc[0]['Date']),
        'end_date': str(df.iloc[-1]['Date']),
        'low_min': float(df['Low'].min()),
        'high_max': float(df['High'].max()),
        'close_start': float(df.iloc[0]['Close']),
        'close_end': float(df.iloc[-1]['Close']),
        'range_pct': float((df['High'].max() - df['Low'].min()) / df.iloc[0]['Close'] * 100.0) if df.iloc[0]['Close'] else 0.0,
    }


def classify(row):
    exit_reason = str(row.get('exit_reason', ''))
    moved = bool(row.get('sl_moved_to_be', False))
    trailing = bool(row.get('trailing_moved', False))
    partial = bool(row.get('partial_exited', False))
    if exit_reason == 'SL_BE':
        return 'Moved to BE, then stopped at breakeven'
    if trailing and exit_reason == 'SL':
        return 'Trailing moved, then stopped out'
    if partial and exit_reason in {'TP2', 'TP3'}:
        return 'Partial / runner profit captured'
    if exit_reason == 'SL' and not moved:
        return 'Stopped at original SL'
    if exit_reason == 'END_OF_DATA':
        return 'Open at end of data / timeout-like exit'
    if exit_reason == 'TP2':
        return 'Take-profit reached'
    return exit_reason


def analyze(symbol, trade_file, snapshot_files, output_name):
    trades = load_trade_file(trade_file)
    rows = []
    for _, trade in trades.iterrows():
        moved_bar = trade.get('sl_moved_bar', -1)
        trailing_bar = trade.get('trailing_bar', -1)
        exit_reason = str(trade.get('exit_reason', ''))
        if pd.isna(moved_bar):
            moved_bar = -1
        if pd.isna(trailing_bar):
            trailing_bar = -1
        if int(moved_bar) < 0 and int(trailing_bar) < 0 and exit_reason not in {'SL_BE', 'TP2', 'SL'}:
            continue
        note = classify(trade)
        rows.append({
            'symbol': symbol,
            'strategy': trade.get('strategy', ''),
            'exit_reason': exit_reason,
            'pnl_r': float(trade.get('pnl_r', 0.0) or 0.0),
            'filled': bool(trade.get('filled', False)),
            'partial_exited': bool(trade.get('partial_exited', False)),
            'sl_moved_to_be': bool(trade.get('sl_moved_to_be', False)),
            'trailing_moved': bool(trade.get('trailing_moved', False)),
            'sl_before_move': float(trade.get('sl_before_move', 0.0) or 0.0),
            'sl_after_move': float(trade.get('sl_after_move', 0.0) or 0.0),
            'sl_moved_bar': int(moved_bar),
            'trailing_bar': int(trailing_bar),
            'tp1_reached_at': int(trade.get('tp1_reached_at', -1) if not pd.isna(trade.get('tp1_reached_at', -1)) else -1),
            'entry_bar': int(trade.get('entry_bar', -1) if not pd.isna(trade.get('entry_bar', -1)) else -1),
            'fill_bar': int(trade.get('fill_bar', -1) if not pd.isna(trade.get('fill_bar', -1)) else -1),
            'exit_bar': int(trade.get('exit_bar', -1) if not pd.isna(trade.get('exit_bar', -1)) else -1),
            'entry_price': float(trade.get('entry_price', 0.0) or 0.0),
            'fill_price': float(trade.get('fill_price', 0.0) or 0.0),
            'exit_price': float(trade.get('exit_price', 0.0) or 0.0),
            'note': note,
        })

    snap_rows = []
    for snap_path in snapshot_files:
        s = snapshot_stats(snap_path)
        if not s:
            continue
        snap_rows.append({'snapshot_file': snap_path.name, **s})

    out = OUTPUT_DIR / output_name
    with open(out, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'symbol','strategy','exit_reason','pnl_r','filled','partial_exited','sl_moved_to_be','trailing_moved',
            'sl_before_move','sl_after_move','sl_moved_bar','trailing_bar','tp1_reached_at','entry_bar','fill_bar','exit_bar',
            'entry_price','fill_price','exit_price','note'
        ]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    snap_out = OUTPUT_DIR / output_name.replace('.csv', '_snapshots.csv')
    with open(snap_out, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['snapshot_file','bars','start_date','end_date','low_min','high_max','close_start','close_end','range_pct']
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in snap_rows:
            w.writerow(r)

    print('Wrote', out)
    print('Wrote', snap_out)


if __name__ == '__main__':
    analyze(
        'CIZBD86',
        OUTPUT_DIR / 'exp_BE_loose_CIZBD86.csv',
        [SNAPSHOT_DIR / 'CIZBD86_trade10_snapshot.csv', SNAPSHOT_DIR / 'CIZBD86_trade11_snapshot.csv', SNAPSHOT_DIR / 'CIZBD86_trade13_snapshot.csv'],
        'snapshot_diagnostics_cizbd86.csv',
    )
    analyze(
        'GBIME',
        OUTPUT_DIR / 'exp_Trailing_loose_GBIME.csv',
        [SNAPSHOT_DIR / 'GBIME_trade5_snapshot.csv', SNAPSHOT_DIR / 'GBIME_trade6_snapshot.csv', SNAPSHOT_DIR / 'GBIME_trade18_snapshot.csv', SNAPSHOT_DIR / 'GBIME_trade19_snapshot.csv'],
        'snapshot_diagnostics_gbime.csv',
    )

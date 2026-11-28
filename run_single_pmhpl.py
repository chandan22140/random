from pathlib import Path
import pandas as pd
from scanner import load_csv, get_symbol
import backtester

CSV_DIR = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\csvs")
fp = CSV_DIR / "PMHPL_table_data.csv"
print('Using file:', fp)
df = load_csv(fp)
if df is None:
    print('Failed to load CSV or insufficient data')
    raise SystemExit(1)
else:
    print('Rows:', len(df))
    strategies = ["OB_Base","OB_BE","OB_Part","OB_Mom","OB_WideSL"]
    all_trades = []
    for strat in strategies:
        print(f'Running {strat}...')
        trades = backtester.run_backtest_single(df.copy(), 'PMHPL', [strat])
        print(f'  Trades generated: {len(trades)}')
        all_trades.extend(trades)
    out_dir = Path(r"C:\Users\HP\Desktop\Projects\SMC_analyser\output")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / 'trades_single_PMHPL.csv'
    backtester.export_trades_csv(all_trades, out_file)
    print('\nExported to', out_file)
    df_out = pd.read_csv(out_file)
    print('\nSample rows:')
    print(df_out.head(20).to_string(index=False))

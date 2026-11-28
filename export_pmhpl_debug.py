import pandas as pd
from pathlib import Path

infile = Path('output') / 'trades_single_PMHPL.csv'
outfile = Path('output') / 'pmhpl_sl_debug.csv'

df = pd.read_csv(infile)
mask = (df['sl_before_move'] != 0) | (df['sl_after_move'] != 0) | (df.get('sl_moved_to_be', False)) | (df.get('trailing_moved', False))
cols = ['strategy','symbol','direction','entry_bar','fill_bar','fill_price','exit_bar','exit_price','exit_reason','sl_before_move','sl_after_move','sl_moved_to_be','sl_moved_bar','trailing_moved','trailing_bar','pnl_r']
cols = [c for c in cols if c in df.columns]
df_debug = df.loc[mask, cols]
outfile.parent.mkdir(parents=True, exist_ok=True)
df_debug.to_csv(outfile, index=False)
print('Wrote', outfile)

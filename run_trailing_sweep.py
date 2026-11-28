from pathlib import Path
import csv
from backtester import load_csv, run_backtest_single, BacktestParams, compute_metrics, export_trades_csv

CSV_DIR = Path('csvs')
OUTPUT = Path('output')
SAMPLE = ['PMHPL','BPCL','BANDIPUR','GILB','GBBL','BHPL','CIZBD86','DDBL','EBLD86','GBIME']

# grid
atr_mults = [0.0, 0.5, 1.0]
be_delays = [0,1,2]

results = []
for atr in atr_mults:
    for delay in be_delays:
        total_r_no = 0.0
        total_r_tr = 0.0
        filled_no = 0
        filled_tr = 0
        params_no = BacktestParams()
        params_tr = BacktestParams()
        params_tr.trailing_on_close_below_low = True
        params_tr.trailing_atr_multiplier = atr
        params_tr.be_move_delay_bars = delay
        for sym in SAMPLE:
            # find CSV
            fp = None
            for p in CSV_DIR.glob('*.csv'):
                if p.stem.upper().startswith(sym.upper()): fp = p; break
            if not fp: continue
            df = load_csv(fp)
            if df is None: continue
            df = df.drop_duplicates(subset=['Date']).reset_index(drop=True)
            trades_no = run_backtest_single(df, sym, ['OB_Base','OB_BE','OB_Part','OB_Mom','OB_WideSL'], params_no)
            trades_tr = run_backtest_single(df, sym, ['OB_Base','OB_BE','OB_Part','OB_Mom','OB_WideSL'], params_tr)
            m_no = compute_metrics(trades_no, sym)
            m_tr = compute_metrics(trades_tr, sym)
            total_r_no += m_no.get('total_r',0)
            total_r_tr += m_tr.get('total_r',0)
            filled_no += m_no.get('filled',0)
            filled_tr += m_tr.get('filled',0)
        results.append({'atr_mult':atr,'be_delay':delay,'total_r_no':round(total_r_no,2),'total_r_tr':round(total_r_tr,2),'diff_r':round(total_r_tr-total_r_no,2),'filled_no':filled_no,'filled_tr':filled_tr})

OUTPUT.mkdir(exist_ok=True)
with open(OUTPUT/'trailing_sweep_results.csv','w',newline='',encoding='utf-8') as f:
    w = csv.DictWriter(f,fieldnames=['atr_mult','be_delay','total_r_no','total_r_tr','diff_r','filled_no','filled_tr'])
    w.writeheader()
    for r in results: w.writerow(r)

print('Wrote output/trailing_sweep_results.csv')

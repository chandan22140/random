import sys
from pathlib import Path
from backtester import load_csv, run_backtest_single, export_trades_csv, BacktestParams, compute_metrics

CSV_DIR = Path("csvs")
OUTPUT_DIR = Path("output")

SAMPLE = [
    "PMHPL",
    "BPCL",
    "BANDIPUR",
    "GILB",
    "GBBL",
    "BHPL",
    "CIZBD86",
    "DDBL",
    "EBLD86",
    "GBIME",
]

def find_csv(sym):
    for p in CSV_DIR.glob("*.csv"):
        if p.stem.upper().startswith(sym.upper()):
            return p
    return None

def run_for_symbol(sym):
    fp = find_csv(sym)
    if not fp:
        print(f"Missing CSV for {sym}")
        return None
    df = load_csv(fp)
    df = df.drop_duplicates(subset=["Date"]).reset_index(drop=True)

    params_no = BacktestParams()
    params_tr = BacktestParams()
    params_tr.trailing_on_close_below_low = True

    trades_no = run_backtest_single(df, sym, ["OB_Base","OB_BE","OB_Part","OB_Mom","OB_WideSL"], params_no)
    trades_tr = run_backtest_single(df, sym, ["OB_Base","OB_BE","OB_Part","OB_Mom","OB_WideSL"], params_tr)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    export_trades_csv(trades_no, OUTPUT_DIR / f"trailing_debug_{sym}_no.csv")
    export_trades_csv(trades_tr, OUTPUT_DIR / f"trailing_debug_{sym}_tr.csv")

    m_no = compute_metrics(trades_no, f"{sym}_NO_TRAIL")
    m_tr = compute_metrics(trades_tr, f"{sym}_TRAIL")

    delta = {
        "symbol": sym,
        "total_r_no": m_no.get("total_r", 0),
        "total_r_tr": m_tr.get("total_r", 0),
        "diff_r": round(m_tr.get("total_r", 0) - m_no.get("total_r", 0), 2),
        "filled_no": m_no.get("filled", 0),
        "filled_tr": m_tr.get("filled", 0),
    }
    return delta

def main():
    rows = []
    for s in SAMPLE:
        print(f"Running {s}...")
        d = run_for_symbol(s)
        if d: rows.append(d)

    import csv
    out = OUTPUT_DIR / "trailing_diff_10symbols.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["symbol","total_r_no","total_r_tr","diff_r","filled_no","filled_tr"])
        w.writeheader()
        for r in rows: w.writerow(r)
    print(f"Wrote {out}")

if __name__ == '__main__':
    main()

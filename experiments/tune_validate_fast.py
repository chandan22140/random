"""
Lean hyperparameter tuning: test each dimension independently (not full Cartesian product).
Then validate best configs on full 382-symbol universe.

Grid reduction:
  - Filters: test one dimension at a time (5+3+4+2+4+3 = 21 tests, vs 1,440)
  - BE/Partial: 2×2×3×3×2 = 72 (kept)
  - Exits: 3×3×3 = 27 (kept)
  - Trailing: 2×2×3 = 12 (kept)
Total: ~132 configs × ~35 symbols × ~20s ≈ 45 minutes
"""
from pathlib import Path
import sys, math, time
from dataclasses import replace, fields

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backtester import BacktestParams, run_backtest_single
from scanner import load_csv, get_symbol

CSV_DIR = ROOT / "csvs"
OUTPUT_DIR = ROOT / "output"
STRATEGIES = ["OB_Part"]

SYMBOLS = [
    "NIBLGF","NMBD2085","CORBL","KBLD90","HURJA","NCCD86","GBBL","NMB50",
    "H8020","C30MF","BOKD86","CIZBD86","GMLI","GHL","HATHY","PBLD86",
    "EBLD86","PMHPL","RHPL","ALICL","MLBS","NIBLSTF","GLH","MANDU","SIGS2",
    "EHPL","ULBSL","SMB","NIMBD90","SALICO","SHEL","JFL","PRVU","NIFRA","ANLB",
]

def load_symbols():
    results = []
    for fp in sorted(CSV_DIR.glob("*.csv")):
        sym = get_symbol(fp)
        if sym.upper() in [s.upper() for s in SYMBOLS]:
            df = load_csv(fp)
            if df is not None and len(df) >= 30:
                df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
                results.append((df, sym))
    print(f"  Loaded {len(results)} symbols")
    return results

def run_trades(params, symbol_set):
    trades = []
    for df, sym in symbol_set:
        trades.extend(run_backtest_single(df, sym, STRATEGIES, params=params))
    return trades

def summarize(trades):
    closed = [t for t in trades if getattr(t,'filled',False) and getattr(t,'closed',False) and getattr(t,'exit_reason','NOT_FILLED')!='NOT_FILLED']
    if not closed:
        return {"closed":0,"win_rate":0,"total_net_r":0,"r_per_trade":0}
    total_net = float(sum(t.pnl_r for t in closed))
    wins = sum(1 for t in closed if t.pnl_r > 0)
    return {"closed":len(closed),"win_rate":wins/len(closed),
            "total_net_r":total_net,"r_per_trade":total_net/len(closed)}

def test_configs(base, overrides_list, stage_name, symbol_set):
    results = []
    total = len(overrides_list)
    start = time.time()
    for i, o in enumerate(overrides_list, 1):
        cfg = replace(base, **o)
        trades = run_trades(cfg, symbol_set)
        m = summarize(trades)
        results.append((m["total_net_r"], m["r_per_trade"], m["closed"], m["win_rate"], o))
    results.sort(key=lambda r: r[0], reverse=True)
    elapsed = time.time()-start
    print(f"  Stage '{stage_name}': {total} configs in {elapsed:.0f}s")
    print(f"    Best: {results[0][0]:+.2f}R  wr={results[0][3]:.1%}  params={results[0][4]}")
    if results[-1][0] < results[0][0]:
        print(f"    Worst: {results[-1][0]:+.2f}R  wr={results[-1][3]:.1%}  params={results[-1][4]}")
    return results

def run_full_universe(params, label):
    all_rs, all_pnls = [], []
    files = sorted(CSV_DIR.glob("*.csv"))
    total = len(files)
    for idx, fp in enumerate(files):
        if (idx+1) % 100 == 0:
            print(f"    {label}: {idx+1}/{total}")
        try:
            df = load_csv(fp)
            if df is None: continue
            df = df.drop_duplicates(subset=["Date"], keep="last").reset_index(drop=True)
            sym = get_symbol(fp)
            trades = run_backtest_single(df, sym, STRATEGIES, params=params)
            for t in trades:
                r = getattr(t,'pnl_r',None)
                if r is not None:
                    try: all_rs.append(float(r))
                    except: pass
        except Exception as e:
            pass
    total_r = float(np.sum(all_rs)) if all_rs else 0.0
    mean_r = float(np.mean(all_rs)) if all_rs else 0.0
    std_r = float(np.std(all_rs, ddof=1)) if len(all_rs)>1 else 0.0
    sharpe = float((mean_r/std_r)*math.sqrt(252)) if std_r>0 else 0.0
    eq = np.cumsum(all_rs) if all_rs else np.array([])
    max_dd = float(np.max(np.maximum.accumulate(eq)-eq)) if len(eq)>0 else 0.0
    print(f"    {label} done: {len(all_rs)} trades, total_r={total_r:+.2f}")
    return {"total_r":total_r,"trades":len(all_rs),"r_per_trade":mean_r,"sharpe":sharpe,"max_dd":max_dd}

def main():
    print("Loading symbol subset...")
    symbol_set = load_symbols()
    if len(symbol_set) < 5:
        print("ERROR: too few symbols loaded"); return

    base = BacktestParams()
    base.include_fees_and_tax = True

    all_best = {}  # stage -> (overrides_dict, summary)

    # ── Baseline ──
    print("\n=== BASELINE (default params) ===")
    m = summarize(run_trades(base, symbol_set))
    print(f"  Total R: {m['total_net_r']:+.2f} | R/trade: {m['r_per_trade']:.4f} | Win: {m['win_rate']:.1%}")
    all_best["baseline"] = ({}, m)

    # ── Stage 1: Filters (test each dimension independently) ──
    print("\n=== STAGE 1: ENTRY FILTERS ===")
    filter_tests = []

    # min_sl_pct (higher = wider min stop distance filter)
    for v in [1.0, 2.0, 3.0, 4.0, 5.0]:
        filter_tests.append((f"min_sl_pct={v}", {"min_sl_pct": v}))
    # max_sl_pct (0 = disabled, else filter out stops wider than this)
    for v in [0.0, 1.0, 2.0]:
        filter_tests.append((f"max_sl_pct={v}", {"max_sl_pct": v}))
    # min_tp_pct (minimum TP distance as % of price)
    for v in [1.0, 2.0, 4.0, 6.0]:
        filter_tests.append((f"min_tp_pct={v}", {"min_tp_pct": v}))
    # require_sma_trend (SMA50/200 alignment)
    for v in [False, True]:
        filter_tests.append((f"sma_trend={v}", {"require_sma_trend": v}))
    # min_volume_20d
    for v in [0.0, 1000.0, 5000.0, 10000.0]:
        filter_tests.append((f"min_vol={v}", {"min_volume_20d": v}))
    # vol_mult_over_avg
    for v in [1.0, 1.2, 1.5]:
        filter_tests.append((f"vol_mult={v}", {"vol_mult_over_avg": v}))

    filter_best_params = {}
    for label, overrides in filter_tests:
        cfg = replace(base, **overrides)
        m = summarize(run_trades(cfg, symbol_set))
        print(f"    {label:<25} total_r={m['total_net_r']:+8.2f}  r/pt={m['r_per_trade']:+7.4f}  wr={m['win_rate']:.1%}  n={m['closed']}")
        filter_best_params[label] = (overrides, m)

    # Pick best from each dimension
    best_filter_overrides = {}
    for dim_name in ["min_sl_pct", "max_sl_pct", "min_tp_pct", "require_sma_trend", "min_volume_20d", "vol_mult_over_avg"]:
        candidates = [(k, v) for k, v in filter_best_params.items() if k.startswith(dim_name)]
        if candidates:
            best_k, (best_o, best_m) = max(candidates, key=lambda x: x[1][1]["total_net_r"])
            best_filter_overrides.update(best_o)
            print(f"    -> Best {dim_name}: {best_k} ({best_m['total_net_r']:+.2f}R)")

    all_best["best_filters"] = (best_filter_overrides, summarize(run_trades(replace(base, **best_filter_overrides), symbol_set)))
    print(f"  Best filter combo: {best_filter_overrides}")

    # ── Stage 2: BE/Partial ──
    print("\n=== STAGE 2: BREAKEVEN / PARTIAL ===")
    from itertools import product
    be_list = []
    for a,b,c,d,e in product(
        [False,True], [False,True], [0,1,2], [0.25,0.5,0.75], [False,True]
    ):
        be_list.append({"conditional_BE":a,"only_BE_if_tp1_fast":b,
                        "be_move_delay_bars":c,"partial_take_pct":d,"partial_on_zone":e})
    be_results = test_configs(base, be_list, "be_partial", symbol_set)
    best_be = be_results[0][4]
    all_best["best_be"] = (best_be, summarize(run_trades(replace(base, **best_be), symbol_set)))

    # ── Stage 3: Exits ──
    print("\n=== STAGE 3: EXIT TARGETS ===")
    exit_list = []
    for a,b,c in product([1.5,2.0,3.0],[3.0,4.0,5.0],[20,30,40]):
        exit_list.append({"tp1_r_mult":a,"tp2_r_mult":b,"trade_timeout":c})
    exit_results = test_configs(base, exit_list, "exits", symbol_set)
    best_exit = exit_results[0][4]
    all_best["best_exit"] = (best_exit, summarize(run_trades(replace(base, **best_exit), symbol_set)))

    # ── Stage 4: Trailing ──
    print("\n=== STAGE 4: TRAILING ===")
    trail_list = []
    for a,b,c in product([False,True],[False,True],[0.0,0.5,1.0]):
        trail_list.append({"trailing_on_close_below_low":a,"trailing_only_after_tp1":b,"trailing_atr_multiplier":c})
    trail_results = test_configs(base, trail_list, "trailing", symbol_set)
    best_trail = trail_results[0][4]
    all_best["best_trail"] = (best_trail, summarize(run_trades(replace(base, **best_trail), symbol_set)))

    # ── Best Combined ──
    print("\n=== BEST COMBINED CONFIG ===")
    combined = replace(base, **best_filter_overrides, **best_be, **best_exit, **best_trail)
    m = summarize(run_trades(combined, symbol_set))
    all_best["best_combined"] = ({k:v for d in [best_filter_overrides,best_be,best_exit,best_trail] for k,v in d.items()}, m)

    # Summary table
    print(f"\n{'='*80}")
    print(f"  TUNING RESULTS (subset: {len(symbol_set)} symbols, WITH fees & taxes)")
    print(f"{'='*80}")
    print(f"  {'Config':<22} {'Trades':>7} {'Win%':>7} {'Total R':>10} {'R/Trade':>10}")
    print(f"  {'-'*22} {'-'*7} {'-'*7} {'-'*10} {'-'*10}")
    for name, (_, m) in all_best.items():
        print(f"  {name:<22} {m['closed']:>7} {m['win_rate']:>6.1%} {m['total_net_r']:>+10.2f} {m['r_per_trade']:>+10.4f}")

    # ── Validate on FULL universe ──
    print(f"\n{'='*80}")
    print(f"  VALIDATING ON FULL UNIVERSE (382 symbols)")
    print(f"{'='*80}")

    configs_to_test = [
        ("baseline", {}),
        ("best_filters", best_filter_overrides),
        ("best_exit", best_exit),
        ("best_trail", best_trail),
        ("best_combined", {k:v for d in [best_filter_overrides,best_be,best_exit,best_trail] for k,v in d.items()}),
    ]

    validation = {}
    for name, overrides in configs_to_test:
        print(f"\n  [{name}] running...")
        cfg = replace(base, **overrides)
        v = run_full_universe(cfg, name)
        validation[name] = v

    # Final report
    print(f"\n{'='*80}")
    print(f"  FINAL VERDICT: Optimal Hyperparams on Full Universe")
    print(f"{'='*80}")
    print(f"  {'Config':<22} {'Trades':>7} {'Total R':>10} {'R/Trade':>10} {'Sharpe':>8} {'MaxDD':>8}  {'Status'}")
    print(f"  {'-'*22} {'-'*7} {'-'*10} {'-'*10} {'-'*8} {'-'*8}  {'-'*12}")
    for name, v in validation.items():
        status = "PROFITABLE" if v["total_r"] > 0 else "LOSS-MAKING"
        print(f"  {name:<22} {v['trades']:>7} {v['total_r']:>+10.2f} {v['r_per_trade']:>+10.4f} {v['sharpe']:>8.3f} {v['max_dd']:>8.2f}  {status}")

    total_profitable = sum(1 for v in validation.values() if v["total_r"] > 0)
    print(f"\n  {total_profitable}/{len(validation)} configs profitable on full universe")

    # Save
    rows = [{"config":n, "trades":v["trades"], "total_r":round(v["total_r"],3),
             "r_per_trade":round(v["r_per_trade"],5), "sharpe":round(v["sharpe"],3),
             "max_dd":round(v["max_dd"],3), "profitable":v["total_r"]>0}
            for n,v in validation.items()]
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "tune_validate_results.csv", index=False)
    print(f"\n  Results: output/tune_validate_results.csv")

if __name__ == "__main__":
    main()

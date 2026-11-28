"""Selection pipeline: feature engineering + rule/ML/hybrid selection experiments

Writes outputs to output/: features_trades.csv, selection_rule_*.csv,
selection_ml_*.csv, selection_hybrid.csv and selection_report.csv

Run: python experiments/selection_pipeline.py
"""
from pathlib import Path
import pandas as pd
import numpy as np
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "csvs"
OUTPUT_DIR = ROOT / "output"
TRADES_CSV = OUTPUT_DIR / "trades_baseline.csv"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def safe_get(df, idx, col):
    try:
        return df.at[int(idx), col]
    except Exception:
        return np.nan

def average_volume_before(df, bar_idx, lookback=20):
    if "Volume" not in df.columns:
        return np.nan
    start = max(0, int(bar_idx) - lookback)
    window = df["Volume"].iloc[start:int(bar_idx)]
    return float(window.mean()) if len(window) > 0 else np.nan

def is_institutional_candle(df, bar_idx, direction):
    try:
        r = df.iloc[int(bar_idx)]
        candle_range = float(r['High'] - r['Low'])
        if candle_range <= 0: return False
        body = abs(float(r['Close'] - r['Open']))
        body_ratio = body / candle_range
        if direction == 'LONG':
            return float(r['Close']) > float(r['Open']) and body_ratio >= 0.6
        return float(r['Close']) < float(r['Open']) and body_ratio >= 0.6
    except Exception:
        return False

def compute_features(trades_df):
    rows = []
    for _, t in trades_df.iterrows():
        sym = t['symbol']
        # load symbol CSV
        csv_path = None
        for p in CSV_DIR.glob(f"{sym}*.csv"):
            csv_path = p
            break
        if csv_path is None:
            # fallback: skip
            continue
        df = pd.read_csv(csv_path)
        # align with scanner.load_csv behavior: sort ascending by Date
        df = df.dropna(how='all')
        df.rename(columns={c: c.strip() for c in df.columns}, inplace=True)
        df = df.reset_index(drop=True)

        signal_bar = int(t.get('signal_bar', -1))
        fill_bar = int(t.get('fill_bar', -1)) if not pd.isna(t.get('fill_bar', np.nan)) else -1

        entry_price = float(t.get('entry_price', np.nan))
        sl = float(t.get('sl', np.nan))
        tp1 = float(t.get('tp1', np.nan))
        tp2 = float(t.get('tp2', np.nan))

        risk = float(t.get('risk', np.nan))
        qty = float(t.get('qty', 0.0)) if 'qty' in t else 0.0

        vol_at_signal = safe_get(df, signal_bar, 'Volume')
        vol_avg20 = average_volume_before(df, signal_bar, 20)
        vol_ratio = (float(vol_at_signal) / vol_avg20) if (pd.notna(vol_at_signal) and pd.notna(vol_avg20) and vol_avg20>0) else np.nan

        rsi_at_signal = safe_get(df, signal_bar, 'RSI') if 'RSI' in df.columns else np.nan
        atr = safe_get(df, signal_bar, 'ATR') if 'ATR' in df.columns else np.nan
        sma50 = safe_get(df, signal_bar, 'SMA50') if 'SMA50' in df.columns else np.nan
        sma200 = safe_get(df, signal_bar, 'SMA200') if 'SMA200' in df.columns else np.nan
        sma_trend = (pd.notna(sma50) and pd.notna(sma200) and sma50 > sma200)

        sl_pct = (risk / entry_price) * 100 if entry_price and not math.isnan(risk) else np.nan
        tp1_pct = ((tp1 - entry_price) / entry_price) * 100 if entry_price and not math.isnan(tp1) else np.nan
        atr_pct = (atr / entry_price) if (pd.notna(atr) and entry_price) else np.nan

        fee_drag_r = float(t.get('fees_total', 0.0)) / (risk * qty) if (risk and qty and (risk*qty)>0) else np.nan

        tp1_reached_at = int(t.get('tp1_reached_at', -1)) if not pd.isna(t.get('tp1_reached_at', np.nan)) else -1
        fast_tp1 = False
        if fill_bar >= 0 and tp1_reached_at >= 0:
            fast_tp1 = (tp1_reached_at - fill_bar) <= int(t.get('tp1_within_bars', 7) if 'tp1_within_bars' in t else 7)

        inst_candle = is_institutional_candle(df, signal_bar, t.get('direction', 'LONG'))

        # symbol-level stats: mean fee_drag across symbol if present
        # We'll compute on-the-fly: mean fees_total per trade for this symbol from trades_df
        sym_trades = trades_df[trades_df['symbol'] == sym]
        sym_fee_mean = sym_trades['fees_total'].replace(0, np.nan).mean()

        rows.append({
            **t.to_dict(),
            'vol_at_signal': vol_at_signal,
            'vol_avg20': vol_avg20,
            'vol_ratio': vol_ratio,
            'rsi_at_signal': rsi_at_signal,
            'atr': atr,
            'atr_pct': atr_pct,
            'sma_trend': sma_trend,
            'inst_candle': inst_candle,
            'sl_pct': sl_pct,
            'tp1_pct': tp1_pct,
            'fee_drag_r': fee_drag_r,
            'fast_tp1': fast_tp1,
            'sym_fee_mean': sym_fee_mean,
        })

    feats = pd.DataFrame(rows)
    return feats

def summarize_selection(df_sel, name):
    closed = df_sel
    if closed.empty:
        return {'name': name, 'trades': 0, 'total_net_r': 0.0, 'net_r_per_trade': 0.0, 'win_rate': 0.0, 'avg_fee_drag_r': 0.0}
    trades = len(closed)
    total_net = closed['net_pnl_r'].sum()
    net_per = closed['net_pnl_r'].mean()
    win_rate = (closed['net_pnl_r'] > 0).mean()
    avg_fee = closed['fee_drag_r'].mean()
    return {'name': name, 'trades': trades, 'total_net_r': total_net, 'net_r_per_trade': net_per, 'win_rate': win_rate, 'avg_fee_drag_r': avg_fee}

def run_rule_experiments(feats):
    # Define three rules: aggressive, medium, conservative
    rules = {}
    rules['aggressive'] = ( (feats['vol_ratio'] >= 1.2) & (feats['fee_drag_r'] <= 0.45) & (feats['sma_trend'] == True) )
    rules['medium'] = ( (feats['vol_ratio'] >= 1.5) & (feats['fee_drag_r'] <= 0.35) & (feats['sma_trend'] == True) & (feats['sl_pct'] >= 3.0) )
    rules['conservative'] = ( (feats['vol_ratio'] >= 2.0) & (feats['fee_drag_r'] <= 0.25) & (feats['sma_trend'] == True) & (feats['sl_pct'] >= 4.0) & (feats['tp1_pct'] >= 4.0) )

    rows = []
    for k,mask in rules.items():
        sel = feats[mask.fillna(False)]
        outp = OUTPUT_DIR / f"selection_rule_{k}.csv"
        sel.to_csv(outp, index=False)
        rows.append(summarize_selection(sel, f"rule_{k}"))
    return rows

def run_ml_ranking(feats):
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import TimeSeriesSplit
    except Exception as e:
        print('sklearn required for ML experiments:', e)
        return []

    # Prepare data: use numeric features only and drop rows with missing label
    feats = feats.copy()
    feats['entry_date'] = pd.to_datetime(feats['entry_date'], errors='coerce')
    feats = feats.sort_values('entry_date')
    feats = feats[feats['filled']==True]
    feats = feats[feats['closed']==True]
    feats = feats.dropna(subset=['net_pnl_r'])

    # Label as requested
    feats['label_pos025'] = (feats['net_pnl_r'] >= 0.25).astype(int)

    feature_cols = ['vol_ratio','fee_drag_r','sl_pct','tp1_pct','rsi_at_signal','atr_pct','sma_trend','inst_candle','fast_tp1']
    # encode booleans
    for c in ['sma_trend','inst_candle','fast_tp1']:
        if c in feats.columns:
            feats[c] = feats[c].astype(int)

    X = feats[feature_cols].copy()
    # Ensure numeric, replace infs and impute medians
    for c in feature_cols:
        if c in X.columns:
            X[c] = pd.to_numeric(X[c], errors='coerce')
            X[c].replace([np.inf, -np.inf], np.nan, inplace=True)
            med = X[c].median()
            if pd.isna(med):
                med = 0.0
            X[c].fillna(med, inplace=True)
    y = feats['label_pos025']

    tscv = TimeSeriesSplit(n_splits=3)
    models = {
        'logreg': LogisticRegression(max_iter=1000),
        'rf': RandomForestClassifier(n_estimators=200, random_state=42)
    }
    summaries = []
    trained = {}
    for name, model in models.items():
        # simple CV: train sequential splits and report mean AUC/precision@k approximations
        probs = np.zeros(len(feats))
        idx = np.arange(len(feats))
        for train_idx, test_idx in tscv.split(X):
            Xtr, Xte = X.iloc[train_idx], X.iloc[test_idx]
            ytr = y.iloc[train_idx]
            if ytr.sum() == 0:
                # no positives in train, skip
                model.fit(Xtr, ytr)
                continue
            model.fit(Xtr, ytr)
            try:
                p = model.predict_proba(Xte)[:,1]
            except Exception:
                p = model.decision_function(Xte)
            probs[test_idx] = p

        # final fit on all
        model.fit(X, y)
        trained[name] = (model, probs)

        feats[f'score_{name}'] = probs

        # select top k per year thresholds
        years = max(1, (feats['entry_date'].max() - feats['entry_date'].min()).days / 365.0 if pd.notna(feats['entry_date'].min()) else 1)
        targets = [20,10,5,2]
        for target in targets:
            k = int(round(target * years))
            if k <= 0:
                continue
            top_idx = feats['score_'+name].nlargest(k).index
            sel = feats.loc[top_idx]
            summaries.append(summarize_selection(sel, f"ml_{name}_top{target}py"))

        # Save scored CSV
        outp = OUTPUT_DIR / f"selection_ml_{name}.csv"
        feats.to_csv(outp, index=False)

    return summaries

def run_hybrid(feats):
    # conservative rule to cut worst ~80%: we'll use medium rule as filter
    mask = (feats['vol_ratio'] >= 1.5) & (feats['fee_drag_r'] <= 0.35) & (feats['sma_trend']==True) & (feats['sl_pct']>=3.0)
    pool = feats[mask.fillna(False)].copy()
    if pool.empty:
        return {'name':'hybrid','trades':0}

    # train RF on pool to predict label and pick top 10% of pool
    try:
        from sklearn.ensemble import RandomForestClassifier
    except Exception:
        return {'name':'hybrid','trades':0}

    pool = pool.reset_index(drop=True)
    feature_cols = ['vol_ratio','fee_drag_r','sl_pct','tp1_pct','rsi_at_signal','atr_pct','sma_trend','inst_candle','fast_tp1']
    for c in ['sma_trend','inst_candle','fast_tp1']:
        if c in pool.columns:
            pool[c] = pool[c].astype(int)
    X = pool[feature_cols].fillna(pool[feature_cols].median())
    y = (pool['net_pnl_r'] >= 0.25).astype(int)
    if y.sum() == 0:
        # nothing positive
        outp = OUTPUT_DIR / f"selection_hybrid.csv"
        pool.to_csv(outp, index=False)
        return {'name':'hybrid','trades':0}

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)
    pool['score_rf'] = model.predict_proba(X)[:,1]
    # choose top 10% of pool
    k = max(1, int(round(0.10 * len(pool))))
    sel = pool.nlargest(k, 'score_rf')
    outp = OUTPUT_DIR / f"selection_hybrid.csv"
    pool.to_csv(outp, index=False)
    return summarize_selection(sel, 'hybrid_top10pct')

def main():
    if not TRADES_CSV.exists():
        print('Trades export not found:', TRADES_CSV)
        sys.exit(1)

    trades = pd.read_csv(TRADES_CSV)
    # use filled+closed
    trades = trades[(trades['filled']==True) & (trades['closed']==True)].copy()

    print('Computing features for', len(trades), 'trades')
    feats = compute_features(trades)
    feats_path = OUTPUT_DIR / 'features_trades.csv'
    feats.to_csv(feats_path, index=False)
    print('Wrote', feats_path)

    # Labeling as requested
    feats['label_pos025'] = (feats['net_pnl_r'] >= 0.25).astype(int)

    print('Running rule-based experiments...')
    rule_summary = run_rule_experiments(feats)

    print('Running ML ranking experiments...')
    ml_summary = run_ml_ranking(feats)

    print('Running hybrid experiment...')
    hybrid_summary = run_hybrid(feats)

    # write summary
    rows = []
    rows.extend(rule_summary)
    rows.extend(ml_summary)
    if isinstance(hybrid_summary, dict):
        rows.append(hybrid_summary)
    else:
        rows.append(hybrid_summary)

    summary_df = pd.DataFrame(rows)
    summary_path = OUTPUT_DIR / 'selection_report.csv'
    summary_df.to_csv(summary_path, index=False)
    print('Wrote selection report to', summary_path)

if __name__ == '__main__':
    main()

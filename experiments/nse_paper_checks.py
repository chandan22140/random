"""Matched sensitivity checks of every positive caption-revision row. No original writes."""
import gc
import json
import sqlite3
from contextlib import closing
from pathlib import Path
import numpy as np
import pandas as pd

import indian_ict_wide_run as w
import indian_ict_wide_data as data
import indian_ict_wide_caption_signals as signals
import indian_joint_engine as engine
from experiments.vacuum_hourly import GapFeatures

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'output/indian_ict_overnight'
REV=STUDY/'caption_revision'
OUT=ROOT/'output/nse_strategy_research'
YEARS=(2023,2024,2025,2026)


def paired(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["case", "year", "mode"]
    cols = keys + ["net", "sharpe", "dd", "trades"]
    if df[keys].duplicated().any() or df[[c for c in cols if c!="sharpe"]].isna().any().any():
        raise ValueError("Duplicate keys or missing values")
    d = df[cols].assign(case=df["case"].astype(int))
    ctrl = d[d["mode"] == "strict"].drop(columns="mode")
    var = d[d["mode"] != "strict"]
    m = var.merge(ctrl, on=["case", "year"], suffixes=("_v", "_c"), validate="m:1")
    if len(m) != len(var):
        raise ValueError("Unmatched variant rows without strict control")
    rows = []
    for (case, mode), g in m.groupby(["case", "mode"], sort=True):
        if len(g) != 4 or g["year"].nunique() != 4:
            raise ValueError(f"Expected 4 matched years for case={case}, mode={mode}")
        rows.append({
            "case": case, "mode": mode,
            "delta_mean_net": g["net_v"].mean() - g["net_c"].mean(),
            "median_delta_sharpe": (g["sharpe_v"] - g["sharpe_c"]).median(skipna=False),
            "dd_reduction": g["dd_c"].max() - g["dd_v"].max(),
            "years_outperforming": int((g["net_v"] > g["net_c"]).sum()),
            "total_fills": int(g["trades_v"].sum()),
            "worst_net": g["net_v"].min(),
            "positive_years": int((g["net_v"] > 0).sum()),
        })
    return pd.DataFrame(rows)


def reference(r,year):
    db=REV/('daily_weekly' if r.tf=='1w' else 'hourly')/'results.sqlite'
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)) as con:
        con.row_factory=sqlite3.Row
        a=con.execute("""select * from evaluations where strategy=? and tf=? and sleeve=?
            and category=? and year=? and profile=0 and cost_bps=10 and side_label=?""",
            (r.strategy,r.tf,r.sleeve,r.category,year,r.side_label)).fetchall()
    assert len(a)==1 and abs(a[0]['net_return_pct']-getattr(r,f'return_{year}_pct'))<1e-8
    return dict(a[0])


def test_case(ctx,panel,sig,r,year,neighbors=False):
    old=reference(r,year)
    params=json.loads(old['params_json'])
    ix=ctx.cohorts[r.category].indices
    b=ctx.get_cohort_base(r.category,2500)
    a,h,l,c,v,va,atr,z,empty=[b[k] for k in ['o','h','l','c','v','vavg','atr','zeros_i8','nans_f32']]
    ob,hi,lo=[np.ascontiguousarray(x[:,ix]) for x in (sig.ob,sig.ob_high,sig.ob_low)]
    trend=np.ascontiguousarray(sig.trend[:,:,ix])
    room=empty if sig.target is None else np.ascontiguousarray(sig.target[:,ix])
    ranged=h>l
    guarded=np.where(ranged,np.minimum(v,va),np.float32(0))
    allowed=ranged.copy()
    allowed[1:] &= ranged[:-1]
    allowed[0] &= panel['h'][ctx.trade_start-1,ix]>panel['l'][ctx.trade_start-1,ix]
    if r.strategy=='fvg_retest':
        allowed[2:] &= ranged[:-2]
    liquid=(v>=1.25*va)&(va>0)
    if sig.target is not None:
        focus=(room-hi)>=1.5*(hi-lo)
        focus_name='target clearance >=1.5 planned R'
    elif r.strategy=='ctrl_raw_ob':
        focus=(c-a)>=1.25*atr[0]
        focus_name='bull body >=1.25 ATR'
    elif r.strategy=='ctrl_range_breakout_pullback':
        focus=(c-hi)>=.40*atr[0]
        focus_name='breakout close >=0.40 ATR above level'
    elif r.strategy=='rs_nifty_proxy':
        base=panel['bench_c']
        stock=panel['c'][:,ix]
        start=ctx.trade_start
        assert start>=13
        focus=stock[start:]*base[start-13:-13,None]>stock[start-13:-13]*base[start:,None]
        focus_name='also beat NIFTYBEES over 13 weeks'
    elif r.strategy=='fvg_retest':
        focus=l-panel['h'][ctx.trade_start-2:-2,ix]>=.25*atr[0]
        focus_name='FVG width >=0.25 ATR'
    elif r.strategy=='liquidity_void':
        focus=(c-lo)>=3*atr[0]
        focus_name='close >=3 ATR above origin stop'
    elif r.strategy=='nwog_continue':
        focus=a-panel['c'][ctx.trade_start-1:-1,ix]>=.25*atr[0]
        focus_name='weekly open gap >=0.25 ATR'
    else:
        assert r.strategy=='vacuum_block'
        focus=(c-l)>=.75*(h-l)
        focus_name='close in upper quartile'
    rows=[]
    primary=('saved','cost20','strict','risk25','trend','volume','focus','focus_volume','half_hold')
    nearby=('strict','hold4','hold6','hold8','hold10','vol100','vol125','vol150','vol175','hold6vol125')
    for mode in (nearby if neighbors else primary):
        p=params.copy()
        changed=mode not in ('saved','cost20')
        mask=allowed.copy() if changed else np.ones_like(allowed)
        if mode in ('volume','focus_volume'): mask &= liquid
        if mode in ('focus','focus_volume'): mask &= focus
        if mode=='trend': p['mkt_trend']=1
        if mode=='risk25': p['risk']=.0025
        if mode=='half_hold': p['timeout']=max(1,round(p['timeout']/2))
        if neighbors:
            if mode.startswith('hold'): p['timeout']=int(mode[4:].split('vol')[0])
            if 'vol' in mode: mask &= (v>=float(mode.split('vol')[1])*va/100)&(va>0)
        cost=30 if neighbors else 10 if mode=='saved' else 20
        log=np.full((len(np.unique(ctx.dates))*5+30,14),np.nan)
        met,eq=engine.simulate(a,h,l,c,v,guarded if changed else va,atr,trend,
            np.where(mask,ob,np.int8(0)),hi,lo,z,z,room,room,ctx.market,ctx.dates,ctx.minutes,
            w._pack_param_vec(p,len(ix)),0,float(cost),1.,log,sig.entry_policy,0,0.,float(old['participation']),b['lots'],int(sig.target is not None))
        raw=log[np.isfinite(log[:,0])]
        pnl=raw[:,5]*(raw[:,9]-raw[:,7])-raw[:,10]-raw[:,11]
        assert len(raw)==met[2] and abs(pnl.sum()+engine.INITIAL_CAPITAL-eq[-1])<.01
        exit,j,entry,origin=raw[:,:4].astype(int).T
        flat=~ranged[entry,j]
        if changed: assert not flat.any() and not (~allowed[origin,j]).any()
        sr=met[8]*np.sqrt(52/252) if r.tf=='1w' else met[8]
        if mode=='saved':
            np.testing.assert_allclose([met[0],met[1],met[2],sr],
                [old[k] for k in ('net_return_pct','max_drawdown_pct','trades','annualized_sharpe')],atol=1e-6,rtol=0,
                err_msg=f'{r.strategy} {r.tf} {r.category} {year}')
        amounts=np.bincount(j,weights=pnl,minlength=len(ix))
        rows.append(dict(case=r.case,strategy=r.strategy,category=r.category,tf=r.tf,year=year,mode=mode,bps=cost,
            symbols=len(set(j.tolist())),net_ex_top3_symbols=met[0]-np.sort(amounts)[-3:].sum()/10000,
            net=met[0],dd=met[1],sharpe=sr if np.std(eq)>0 else np.nan,trades=int(met[2]),fees=met[5],
            benchmark=old['bench_ret_pct'],entry_policy=sig.entry_policy,target='structural' if sig.target is not None else '2R',
            expiry=p['entry_expiry'],timeout=p['timeout'],focus=focus_name,participation=old['participation'],
            flat_entries=int(flat.sum()),flat_exits=int((~ranged[exit,j]).sum()),flat_entry_pnl=pnl[flat].sum(),
            largest_trade=pnl.max() if len(raw) else 0,net_ex_best_trade=met[0]-(pnl.max() if len(raw) else 0)/10000))
    return rows


def run_tf(year,tf,sub,neighbors=False):
    caps,ok,_=w._load_cap_csv(STUDY/'metadata/cap.csv')
    panel=data.load_panel(ROOT/'indian_data',STUDY/'cache',year,tf,cohort='all',min_etf_sessions=0)
    module=signals
    if tf!='1w':
        class Hourly:
            @staticmethod
            def build_features(panel,tf):
                return GapFeatures.build_features(panel,'1h')
        module=Hourly
    ctx=w.PanelContext(year,tf,panel,module,caps,ok,{},False,max_cache_bytes=0)
    rows=[]
    for name,g in sub.groupby('strategy',sort=False):
        sig=ctx.build_signal(signals,name,0)
        for r in g.itertuples():
            rows.extend(test_case(ctx,panel,sig,r,year,neighbors))
    print(year,tf,len(rows),'passed',flush=True)
    return rows


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    cases=pd.read_csv(REV/'positive_all_folds.csv')
    cases['case']=np.arange(1,len(cases)+1)
    assert len(cases)==21 and cases.strategy.nunique()==12
    result=[]
    for tf in ('1w','1h','2h'):
        for y in YEARS:
            result+=run_tf(y,tf,cases[cases.tf==tf])
            gc.collect()
    df=pd.DataFrame(result)
    assert len(df)==21*4*9
    df.to_csv(OUT/'annual.csv',index=False)
    paired(df).to_csv(OUT/'paired.csv',index=False)
    grouped=df.groupby(['case','strategy','tf','category','mode'])
    summary=grouped.agg(mean_pct=('net','mean'),median_sharpe=('sharpe',lambda x:x.median(skipna=False)),
        worst_dd=('dd','max'),trades=('trades','sum'),min_trades=('trades','min'),worst_pct=('net','min'),
        positive=('net',lambda x:int((x>0).sum())),flat_entries=('flat_entries','sum'),flat_exits=('flat_exits','sum'),
        positive_ex_best=('net_ex_best_trade',lambda x:int((x>0).sum())),focus=('focus','first')).reset_index()
    summary.to_csv(OUT/'summary.csv',index=False)


def local_checks():
    cases=pd.read_csv(REV/'positive_all_folds.csv')
    cases['case']=np.arange(1,len(cases)+1)
    rows=[]
    for y in YEARS:
        rows+=run_tf(y,'1w',cases[cases.tf=='1w'],True)
        gc.collect()
    x=pd.DataFrame(rows)
    assert len(x)==720
    x.to_csv(OUT/'weekly_neighborhood.csv',index=False)
    paired(x).to_csv(OUT/'weekly_paired.csv',index=False)


if __name__=='__main__':
    import sys
    if '--weekly' in sys.argv:
        local_checks()
    else:
        main()

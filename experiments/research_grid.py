"""Resumable NSE research campaign. Defaults to a count-only dry run."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing
from threading import Event
import zlib
import numpy as np
import pandas as pd
from experiments.research_space import configs,space,size,products
from experiments.research_signals import ROOT,STUDY,load
from experiments.research_replay import evaluate

DEST=ROOT/'output/strategy_grid'
SRC=ROOT/'output/nse_strategy_research'
FILE=ROOT/'experiments/nse_caption_positive_all_folds.csv'
CASES=pd.read_csv(FILE)
CASES.insert(0,'case',np.arange(1,len(CASES)+1))
YEARS=[2023,2024,2025,2026]
EXEC={'slots','new_day','risk','weight','participation','expiry','timeout','cost','sector_slots',
      'partial','trail','breakeven','be_volume','fill','ratio_exit'}




def block_test(X, n=500, seed=42, block=4):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if X.ndim != 2 or min(X.shape) < 1 or n < 1 or not np.all(np.isfinite(X)):
        return np.nan
    T, _ = X.shape
    mu = X.mean(axis=0)
    obs = mu.max()
    Xc = X - mu
    rng = np.random.default_rng(seed)
    p = 1.0 / max(1.0, float(block))
    idx = np.empty((n, T), dtype=int)
    idx[:, 0] = rng.integers(T, size=n)
    jumps = rng.random((n, T - 1)) < p
    starts = rng.integers(T, size=(n, T - 1))
    for t in range(1, T):
        idx[:, t] = np.where(jumps[:, t - 1], starts[:, t - 1], (idx[:, t - 1] + 1) % T)
    W = np.bincount((idx + np.arange(n)[:, None] * T).ravel(), minlength=n * T).reshape(n, T)
    boot_max = ((W @ Xc) / T).max(axis=1)
    return float((np.sum(boot_max >= obs) + 1) / (n + 1))


def clean(p):
    p=p.copy()
    if p.get('calendar')=='weekday' and p['clock']=='week':
        p['clock']='first_day'
    if p['entry']=='open' or p.get('control')=='leader': p['expiry']=1
    if not p['breakeven']: p['be_volume']=0
    if not p['volume']: p['volume_window']=20
    return p


def jobs(row,args):
    slug=row.strategy
    axes=args.axes
    if axes and not set(axes)<=space(slug).keys(): raise ValueError(f'Invalid axes for {slug}')
    base=next(configs(slug,'base'))
    anchor=dict(base,source='caption',target='caption')
    if slug in ('amd_swing','irl_to_erl','nwog_continue'): anchor.update(entry='open',expiry=1)
    yield 'caption',anchor
    yield 'reference',clean(base)
    count=0
    seen={json.dumps(clean(base),sort_keys=True)}
    for p in configs(slug,args.design,axes):
        c=clean(p)
        name=json.dumps(c,sort_keys=True)
        if name in seen: continue
        if args.limit and count>=args.limit: break
        # Full products are deliberately lazy. SQLite deduplicates canonical equivalents.
        if args.design!='full' and not axes: seen.add(name)
        count+=1
        yield hashlib.sha256(name.encode()).hexdigest()[:24],c


def plan(rows,args):
    DEST.mkdir(exist_ok=True,parents=True)
    output=[]
    for row in rows:
        if args.axes or args.design=='full':
            n=size(row.strategy,args.design,args.axes)
            jobs_upper=2+min(n-1,args.limit or n)
        else:
            jobs_upper=sum(1 for _ in jobs(row,args))
        output.append(dict(case=row.case,strategy=row.strategy,tf=row.tf,category=row.category,
                           trials_max=jobs_upper,annual_max=jobs_upper*len(args.years),
                           full_product=str(size(row.strategy,'full')),axes=len(space(row.strategy))))
    print(pd.DataFrame(output).drop(columns='full_product').to_string(index=False))
    print('Maximum annual replays',sum(x['annual_max'] for x in output))
    if args.action=='plan':
        (DEST/'space.json').write_text(json.dumps({r.strategy:space(r.strategy) for r in rows},indent=2))
        pd.DataFrame(output).to_csv(DEST/'plan.csv',index=False)
        (DEST/'products.json').write_text(json.dumps({r.strategy:products(r.strategy) for r in rows},indent=2))
    return output


def fingerprint():
    items=[Path(__file__),FILE,STUDY/'metadata/cap.csv',STUDY/'metadata/industry.csv',
           ROOT/'indian_ict_wide_run.py',ROOT/'indian_ict_wide_data.py',ROOT/'indian_joint_engine.py',
           ROOT/'experiments/vacuum_partial.py',ROOT/'experiments/vacuum_hourly.py',
           *ROOT.glob('indian_ict_caption_*.py'),*ROOT.glob('indian_ict_wide*signals.py'),
           *Path(__file__).parent.glob('research_*.py')]
    h=hashlib.sha256()
    for path in sorted(set(items)):
        h.update(path.read_bytes().replace(b'\r\n',b'\n'))
    for directory in (STUDY/'cache',ROOT/'output/vacuum_research'):
        for file in sorted(directory.rglob('*') if directory.name=='cache' else directory.glob('observed.npz')):
            if file.is_file() and file.suffix in ('.npz','.npy','.json'):
                h.update(file.relative_to(ROOT).as_posix().encode())
                with file.open('rb') as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''): h.update(chunk)
    return h.hexdigest()


def database(args):
    path=DEST/args.name
    path.mkdir(exist_ok=True,parents=True)
    db=sqlite3.connect(path/'study.sqlite',timeout=60)
    db.execute('pragma journal_mode=WAL')
    db.execute('create table if not exists settings(k text primary key,v text)')
    db.execute('create table if not exists results(cid int, year int, trial text, cfg text, metrics text, tape blob, primary key(cid,year,trial))')
    if args.action=='run':
        tag=fingerprint()
        db.execute("insert or ignore into settings values('revision',?)",(tag,))
        db.commit()
        if db.execute("select v from settings where k='revision'").fetchone()[0]!=tag:
            raise RuntimeError('Source or data changed. Choose a new --name to keep runs separate.')
    return path,db


def signal_key(p):
    return tuple(sorted((k,v) for k,v in p.items() if k not in EXEC or (k=='cost' and p['min_room'])))


def run_fold(path,row,year,args,stop):
    # Each thread owns its panels, feature cache and SQLite connection.
    with closing(sqlite3.connect(path/'study.sqlite',timeout=120)) as db:
        completed={r[0] for r in db.execute('select trial from results where cid=? and year=?',(row.case,year))}
        pending=((trial,p) for trial,p in jobs(row,args) if trial not in completed)
        if args.design!='full' and not args.axes:
            # Keep the two NWOG clocks together and reuse signals across execution settings.
            pending=sorted(pending,key=lambda x:(x[1].get('clock','week')!='week',repr(signal_key(x[1]))))
        market=prepared=prev=clock=None
        done=0
        try:
            for trial,p in pending:
                if stop.is_set(): return
                if trial in completed: continue
                newclock='intraday' if p.get('clock','week')!='week' else 'week'
                if clock!=newclock:
                    if market is not None: market.calc.cache_clear()
                    market=prepared=prev=None
                    gc.collect()
                    market=load(row,year,p.get('clock','week'))
                    clock=newclock
                key=signal_key(p)
                if key!=prev:
                    prepared=market.original(p) if trial=='caption' else market.build(p)
                    prev=key
                stats,dates,ret,bench=evaluate(market,p,prepared)
                tape=zlib.compress(np.array([dates,ret,bench],dtype='<f8').tobytes())
                with db:
                    result=db.execute('insert or ignore into results values(?,?,?,?,?,?)',(row.case,year,trial,
                               json.dumps(p,sort_keys=True),json.dumps(stats,allow_nan=False),tape))
                if args.design!='full' and not args.axes: completed.add(trial)
                done+=result.rowcount
                if result.rowcount and done%100==0: print(year,row.case,done,'new trials',flush=True)
        finally:
            if market is not None: market.calc.cache_clear()
            del market,prepared
            gc.collect()
        print(year,row.case,row.strategy,done,'added',flush=True)


def run(path,rows,args):
    stop=Event()
    with ThreadPoolExecutor(max_workers=args.workers,thread_name_prefix='grid') as pool:
        tasks=[pool.submit(run_fold,path,row,y,args,stop) for y in dict.fromkeys(args.years) for row in rows]
        try:
            for f in as_completed(tasks): f.result()
        finally:
            stop.set()
            for f in tasks: f.cancel()


def status(path):
    if not (path/'study.sqlite').exists(): raise SystemExit('No checkpoint for this name')
    with closing(sqlite3.connect(path/'study.sqlite',timeout=60)) as db:
        a=pd.read_sql('select cid,year,count(*) n from results group by cid,year',db)
        if len(a): print(a.pivot(index='cid',columns='year',values='n').fillna(0).astype(int))
        print(int(a.n.sum()),'annual trials committed')
        if (path/'expected.json').exists():
            print(json.loads((path/'expected.json').read_text())['annual_max'],'planned upper bound for last invocation')


def report(db,path):
    records=[]
    tests=[]
    for row in CASES.itertuples():
        a=pd.read_sql('select year,trial,cfg,metrics from results where cid=? order by trial,year',db,params=(row.case,))
        if a.empty: continue
        a=pd.concat([a.drop(columns='metrics'),pd.DataFrame(a.metrics.map(json.loads).tolist())],axis=1)
        a.to_csv(path/f'case_{row.case:02}_annual.csv',index=False)
        for trial,g in a.groupby('trial'):
            p=json.loads(g.cfg.iloc[0])
            base=next(configs(row.strategy,'base'))
            diff={k:v for k,v in p.items() if base.get(k)!=v}
            train=g[g.year<=2024]
            test=g[g.year>=2025]
            records.append(dict(case=row.case,strategy=row.strategy,category=row.category,tf=row.tf,trial=trial,
                changes=json.dumps(diff,sort_keys=True),bps=p['cost'],folds=len(g),complete=len(g)==4,
                selection=train.net.mean() if len(train)==2 else None,
                later_examined=test.net.mean() if len(test)==2 else None,
                mean_pct=g.net.mean(),median_sharpe=g.sharpe.median(skipna=False),worst_dd=g.dd.max(),tail=g['tail'].min(),
                trades=g.trades.sum(),min_trades=g.trades.min(),positive=int((g.net>0).sum()),ex3_positive=int((g.ex3>0).sum()),
                signals=g.signals.sum(),open_marks=g.open_positions.sum(),blocked=g.blocked_bars.sum(),
                **{f'y{r.year}':r.net for r in g.itertuples()}))
        # Only compare common calendars. Weekly intraday timing experiments have a separate clock.
        for bps in (10,15,20,30):
            ids=[r['trial'] for r in records if r['case']==row.case and r['bps']==bps and r['complete']]
            if len(ids)<2: continue
            matrices={}
            for ident in ids:
                tapes=[np.frombuffer(zlib.decompress(t[0]),dtype='<f8').reshape(3,-1) for t in db.execute(
                    'select tape from results where cid=? and trial=? order by year',(row.case,ident))]
                for y,arr in zip(YEARS,tapes):
                    if row.tf=='1w' and len(arr[0])>60: break
                    matrices.setdefault(y,[]).append(arr)
            if len(matrices)!=4 or len({len(z) for z in matrices.values()})!=1: continue
            if len(matrices[2023])<2: continue
            excess=[]
            for year,arrs in matrices.items():
                assert all(np.array_equal(arrs[0][0],r[0]) for r in arrs)
                excess.append(np.column_stack([r[1]-r[2] for r in arrs]))
            xx=np.vstack(excess)
            tests.append(dict(case=row.case,bps=bps,rules=xx.shape[1],observations=len(xx),
                p_vs_benchmark=block_test(xx,block=4 if row.tf=='1w' else 10)))
    if not records: print('No completed trials'); return
    df=pd.DataFrame(records)
    df.to_csv(path/'summary.csv',index=False)
    pd.DataFrame(tests,columns=['case','bps','rules','observations','p_vs_benchmark']).to_csv(path/'bootstrap.csv',index=False)
    print('Saved',len(df),'configurations,',int(df.complete.sum()),'with all four folds in',path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['plan','run','report','status'],nargs='?',default='plan')
    parser.add_argument('--design',choices=['base','single','guided','pairs','campaign','full'],default='guided')
    parser.add_argument('--cases',type=int,nargs='+',choices=range(1,22))
    parser.add_argument('--years',type=int,nargs='+',choices=YEARS,default=YEARS)
    parser.add_argument('--axes',nargs='+',default=[])
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--name',default='main')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.workers<1: parser.error('workers must be positive')
    if not args.name.replace('_','').replace('-','').isalnum() or args.limit<0: parser.error('Invalid name or limit')
    rows=[r for r in CASES.itertuples() if not args.cases or r.case in args.cases]
    if args.action=='status': return status(DEST/args.name)
    if args.action!='report': bounds=plan(rows,args)
    if args.action=='plan': return
    path,db=database(args)
    try:
        if args.action=='run':
            (path/'expected.json').write_text(json.dumps(dict(args=vars(args),cases=bounds,
                annual_max=sum(r['annual_max'] for r in bounds)),indent=2))
            run(path,rows,args)
        report(db,path)
    finally:
        db.close()


if __name__=='__main__': main()

"""Recover observed regular bars on incomplete symbol-days for sensitivity runs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / 'output/vacuum_research/observed.npz'


def build():
    shards = ROOT / 'output/indian_ict_overnight/cache/raw/shards'
    names, ids, times, rows, jumps = [], [], [], [], []
    for path in sorted(shards.glob('shard_*/meta.json')):
        for s in json.loads(path.read_text())['symbols']:
            if not s['csv_found']:
                continue
            df = pd.read_csv(ROOT / 'indian_data' / s['csv_relpath'], usecols=range(6)).drop_duplicates()
            # Vendor timestamps are in IST. Parse each distinct regular time once.
            stamp0 = df.iloc[:,0].str.slice(0,16).to_numpy(dtype='datetime64[m]')
            days = stamp0.astype('datetime64[D]')
            minute = (stamp0-days).astype(np.int64)
            d = np.char.replace(days.astype('U10'),'-','').astype(np.int64)
            values = df.iloc[:, 1:].to_numpy(float)
            o,h,l,c,v = values.T
            valid = (np.isin(minute, np.arange(555,916,60)) & np.isfinite(values).all(axis=1)
                     & (values>0).all(axis=1) & (h>=np.maximum(o,c)) & (l<=np.minimum(o,c)))
            stamp = d*1000 + minute
            valid &= ~pd.Index(stamp).duplicated(keep=False)
            ix = np.flatnonzero(valid)
            ix = ix[np.argsort(stamp[ix])]
            ratios = o[ix[1:]] / c[ix[:-1]]
            for i in np.flatnonzero((ratios>2.) | (ratios<.5)):
                a,b = ix[i:i+2]
                jumps.append(dict(isin=s['isin'],symbol=s['trading_symbol'],prev_stamp=stamp[a],
                                  stamp=stamp[b],prev_close=c[a],new_open=o[b],ratio=ratios[i]))
            _, inv, counts = np.unique(d[valid], return_inverse=True, return_counts=True)
            subset = np.flatnonzero(valid)[counts[inv] < 7]
            if len(subset):
                ids.append(np.full(len(subset), len(names), dtype=np.int32))
                names.append(s['isin'])
                times.append(stamp[subset])
                rows.append(values[subset].astype(np.float32))
    assert len(set(names)) == len(names)
    FILE.parent.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(jumps).to_csv(FILE.parent/'discontinuities.csv',index=False)
    np.savez(FILE, names=names, ids=np.concatenate(ids), stamps=np.concatenate(times), bars=np.vstack(rows))
    print(len(names), sum(map(len,ids)), 'symbols and recovered bars')


def restore(panel):
    with np.load(FILE) as x:
        r = pd.Index(panel['dates'].astype('int64')*1000 + panel['minutes']).get_indexer(x['stamps'])
        c = pd.Index(panel['isin']).get_indexer(x['names'])[x['ids']]
        valid = (r>=0) & (c>=0)
        r,c = r[valid],c[valid]
        assert len(r) and not np.isfinite(panel['c'][r,c]).any()
        for k,a in zip('ohlcv',x['bars'][valid].T):
            panel[k][r,c] = a
        print(len(r), 'restored including warmup')


if __name__ == '__main__':
    build()

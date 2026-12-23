"""Verify a completed campaign against its exact canonical configuration IDs."""
import argparse
from contextlib import closing
import csv
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from experiments.research_grid import CASES, DEST, YEARS, jobs, fingerprint


def verify(path):
    args=SimpleNamespace(design='campaign',axes=[],limit=0)
    if not (path/'study.sqlite').is_file():
        raise SystemExit('No study.sqlite')
    expected=set()
    with closing(sqlite3.connect(path/'study.sqlite')) as db:
        if db.execute('pragma quick_check').fetchall()!=[('ok',)]:
            raise SystemExit('Database integrity check failed')
        if db.execute("select v from settings where k='revision'").fetchone()!=(fingerprint(),):
            raise SystemExit('Revision mismatch')
        for row in CASES.itertuples():
            ids={key for key,_ in jobs(row,args)}
            expected.update((row.case,k) for k in ids)
            for year in YEARS:
                actual={r[0] for r in db.execute('select trial from results where cid=? and year=?',(row.case,year))}
                if ids!=actual:
                    raise SystemExit(f'Case {row.case}, {year}. Missing {len(ids-actual)}, unexpected {len(actual-ids)}')
        if db.execute('select count(*) from results').fetchone()[0]!=len(expected)*len(YEARS):
            raise SystemExit('Unexpected database rows')
    count=len(expected)
    with (path/'summary.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            key=int(row['case']),row['trial']
            if key not in expected or row['complete']!='True' or int(row['folds'])!=len(YEARS):
                raise SystemExit(f'Unexpected or incomplete summary row {key}')
            expected.remove(key)
    if expected: raise SystemExit(f'{len(expected)} missing summary rows')
    print(f'Validated {count} configurations and {count*len(YEARS)} annual trials')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name',default='nse_campaign_v1')
    verify(DEST/parser.parse_args().name)

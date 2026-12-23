"""Data-independent checks for the NSE search design and threaded checkpoints."""
import itertools
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
from unittest import TestCase, mock

import numpy as np
from experiments import research_grid as grid
from experiments.research_space import EXTRA, products, space


def options(**kw):
    return SimpleNamespace(**dict(dict(design='campaign',axes=[],limit=0,workers=2,years=[2023,2024]),**kw))


class SearchTests(TestCase):
    def test_pair_coverage_and_products(self):
        for slug in EXTRA:
            row=SimpleNamespace(strategy=slug)
            settings=dict(grid.jobs(row,options()))
            self.assertIn('caption',settings)
            self.assertIn('reference',settings)
            axes=space(slug)
            # Verify every exact pair and every focused product against actual emitted jobs.
            canon={tuple(sorted(p.items())) for p in settings.values()}
            base={k:v[0] for k,v in axes.items()}
            for group in itertools.chain(itertools.combinations(axes,2),products(slug)):
                for values in itertools.product(*(axes[k] for k in group)):
                    p=dict(base,**dict(zip(group,values)))
                    expected=tuple(sorted(grid.clean(p).items()))
                    if expected not in canon: self.fail((slug,group,values))
            self.assertTrue(any(p['be_volume']==1.5 and p['breakeven']==1 and p['trail']==3 for p in settings.values()))
            self.assertTrue(any(p['volume_window']==40 and p['volume'] and p['cost']==30 for p in settings.values()))

    def test_threaded_restart(self):
        row=SimpleNamespace(case=7,strategy='ctrl_range_breakout_pullback')
        args=options(axes=['clearance','range_n'])
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(grid,'DEST',Path(tmp)), \
             mock.patch.object(grid,'fingerprint',return_value='fixture'), \
             mock.patch.object(grid,'load',return_value=mock.MagicMock()), \
             mock.patch.object(grid,'evaluate',return_value=({'net':1.},[1],[0.],[0.])) as evaluate:
            path,db=grid.database(options(action='run',name='test'))
            try:
                grid.run(path,[row],args)
                self.assertEqual(evaluate.call_count,20)
                rows=db.execute('select cfg from results where year=2023 and trial!="caption"').fetchall()
                configs=[json.loads(r[0]) for r in rows]
                self.assertEqual(len({(r['range_n'],r['clearance']) for r in configs}),9)
                db.execute("delete from results where year=2023 and trial='reference'")
                db.commit()
                args.workers=1
                grid.run(path,[row],args)
                self.assertEqual(evaluate.call_count,21)
                grid.run(path,[row],args)
                self.assertEqual(evaluate.call_count,21)
            finally:
                db.close()

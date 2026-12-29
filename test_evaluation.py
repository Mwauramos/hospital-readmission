from pathlib import Path
import unittest
import json
from evaluate import FEATURES, GRID, partition
import pandas as pd

class Checks(unittest.TestCase):
    def setUp(self):
        self.s=json.loads(Path(__file__).with_name('summary.json').read_text(encoding='utf8'))

    def test_patient_split(self):
        a,b,c=partition(pd.DataFrame({'patient_nbr':list(range(100))*3}))
        self.assertEqual([len(x) for x in (a,b,c)],[180,60,60])
        self.assertFalse(set(FEATURES)&{'age','patient_nbr','encounter_id','readmitted','y'})
        self.assertEqual(sum(x['patients'] for x in self.s['splits'].values()),69990)

    def test_selection(self):
        self.assertEqual(self.s['selected'],max(self.s['validation'],key=lambda k:self.s['validation'][k]['ap']))
        self.assertEqual([r['threshold'] for r in self.s['curve']],GRID)
        self.assertEqual(max(self.s['curve'],key=lambda r:r['f1'])['threshold'],self.s['test']['threshold'])

    def test_totals(self):
        for r in self.s['curve']+[self.s['test']]:
            cohort=self.s['splits']['Test' if r==self.s['test'] else 'Validation']
            self.assertEqual(r['tp']+r['fn'],cohort['events'])
            self.assertEqual(sum(r[k] for k in ('tp','tn','fp','fn')),cohort['n'])
        for k in ('tp','tn','fp','fn'):
            self.assertEqual(sum(a[k] for a in self.s['ages']),self.s['test'][k])
        self.assertEqual(sum(x['n'] for x in self.s['deciles']),19802)

    def test_baseline(self):
        self.assertAlmostEqual(self.s['baseline']['ap'],2216/19802)
        self.assertEqual(self.s['baseline']['auc'],.5)

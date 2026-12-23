from copy import deepcopy
import unittest
from resolve36 import HOLD,GEO,release

def example():
    reason='above_matched_mean'
    return dict(jobs={HOLD:dict(stage='investigate',reason=reason,score=dict(case_pct=27,matched_mean=25)), 'ongoing':dict(stage='training')},
        geo27=dict(stage='retained'),model_hold={GEO:dict(id=HOLD,reason=reason),'unrelated':{}})

class TestReview(unittest.TestCase):
    def test_once(self):
        q=example()
        b=deepcopy(q)
        self.assertTrue(release(q,'pin'))
        self.assertFalse(release(q,'pin'))
        self.assertEqual(q['jobs'][HOLD]['score'],b['jobs'][HOLD]['score'])
        self.assertEqual(q['jobs']['ongoing'],b['jobs']['ongoing'])
        self.assertEqual(q['model_hold'],{'unrelated':{}})
        with self.assertRaises(AssertionError):release(q,'other')
    def test_stale(self):
        q=example()
        q['model_hold'][GEO]['id']='other'
        with self.assertRaises(AssertionError):release(q,'pin')
    def test_unresolved_error(self):
        q=example()
        q['jobs'][HOLD]['reason']='nonfinite'
        with self.assertRaises(AssertionError):release(q,'pin')

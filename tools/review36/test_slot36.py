from copy import deepcopy
import unittest
from slot36 import GEO,HOLD,PREV,validate_slot,key

def pair():
    q=dict(continuous26=dict(slots=1,failure=dict(block=False),wave='x'),
        model_hold={GEO:dict(id=HOLD)},jobs={HOLD:dict(stage='investigate'),
        PREV:dict(stage='training',remote_holds={},run_id='current')})
    s=dict(wave='x',terminal=dict(results={PREV:dict(stage='complete')}),active=False,
        known=True,states={PREV:dict(job=dict(run_id='current'))})
    return q,s

class Slot(unittest.TestCase):
    def test_after_close_only(self):
        validate_slot(*pair())
        for flag in (dict(active=True),dict(known=False),dict(wave='older')):
            q,s=pair()
            with self.assertRaises(AssertionError):
                validate_slot(q,dict(s,**flag))
    def test_unverified(self):
        q,s=pair()
        s['terminal']['results'][PREV]['stage']='profiled'
        with self.assertRaises(AssertionError):validate_slot(q,s)
    def test_owner(self):
        q,s=pair()
        q['jobs'][key('E09',41,'rms')]=dict(stage='reserved')
        with self.assertRaises(AssertionError):validate_slot(q,s)
    def test_hold(self):
        q,s=pair()
        q['model_hold'][GEO]['id']='unrelated'
        with self.assertRaises(AssertionError):validate_slot(q,s)
    def test_concurrent(self):
        q,s=pair()
        q['jobs']['other']=dict(stage='measuring')
        with self.assertRaises(AssertionError):validate_slot(q,s)

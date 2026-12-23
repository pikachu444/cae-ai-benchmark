import unittest
from copy import deepcopy
from policy37 import *
from hold37 import freeze, PLAN, BOOK, REASON

def records(m):
    return [dict(ex=e,model=m,seed=s,arm=a,rate=RATES[m],batch=1,updates=8000,
                 zero=100.,matched_mean=20.,train_mean=71.,cases="a",order=str(s),
                 data=e,supervised_times=8000*(12 if e=="E09" else 16),
                 initial="seed41-procedure" if s==41 and a=="original" and (m,e) in REUSE else str(s),
                 run_id=str((e,s,a)),case_pct=10 if a=="original" else 9.5)
            for e in EX for s in (41,42) for a in ("original","rms")]

class Review37(unittest.TestCase):
    def test_protocol(self):
        protocol()
        self.assertEqual(len(set(key(*t) for t in TASKS)),20)
        self.assertEqual(len(REUSE),4)

    def test_threshold(self):
        for m in RATES:
            r=records(m)
            self.assertEqual(verdict(m,r)["decision"],"adopt")
            r[-1]["case_pct"]=9.5001
            self.assertEqual(verdict(m,r)["decision"],"retain")

    def test_node_gate(self):
        r=records("transolver")
        for a in r:a["matched_mean"]=9.49
        self.assertEqual(verdict("transolver",r)["decision"],"retain")

    def test_initial_and_cases(self):
        for field in ("data","order","cases","rate","initial"):
            r=records("meshgraphnet")
            r[1][field]="different"
            with self.assertRaises(AssertionError):verdict("meshgraphnet",r)

    def test_missing_nonfinite(self):
        r=records("transolver")
        with self.assertRaises(AssertionError):verdict("transolver",r[1:])
        r[-1]["case_pct"]=float("nan")
        with self.assertRaises(AssertionError):verdict("transolver",r)

    def test_unstarted_only(self):
        q=rd(BOOK)
        if "output37" in q:
            self.assertFalse(freeze(q,rd(PLAN)))
            return
        before=deepcopy(q)
        self.assertTrue(freeze(q,rd(PLAN)))
        self.assertEqual(q["jobs"],before["jobs"])
        self.assertEqual(q["continuous26"],before["continuous26"])
        self.assertEqual(set(q["held"])-set(before["held"]),set(RATES))
        for k,ids in q["output37"]["ids"].items():
            self.assertEqual(q["model_hold"][k]["reason"], REASON)
            self.assertTrue(all(q["jobs"][i]["owner"]=="pc" and q["jobs"][i]["stage"]=="reserved" for i in ids))
        self.assertFalse(freeze(q,rd(PLAN)))

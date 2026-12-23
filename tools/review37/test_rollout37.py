import unittest
from unittest.mock import patch
from rollout37 import *
from revision36 import configure


class Rollout(unittest.TestCase):
    def test_retention_cannot_install(self):
        for m in RATES:
            with patch("rollout37.check_decision",return_value="retain"), patch("rollout37.sync") as transfer:
                with self.assertRaises(AssertionError): Revision(m).enable(None)
                transfer.assert_not_called()

    def test_ledger(self):
        q=rd(BOOK)
        initial=deepcopy(q)
        for m in RATES:
            app,links=replace_plan(rd(APP),m,rd(UNITS))
            projected=replacement(q,links,fresh(app,links))
            self.assertEqual(len(validate(projected,app["jobs"])),102)
            self.assertFalse(set(links)&set(projected["jobs"]))
            for k,s in rd(PLAN).items():
                if k in links:
                    self.assertEqual(s["model"],m)
                    self.assertEqual(s["ex"] in ORDER,True)
                else:
                    self.assertEqual(app["jobs"][k],s)
            self.assertEqual(q,initial)

    def test_body(self):
        for name,code in assets().items():compile(code,name,"exec")
        self.assertEqual(assets()["batch37.py"].count('install(trial.model,pr["scale"])'),1)
        self.assertNotIn("batch29",assets()["station37.py"])

    def test_chooser(self):
        jobs={e:dict(spec=dict(ex=e),stage="reserved") for e in ORDER}
        self.assertEqual(choose({},jobs,[],1),("measure",["E08"]))
        jobs["E08"]["stage"]="profiled"
        self.assertEqual(choose({},jobs,[],1),("continue",["E08"]))
        self.assertEqual(choose({},jobs,["figconvunet"],1),(None,[]))

    def test_separate_namespace(self):
        r=configure()
        m=Revision("transolver")
        m.connect(r)
        self.assertNotEqual(r.sequence.LEDGER,m.worker.LEDGER)
        self.assertEqual(m.ledger.PLAN,m.plan)
        self.assertEqual(m.worker.check_wave,m.ledger.check_wave)

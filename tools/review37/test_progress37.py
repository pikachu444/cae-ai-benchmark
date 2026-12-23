import unittest
import progress37 as p
from copy import deepcopy

class Progress(unittest.TestCase):
    def test_current(self):
        q,plan=p.overlay()
        original=deepcopy(q)
        self.assertEqual(len(plan),102)
        self.assertEqual(len(set((x["ex"],x["model"]) for x in plan.values())),102)
        self.assertEqual(original,q)
        self.assertTrue(all(k==v["id"] for k,v in plan.items()))

    def test_credit(self):
        spec=dict(model="transolver",ex="E08",updates=8000)
        sizes={"E08":{"nodes":{"mean":1}}}
        weights={"transolver":.45}
        self.assertEqual(p.pending_cost({"a":spec},{"key":"a","state":{"step":2000}},weights,sizes),.75)
        self.assertEqual(p.pending_cost({"a":spec},{"key":"other","state":{"step":2000}},weights,sizes),1)

    def test_three_references(self):
        stats=dict(model="transolver",ex="E09",seed=41,case_pct=10.,case_mm=.5,
                   zero=100,train_mean=92.090,matched_mean=24.668)
        self.assertTrue(p.rowtext(stats).endswith("|100|92.09|24.67|"))

    def test_telemetry(self):
        result=p.timing(p.overlay()[1])
        self.assertTrue(result)
        self.assertTrue(all(x["full"] and x["solo"] and x["period"]=="outside"
                            for x in result if x["time_comparable"]))

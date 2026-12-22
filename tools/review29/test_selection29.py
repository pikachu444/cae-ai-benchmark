from copy import deepcopy
import unittest
from selection29 import revision, MODELS, GEO
from policy26 import MODELS as ALL


def example():
    jobs = {}
    for e in [f"E{i:02d}" for i in range(1, 11)] + ["01", "02", "09", "E8", "E9"]:
        t = {
            "01": "p2_collision",
            "02": "p2_collision",
            "09": "p2_phone",
            "E8": "p1_static",
            "E9": "p1_static",
        }.get(e, "p1_dynamic")
        for m in ALL:
            if m == "meshgraphnet_ar" and t in ("p2_phone", "p1_static"):
                continue
            k = m + "-" + e
            s = dict(
                model=m,
                track=t,
                role="main",
                updates=8000,
                rate=0.001,
                batch=1,
                seed=41,
                id=k,
                ex=e,
            )
            active = e == "E08" and m == "meshgraphnet_ar"
            jobs[k] = dict(
                spec=s,
                stage="wait_global29"
                if active
                else "verified"
                if e == "E08"
                else "reserved",
                owner="pc",
            )
    return dict(
        jobs=jobs, scale29=dict(stage="contrast"), geo27=dict(stage="pending_global29")
    ), {k: v["spec"] for k, v in jobs.items()}


class Claims(unittest.TestCase):
    def setUp(self):
        self.q, self.r = example()
        self.choices = {m: "retain" for m in MODELS}
        self.choices[GEO] = "adopt"

    def test_new_id_preserves_first_result_and_all_static(self):
        k = GEO + "-E08"
        self.q["jobs"][k]["score"] = {"case_pct": 12.161}
        baseline = deepcopy(self.q)
        q, r = revision(self.q, self.r, self.choices)
        self.assertEqual(self.q, baseline)
        self.assertEqual(q["prior29"][k]["previous"], baseline["jobs"][k])
        self.assertNotIn(k, r)
        self.assertEqual(r["z29-" + k]["rate"], self.r[k]["rate"])
        self.assertEqual(len(q["scale29"]["scaled"]), 12)
        self.assertEqual(q["jobs"]["meshgraphnet_ar-E08"]["stage"], "fit")
        for key, s in r.items():
            if s["track"] in ("p1_static", "p2_phone"):
                self.assertEqual(q["jobs"][key], self.q["jobs"][key])

    def test_every_model_and_k2_isolation(self):
        k = "lite-29M-09"
        self.q["secondary28"] = dict(ids=[k], reservation="frozen")
        self.q["jobs"][k].update(stage="queued", owner="k2")
        q, r = revision(self.q, self.r, dict.fromkeys(self.choices, "adopt"))
        self.assertEqual(q["jobs"][k], self.q["jobs"][k])
        self.assertEqual(len(q["prior29"]), 6)
        self.assertEqual(len(q["scale29"]["scaled"]), 84)
        self.assertEqual(len(r), 102)
        with self.assertRaises(AssertionError):
            revision(q, r, self.choices)

    def test_reject_missing_or_active(self):
        with self.assertRaises(AssertionError):
            revision(self.q, self.r, {GEO: "adopt"})
        self.q["jobs"][GEO + "-E07"]["session"] = "already assigned"
        with self.assertRaises(AssertionError):
            revision(self.q, self.r, self.choices)

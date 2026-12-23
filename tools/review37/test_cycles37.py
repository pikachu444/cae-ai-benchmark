import unittest
from unittest.mock import patch
from cycles37 import *
from compare37 import anchor, REUSE, ensure


class Cycles(unittest.TestCase):
    def test_one_device(self):
        seen=set()
        counts=[]
        for _ in range(11):
            chunk=group(TASKS,seen)
            self.assertEqual(len({(t[0],t[2]) for t in chunk}),1)
            counts.append(len(chunk))
            for t in chunk:
                self.assertNotIn(key(*t),seen)
                seen.add(key(*t))
        self.assertEqual(counts,[2,2,2,2,1,2,2,2,1,2,2])
        self.assertEqual(group(TASKS,seen),[])

    def test_previous_controls(self):
        for m,ex in REUSE:
            sample=anchor(m,ex)
            self.assertEqual(sample["updates"],8000)
            self.assertEqual(sample["zero"],100)
            self.assertEqual(sample["arm"],"original")

    def test_no_scale_without_adoption(self):
        with patch("lane36.guard") as lock:
            self.assertFalse(geo_ready(False))
            lock.assert_not_called()

    def test_geo_block(self):
        with patch("lane36.guard"), patch("cycles37.rd",return_value={"model_hold":{"geotransolver":{}}}):
            self.assertFalse(geo_ready(True))

    def test_cpu_hash(self):
        dry=rd(D/"dry.json")
        self.assertEqual(len(dry["checks"]),20)
        self.assertEqual(dry["config"],sha(D/"prepared.json"))
        self.assertTrue(all(dry["checks"][key(m,"E09",41,"rms")]["max_difference"]<1e-5 for m in RATES))

    def test_admission_on_busy(self):
        q=dict(continuous26=dict(wave="w",failure=dict(block=False),slots=1))
        self.assertIsNone(geo.ready(q,dict(wave="w",known=True,active=True)))

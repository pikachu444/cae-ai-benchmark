import unittest
from copy import deepcopy
from unittest.mock import patch
from revision36 import (
    rd,
    APP,
    BOOK,
    preview,
    UNITS,
    materialize,
    project,
    GEO,
    EXAMPLES,
    configure,
    sources,
    validate,
    enable,
)
from lane36 import isolated, select, ready


class Version(unittest.TestCase):
    def test_not_adopted(self):
        with (
            patch("revision36.outcome", return_value={"decision": "retain"}),
            patch("revision36.sync") as sync,
        ):
            with self.assertRaises(AssertionError):
                enable()
            sync.assert_not_called()

    def test_coverage(self):
        signed = rd(APP)
        app, links = materialize()
        self.assertEqual(len(app["jobs"]), 102)
        self.assertEqual(
            set(x["ex"] for x in app["jobs"].values() if x["model"] == GEO),
            set(EXAMPLES),
        )
        self.assertEqual(len(links), 15)
        for k, s in signed["jobs"].items():
            self.assertEqual(app["jobs"][links.get(k, k)], dict(s, id=links.get(k, k)))
            self.assertEqual(k in links, s["model"] == GEO)
        q = rd(BOOK)
        before = deepcopy(q)
        ledger = dict(
            jobs={
                n: dict(owner="pc", stage="reserved", spec=app["jobs"][n])
                for n in links.values()
            },
            model_hold={},
        )
        result = project(q, links, ledger)
        self.assertEqual(len(validate(result, app["jobs"])), 102)
        self.assertEqual(before, q)
        self.assertFalse(set(links) & set(result["jobs"]))
        self.assertNotIn(GEO, result["model_hold"])

    def test_sources(self):
        for n, t in sources().items():
            compile(t, n, "exec")
        self.assertEqual(sources()["batch36.py"].count("set_unit(trial.model.net"), 1)

    def test_invalid_units(self):
        for scale in [0, -1, float("nan")]:
            u = rd(UNITS)
            u["E09"]["scale"] = scale
            with self.assertRaises(AssertionError):
                preview(rd(APP), u)

    def test_pause_and_hold(self):
        jobs = {e: dict(spec=dict(ex=e), stage="reserved") for e in EXAMPLES}
        self.assertEqual(select({}, jobs, set(), 1), ("measure", ["E08"]))
        jobs["E08"]["stage"] = "profiled"
        self.assertEqual(select({}, jobs, set(), 1), ("continue", ["E08"]))
        self.assertEqual(select({}, jobs, {GEO}, 1), (None, []))
        jobs["E08"]["stage"] = "verified"
        self.assertEqual(select({}, jobs, set(), 1), ("measure", ["E09"]))

    def test_existing_slot(self):
        q = dict(
            continuous26=dict(wave="a", slots=1, failure=dict(block=False)),
            jobs={"k": dict(stage="training", run_id="1", remote_holds={})},
        )
        live = dict(
            active=True,
            known=True,
            wave="a",
            terminal=dict(results=dict(k=dict(stage="complete"))),
            states=dict(k=dict(job=dict(run_id="1"))),
        )
        self.assertIsNone(ready(q, live))
        live["active"] = False
        self.assertEqual(ready(q, live), "k")
        live["terminal"] = None
        self.assertIsNone(ready(q, live))
        q["continuous26"]["wave"] = None
        self.assertIsNone(ready(q, live))

    def test_isolation(self):
        r = configure()
        l, w = isolated(r)
        self.assertNotEqual(l.LEDGER, r.ledger.LEDGER)
        self.assertNotEqual(w.ENTRY, r.sequence.ENTRY)
        self.assertIs(w.check_wave, l.check_wave)
        self.assertIs(w.finalize.__globals__["rescore"], l.rescore)
        self.assertIs(w.finalize.__globals__["close_wave"], l.close_wave)
        self.assertIs(w.monitor.__globals__["LEDGER"], l.LEDGER)

from unittest import TestCase, main
from copy import deepcopy
from pair25 import LEDGER, rd, actual_events, baselines, NEW
from pair_policy25 import IDS, choose, decide, FaultWatch
from lane25 import OUT


class Scheduling(TestCase):
    def setUp(self):
        self.book = rd(OUT / "measured.json")["snapshot"]
        self.book["jobs"].update(
            {i: rd(LEDGER)["jobs"][i] for i in [k.replace("E02", "E08") for k in IDS]}
        )
        for k in IDS:
            self.book["jobs"][k] = dict(
                owner="pc", stage="reserved", spec=rd(NEW)["jobs"][k]
            )
        self.windows = [
            dict(keys=[k], seconds=300, delta={k: 2000}, free=1300000000, ok=True)
            for k in IDS
        ]
        self.windows.append(
            dict(
                keys=list(IDS),
                seconds=600,
                delta={k: 2400 for k in IDS},
                free=800000001,
                ok=True,
            )
        )

    def test_owner(self):
        self.assertEqual([s["id"] for s in choose(self.book)], list(IDS))
        for key, value in [
            ("owner", "k2"),
            ("stage", "training"),
            ("score", {"done": 1}),
        ]:
            book = deepcopy(self.book)
            book["jobs"][IDS[1]][key] = value
            self.assertRaises(ValueError, choose, book)

    def test_hold(self):
        self.book["jobs"][IDS[0].replace("E02", "E08")]["stage"] = "investigate"
        self.assertRaises(ValueError, choose, self.book)

    def test_duplicate(self):
        self.assertRaises(ValueError, choose, self.book, [IDS[0]] * 2)

    def test_original_cases(self):
        val = rd(NEW)["examples"]["E02"]["val"]
        self.assertEqual(baselines("E02", val)["zero"], 100.0)
        self.assertRaises(AssertionError, baselines, "E02", val[:-1])

    def test_throughput(self):
        self.assertEqual(decide(self.windows)["slots"], 2)
        self.windows[2]["delta"][IDS[0]] -= 1
        self.assertEqual(decide(self.windows)["slots"], 1)

    def test_actual_floor(self):
        self.windows[2]["free"] = 800000000
        self.assertEqual(decide(self.windows)["slots"], 1)

    def test_short(self):
        self.windows[2]["seconds"] = 599
        self.assertFalse(decide(self.windows)["valid"])
        self.assertEqual(decide(self.windows[:2])["slots"], 1)

    def test_ram_or_paging(self):
        self.assertEqual(decide(self.windows, holds=1)["slots"], 1)
        self.assertEqual(decide(self.windows, fault=True)["slots"], 1)

    def test_sustained(self):
        f = FaultWatch()
        self.assertFalse(f.alert(0, 120))
        self.assertFalse(f.alert(60, 140))
        self.assertTrue(f.alert(65, 130))
        self.assertFalse(f.alert(70, 99))
        self.assertFalse(f.alert(75, 140))

    def test_exclude_planned(self):
        events = [
            dict(kind="pause", attempt=0),
            dict(kind="launch", attempt=1),
            dict(kind="pause", attempt=1),
        ]
        self.assertEqual(actual_events(events, [0]), events[1:])


if __name__ == "__main__":
    main()

"""Budget, task assignment and physics boundary invariants; no optimizer updates."""

import unittest
from context import V, rd
from plan9 import slots, choose, control
from protocol7 import budget
import torch
from pilot9 import load_case
from ar9 import pair
from nemo8.autoregressive import MultiGraph
from nemo8.reference import preset


class Pilot(unittest.TestCase):
    def setUp(self):
        self.policy = rd(V / "conf/decision_v9.json")
        self.speeds = {
            (n, e): 0.2
            for n in self.policy["audit_complete"]
            for e in self.policy["lr"]["examples"]
        }
        self.root = V / "out/review9/prepared"

    def test_schedule(self):
        s, t = slots(self.policy, self.speeds)
        self.assertEqual(sum(map(len, s)), 63)
        self.assertEqual(len({r["id"] for slot in s for r in slot}), 63)
        self.assertFalse(self.policy["approval"]["main_runs"])
        self.assertTrue(
            all(budget(self.policy, n, True) == (800, 1) for n, e in self.speeds)
        )
        self.assertAlmostEqual(sum(t), 10080.0)

    def test_selection(self):
        q, _ = slots(self.policy, self.speeds)
        obs = [
            dict(spec=x, updates=800, relative_pct=(2, 1, 4)[int(x["id"][-1])])
            for slot in q
            for x in slot
        ]
        picked = choose(self.policy, obs)
        self.assertEqual(
            {n: v["rate"] for n, v in picked.items()}, self.policy["lr"]["anchors"]
        )
        self.assertEqual(control(picked)["ex"], "E03")
        with self.assertRaises(ValueError):
            choose(self.policy, obs[:-1])
        with self.assertRaises(ValueError):
            choose(self.policy, obs + obs[:1])

    def test_masks(self):
        for ex in ("E03", "E07", "E10"):
            a = load_case(self.root, sorted(self.root.glob(ex + "_*.pt"))[0].stem)
            g = a["ar"]
            self.assertTrue((~g["normal"]).any())
            self.assertFalse(g["body"][g["moving"]].any())
            self.assertTrue((a["targets"]["displacement"][:, ~g["normal"]] == 0).all())
            self.assertTrue(
                (g["before"][g["moving"], 2] > g["reference"][g["moving"], 2]).all()
            )
            self.assertTrue(g["moving"].any())

    def test_checkpoint(self):
        a = load_case(self.root, "E03_0002")
        s = torch.load(self.root / "E03.pt", weights_only=True)["calibration"]
        q = pair(a["ar"], a["targets"]["displacement"], 0)
        net = MultiGraph(recipe=dict(preset("meshgraphnet_ar"), depth=1, width=8))

        def gradient(flag):
            net.recipe["checkpoint"] = flag
            net.zero_grad(set_to_none=True)
            loss = net.training_objective(q, s, torch.zeros_like(q["current"]))
            loss.backward()
            return torch.cat(
                [p.grad.flatten() for p in net.parameters() if p.grad is not None]
            )

        torch.testing.assert_close(gradient(False), gradient(True))


class PollBarrier(unittest.TestCase):
    def test_wait_before_fresh_permission(self):
        from control7 import PrivateFlag
        from unittest.mock import patch
        from urllib.error import URLError

        guard = PrivateFlag("https://example.invalid/start", "dummy")
        with (
            patch("time.sleep"),
            patch.object(
                guard,
                "_fetch",
                side_effect=[
                    URLError("transport"),
                    {"state": "STOP"},
                    {"state": "RUN"},
                ],
            ) as read,
        ):
            self.assertEqual(guard()["state"], "STOP")
            self.assertEqual(read.call_count, 2)
        with (
            patch("time.sleep"),
            patch.object(guard, "_fetch", side_effect=URLError("offline")) as read,
        ):
            with self.assertRaises(URLError):
                guard()
            self.assertEqual(read.call_count, 4)


class Future(unittest.TestCase):
    def test_single_and_whole(self):
        from pilot9 import absolute_future

        x = torch.tensor([[1.0, 2, 3], [4.0, 5, 6], [7.0, 8, 9], [10.0, 11, 12]])
        u = torch.arange(36.0).reshape(3, 4, 3)
        truth = absolute_future(u, x)
        self.assertEqual(truth.shape, (4, 2, 3))
        for j in [1, 2]:
            torch.testing.assert_close(truth[:, j - 1], u[j] + x)
            torch.testing.assert_close(absolute_future(u, x, j), truth[:, j - 1])
        with self.assertRaises(ValueError):
            absolute_future(u, x, 0)

    def test_physical_reference(self):
        from pilot9 import absolute_future

        for ex in ("E03", "E07", "E10"):
            root = V / "out/review9/prepared"
            rid = rd(root / (ex + ".json"))["train"][0]
            a = load_case(root, rid)
            u = a["targets"]["displacement"]
            xyz = a["mesh"].coords
            torch.testing.assert_close(
                absolute_future(u, xyz).transpose(0, 1), u[1:] + xyz
            )

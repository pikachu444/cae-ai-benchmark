"""CPU model contracts, with real training inputs. No updates or test data."""

import unittest
from unittest.mock import patch
import torch
from adapt19 import TimedShell, FigControl, conditioned, factory
from gate16 import pilot_jobs
from local16 import data
from pilot9 import Trial
from ar9 import pair
from shared16 import vector_names


def spec(model, ex="E03"):
    (s,) = [s for s in pilot_jobs([model]) if s["ex"] == ex]
    s["rate"] = 0.0064 if model == "figconvunet" else 2.5e-5
    return s


class Paths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_clock_and_design_all_transitions(self):
        for ex in ("E03", "01", "02"):
            base = {"design": torch.arange(len(vector_names(ex)), dtype=torch.float32)}
            for j in range(30):
                z = conditioned(base, j, 120)["design"]
                torch.testing.assert_close(z[:-1], base["design"])
                self.assertAlmostEqual(float(z[-1]), (4 * j + 3) / 120)

    def test_clock_never_infers_observed_stop(self):
        state = {"design": torch.ones(27)}
        for j in (-1, 5, 0.5):
            with self.assertRaises(ValueError):
                conditioned(state, j, 20)

    def test_train_receives_the_same_clock(self):
        t = TimedShell(data("E03"), spec("meshgraphnet_ar"), "cpu", {})
        t.order.shuffle(t.pool)
        rid, j = t.pool[1]
        a = t.case(rid)
        r = pair(a["ar"], a["targets"]["displacement"], j)
        expected = conditioned(r, j, t.horizon)

        class Reached(Exception):
            pass

        def inspect(actual, cal):
            torch.testing.assert_close(actual, expected)
            raise Reached

        with (
            patch.object(t.model, "training_objective", side_effect=inspect),
            self.assertRaises(Reached),
        ):
            t.update(2)

    def test_no_double_append_or_teacher_forcing(self):
        t = TimedShell(data("E03"), spec("meshgraphnet_ar"), "cpu", {})
        a = t.case(t.meta["val"][0])
        del a["targets"]
        seen = []

        def advance(state, cal):
            self.assertNotIn("future", state)
            self.assertEqual(state["design"].numel(), 28)
            seen.append(state["design"][-1].item())
            return state["current"], None

        with patch.object(t.model, "advance", side_effect=advance):
            out = t.prediction(a, lambda: None)
        self.assertEqual(len(out), t.horizon // 4)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(float(out.abs().max()), 0)

    def test_original_fig_parameters_and_input(self):
        s = spec("figconvunet")
        root = data(s["ex"])
        t = FigControl(root, s, "cpu", {})
        v9 = Trial(root, s, "cpu")
        torch.testing.assert_close(
            t.model.state_dict(), v9.model.state_dict(), rtol=0, atol=0
        )
        a = t.case(t.pool[0][0])
        self.assertEqual(t.pool, v9.pool)
        torch.testing.assert_close(t.inputs(a), v9.inputs(a))
        self.assertNotIn("design", t.inputs(a))
        with torch.no_grad():
            t.model.eval()
            v9.model.eval()
            torch.testing.assert_close(
                t.model(**t.inputs(a), frame=None), v9.model(**v9.inputs(a))
            )

    def test_no_control_in_main(self):
        s = dict(spec("figconvunet"), role="main", updates=8000)
        sentinel = object()
        make = factory(lambda *args: sentinel)
        self.assertIs(make(None, s, "cpu", {}), sentinel)
        with self.assertRaises(AssertionError):
            make(None, dict(s, control="fig_without_design"), "cpu", {"geometry": {}})


if __name__ == "__main__":
    unittest.main(verbosity=2)

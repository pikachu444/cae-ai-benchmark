from tdinputs28 import free_dofs, setup, inputs
import unittest
import torch


class IndependentLoading(unittest.TestCase):
    def setUp(self):
        self.text = (
            "".join(f"*NSET, NSET=FIX{i}\n{i + 1},4\n" for i in range(3))
            + "*STEP, NLGEOM\n*BOUNDARY\n"
            + "".join(f"FIX{i}, {i + 1}, {i + 1}, 0.\n" for i in range(3))
            + "*DLOAD\n"
        )

    def test_component_constraints(self):
        free = free_dofs(self.text, 4)
        self.assertTrue(torch.equal(free[:3], ~torch.eye(3, dtype=torch.bool)))
        self.assertTrue((~free[3]).all())

    def test_reject_invalid_cards(self):
        for bad in [
            self.text.replace("1,4", "0,4"),
            self.text.replace("1,4", "5,4"),
            self.text.replace("0.", "1."),
            self.text.replace("NLGEOM", "LINEAR"),
        ]:
            with self.assertRaises(AssertionError):
                free_dofs(bad, 4)

    def test_no_other_splits(self):
        for n in ("val", "test"):
            with self.assertRaises(AssertionError):
                inputs("E8", "E8_" + n + "_0000", None, None)

    def test_physical_decks(self):
        torch.set_num_threads(1)
        for ex, count in [("E8", 41412), ("E9", 96987)]:
            base, p, ids = setup(ex)
            op, point, d = inputs(ex, ids[0], base, p)
            self.assertEqual(int(op.free.sum()), count)
            self.assertEqual(len(d), 64)
            self.assertEqual(len(point), 6)

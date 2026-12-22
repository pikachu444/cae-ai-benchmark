from hinge30 import hinges, patch, np
import unittest


class Candidates(unittest.TestCase):
    def test_clamped_or_shared(self):
        q = np.array([[0, 1, 2, 2], [3, 4, 2, 2]])
        free = np.zeros(5, dtype=int)
        self.assertEqual(hinges(q, free), (2, 1))
        self.assertEqual(hinges(q[:1], free), (1, 0))
        free[2] = 1
        self.assertEqual(hinges(q[:1], free), (1, 1))
        self.assertEqual(hinges(np.array([[0, 1, 2, 3]]), free), (0, 0))

    def test_only_hinge(self):
        line = "mass[i]+=1; auto key=minmax(i,j);"
        self.assertEqual(patch(line).replace("if(i==j)continue; ", ""), line)

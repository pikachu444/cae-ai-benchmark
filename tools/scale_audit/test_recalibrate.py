import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch
from recalibrate import calibrate, pair
from nemo8.autoregressive import noisy_pair, targets
from nemo8.reference import mesh_edges, preset


class Noise(unittest.TestCase):
    def test_target_has_unit_scale_when_noise_dominates(self):
        n = 20
        x, y = torch.meshgrid(torch.arange(n) * 0.05, torch.arange(n) * 0.05, indexing="ij")
        ref = torch.stack((x.flatten(), y.flatten(), torch.zeros(n * n)), 1)
        ids = torch.arange(n * n).view(n, n)
        quads = torch.stack((ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]), -1).view(-1, 4)
        free = torch.ones(n * n, 3, dtype=torch.bool)
        g = dict(reference=ref, structural=mesh_edges(quads, n * n, False), normal=free[:, 0],
                 free=free, before=ref, scale=1.0)
        # Motion along z only: the lateral targets consist of the noise correction alone.
        u = torch.zeros(9, n * n, 3)
        u[4:, :, 2] = 0.02 * (1 + ref[:, 0])
        u[8, :, 2] *= 1.5
        # Four nodes sit close above others so the contact stream is not empty.
        ref[-4:] = ref[:4] + torch.tensor([0.0, 0.0, 0.02])
        stats = calibrate([(g, u, 2)])
        recipe = preset("meshgraphnet_ar")
        std = stats["output"][1]
        self.assertAlmostEqual(float(std[0]) / (1.1 * recipe["sigma"]), 1, delta=0.1)
        r = pair(g, u, 1)
        cur, nxt = noisy_pair(r["current"], r["future"], free, recipe)
        z = (targets(r["previous"], cur, nxt) - stats["output"][0]) / std
        self.assertAlmostEqual(float(z[:, 0].square().mean()), 1, delta=0.2)


if __name__ == "__main__":
    unittest.main()

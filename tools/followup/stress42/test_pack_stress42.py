import numpy as np
import pytest
import torch

import pack_stress42 as p


def pieces(gap=0.0):
    u = torch.rand(121, 6, 3)
    case = dict(source="deck", time=torch.arange(121) * 0.5, targets=dict(displacement=u),
                mesh=dict(material_id=torch.tensor([1, 3])))
    times = np.append(np.arange(121) * 0.5 + 3e-4, 60.05)
    data = dict(source=np.array("npz"), deck=np.array("deck"), time=times,
                displacement=np.concatenate([u.numpy(), u[-1:].numpy()]) * (1 + gap),
                von_mises=np.random.rand(122, 2).astype("f4"), plastic_strain=np.random.rand(122, 2).astype("f4"))
    return case, data


def test_fields_are_added_and_displacement_is_kept():
    case, data = pieces(0.01)
    out, gap = p.add(case, data)
    assert out["targets"]["displacement"] is case["targets"]["displacement"] and gap == pytest.approx(1, abs=1e-3)
    assert np.array_equal(out["targets"]["von_mises"][:, 0], data["von_mises"][:121, 0])
    assert not out["targets"]["plastic_strain"][:, 1].any()  # rigid impactor


def test_other_data_is_refused():
    for change in (dict(deck=np.array("x")), dict(time=np.arange(122) * 0.49)):
        case, data = pieces()
        with pytest.raises(ValueError):
            p.add(case, data | change)
    with pytest.raises(ValueError, match="differs"):
        p.add(*pieces(0.05))


def test_statistics_use_deformable_shells_after_the_first_frame():
    case, _ = p.add(*pieces())
    m = p.Moments()
    m.add(case)
    vm, eps = m.result()
    x, z = case["targets"]["von_mises"][1:, 0], torch.asinh(case["targets"]["plastic_strain"][1:, 0] / 0.001)
    assert vm.tolist() == pytest.approx([float(x.mean()), float(x.std(correction=0))], rel=1e-5)
    assert eps.tolist() == pytest.approx([float(z.mean()), float(z.std(correction=0))], rel=1e-5)

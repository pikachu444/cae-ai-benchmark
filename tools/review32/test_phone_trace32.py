from phone_trace32 import np, check_support


def test_constrained_mids_need_both_ends():
    mask = np.zeros((10, 3), bool)
    mask[[0, 4], 0] = True
    c = np.arange(10)[None, :]
    assert check_support(c, mask) == 1
    mask[1, 0] = True
    assert check_support(c, mask) == 0

"""One engineering maximum per study-1 example, defined once for FE and for every model.

Value: largest |u| over a fixed set of deformable nodes and over time, in mm.
FE takes it from TMAX (every solver cycle). Models take it from their 0.5 ms output.
"""

import numpy as np

STRUCK_END = ("E01", "E02", "E05", "E06")
PARTS = {
    "E07": ("bumper",),
    "E08": ("inner_panel",),
    "E09": ("module_left", "module_right"),
    "E10": ("cross_member",),  # the dash panel stays below 0.3 mm in 6 of 7 test designs
}
LABEL = {
    **dict.fromkeys(STRUCK_END, "struck edge"),
    "E03": "mid-span section",
    "E04": "plate",
    **{ex: "+".join(names) for ex, names in PARTS.items()},
}


def node_set(ex, coords, shells, part, meta_parts):
    """Boolean node mask from the rest mesh only. `shells` is zero-based, `part` is per shell."""
    rigid = [p["id"] for p in meta_parts if p["rigid"]]
    names = PARTS.get(ex)
    chosen = [p["id"] for p in meta_parts if (p["name"] in names if names else p["id"] not in rigid)]
    if not chosen or (names and len(chosen) != len(names)):
        raise ValueError(f"{ex}: parts not found")
    mask = np.zeros(len(coords), bool)
    mask[shells[np.isin(part, chosen)].ravel()] = True
    if ex in STRUCK_END:  # the impactor moves along -Z
        mask &= coords[:, 2] > coords[mask, 2].max() - 1e-3
    elif ex == "E03":  # |u| of the whole beam peaks at its free ends, not under the punch
        axis = int(np.ptp(coords[mask], axis=0).argmax())
        middle = (coords[mask, axis].min() + coords[mask, axis].max()) / 2
        mask &= abs(coords[:, axis] - middle) <= 2.6
    if not mask.any():
        raise ValueError(f"{ex}: empty node set")
    return mask


def maximum(displacement, mask):
    """[N,3] TMAX field or [T,N,3] history to one value in mm."""
    return float(np.linalg.norm(np.asarray(displacement)[..., mask, :], axis=-1).max())

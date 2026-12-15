"""Sample E02 wall coverage, E03 bearing and E04 dents on the animation clock.

Clearances use nominal shell half-thicknesses and the rigid tool geometry.
They describe sampled positions, not solver penalty forces or a fracture test.
"""

import numpy as np


def _part(grid, pid):
    # A rigid-body display link can reuse another part's ID. Only physical
    # shells have positive element IDs, including the inactive rigid facets.
    cells = grid.cell_data
    return grid.extract_cells((cells["PART_ID"] == pid) & (cells["ELEMENT_ID"] > 0))


def _bearing(row, bounds, side, clearance):
    """Return overhang and vertical gap at the roller axis for one flange row."""
    x0, x1, y0, y1, _, top = bounds
    axis = (x0 + x1) / 2
    x = row[:, 0]
    overhang = float((side * (x - axis)).max())
    # The section can slide or twist, so do not follow one original node.
    crosses = ((x[:-1] <= axis) & (axis <= x[1:])) | ((x[1:] <= axis) & (axis <= x[:-1]))
    a, b = row[:-1][crosses], row[1:][crosses]
    dx = b[:, 0] - a[:, 0]
    f = np.divide(axis - a[:, 0], dx, out=np.zeros_like(dx, dtype=float), where=dx != 0)
    _, y, z = (a + f[:, None] * (b - a)).T
    z = z[(y0 <= y) & (y <= y1)]
    return overhang, float(z.min() - top - clearance) if len(z) else None


def _beam(grids, start, end, params, strain):
    x, y, z = start.points.T
    bottom = z == z.min()
    center = bottom & np.isclose(abs(x), abs(x[bottom]).min())
    rows = [np.where(bottom & (y == v))[0] for v in np.unique(y[bottom])]
    rows = [r[np.argsort(x[r])] for r in rows]
    half_t = (params["thickness"] + 1) / 2
    gaps, margins, peak = [], [], -np.inf
    missing = 0
    for grid in grids:
        ids = grid.point_data["NODE_ID"]
        order = np.argsort(ids)
        specimen = start.point_data["NODE_ID"]
        index = np.searchsorted(ids[order], specimen)
        if index.max() >= len(ids) or not np.array_equal(ids[order[index]], specimen):
            raise ValueError("Missing original beam nodes")
        points = grid.points[order[index]]
        sample = []
        for pid, side in ((3, -1), (4, 1)):
            roller = _part(grid, pid)
            for sign in (-1, 1):
                # Each original row runs along X. Keep rows separate so
                # interpolation cannot bridge the end of one to the next.
                bearing = [_bearing(points[r], roller.bounds, side, half_t)
                           for r in rows if sign * y[r[0]] > 0]
                margins.append(min(m for m, _ in bearing))
                contact = [g for _, g in bearing if g is not None]
                if contact:
                    sample.append(min(contact))
                else:
                    missing += 1
        gaps.extend(sample)
        sag = float(-points[center, 2].mean())
        if sag > peak:
            peak = sag
            at_peak = sample
            peak_time = float(grid.field_data["TIME"][0])

    # Compare outer integration points across the striker footprint and the
    # rest of the beam. Mid-layer plastic strain understates bending.
    eps = np.maximum(end.cell_data[strain + "_Upper"], end.cell_data[strain + "_Lower"])
    ex = dict(zip(start.cell_data["ELEMENT_ID"], start.cell_centers().points[:, 0]))
    x0 = np.array([ex[i] for i in end.cell_data["ELEMENT_ID"]])
    central = abs(x0) <= 20  # radius of the E03 striker
    return dict(peak_flange_sag_mm=peak, peak_sag_ms=peak_time,
                min_flange_overhang_mm=min(margins), unsupported_flange_samples=missing,
                min_roller_gap_mm=min(gaps, default=None), max_roller_gap_mm=max(gaps, default=None),
                peak_sag_roller_gaps_mm=at_peak, peak_surface_strain_x_mm=float(x0[eps.argmax()]),
                central_surface_strain_max=float(eps[central].max()),
                outboard_surface_strain_max=float(eps[~central].max()))


def _profile(points, offset, radius):
    """Mean downward motion within one element of the axis and in two annuli."""
    r = np.hypot(points[:, 0] - offset, points[:, 1])
    bands = [points[abs(r - d) <= 4, 2] for d in (0, radius, 2 * radius)]
    return [float(-z.mean()) if len(z) else None for z in bands]


def _plate(grids, params):
    radius = params["diameter"] / 2
    half_t = (params["thickness"] + 1) / 2
    peak = -np.inf
    gaps = []
    for grid in grids:
        cells = grid.cell_data
        plate = grid.extract_cells((cells["PART_ID"] == 1) & (cells["ELEMENT_ID"] > 0)
                                   & (cells["EROSION_STATUS"] == 1))
        # Rigid shell graphics are present even with EROSION_STATUS=0.
        ball = _part(grid, 2)
        center = np.asarray(ball.center)
        _, nearest = plate.find_closest_cell(center, return_closest_point=True)
        delta = center - nearest
        gaps.append(float(np.copysign(np.linalg.norm(delta), delta[2]) - radius - half_t))
        depth = float(-plate.points[:, 2].min())
        profile = _profile(plate.points, params["offset"], radius)
        if depth > peak:
            peak = depth
            peak_time = float(grid.field_data["TIME"][0])
            at_peak = profile
    return dict(peak_dent_mm=peak, peak_dent_ms=peak_time,
                peak_depth_at_0_R_2R_mm=at_peak, final_depth_at_0_R_2R_mm=profile,
                min_ball_gap_mm=min(gaps), final_ball_gap_mm=gaps[-1])


def inspect(code, paths, start, end, params, strain):
    """Add tool-relative measurements to the specimen's animation metrics."""
    import pyvista as pv

    grids = (pv.read(path) for path in paths)
    if code == "E03":
        return _beam(grids, start, end, params, strain)
    if code == "E04":
        return _plate(grids, params)
    if code == "E02":
        margins = []
        for grid in grids:
            wall = _part(grid, 2).bounds
            tube = _part(grid, 1).bounds
            margins.append([tube[0]-wall[0], wall[1]-tube[1], tube[2]-wall[2], wall[3]-tube[3]])
        return {"min_wall_margins_xy_mm": np.min(margins, axis=0).tolist()}
    return {}

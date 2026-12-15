"""Measure wall coverage, bearing, dents and assembly deformation on the animation clock.

Clearances use nominal shell half-thicknesses and the rigid tool geometry.
They describe sampled positions, not solver penalty forces or a fracture test.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from crashbench.sims.qc import read_history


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


def inspect(code: str, paths: list, start: Any, end: Any, params: dict, strain: str) -> dict:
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


def _minimum_distance(a, b):
    """Smallest sampled vertex-to-opposite-facet distance, checking both directions."""
    def distance(points, mesh):
        _, closest = mesh.find_closest_cell(points, return_closest_point=True)
        return float(np.linalg.norm(points - closest, axis=1).min())
    return min(distance(a.points, b), distance(b.points, a))


def _axial_motion(initial, current):
    """Cap-to-cap shortening is positive in crush, independent of rigid translation."""
    z = initial[:, 2]
    dz = current[:, 2] - z
    return float(dz[z == z.min()].mean() - dz[z == z.max()].mean())


def _rail_folds(initial, current):
    """Find lobes in the radial displacement of the two hat sections combined."""
    profile = []
    for level in np.unique(initial[:, 2]):
        ids = initial[:, 2] == level
        def radius(points):
            xy = points[ids, :2]
            return np.linalg.norm(xy - xy.mean(axis=0), axis=1)
        profile.append(float(np.sqrt(np.mean((radius(current) - radius(initial))**2))))
    return sum(b > max(a, 2.0) and b >= c for a, b, c in zip(profile, profile[1:], profile[2:]))


def inspect_assembly(run_dir: Path, paths: list, start: Any, end: Any, metadata: dict, strain: str) -> dict:
    """Track each physical part by native IDs. Distances are geometric contact
    indicators, not pair forces from the shared self-contact interface.
    """
    import pyvista as pv

    code = metadata["example"][:3]
    parts = {p["id"]: p for p in metadata["parts"] if not p["rigid"]}
    # Never assume VTK point order is deck order, even for a rigid body.
    ids = {pid: _part(start, pid).point_data["NODE_ID"] for pid in parts}
    original = np.zeros((metadata["nodes"] + 1, 3))
    original[start.point_data["NODE_ID"]] = start.points
    history = read_history(run_dir / f"{run_dir.name}T01.csv")
    result = dict(final_time_ms=float(end.field_data["TIME"][0]),
                  deleted_shells=len(set(start["ELEMENT_ID"]) - set(end["ELEMENT_ID"])),
                  peak_plastic_strain=float(end.cell_data[strain].max()))
    summaries = {}
    for pid, part in parts.items():
        key = part["name"] + " IE"
        shell = _part(end, pid)
        summaries[part["name"]] = dict(
            final_ie_J=history[-1][key], peak_ie_J=max(row[key] for row in history),
            final_max_epsp=float(shell.cell_data[strain].max()),
            final_mean_epsp=float(shell.cell_data[strain].mean(dtype=np.float64)),
            peak_surface_epsp=max(float(shell.cell_data[strain + layer].max())
                                  for layer in ("_Upper", "_Lower")),
            max_dz_down_mm=0.0)
    result["parts"] = summaries
    pairs = {
        "E08": [(1, 3), (3, 4), (1, 4)],
        "E09": [(1, 3), (1, 4), (3, 4), (3, 5), (3, 6), (4, 5), (4, 6)],
    }.get(code, [])
    gaps = {pair: [] for pair in pairs}
    if pairs:
        result["midsurface_intersections"] = []
    joints = np.array([w["nodes"] for w in metadata["connectors"]], dtype=int)
    if len(joints):
        lengths = np.linalg.norm(original[joints[:, 0]] - original[joints[:, 1]], axis=1)
        result["max_joint_length_change_mm"] = 0.0
    axial = {"E06": [1, 3], "E07": [3, 4], "E10": [3, 4, 6, 7]}.get(code, [])
    for pid in axial:
        summaries[parts[pid]["name"]].update(max_crush_mm=0.0, first_2mm_ms=None)
    for path in paths:
        grid = pv.read(path)
        t = float(grid.field_data["TIME"][0])
        node_ids = grid.point_data["NODE_ID"]
        physical = (node_ids > 0) & (node_ids <= metadata["nodes"])
        xyz = np.full_like(original, np.nan)
        xyz[node_ids[physical]] = grid.points[physical]
        if not np.isfinite(xyz[1:]).all():
            raise ValueError(f"Missing physical node in {path.name}")
        if code == "E10":
            # Positive margins mean the entire bumper is inside the tool's
            # projected rectangle, a stricter check than any overlap in Y.
            wall = _part(grid, 2).bounds
            x, y = xyz[ids[1], :2].T
            margins = [x.min()-wall[0], wall[1]-x.max(), y.min()-wall[2], wall[3]-y.max()]
            key = "min_wall_margins_xy_mm"
            result[key] = np.minimum(result.get(key, margins), margins).tolist()
        if len(joints):
            now = np.linalg.norm(xyz[joints[:, 0]] - xyz[joints[:, 1]], axis=1)
            result["max_joint_length_change_mm"] = max(
                result["max_joint_length_change_mm"], float(abs(now - lengths).max()))
        for pid, index in ids.items():
            item = summaries[parts[pid]["name"]]
            a, b = original[index], xyz[index]
            item["max_dz_down_mm"] = max(item["max_dz_down_mm"], float((a[:, 2]-b[:, 2]).max()))
            if code == "E10":
                dy = b[:, 1] - a[:, 1]
                key = "max_abs_mean_dy_mm"
                item[key] = max(item.get(key, 0), abs(float(dy.mean())))
                if pid in (6, 7):
                    z = a[:, 2]
                    for cap, level in (("foot", z.min()), ("head", z.max())):
                        key = f"max_abs_mean_{cap}_dy_mm"
                        item[key] = max(item.get(key, 0), abs(float(dy[z == level].mean())))
            if pid in axial:
                crush = _axial_motion(a, b)
                item["max_crush_mm"] = max(item["max_crush_mm"], crush)
                item["final_crush_mm"] = crush
                if crush >= 2 and item["first_2mm_ms"] is None:
                    item["first_2mm_ms"] = t
        if code in ("E07", "E10"):
            # Bending of the rear bumper face relative to its own end chord.
            a = original[ids[1]]
            centerline = (a[:, 2] == a[:, 2].min()) & (a[:, 1] == 0)
            x = a[centerline, 0]
            z = xyz[ids[1][centerline], 2]
            chord = np.interp(x, [x.min(), x.max()], z[[x.argmin(), x.argmax()]])
            result["max_bumper_bow_mm"] = max(result.get("max_bumper_bow_mm", 0),
                                                float(abs(z - chord).max()))
        if code == "E06":
            # A wide pitch can allow opening between the spot welds.
            edges = [np.sort(index[np.abs(original[index, 0]) > 29]) for index in ids.values()]
            separation = np.linalg.norm(xyz[edges[0]] - xyz[edges[1]], axis=1)
            result["max_flange_edge_spacing_mm"] = max(
                result.get("max_flange_edge_spacing_mm", 0), float(separation.max()))
        if pairs:
            meshes = {pid: _part(grid, pid) for pid in parts}
            for i, j in pairs:
                dist = _minimum_distance(meshes[i], meshes[j])
                gap = dist - (parts[i]["thickness"] + parts[j]["thickness"]) / 2
                gaps[i, j].append((t, gap))
            # A small penalty overlap relative to nominal shell thickness
            # is different from an actual crossing of the two midsurfaces.
            meshes[2] = _part(grid, 2)
            surfaces = {pid: m.extract_surface(algorithm="dataset_surface").triangulate()
                        for pid, m in meshes.items()}
            for i, j in combinations(sorted(surfaces), 2):
                if surfaces[i].collision(surfaces[j], contact_mode=1)[1]:
                    result["midsurface_intersections"].append(dict(time_ms=t, parts=[i, j]))
    if code == "E06":
        both = np.concatenate(list(ids.values()))
        result["radial_lobes_est"] = _rail_folds(original[both], xyz[both])
    if pairs:
        result["nominal_gaps"] = {
            f"{parts[i]['name']}/{parts[j]['name']}": dict(
                initial_mm=seq[0][1], minimum_mm=min(g for _, g in seq), samples_ms_mm=seq,
                first_closed_ms=next((t for t, g in seq if g <= 0.0), None))
            for (i, j), seq in gaps.items()}
    return result

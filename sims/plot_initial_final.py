"""Render the first and last pilot animations. Run without arguments for E01–E05.

Example: python sims/plot_initial_final.py E02 --corner low
"""
import argparse
import json
import os
from pathlib import Path

SIMS = Path(__file__).resolve().parent
FIGURES = SIMS.parent / "reports" / "figures"

# Keep font caches and temporary files inside this checkout, even on Windows.
cache = SIMS.parent / "logs" / "plot_cache"
cache.mkdir(parents=True, exist_ok=True)
for name in ("MPLCONFIGDIR", "PYVISTA_USERDATA_PATH", "TMP", "TEMP", "TMPDIR"):
    os.environ[name] = str(cache)

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

if __package__:
    from .inspect_pilots import inspect
else:
    from inspect_pilots import inspect


EXAMPLES = {
    "E01": ("E01_square_tube_axial", "Axial crush of a square tube"),
    "E02": ("E02_round_tube_oblique", "Oblique impact on a round tube"),
    "E03": ("E03_hat_beam_3pt_bend", "Three-point bending of a hat beam"),
    "E04": ("E04_plate_ball_impact", "Ball impact on a clamped plate"),
    "E05": ("E05_tube_shape_variants", "Crush of a grooved tube"),
}
PARAMS = {
    "thickness": ("Thickness", " mm"), "angle": ("Angle", "°"),
    "span": ("Span", " mm"), "diameter": ("Ball diameter", " mm"),
    "offset": ("Offset", " mm"), "taper_ratio": ("Taper ratio", ""),
    "groove_depth": ("Groove depth", " mm"), "groove_position": ("Position", " mm"),
    "velocity": ("Speed", " m/s"), "mass": ("Mass", " kg"), "friction": ("Friction", ""),
}
STRAIN = "2DELEM_Plastic_Strain"
CMAP = colormaps["viridis"]


def read_frame(path):
    grid = pv.read(path)
    # anim_to_vtk already writes displaced points. Some wall graphics have
    # PART_ID=1 too but no physical element ID.
    cells = grid.cell_data
    shell = grid.extract_cells(
        (cells["PART_ID"] == 1) & (cells["ELEMENT_ID"] > 0) & (cells["EROSION_STATUS"] == 1)
    )
    if not shell.n_cells or not np.isfinite(shell.cell_data[STRAIN]).all():
        raise ValueError(f"Missing active shells or invalid plastic strain in {path}")
    return float(grid.field_data["TIME"][0]), shell


def render_views(code, frames, peak, width, height):
    """Use one orthographic camera fitted to both meshes, preserving motion and scale."""
    eye = np.array({"E02": (0.28, -1, 0.20), "E03": (0.42, -1, 0.56),
                    "E04": (0.63, -1, 0.60)}.get(code, (0.72, -1, 0.32)))
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    basis = np.array([right, up, eye])
    projected = np.vstack([mesh.points for _, mesh in frames]) @ basis.T
    center = (projected.max(0) + projected.min(0)) / 2 @ basis
    dx, dy, dz = np.ptp(projected, axis=0)
    scale = 0.54 * max(dy, dx * height / width)
    for _, mesh in frames:
        view = pv.Plotter(off_screen=True, window_size=(width, height))
        try:
            view.set_background("white")
            view.add_mesh(mesh, scalars=STRAIN, preference="cell", clim=(0, peak),
                          cmap=CMAP, show_scalar_bar=False, ambient=0.62, diffuse=0.38,
                          show_edges=True, edge_opacity=0.13, edge_color="white")
            view.camera_position = [center + eye * (dx + dy + dz), center, up]
            view.enable_parallel_projection()
            view.camera.parallel_scale = scale
            view.reset_camera_clipping_range()
            yield view.screenshot()
        finally:
            view.close()


def animations(run_dir):
    paths = sorted(run_dir.glob(f"{run_dir.name}A[0-9]*.vtk"),
                   key=lambda path: int(path.stem.rsplit("A", 1)[1]))
    if len(paths) < 2:
        raise FileNotFoundError(f"Need two or more animations in {run_dir}")
    frames = [read_frame(path) for path in (paths[0], paths[-1])]
    if frames[0][0] != 0 or frames[1][0] <= 0:
        raise ValueError(f"Expected an initial and a later animation in {run_dir}")
    metadata = json.loads((run_dir / f"{run_dir.name}.json").read_text(encoding="utf-8"))
    return paths, frames, metadata


def physical_metrics(run_dir: Path) -> dict:
    """Describe actual shell motion without rendering or imposing additional QC gates.

    Positions are material locations in the initial mesh. Displacements use +Z up,
    while crush and dent depth are positive downwards. Times are animation samples.
    """
    paths, ((_, start), (time, end)), metadata = animations(Path(run_dir))
    code, params = metadata["example"][:3], metadata["params"]
    # Remap by native IDs, since point order may change or shells may disappear.
    nodes = dict(zip(start.point_data["NODE_ID"], start.points))
    centers = dict(zip(start.cell_data["ELEMENT_ID"], start.cell_centers().points))
    initial = np.array([nodes[nid] for nid in end.point_data["NODE_ID"]])
    x, y, z = initial.T
    displacement = end.points - initial
    dz = displacement[:, 2]
    result = {
        "final_time_ms": time,
        "peak_plastic_strain": float(end.cell_data[STRAIN].max()),
        "deleted_shells": len(centers.keys() - set(end.cell_data["ELEMENT_ID"])),
    }

    def hotspot(mesh):
        return centers[mesh.cell_data["ELEMENT_ID"][mesh.cell_data[STRAIN].argmax()]]

    if code == "E04":
        i = dz.argmin()
        result.update(dent_depth_mm=-float(dz[i]), dent_x_mm=float(x[i]), dent_y_mm=float(y[i]))
    elif code == "E03":
        # Follow the same bottom-flange material at midspan and over both rollers.
        flange = z == z.min()
        half = params["span"] / 2
        for label, location in (("center", 0), ("left", -half), ("right", half)):
            distance = abs(x - location)
            nearest = flange & np.isclose(distance, distance[flange].min())
            result[f"{label}_dz_mm"] = float(dz[nearest].mean())
        result["peak_strain_x_mm"] = float(hotspot(end)[0])
    elif code in ("E01", "E02", "E05"):
        top = displacement[z == z.max()].mean(axis=0)
        result.update(top_lateral_mm=float(np.linalg.norm(top[:2])), axial_crush_mm=-float(top[2]),
                      first_plastic_ms=None, first_plastic_from_top_mm=None)
        for path in paths[1:]:
            t, frame = read_frame(path)
            if frame.cell_data[STRAIN].max() > 0:
                depth = float(z.max() - hotspot(frame)[2])
                result.update(first_plastic_ms=t, first_plastic_from_top_mm=depth)
                break
        # Approximate lobes by local peaks in RMS ring-radius change above one
        # wall thickness. Recentring in 3D removes rigid translation and tilt.
        def radii(ring):
            return np.linalg.norm(ring - ring.mean(axis=0), axis=1)

        profile, drift = [], []
        for level in np.unique(z):
            ring = z == level
            drift.append(float(np.linalg.norm(displacement[ring, :2].mean(axis=0))))
            delta = radii(end.points[ring]) - radii(initial[ring])
            profile.append(float(np.sqrt(np.mean(delta**2))))
        result["max_ring_lateral_mm"] = max(drift)
        result["ring_lobes_est"] = sum(
            b > max(a, params["thickness"]) and b >= c
            for a, b, c in zip(profile, profile[1:], profile[2:])
        )
    else:
        raise ValueError(f"Unknown example {code}")
    result.update(inspect(code, paths, start, end, params, STRAIN))
    return result


def plot(code, run_dir, output):
    _, frames, metadata = animations(run_dir)
    params = metadata["params"]
    subtitle = "     ".join(f"{name} {params[key]:g}{unit}"
                            for key, (name, unit) in PARAMS.items() if key in params)
    if "wall_friction" in params:
        subtitle = subtitle.replace("Friction", "Tube friction")
        subtitle += f"     Wall friction {params['wall_friction']:g}"
    peak = max(float(mesh.cell_data[STRAIN].max()) for _, mesh in frames)
    if peak <= 0:
        raise ValueError(f"No plastic deformation in {run_dir}")

    width, height = 880, {"E03": 400, "E04": 580}.get(code, 760)
    canvas = height + 400
    fig = Figure(figsize=(12, canvas / 160), dpi=160)
    FigureCanvasAgg(fig)
    ink, secondary = "#152e43", "#435f70"
    fig.text(0.045, 1 - 73 / canvas, EXAMPLES[code][1], size=19, weight="bold", color=ink)
    fig.text(0.955, 1 - 73 / canvas, run_dir.name, ha="right", size=13, color=secondary)
    fig.text(0.045, 1 - 126 / canvas, subtitle, size=11, color=secondary)
    images = render_views(code, frames, peak, width, height)
    for i, image in enumerate(images):
        x = 0.27 + 0.46 * i
        label = "Initial" if i == 0 else "Final"
        fig.text(x, 1 - 204 / canvas, f"{label}   ·   {frames[i][0]:.3f} ms",
                 size=12, weight="bold", ha="center", color=ink)
        ax = fig.add_axes([x - width / 3840, 180 / canvas, width / 1920, height / canvas])
        ax.imshow(image)
        ax.set_axis_off()
    fig.text(0.5, 124 / canvas, "Mid-layer equivalent plastic strain (%)",
             ha="center", size=11, color=ink)
    bar = fig.colorbar(None, cax=fig.add_axes([0.24, 79 / canvas, 0.52, 20 / canvas]),
                       norm=Normalize(0, 100 * peak), cmap=CMAP, orientation="horizontal",
                       ticks=np.linspace(0, 100 * peak, 6), format="%.3g")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=secondary, labelsize=10, length=0, pad=5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    print(f"{run_dir.name}   {frames[-1][0]:.3f} ms   peak strain {peak:.4g}   {output}")


def plot_histories(output):
    """Compare all corners on the native TH clock without smoothing the force."""
    fig = Figure(figsize=(13, 12), dpi=145)
    FigureCanvasAgg(fig)
    axes = fig.subplots(5, 3, sharex="row")
    fig.subplots_adjust(left=.096, right=.98, bottom=.065, top=.895, hspace=.37, wspace=.23)
    ink = "#152e43"
    fig.text(.045, .956, "Pilot impact histories", fontsize=19, weight="bold", color=ink)
    fig.text(.045, .929, "Time in ms   ·   +Z points upward   ·   Force from change in tool momentum over each 0.05 ms interval",
             fontsize=10, color="#435f70")
    for ax, title in zip(axes[0], ("Tool force (kN)", "Tool velocity (m/s)", "Internal energy / initial KE (%)")):
        ax.set_title(title, pad=12, fontsize=12, color=ink)
    for row, (code, (example, _)) in zip(axes, EXAMPLES.items()):
        row[0].set_ylabel(code, rotation=0, labelpad=23, fontsize=12, weight="bold", color=ink)
        for corner, color in zip(("low", "mid", "high"), ("#137c77", "#3154ae", "#c04b1c")):
            path = SIMS / example / "pilot" / f"{code}_{corner}" / "history.csv"
            t, v, force, ie, ke = np.loadtxt(path, delimiter=",", skiprows=1,
                                             usecols=range(5), unpack=True)
            for ax, y in zip(row, (force, v, 100*ie/ke[0])):
                ax.plot(t, y, lw=1.25, color=color, label=corner.capitalize())
        row[2].set_ylim(-2, 105)
        for ax in row:
            ax.set_xlim(left=0)
            ax.spines[:].set_visible(False)
            ax.tick_params(colors="#435f70", labelsize=9, length=0, pad=4)
            ax.grid(axis="y", color="#dce5ea", linewidth=.7)
            ax.axhline(0, color="#98aeb9", linewidth=.8, zorder=0)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=3, frameon=False,
               loc="upper right", bbox_to_anchor=(.98, .985))
    fig.savefig(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", nargs="*", metavar="E01…E05")
    parser.add_argument("--corner", choices=("low", "mid", "high"))
    args = parser.parse_args()
    for code in args.examples or EXAMPLES:
        if code not in EXAMPLES:
            parser.error(f"Unknown example {code}")
        example = EXAMPLES[code][0]
        corner = args.corner or ("high" if code == "E02" else "mid")
        run_dir = SIMS / example / "pilot" / f"{code}_{corner}"
        plot(code, run_dir, FIGURES / f"{example}_pilot.png")


if __name__ == "__main__":
    main()

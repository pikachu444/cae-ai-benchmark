"""Render the first and last pilot animations. Run without arguments for E01–E10.

Example: crashbench plot E02 --corner low
"""
from __future__ import annotations

import logging
from collections.abc import Iterator
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from crashbench.sims.registry import pilot_id
from .inspection import inspect, inspect_assembly


SIMS = Path.cwd() / "sims"
FIGURES = SIMS.parent / "reports" / "figures"
logger = logging.getLogger(__name__)

EXAMPLES = {
    "E01": ("E01_square_tube_axial", "Axial crush of a square tube"),
    "E02": ("E02_round_tube_oblique", "Oblique impact on a round tube"),
    "E03": ("E03_hat_beam_3pt_bend", "Three-point bending of a hat beam"),
    "E04": ("E04_plate_ball_impact", "Ball impact on a clamped plate"),
    "E05": ("E05_tube_shape_variants", "Crush of a grooved tube"),
    "E06": ("E06_double_hat_rail_welded", "Axial crush of a welded double-hat rail"),
    "E07": ("E07_bumper_crashbox", "Bumper and crash boxes under barrier impact"),
    "E08": ("E08_door_side_pole", "Side-pole impact on a door assembly"),
    "E09": ("E09_battery_underbody", "Bollard impact on a battery enclosure"),
    "E10": ("E10_simple_front_end", "Full-width impact on a front-end assembly"),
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
PART_COLORS = ("#147d84", "#cc6328", "#4364ae", "#875791", "#4a873b", "#bd4770", "#8b6415")


def read_frame(path: Path, part_ids: tuple[int, ...] = (1,)) -> tuple[float, pv.DataSet]:
    """Read one animation and retain the requested shell parts."""
    grid = pv.read(path)
    # anim_to_vtk already writes displaced points. Some wall graphics have
    # PART_ID=1 too but no physical element ID.
    cells = grid.cell_data
    shell = grid.extract_cells(np.isin(cells["PART_ID"], part_ids)
                               & (grid.celltypes == pv.CellType.QUAD)
                               & (cells["ELEMENT_ID"] > 0) & (cells["EROSION_STATUS"] == 1))
    if not shell.n_cells or not np.isfinite(shell.cell_data[STRAIN]).all():
        raise ValueError(f"Missing active shells or invalid plastic strain in {path}")
    return float(grid.field_data["TIME"][0]), shell


def render_views(
    code: str, frames: list, peak: float, width: int, height: int, colors: dict | None = None
) -> Iterator[np.ndarray]:
    """Use one orthographic camera fitted to both meshes, preserving motion and scale."""
    if code == "E09":
        # The outer tray otherwise hides every module. Cut through the front
        # cross member and retain the struck center of the floor in both views.
        frames = [(t, mesh.clip(normal="y", origin=(0, -25, 0), invert=False))
                  for t, mesh in frames]
    eye = np.array({"E02": (0.28, -1, 0.20), "E03": (0.42, -1, 0.56),
                    "E04": (0.63, -1, 0.60), "E06": (0.93, -1, 0.54),
                    "E07": (0.46, -1, 0.45), "E08": (0.45, -1, 0.58),
                    "E09": (0.57, -1, 0.68), "E10": (0.75, 1, 0.46)
                    }.get(code, (0.72, -1, 0.32)))
    eye /= np.linalg.norm(eye)
    right = np.cross([0, 0, 1], eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    basis = np.array([right, up, eye])
    projected = np.vstack([mesh.points for _, mesh in frames]) @ basis.T
    center = (projected.max(0) + projected.min(0)) / 2 @ basis
    dx, dy, dz = np.ptp(projected, axis=0)
    scale = 0.54 * max(dy, dx * height / width)
    for time, mesh in frames:
        view = pv.Plotter(off_screen=True, window_size=(width, height))
        try:
            view.set_background("white")
            if colors and time == 0:
                rgb = np.array([to_rgb(colors[pid]) for pid in mesh.cell_data["PART_ID"]])
                paint = dict(scalars=np.rint(rgb * 255).astype(np.uint8), rgb=True)
            else:
                paint = dict(scalars=STRAIN, clim=(0, peak), cmap=CMAP)
            view.add_mesh(mesh, **paint, preference="cell",
                          show_scalar_bar=False, ambient=0.62, diffuse=0.38,
                          show_edges=True, edge_opacity=0.13, edge_color="white")
            view.camera_position = [center + eye * (dx + dy + dz), center, up]
            view.enable_parallel_projection()
            view.camera.parallel_scale = scale
            view.reset_camera_clipping_range()
            yield view.screenshot()
        finally:
            view.close()


def animations(run_dir: Path) -> tuple:
    """Read initial and final animations with their deck metadata."""
    paths = sorted(run_dir.glob(f"{run_dir.name}A[0-9]*.vtk"),
                   key=lambda path: int(path.stem.rsplit("A", 1)[1]))
    if len(paths) < 2:
        raise FileNotFoundError(f"Need two or more animations in {run_dir}")
    metadata = json.loads((run_dir / f"{run_dir.name}.json").read_text(encoding="utf-8"))
    deformable = [part["id"] for part in metadata.get("parts", []) if not part["rigid"]]
    frames = [read_frame(path, deformable or [1]) for path in (paths[0], paths[-1])]
    if frames[0][0] != 0 or frames[1][0] <= 0:
        raise ValueError(f"Expected an initial and a later animation in {run_dir}")
    return paths, frames, metadata


def physical_metrics(run_dir: Path) -> dict:
    """Describe actual shell motion without rendering or imposing additional QC gates.

    Positions are material locations in the initial mesh. Displacements use +Z up,
    while crush and dent depth are positive downwards. Times are animation samples.
    """
    paths, ((_, start), (time, end)), metadata = animations(Path(run_dir))
    code, params = metadata["example"][:3], metadata["params"]
    if code >= "E06":
        return inspect_assembly(run_dir, paths, start, end, metadata, STRAIN)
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


def assembly_sections(code: str, frames: list, params: dict, colors: dict | None) -> tuple:
    """Cut the two configurations in the same spatial plane, without moving the parts."""
    # A transverse cut through the pole shows both flanges of the intrusion beam.
    # On E10 cut through the left rail with Y vertical. The folded bumper
    # moves away from Y = 0 and would vanish from a transverse section.
    axis, level, axes = {
        "E06": (0, 0, (2, 1)), "E08": (0, params.get("pole_x", 0), (1, 2)),
        "E09": (1, 25, (0, 2)),  # opposite cross member to the cutaway
        "E10": (0, -80, (2, 1)),
    }.get(code, (1, 0, (0, 2)))
    normal = np.eye(3)[axis]
    sections = []
    for _, mesh in frames:
        cut = mesh.slice(normal=normal, origin=normal * level)
        # Each cut quad yields line segments; preserve disjoint parts and gaps.
        lines = cut.lines.reshape(-1, 3)
        segments = cut.points[:, axes][lines[:, 1:]]
        sections.append((segments, [colors[pid] for pid in cut.cell_data["PART_ID"]]))
    label = f"Section at {'XYZ'[axis]} = {level:g} mm"
    if code in ("E06", "E10"):
        label += "   ·   struck end at right"
    return label, sections


def assembly_subtitle(code: str, metadata: dict) -> str:
    """Describe geometry and loading for the requested assembly."""
    p = metadata["params"]
    speed = f"{3.6*p['velocity']:g} km/h" if code == "E10" else f"{p['velocity']:g} m/s"
    fields = [f"Speed {speed}", f"Mass {p['mass']:g} kg", f"Friction {p['friction']:g}"]
    if "wall_friction" in p:
        fields.append(f"Tool friction {p['wall_friction']:g}")
    if code == "E07":
        fields.append("40% overlap" if p["offset"] else "Full width")
    for key, label in (("weld_pitch", "Weld pitch"), ("pole_x", "Pole X"),
                       ("panel_gap", "Panel gap"), ("impact_x", "Impact X"),
                       ("module_gap", "Module gap")):
        if key in p:
            fields.append(f"{label} {p[key]:g} mm")
    if metadata["connectors"]:
        fields.append(f"{len(metadata['connectors'])} welds")
    if code == "E09":
        fields.append("Cutaway at Y = −25 mm")
    return "     ".join(fields)


def plot(code: str, run_dir: Path, output: Path) -> None:
    """Save matched initial and final shell views for one pilot."""
    _, frames, metadata = animations(run_dir)
    params = metadata["params"]
    peak = max(float(mesh.cell_data[STRAIN].max()) for _, mesh in frames)
    if peak <= 0:
        raise ValueError(f"No plastic deformation in {run_dir}")

    width, height = 880, {"E03": 400, "E04": 580, "E07": 510, "E08": 400,
                          "E09": 520, "E10": 740}.get(code, 760)
    canvas, colors = height + 400, {}
    if code >= "E06":
        subtitle = assembly_subtitle(code, metadata)
        parts = [part for part in metadata["parts"] if not part["rigid"]]
        colors = {part["id"]: color for part, color in zip(parts, PART_COLORS)}
        label, sections = assembly_sections(code, frames, params, colors)
        points = np.vstack([segments.reshape(-1, 2) for segments, _ in sections])
        lo, hi = points.min(0), points.max(0)
        section_height = int(width * (hi[1] - lo[1]) / (hi[0] - lo[0])) + 22
        canvas = height + 485 + section_height
    else:
        subtitle = "     ".join(f"{name} {params[key]:g}{unit}"
                                for key, (name, unit) in PARAMS.items() if key in params)
        if "wall_friction" in params:
            subtitle = subtitle.replace("Friction", "Tube friction")
            subtitle += f"     Wall friction {params['wall_friction']:g}"
    fig = Figure(figsize=(12, canvas / 160), dpi=160)
    FigureCanvasAgg(fig)
    ink, secondary = "#152e43", "#435f70"
    fig.text(0.045, 1 - 73 / canvas, EXAMPLES[code][1], size=19, weight="bold", color=ink)
    fig.text(0.955, 1 - 73 / canvas, run_dir.name, ha="right", size=13, color=secondary)
    fig.text(0.045, 1 - 126 / canvas, subtitle, size=11, color=secondary)
    images = render_views(code, frames, peak, width, height, colors)
    for i, image in enumerate(images):
        x = 0.27 + 0.46 * i
        state = "Initial" if i == 0 else "Final"
        fig.text(x, 1 - 204 / canvas, f"{state}   ·   {frames[i][0]:.3f} ms",
                 size=12, weight="bold", ha="center", color=ink)
        ax = fig.add_axes([x - width / 3840, 1 - (220 + height) / canvas, width / 1920, height / canvas])
        ax.imshow(image)
        ax.set_axis_off()
    if colors:
        handles = [Patch(facecolor=colors[p["id"]],
                         label=f"{p['name'].replace('_', ' ').capitalize()}  {p['thickness']:g} mm")
                   for p in parts]
        fig.legend(handles=handles, loc="center", bbox_to_anchor=(.27, 1 - (height + 302) / canvas),
                   ncols=2 if len(parts) <= 4 else 3, frameon=False, handlelength=1,
                   handletextpad=.55, columnspacing=1.1, fontsize=9, labelcolor=ink)
        fig.text(.5, 1 - (height + 403) / canvas, label + "   ·   shell midsurfaces by part",
                 ha="center", size=11, weight="bold", color=ink)
        for x, (segments, line_colors) in zip((.27, .73), sections):
            ax = fig.add_axes([x - width / 3840, 55 / canvas, width / 1920, section_height / canvas])
            ax.add_collection(LineCollection(segments, colors=line_colors, linewidths=1.6,
                                             capstyle="round"))
            ax.set(xlim=(lo[0] - 3, hi[0] + 3), ylim=(lo[1] - 3, hi[1] + 3), aspect="equal")
            ax.set_axis_off()
    center, span = (.73, .37) if colors else (.5, .52)
    fig.text(center, 1 - (height + 276) / canvas, "Mid-layer equivalent plastic strain (%)",
             ha="center", size=11, color=ink)
    bar = fig.colorbar(None, cax=fig.add_axes([center - span / 2, 1 - (height + 321) / canvas,
                                              span, 20 / canvas]),
                       norm=Normalize(0, 100 * peak), cmap=CMAP, orientation="horizontal",
                       ticks=np.linspace(0, 100 * peak, 6), format="%.3g")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=secondary, labelsize=10, length=0, pad=5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    logger.info(f"{run_dir.name}   {frames[-1][0]:.3f} ms   peak strain {peak:.4g}   {output}")


def plot_histories(output: Path, *, multipart: bool = False) -> None:
    """Compare all corners on the native TH clock without smoothing the force."""
    fig = Figure(figsize=(13, 12), dpi=145)
    FigureCanvasAgg(fig)
    axes = fig.subplots(5, 3, sharex="row")
    fig.subplots_adjust(left=.096, right=.98, bottom=.065, top=.895, hspace=.37, wspace=.23)
    ink = "#152e43"
    title = "Multi-part impact histories" if multipart else "Pilot impact histories"
    fig.text(.045, .956, title, fontsize=19, weight="bold", color=ink)
    fig.text(.045, .929, "Time in ms   ·   +Z points upward   ·   Force from change in tool momentum over each 0.05 ms interval",
             fontsize=10, color="#435f70")
    for ax, title in zip(axes[0], ("Tool force (kN)", "Tool velocity (m/s)", "Internal energy / initial KE (%)")):
        ax.set_title(title, pad=12, fontsize=12, color=ink)
    examples = [(code, name) for code, (name, _) in EXAMPLES.items() if (code >= "E06") == multipart]
    for row, (code, example) in zip(axes, examples, strict=True):
        row[0].set_ylabel(code, rotation=0, labelpad=23, fontsize=12, weight="bold", color=ink)
        for corner, color in zip(("low", "mid", "high"), ("#137c77", "#3154ae", "#c04b1c")):
            path = SIMS / example / "pilot" / pilot_id(code, corner) / "history.csv"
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
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)


def plot_contact_sequence(output: Path) -> None:
    """Show the separate pair closures hidden by a global contact history."""
    fig = Figure(figsize=(12, 6.4), dpi=160)
    FigureCanvasAgg(fig)
    ink, muted = "#152e43", "#435f70"
    fig.text(.04, .91, "When the gaps close", fontsize=19, weight="bold", color=ink)
    fig.text(.04, .851, "Each dot represents one 0.5 ms animation sample. Colored dots mark a gap "
             "at or below zero after subtracting both shell half-thicknesses.", fontsize=10, color=muted)
    groups = [
        ("E08", "Door", 8, {"outer_panel/beam": "Outer / beam", "beam/inner_panel": "Beam / inner",
                            "outer_panel/inner_panel": "Outer / inner"}),
        ("E09", "Battery enclosure", 6, {"pack_case/module_left": "Case / left",
                                       "pack_case/module_right": "Case / right",
                                       "module_left/module_right": "Left / right"}),
    ]
    for col, (code, title, duration, labels) in enumerate(groups):
        ax = fig.add_axes([.16 + col*.485, .16, .307, .565])
        ax.set_title(f"{code}    {title}", loc="left", color=ink, weight="bold", pad=15)
        for index, (corner, color) in enumerate(zip(
                ("low", "mid", "high"), ("#137c77", "#3154ae", "#c04b1c"))):
            run = SIMS / EXAMPLES[code][0] / "pilot" / pilot_id(code, corner)
            data = json.loads((run / "physical_metrics.json").read_text(encoding="utf-8"))
            y = 10 - index * 4
            ax.text(-.36, (y - 1 + .6)/11.2, corner.capitalize(), transform=ax.transAxes,
                    va="center", ha="right", color=color, weight="bold", fontsize=10)
            for j, key in enumerate(labels):
                samples = np.asarray(data["nominal_gaps"][key]["samples_ms_mm"])
                # Some runs append a termination frame 0.05 ms after the last tick.
                t, gap = samples[samples[:, 0] <= duration + 0.005].T
                ax.scatter(t, np.full_like(t, y-j), s=np.where(gap <= 0, 48, 19),
                           c=np.where(gap <= 0, color, "#dbe3e7"), linewidths=0)
        ax.set(ylim=(-.6, 10.6), xlim=(-.25, duration+.25), xticks=range(duration+1))
        ax.set_yticks([10, 9, 8, 6, 5, 4, 2, 1, 0], list(labels.values()) * 3)
        ax.set_xlabel("Time (ms)", color=muted, labelpad=8)
        ax.tick_params(length=0, labelsize=9, colors=muted, pad=5)
        ax.spines[:].set_visible(False)
    fig.text(.04, .038, "Gaps are measured between vertices and opposite facets. "
             "Contacts shorter than one frame may be missed.", fontsize=9, color=muted)
    fig.savefig(output)


def main(argv: list[str] | None = None) -> None:
    """Parse command arguments and execute the selected operation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", nargs="*", metavar="E01…E10")
    parser.add_argument("--corner", choices=("low", "mid", "high"))
    parser.add_argument("--kind", choices=("shape", "histories", "multipart", "contact"), default="shape")
    args = parser.parse_args(argv)
    if args.kind == "contact":
        FIGURES.mkdir(parents=True, exist_ok=True)
        return plot_contact_sequence(FIGURES / "pilot_contact_sequence.png")
    if args.kind != "shape":
        multipart = args.kind == "multipart"
        filename = "pilot_histories_multipart.png" if multipart else "pilot_histories.png"
        return plot_histories(FIGURES / filename, multipart=multipart)
    for code in args.examples or EXAMPLES:
        if code not in EXAMPLES:
            parser.error(f"Unknown example {code}")
        example = EXAMPLES[code][0]
        corner = args.corner or ("high" if code in ("E02", "E07") else "mid")
        run_dir = SIMS / example / "pilot" / pilot_id(code, corner)
        plot(code, run_dir, FIGURES / f"{example}_pilot.png")


if __name__ == "__main__":
    main()

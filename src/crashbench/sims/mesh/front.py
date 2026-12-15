"""Shared front-structure geometry for E07 and E10. Units mm, ms, kg, kN."""
from __future__ import annotations

from . import Model


def _face(model, pid, x0, x1, half_height, z, *, reverse=False):
    """Structured face, indexed by transverse and vertical position for spot welds."""
    xs = range(x0, x1 + 1, 5)
    ys = range(-half_height, half_height + 1, 5)
    face = {(x, y): model.node(pid, (x, y, z)) for y in ys for x in xs}
    rows = [[face[x, y] for x in xs] for y in ys]
    model.grid(pid, rows[::-1] if reverse else rows)
    return face


def _member(model, pid, cx, half_width, half_height, base, depth, *, trigger=False):
    """Box with welded end faces. Share all rim nodes with the four side walls."""
    left, right = cx - half_width, cx + half_width
    h = half_height
    bottom = _face(model, pid, left, right, h, base, reverse=True)
    top = _face(model, pid, left, right, h, base + depth)
    rim = ([(x, -h) for x in range(left, right, 5)] +
           [(right, y) for y in range(-h, h, 5)] +
           [(x, h) for x in range(right, left, -5)] +
           [(left, y) for y in range(h, -h, -5)])
    rings = [[bottom[xy] for xy in rim]]
    # A pressed bead 13.5 mm behind the bumper seeds progressive box folding.
    # The 4.5 mm step leaves room for the incline while keeping edges <= 5 mm.
    count = round(depth / (4.5 if trigger else 5))
    for i in range(1, count):
        inset = max(0, 1.5 - 0.75 * abs(count - i - 3)) if trigger else 0
        scale = 1 - inset / half_width
        z = base + depth * i / count
        rings.append([model.node(pid, (cx + (x - cx)*scale, y*scale, z)) for x, y in rim])
    rings.append([top[xy] for xy in rim])
    model.grid(pid, rings, closed=True)
    return bottom, top


def _attach(model, lower, upper, center, radius):
    """Eight distinct weld pairs around a square on the overlapping sheets."""
    for dx in (-radius, 0, radius):
        for y in (-radius, 0, radius):
            if dx or y:
                point = (center + dx, y)
                model.weld(lower[point], upper[point])


def front_structure(example: str, p: dict, *, rails: bool) -> Model:
    """Build from the restrained rear panel towards the moving barrier (+Z)."""
    def spacing(a, b):
        # Midsurface spacing includes both half-thicknesses and assembly clearance.
        return (a + b) / 2 + p["assembly_gap"]

    model = Model(example, p)
    bumper, box = p["bumper_thickness"], p["box_thickness"]
    model.part(1, "bumper", bumper)
    model.part(3, "box_left", box)
    model.part(4, "box_right", box)
    centers = (-80, 80)
    if rails:
        rail = p["rail_thickness"]
        support = p["cross_thickness"]
        model.part(5, "cross_member", support)
        model.part(6, "rail_left", rail)
        model.part(7, "rail_right", rail)
        model.part(8, "dash_panel", p["dash_thickness"])
        panel = _face(model, 8, -130, 130, 40, 0)
        rail_base = spacing(p["dash_thickness"], rail)
        cross_base = rail_base + 105 + spacing(rail, support)
        lower, upper = _member(model, 5, 0, 115, 25, cross_base, 20)
        for pid, cx in enumerate(centers, 6):
            foot, head = _member(model, pid, cx, 20, 20, rail_base, 105)
            _attach(model, panel, foot, cx, 15)
            _attach(model, head, lower, cx, 15)
            # Support the dash behind the rail rim. Loads still enter through
            # the eight welds one mesh row inside this clamped mounting ring.
            model.fixed.extend(panel[x, y] for x, y in foot
                               if max(abs(x - cx), abs(y)) == 20)
        box_base = cross_base + 20 + spacing(support, box)
    else:
        support = p["back_thickness"]
        model.part(5, "back_plate", support)
        panel = upper = _face(model, 5, -115, 115, 30, 0)
        box_base = spacing(support, box)
    xmax, ymax = max(panel)
    model.fixed.extend(nid for (x, y), nid in panel.items() if abs(x) == xmax or abs(y) == ymax)

    bumper_base = box_base + 90 + spacing(box, bumper)
    rear, _ = _member(model, 1, 0, 150, 25, bumper_base, 20)
    for pid, cx in enumerate(centers, 3):
        foot, head = _member(model, pid, cx, 15, 15, box_base, 90, trigger=True)
        _attach(model, upper, foot, cx, 10)
        _attach(model, head, rear, cx, 10)
    wall_z = bumper_base + 20 + (bumper + 1)/2 + 0.25
    if rails:
        # Old pilots swept |x| and |y| up to 154 mm. Leave >70 mm beyond
        # that envelope on each side while retaining the 5 mm contact mesh.
        _face(model, 2, -225, 225, 225, wall_z, reverse=True)
    else:
        # 40% overlap covers x = -150 .. -30 mm, directly loading only the left box.
        edge = -30 if p.get("offset") else 165
        _face(model, 2, -165, edge, 40, wall_z, reverse=True)
    return model

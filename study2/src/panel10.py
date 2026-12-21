import numpy as np, gmsh as g, json, hashlib, os, sys, subprocess, time, math
from pathlib import Path as P

base = P(__file__).resolve().parents[1]
os.chdir(base)


def config(tag):
    # label e.g. P18B_L2_H60 or P18A_L3_H35_G21
    lab, l, h, *opts = tag.split("_")
    nl = int(l[1:])
    loc = int(h[1:]) * 0.01
    global_h = next((int(o[1:]) / 10 for o in opts if o.startswith("G")), 2.8)
    import csv

    row = next(
        r for r in csv.DictReader(open(base / "conf/split.csv")) if r["key"] == lab
    )
    assert row["split"] in ("train", "val") and row["case"] == "09"
    dest = base / "out" / "phone10" / tag
    return (
        lab,
        nl,
        loc,
        global_h,
        float(row["x"]) / 2,
        float(row["y"]),
        float(row["t_mm"]),
        dest,
    )


def make(tag):
    lab, nl, h, H, a, w, t, d = config(tag)
    d.mkdir(parents=True, exist_ok=False)
    step = base / "out/phone/step" / (lab + ".step")
    g.initialize()
    g.option.setNumber("General.Terminal", 0)
    g.option.setNumber("General.NumThreads", 1)
    o = g.model.occ
    add = o.importShapes(str(step))
    assert len(add) == 9
    # intersect each member of the STEP assembly with the x >= 0 symmetry domain
    box = (3, o.addBox(0, -100, -20, 50, 185, 20))
    shapes, mp = o.intersect(add, [box])
    assert len(shapes) == 5 and all(dim == 3 for dim, i in shapes), shapes
    plates = [
        (3, o.addBox(0, -84.2, -4.55 + i * 0.8 / nl, 32.3, 148.5, 0.8 / nl))
        for i in range(nl)
    ]
    allvol, mp = o.fragment(plates, shapes)
    o.synchronize()
    assert len(allvol) == nl + 5 and all(len(m) == 1 for m in mp)
    mat = {
        "PANEL": (2200, 0.35),
        "PAD": (20, 0.35),
        "FRAME": (69000, 0.33),
        "BUSH": (100000, 0.31),
    }
    groups = {k: [] for k in mat}
    for i, els in enumerate(mp):
        j = els[0][1]
        vol = o.getMass(3, j)
        name = (
            "PANEL"
            if i < nl
            else "FRAME"
            if vol > 500
            else "PAD"
            if vol > 55
            else "BUSH"
        )
        groups[name].append(j)
    assert [len(x) for x in groups.values()] == [nl, 2, 1, 2], groups
    vols = {k: sum(o.getMass(3, j) for j in js) for k, js in groups.items()}
    # Size target at outer free-edge/adhesive transition, and at re-entrant arm/rail junctions.
    W = ((a - 7) * w + 5 * (11 - w / 2)) / (a - 20)
    rys = [-10 + s * a for s in [-1, 1]]
    if json.loads((base / "out/meta" / (lab + ".json")).read_text())["layout"] == "B":
        corners = [(8.3 + u * W / 2, -10 + s * 13) for u in [-1, 1] for s in [-1, 1]]
    else:
        corners = [
            (x, -10 + s * 7 + u * 2.5)
            for x in [25 - w / 2, 14]
            for s in [-1, 1]
            for u in [-1, 1]
        ]
    hot = [(x, y + s * 6) for x in [31.25, 19.0] for y in rys for s in [-1, 1]]

    def size(dim, tag, x, y, z, lc):
        m = H
        if abs(abs(y + 10) - a) < 14:
            # Local refinement both through the interface and onto the clamped rim
            edge = min(math.hypot(x - u, y - v) for u, v in hot)
            m = min(
                m,
                h + 0.46 * max(0, edge - 1.1),
                1.45 + 0.45 * max(0, abs(abs(y + 10) - a) - 8),
            )
        if abs(y + 10) < 26 and z < -4.550001:
            r = min(math.hypot(x - u, y - v) for u, v in corners)
            m = min(m, h + 0.48 * max(0, r - 1.05))
            if (
                abs(x - 8.5) < 3.4
                and abs(abs(y + 10) - 7.5) < 3.4
                and z < -4.95 - t - 0.799
            ):
                m = 0.80
        return m

    g.model.mesh.setSizeCallback(size)
    for k, v in [
        ("Mesh.MeshSizeMin", 0.08),
        ("Mesh.MeshSizeMax", H),
        ("Mesh.MeshSizeExtendFromBoundary", 0),
        ("Mesh.SecondOrderLinear", 1),
        ("Mesh.MinimumCirclePoints", 12),
        ("Mesh.Optimize", 1),
        ("Mesh.Algorithm", 6),
    ]:
        g.option.setNumber(k, v)
    g.model.mesh.generate(3)
    g.model.mesh.setOrder(2)
    g.model.mesh.renumberNodes()
    nid, vec, _ = g.model.mesh.getNodes()
    xyz = vec.reshape(-1, 3)[np.argsort(nid)]
    assert len(nid) == nid.max() and np.min(xyz[:, 0]) > -1e-6
    ne = 0
    ids = {}
    data = {}
    qm = {}
    layers = []
    for name, gg in groups.items():
        elems = []
        quality = []
        for j in gg:
            typ, e, n = g.model.mesh.getElements(3, j)
            assert list(typ) == [11]
            ar = n[0].reshape(-1, 10)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]].astype(int)
            quality.extend(g.model.mesh.getElementQualities(e[0], "minSICN"))
            if name == "PANEL":
                assert np.max(np.ptp(xyz[ar[:, :4] - 1, 2], 1)) <= 0.8 / nl + 1e-6
                layers.append(len(ar))
            elems.append(ar)
        ar = np.concatenate(elems)
        ids[name] = np.unique(ar)
        ne += len(ar)
        data[name] = ar
        qm[name] = float(min(quality))
    assert min(qm.values()) > 0, qm
    for f, l in [("PANEL", "PAD"), ("PAD", "FRAME"), ("FRAME", "BUSH")]:
        assert len(np.intersect1d(ids[f], ids[l])) >= 12
    g.finalize()
    X, Y, Z = xyz.T
    plate = ids["PANEL"]
    edge = plate[(np.isclose(X, 32.3) | np.isclose(abs(Y + 9.95), 74.25))[plate - 1]]
    sym = np.flatnonzero(abs(X) < 1.0e-6) + 1
    sym = np.setdiff1d(sym, edge)
    assert len(sym) > 100 and len(edge) > 100
    lines = ["*HEADING", "PinePhone half symmetry X=0 units mm N MPa", "*NODE"] + [
        "%d, %.12g, %.12g, %.12g" % (i + 1, *coord) for i, coord in enumerate(xyz)
    ]
    es = 0
    for name, ar in data.items():
        lines.append("*ELEMENT,TYPE=C3D10,ELSET=" + name)
        for row in ar:
            es += 1
            lines.append(str(es) + "," + ",".join(map(str, row)))
        lines += [
            "*MATERIAL,NAME=" + name,
            "*ELASTIC",
            "%g,%g" % mat[name],
            "*SOLID SECTION,ELSET=" + name + ",MATERIAL=" + name,
        ]
    for key, ids1 in [("EDGE", edge), ("SYM", sym)]:
        lines += ["*NSET,NSET=" + key] + [
            ",".join(map(str, ids1[i : i + 14])) for i in range(0, len(ids1), 14)
        ]
    lines += [
        "*NSET,NSET=ALLN,GENERATE",
        f"1,{len(X)},1",
        "*BOUNDARY",
        "EDGE,1,3",
        "SYM,1,1",
        "*STEP",
        "*STATIC",
        "*CLOAD",
    ]
    load = []
    for s in [-1, 1]:
        bush = ids["BUSH"]
        nd = bush[
            (
                np.isclose(Z, -4.95 - t - 0.8)
                & (abs(X - 8.5) < 3.3)
                & (abs(Y + 10 - s * 7.5) < 3.3)
            )[bush - 1]
        ]
        assert len(nd) > 15
        for n in nd:
            lines.append("%d,3,%.15g" % (n, -1.0 / len(nd)))
        load.append(nd.tolist())
    if tag.endswith("_NL"):
        lines[lines.index("*STEP")] = "*STEP,NLGEOM,INC=60"
        lines.insert(lines.index("*STATIC") + 1, "0.25,1.,0.0001,0.5")
    lines += [
        "*NODE PRINT,NSET=ALLN,FREQUENCY=9999",
        "U",
        "*NODE PRINT,NSET=EDGE,TOTALS=ONLY",
        "RF",
    ]
    for name in mat:
        lines += ["*EL PRINT,ELSET=" + name, "S"]
    lines += ["*END STEP"]
    inp = d / "fe.inp"
    inp.write_text("\n".join(lines) + "\n")
    np.savez_compressed(d / "mesh.npz", xyz=xyz, **data, edge=edge, sym=sym)
    brief = dict(
        tag=tag,
        step=hashlib.sha256(step.read_bytes()).hexdigest(),
        inp=hashlib.sha256(inp.read_bytes()).hexdigest(),
        nodes=len(X),
        elements=ne,
        group_sizes={name: len(ar) for name, ar in data.items()},
        minSICN=qm,
        volumes=vols,
        layer_elements=layers,
        load_nodes=list(map(len, load)),
        centroids=[xyz[np.array(n) - 1, :2].mean(0).tolist() for n in load],
        load_hash=hashlib.sha256(
            str(
                sorted(tuple(x) for x in xyz[np.concatenate(load) - 1].round(6))
            ).encode()
        ).hexdigest(),
        h=H,
        local=h,
        hot=hot,
        corners=corners,
        layers=nl,
    )
    (d / "mesh.json").write_text(json.dumps(brief))
    print(tag, len(X), ne, qm, brief["load_nodes"], flush=True)


def solve(tag):
    d = config(tag)[-1]
    m = json.loads((d / "mesh.json").read_text())
    assert m["nodes"] < 240000 and not (d / "run.log").exists()
    with (d / "run.log").open("x") as f:
        p = subprocess.run(
            ["/usr/bin/time", "-f", "%e %M", "-o", "cost.txt", "ccx", "fe"],
            cwd=d,
            stdout=f,
            stderr=subprocess.STDOUT,
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "CCX_NPROC_EQUATION_SOLVER": "1",
            },
        )
    assert (
        p.returncode == 0
        and "Job finished" in (d / "run.log").read_text()
        and "*ERROR" not in (d / "run.log").read_text()
    )
    print("SOLVED", tag, (d / "cost.txt").read_text().strip(), flush=True)

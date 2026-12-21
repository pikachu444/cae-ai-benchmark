"""All new runs train with a locked per-model rate. No test or optimizer step during selection of hyperparameters."""

from crashbench.train.batching import Batch, training_loss
from crashbench.train.losses import initial_state, advance
import torch, numpy as np, math, time


def indices(times, ar=False):
    # Exclude the near-duplicate terminal .05 ms point, not a normal end frame.
    t = times.cpu().numpy()
    assert t[0] == 0 and np.all(np.diff(t) > 0)
    n = len(t) - (int(t[-1] - t[-2] < 0.055) if len(t) > 1 else 0)
    v = list(range(4 if ar else 1, n, 4 if ar else 1))
    if ar:
        # Stop only at an irregular last output. A missing interior time cannot be skipped.
        if v and v[-1] == n - 1 and 0 < t[v[-1]] - t[v[-1] - 4] < 1.99:
            v.pop()
        if not v or not np.all(np.abs(np.diff(t[[0] + v]) - 2.0) < 0.01):
            raise ValueError("broken 2 ms grid")
    assert v
    return v


def bodymask(parts, case):
    x = parts != 2
    if case.startswith("E03_"):
        x = x & (parts != 3) & (parts != 4)
    assert x.any() and (~x).any()
    return x


def error(y, p, mask):
    y = y[:, mask].double()
    err = p[:, mask].double() - y
    n = err.numel()
    sse = float((err**2).sum())
    den = float((y**2).sum())
    assert den > 0 and math.isfinite(sse)
    return dict(
        rel_pct=100 * math.sqrt(sse / den), sse=sse, n=n, rmse_mm=math.sqrt(sse / n)
    )


def ar_step(m, ds, st, c, e, ids, rng, device):
    samples = []
    for i in ids:
        ix = [0] + indices(ds.times(i), True)
        assert len(ix) >= 3
        start = rng.randrange(len(ix) - 2)
        a = ix[max(start - 1, 0) : start + 3]
        w = ds.sample(i, a).to(device)
        samples.append((i, w, 1 if start == 0 else 2))
    cfg = dict(
        model="meshgraphnet_ar",
        rollout_steps=2,
        ar_noise_std=c["ar_noise_std"],
        ar_pushforward=c["ar_pushforward"],
        weights=dict(
            zip(["displacement", "von_mises", "plastic_strain"], c["weights"])
        ),
    )
    assert cfg["ar_pushforward"] == (e in ("E01", "E02")) and cfg["ar_noise_std"] == (
        0.01 if cfg["ar_pushforward"] else 0.0
    )
    return training_loss(m, Batch(samples), st, cfg)


@torch.inference_mode()
def assess_l2(m, ds, st, c, predict, d=None, device="cuda"):
    m.eval()
    scores = []
    sse = 0.0
    num = 0
    elapsed = 0.0
    ar = c["model"] == "meshgraphnet_ar"

    def clock():
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        return time.perf_counter()

    for i, a in enumerate(ds.runs):
        ts = ds.times(i)
        ix = indices(ts, ar)
        pred = []
        obs = []
        one = []
        ref = ds.sample(i, 0).to(device)
        mask = deformable_nodes(ref.mesh)
        if ar:
            state = prev = initial_state(ref, st)
            t0 = ref.time
            for j in ix:
                sample = ds.sample(i, j).to(device)
                t = sample.time
                dt = t - t0
                assert abs(float(dt) - 2.0) < 0.01
                start = clock()
                state = advance(m, ref.mesh, ref.params, t, state, dt)
                pred.append(st.physical(state)["displacement"][None])
                elapsed += clock() - start
                if d:
                    teacher = advance(m, ref.mesh, ref.params, t, prev, dt)
                    one.append(st.physical(teacher)["displacement"][None])
                    tar = st.normalize(sample.targets)
                    prev = dict(
                        tar, velocity=(tar["displacement"] - prev["displacement"]) / dt
                    )
                t0 = t
                obs.append(sample.targets["displacement"][None])
        else:
            for start in range(0, len(ix), c["batch"]):
                xs = [
                    ds.sample(i, j).to(device) for j in ix[start : start + c["batch"]]
                ]
                tick = clock()
                ps = predict(m, xs, st)
                pred.append(torch.stack([st.physical(p)["displacement"] for p in ps]))
                elapsed += clock() - tick
                obs.append(torch.stack([s.targets["displacement"] for s in xs]))
        y = torch.cat(obs)
        p = torch.cat(pred)
        result = dict(id=a.run_id, **error(y, p, mask))
        sse += result["sse"]
        num += result["n"]
        if d:
            times = ts[ix].cpu().numpy()
            b = mask.cpu().numpy()
            coord = ref.mesh.coords.cpu().numpy()
            ids = np.flatnonzero(b)
            probe = ids[
                np.linalg.norm(
                    coord[b] - (coord[b].max(0) + coord[b].min(0)) * 0.5, axis=1
                ).argmin()
            ]
            yy, pp = y.cpu().numpy(), p.cpu().numpy()
            result["probe_node0"] = int(probe)
            for k, u in [("fe", yy), ("pred", pp)]:
                peak = np.linalg.norm(u[:, b], axis=2).max(1)
                j = peak.argmax()
                result[k] = dict(
                    peak_mm=float(peak[j]),
                    time_ms=float(times[j]),
                    probe_z_mm=float(u[-1, probe, 2]),
                    neg_z_mm=float(-u[:, b, 2].min()),
                )
            extra = {}
            if ar:
                z = torch.cat(one)
                result["one_step"] = error(y, z, mask)
                extra["one_mm"] = z.cpu().numpy()
            np.savez_compressed(
                d / (a.run_id + ".npz"), times_ms=times, pred_mm=pp, body=b, **extra
            )
        scores.append(result)
    return dict(
        cases=scores,
        mean_rel_pct=float(np.mean([q["rel_pct"] for q in scores])),
        mean_mm=float(np.mean([q["rmse_mm"] for q in scores])),
        pooled_mm=math.sqrt(sse / num),
        inference_s=elapsed,
    )


def deformable_nodes(mesh):
    """Use FE material tags on incident shells, including rigid support parts 3 and 4 in E03."""
    nodes = mesh.shells[mesh.material_id != 3].reshape(-1)
    mask = torch.zeros(len(mesh.coords), dtype=torch.bool, device=nodes.device)
    mask[nodes] = True
    if not mask.any():
        raise ValueError("no deformable body")
    return mask


def _fig_forward(self, grid_features_group):
    """FIGConv §3.4. B,C,X,Y,Z maps to D=X,H=Y,W=Z. grid_sample expects W,H,D."""
    from physicsnemo.models.figconvnet.geometries import GridFeaturesMemoryFormat

    formats = [grid.memory_format for grid in grid_features_group]
    try:
        for grid in grid_features_group:
            grid.to(memory_format=GridFeaturesMemoryFormat.b_c_x_y_z)
        fields = [grid.features for grid in grid_features_group]
        if len({field.shape[:2] for field in fields}) != 1:
            raise ValueError("batch/channel mismatch")
        locations = []
        for grid, field in zip(grid_features_group, fields, strict=True):
            vertices = grid.vertices
            if tuple(vertices.shape[1:4]) != tuple(field.shape[2:]):
                vertices = grid.strided_vertices(tuple(field.shape[2:]))
            if vertices.shape != (field.shape[0], *field.shape[2:], 3):
                raise ValueError("vertex shape")
            locations.append(vertices.detach().float())
        if self.communication_type not in ("mul", "sum"):
            raise ValueError("unknown communication")
        for target, grid in enumerate(grid_features_group):
            result = fields[target]
            for source, field in enumerate(fields):
                if target == source:
                    continue
                lower = locations[source].amin((1, 2, 3), keepdim=True)
                extent = locations[source].amax((1, 2, 3), keepdim=True) - lower
                normalized = (
                    2 * (locations[target] - lower) / extent.clamp_min(1.0e-12) - 1
                )
                xyz = torch.where(extent > 0, normalized, torch.zeros_like(normalized))
                sampled = torch.nn.functional.grid_sample(
                    field, xyz.flip(-1).to(field.dtype), align_corners=True
                )
                result = (
                    result + sampled
                    if self.communication_type == "sum"
                    else result * sampled
                )
            grid.features = result
        return grid_features_group
    finally:
        for grid, layout in zip(grid_features_group, formats, strict=True):
            grid.to(memory_format=layout)


def _fig_points(self, grid_features, point_features):
    """PhysicsNeMo 2.3.0 point_feature_grid_ops.py:551–566; preserve B,N,C even at 1."""
    from physicsnemo.models.figconvnet.geometries import (
        PointFeatures,
        GridFeaturesMemoryFormat,
    )

    layout = grid_features.memory_format
    try:
        grid_features.to(memory_format=GridFeaturesMemoryFormat.b_c_x_y_z)
        xyz = point_features.vertices
        data = grid_features.batch_features
        if xyz.ndim != 3 or xyz.shape[0] != len(data):
            raise ValueError("expected B,N,3")
        lo, hi = self.aabb_min.to(xyz), self.aabb_max.to(xyz)
        if not (hi > lo).all():
            raise ValueError("invalid FIG grid")
        query = ((xyz - lo) * 2 / (hi - lo) - 1).flip(-1)[:, None, None, :, :]
        values = torch.nn.functional.grid_sample(
            data, query.to(data.dtype), align_corners=True
        )
        out = PointFeatures(xyz, values[:, :, 0, 0, :].transpose(1, 2).contiguous())
        return self.cat(point_features, out) if self.cat_in_point_features else out
    finally:
        grid_features.to(memory_format=layout)


def fix_fig_axes(model, upstream_axis=False):
    """PhysicsNeMo 2.3.0 per-instance correction. No mutation of the library or another model."""
    import inspect, hashlib, types
    from pathlib import Path
    from physicsnemo.models.figconvnet.grid_feature_group import (
        GridFeaturesGroupIntraCommunication,
    )

    from physicsnemo.models.figconvnet.point_feature_grid_ops import (
        GridFeatureToPointInterp,
    )

    if type(upstream_axis) is not bool:
        raise ValueError("upstream_axis must be boolean")
    if upstream_axis:
        return model
    points = (
        Path(inspect.getfile(GridFeatureToPointInterp))
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    if (
        hashlib.sha256(points).hexdigest()
        != "67bf97db9ef9e1eac513c53f08e7404dbcc69ebf14f5086b22fb3203d82e5a45"
    ):
        raise RuntimeError("re-audit PhysicsNeMo trilinear sampling version")
    source = (
        Path(inspect.getfile(GridFeaturesGroupIntraCommunication))
        .read_bytes()
        .replace(b"\r\n", b"\n")
    )
    if (
        hashlib.sha256(source).hexdigest()
        != "80cf860cfc453d63c129d73621fd8ed1c70df01731159acb03dfc6f3e5237ed5"
    ):
        raise RuntimeError("re-audit PhysicsNeMo grid communication version")
    layers = [
        layer
        for layer in model.modules()
        if isinstance(layer, GridFeaturesGroupIntraCommunication)
    ]
    samplers = [
        layer
        for layer in model.modules()
        if isinstance(layer, GridFeatureToPointInterp)
    ]
    if not (layers or samplers):
        raise RuntimeError("no FIG sampling layers found")
    for layer in samplers:
        layer.forward = types.MethodType(_fig_points, layer)
    for layer in layers:
        layer.forward = types.MethodType(_fig_forward, layer)
    return model

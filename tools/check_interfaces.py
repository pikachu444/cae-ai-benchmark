"""Additional offline parity checks for the split beyond the original 90 checks."""

from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import zipfile

import torch
from crashbench.data.schema import Mesh, Sample, PARAM_SCALES
from crashtral.checks.test_armadillo import Verification
from crashtral_adapter import Armadillo, adapt
from hidennbench.solvers.contact import SRC, compile_contact, probes
from hidennbench.solvers.resume import sha
from model_deps import add_crashtral


def dynamic_channels():
    case = Verification()
    case.setUp()
    source = case.sample
    full = torch.arange(len(PARAM_SCALES), dtype=torch.float32) + 0.125
    mesh = Mesh(**vars(source.mesh), topology_key="synthetic")
    sample = Sample(mesh, full, source.time, source.targets)
    expected = full[
        [list(PARAM_SCALES).index(k) for k in ("velocity", "barrier_distance")]
    ]
    torch.testing.assert_close(adapt(sample).params, expected, rtol=0, atol=0)
    assert adapt(sample, design_vector=True).params is full
    bridge = Armadillo(case.config)
    bridge.load_state_dict(case.model.state_dict(), strict=True)
    with torch.no_grad():
        case.model.eval()
        bridge.eval()
        reference = case.model(replace(source, params=expected), case.stats, case.route)
        actual = bridge(sample, case.stats, case.route)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    print("Exact forward parity for all outputs. Static design vector unchanged.")


def contact(original):
    """Retain the previous binary and design checks outside the portable package."""
    folder = original / "out/review6/contact"
    policy = original / "conf/unseen.json"
    lock = json.loads((folder / "lock.json").read_bytes())
    assert sha(folder / "v6.so") == lock["lib"]
    assert sha(policy) == lock["original"]
    assert lock["designs"] == json.loads(policy.read_bytes())["designs"]
    assert sha(folder / "synthetic.json") == lock["probes"]
    assert (
        sha(SRC / "impact_assembly.cpp")
        == lock["settings"]["solver_src"]["impact_assembly.cpp"]
    )
    expected = json.loads((folder / "synthetic.json").read_bytes())["after"]
    assert probes(folder / "after_probe.so") == expected
    with tempfile.TemporaryDirectory() as target:
        probe = Path(target) / "probe.so"
        compile_contact(
            SRC / "impact_assembly.cpp", probe, lock["settings"]["compiler"], True
        )
        assert probes(probe) == expected
    print("Verified original solver, design lock and all five contact responses.")


def offline_files():
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        add_crashtral(archive)
    with zipfile.ZipFile(buf) as archive:
        members = archive.namelist()
        assert len(members) == len(set(members))
        assert "src/crashtral_adapter.py" in members
        assert "src/crashtral/armadillo/model.py" in members
        assert "src/crashtral/armadillo.json" in members
        for name in members:
            assert "/checks/" not in name and not name.startswith("src/armadillo/")
            if name.endswith(".py"):
                compile(archive.read(name), name, "exec")
    print("Offline package contains only model sources, adapter and settings.")


if __name__ == "__main__":
    dynamic_channels()
    contact(Path(sys.argv[1]))
    offline_files()

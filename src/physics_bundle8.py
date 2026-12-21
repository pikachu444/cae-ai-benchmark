"""Assemble the verified v2.3.0 adapter with the review 6 per-instance FIG correction."""

from context import V, C, sha, rd
from offline8 import ROOT, REF


def add_physics(z):
    z.write(V / "conf/nemo8.json", "conf/nemo8.json")
    for filename in ("__init__.py", "reference.py", "models.py"):
        z.write(V / "src/nemo8" / filename, "src/nemo8/" + filename)
    z.write(V / "src/physics8.py", "src/factory8.py")
    for pkg in ("models", "models/baselines"):
        z.writestr("src/crashbench/" + pkg + "/__init__.py", "")
    z.write(
        C / "comparison/work/src632/src/crashbench/models/baselines/_scatter.py",
        "src/crashbench/models/baselines/_scatter.py",
    )
    contents = (V / "src/l2_core.py").read_text()
    fig = "import torch\n" + contents[contents.index("def _fig_forward") :]
    compile(fig, "l2_core.py", "exec")
    z.writestr("src/l2_core.py", fig)


def confirm():
    from kaggle import api
    from kaggle.api.kaggle_api_extended import ApiGetDatasetRequest

    req = ApiGetDatasetRequest()
    req.owner_slug, req.dataset_slug = REF.split("/")
    with api.build_kaggle_client() as c:
        ds = c.datasets.dataset_api_client.get_dataset(req)
        assert ds.is_private is True and ds.current_version_number == 1
    spec = rd(ROOT / "bundle/receipt.json")
    assert spec["ref"] == REF
    return spec

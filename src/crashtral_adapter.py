"""Adapt the comparison schema without changing checkpoint names or feature scales."""

from dataclasses import fields

from crashbench.data.schema import PARAM_SCALES as SOURCE_SCALES
from crashtral import Armadillo as Network, Mesh, Sample
from crashtral.armadillo.mixed import MixedMesh
from crashtral.schema import PARAM_SCALES as INPUT_SCALES

CHANNELS = tuple(list(SOURCE_SCALES).index(name) for name in INPUT_SCALES)
if any(SOURCE_SCALES[name] != scale for name, scale in INPUT_SCALES.items()):
    raise ValueError(
        "Crashtral input scales changed. Review the dataset normalization."
    )


def mesh_record(source):
    """Drop dataset bookkeeping, retaining all connector and mixed-element fields."""
    if isinstance(source, Mesh):
        return source
    attributes = source if isinstance(source, dict) else vars(source)
    cls = MixedMesh if attributes.get("solid") is not None else Mesh
    return cls(
        **{f.name: attributes[f.name] for f in fields(cls) if f.name in attributes}
    )


def adapt(sample, *, design_vector=False):
    """Static designs already have their own standardized coordinates."""
    if isinstance(sample, Sample):
        return sample
    params = sample.params
    if not design_vector:
        if params.shape != (len(SOURCE_SCALES),):
            raise ValueError("expected a complete benchmark parameter vector")
        params = params[list(CHANNELS)]
    return Sample(mesh_record(sample.mesh), params, sample.time, sample.targets)


class Armadillo(Network):
    """Keep parameter names and optimizer partitioning identical to the original model."""

    def forward(self, sample, stats, route=None, rotation=None, metadata=None):
        native = adapt(sample, design_vector=self.config.get("design_vector", False))
        return super().forward(native, stats, route, rotation, metadata)

"""Common scores at the 0.5 ms output step, next to the frozen 2 ms score.

E04 and E09 end at 6 ms, so the 2 ms grid holds three frames and misses the peak.
MeshGraphNet-AR advances 2 ms per step and has no value on this grid.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fe/study1"))
from quantities import maximum

STEP_MS = 0.5
DIRECT = ("meshgraphnet", "transolver", "geotransolver", "figconvunet", "lite-5M", "lite-29M")


def l2(predicted, truth, mask):
    """Relative L2 in percent and component RMSE in mm. [T,N,3], deformable nodes, float64."""
    if predicted.shape != truth.shape or truth.ndim != 3 or truth.shape[2] != 3:
        raise ValueError("time x node x xyz required")
    ref = truth[:, mask].double()
    error = predicted[:, mask].double() - ref
    energy = float(ref.square().sum())
    if not energy > 0 or not bool(error.isfinite().all()):
        raise FloatingPointError("undefined or nonfinite score")
    return dict(
        relative_pct=100 * (float(error.square().sum()) / energy) ** 0.5,
        rmse_mm=float(error.square().mean()) ** 0.5,
    )


def score(model, predicted, truth, body, selected, tmax_mm):
    """Frames 0.5, 1.0, ... ms. `tmax_mm` is the FE maximum over all solver cycles."""
    if model not in DIRECT:
        raise ValueError(f"{model} has no 0.5 ms output")
    coarse = slice(3, None, 4)
    peak = maximum(predicted, selected)
    return dict(
        fine=l2(predicted, truth, body),
        coarse=l2(predicted[coarse], truth[coarse], body),
        peak_mm=peak,
        peak_reference_mm=tmax_mm,
        peak_error_pct=100 * (peak - tmax_mm) / tmax_mm,
        # What a perfect 0.5 ms prediction would score, because TMAX sees every cycle.
        peak_floor_pct=100 * (maximum(truth, selected) - tmax_mm) / tmax_mm,
    )

"""titan_hcl/logic/middle_path.py — Middle Path coherence and loss functions."""
import math
from typing import Sequence


try:
    from ..params import get_params
    _MP_PARAMS = get_params("middle_path")
    CENTER = float(_MP_PARAMS.get("center", 0.5))
    DEFAULT_WEIGHTS = (
        float(_MP_PARAMS.get("weight_body", 1.0)),
        float(_MP_PARAMS.get("weight_mind", 1.0)),
        float(_MP_PARAMS.get("weight_spirit", 1.2)),
    )
except Exception:
    # Fallback if params module unavailable (e.g. standalone test import).
    CENTER = 0.5
    DEFAULT_WEIGHTS = (1.0, 1.0, 1.2)

# Max possible variance for values in [0, 1]: half at 0, half at 1 → 0.25
_MAX_VARIANCE = 0.25


def layer_coherence(tensor: Sequence[float]) -> float:
    """Coherence of a single layer's 5DT tensor."""
    if len(tensor) < 2:
        return 1.0
    mean_val = sum(tensor) / len(tensor)
    variance = sum((v - mean_val) ** 2 for v in tensor) / len(tensor)
    return max(0.0, 1.0 - variance / _MAX_VARIANCE)


def layer_loss(tensor: Sequence[float]) -> float:
    """L2 distance from center for a single layer's 5DT tensor."""
    return math.sqrt(sum((v - CENTER) ** 2 for v in tensor))


def middle_path_loss(
    body: Sequence[float],
    mind: Sequence[float],
    spirit: Sequence[float],
    weights: tuple[float, float, float] = DEFAULT_WEIGHTS,
) -> float:
    """Combined weighted Middle Path loss across the Trinity."""
    wb, wm, ws = weights
    total_weight = wb + wm + ws

    body_l = layer_loss(body)
    mind_l = layer_loss(mind)
    spirit_l = layer_loss(spirit)

    # Theoretical max L2 for 5-dim tensor at all-0 or all-1
    max_l2 = math.sqrt(5 * 0.25)  # ~1.118

    # Weighted average, normalized to 0-1
    raw = (wb * body_l + wm * mind_l + ws * spirit_l) / total_weight
    return min(1.0, raw / max_l2)


def per_dim_loss(tensor: Sequence[float]) -> list[float]:
    """Per-dimension squared distance from center. Used by FOCUS PID."""
    return [(v - CENTER) ** 2 for v in tensor]

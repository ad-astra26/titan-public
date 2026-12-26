"""A picture of cells shows cells."""
import asyncio

import numpy as np
import pytest
from PIL import Image

from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper


@pytest.mark.parametrize("mood", [0.1, 0.5, 0.9])
@pytest.mark.parametrize("spirit", [0.05, 0.6, 1.0])
def test_life_can_be_seen_in_his_cell_pictures(tmp_path, mood, spirit):
    made = asyncio.run(ArtGenerateHelper(str(tmp_path)).execute(
        {"style": "cellular", "trinity_snapshot": {"body": [0.5] * 5, "mind": [0.5] * 4 + [mood] + [0.5] * 10, "spirit": [spirit] * 45}}))
    assert made["success"], made
    light = np.asarray(Image.open(made["file_path"]).convert("RGB")).max(axis=2)
    assert (light > 60).mean() > 0.05, f"{(light > 60).mean():.1%} of the picture can be seen"
    assert light.std() > 10, f"one even colour (spread {light.std():.1f})"

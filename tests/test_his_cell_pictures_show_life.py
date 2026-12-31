"""A picture of cells shows cells."""
import asyncio

import numpy as np
import pytest
from PIL import Image

from titan_hcl.expressive.his_brush import LEVERS
from titan_hcl.logic.agency.helpers import art_generate
from titan_hcl.logic.agency.helpers.art_generate import ArtGenerateHelper


@pytest.mark.parametrize("many", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("long", [0.0, 0.5, 1.0])
def test_life_can_be_seen_in_his_cell_pictures(tmp_path, monkeypatch, many, long):
    levers = [0.5] * len(LEVERS)
    levers[LEVERS.index("crowd")], levers[LEVERS.index("stride")] = many, long

    async def he_stands():
        return levers, b"a moment"
    monkeypatch.setattr(art_generate, "where_he_stands", he_stands)
    made = asyncio.run(ArtGenerateHelper(str(tmp_path)).execute({"style": "cellular"}))
    assert made["success"], made
    light = np.asarray(Image.open(made["file_path"]).convert("RGB")).max(axis=2)
    assert (light > 60).mean() > 0.05, f"{(light > 60).mean():.1%} of the picture can be seen"
    assert light.std() > 10, f"one even colour (spread {light.std():.1f})"

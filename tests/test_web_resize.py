"""The browser's resampling must match the Pillow call used in training."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

SCRIPT = """
const { resizeRoad } = await import(process.argv[1]);
let text = ""; for await (const part of process.stdin) text += part;
const { rgba, width, height, top, bottom } = JSON.parse(text);
console.log(JSON.stringify(Array.from(resizeRoad(rgba, width, height, top, bottom))));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
@pytest.mark.parametrize("width,height,top,bottom", [(800, 128, 0, 128), (1100, 260, 3.4, 255.8), (400, 60, 0.5, 59.2)])
def test_matches_pillow(width, height, top, bottom):
    pixels = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
    rgba = np.dstack([pixels, np.full((height, width), 255, np.uint8)])
    payload = json.dumps({"rgba": rgba.ravel().tolist(), "width": width, "height": height, "top": top, "bottom": bottom})
    module = (Path(__file__).parent.parent / "web/resize.js").as_uri()
    run = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, module], input=payload, capture_output=True, text=True, check=True)
    browser = np.array(json.loads(run.stdout)).reshape(3, 128, 800).transpose(1, 2, 0) * 255
    pillow = np.asarray(Image.fromarray(pixels).resize((800, 128), Image.Resampling.BILINEAR, box=(0, top, width, bottom)))
    assert np.abs(browser - pillow).max() < 1.51  # Pillow rounds to whole levels twice

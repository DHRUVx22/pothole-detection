import csv
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

from potholes.predict import MODEL_DIR, Detector

pytestmark = pytest.mark.skipif(not (MODEL_DIR / "pothole.onnx").exists(), reason="exported model not present")


@pytest.fixture(scope="module")
def detector():
    return Detector()


def noise(width=800, height=600):
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (height, width, 3), dtype=np.uint8))


@pytest.mark.parametrize("size", [(800, 600), (1920, 1080), (333, 777)])
def test_any_frame_size(detector, size):
    probability, patches = detector(noise(*size))
    assert 0 <= probability <= 1 and patches.shape == (4, 25)


def test_pixels_outside_the_road_band_are_ignored(detector):
    image = noise()
    changed = image.copy()
    changed.paste((255, 0, 255), (0, 0, 800, 264))
    changed.paste((0, 255, 0), (0, 392, 800, 600))
    assert detector(image)[0] == detector(changed)[0]


def test_overlay_keeps_size(detector):
    image = noise(640, 480)
    assert detector.overlay(image, *detector(image)).size == image.size


def test_bad_band_is_rejected():
    with pytest.raises(ValueError):
        Detector(band=(0.8, 0.2))


def test_cli_writes_csv(tmp_path):
    noise().save(tmp_path / "a.jpg")
    out = tmp_path / "r.csv"
    subprocess.run([sys.executable, "-m", "potholes.predict", str(tmp_path / "a.jpg"), "--out", str(out)], check=True)
    rows = list(csv.DictReader(open(out)))
    assert len(rows) == 1 and rows[0]["pothole"] in "01"


def test_cli_rejects_missing_file():
    r = subprocess.run([sys.executable, "-m", "potholes.predict", "nope.jpg"], capture_output=True, text=True)
    assert r.returncode != 0 and "nope.jpg" in r.stderr

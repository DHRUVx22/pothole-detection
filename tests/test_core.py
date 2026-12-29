import csv

import numpy as np
import pytest
import torch
from PIL import Image

from potholes.data import MANIFEST, VIEWS, crop_view
from potholes.metrics import best_f1_threshold, fit_temperature, group_bootstrap, sigmoid, within_drive_auc
from potholes.model import PotholeNet
from potholes.train import augment, centre


@pytest.fixture(scope="module")
def manifest():
    with open(MANIFEST, newline="") as f:
        return list(csv.DictReader(f))


def test_no_scene_crosses_splits(manifest):
    splits = {}
    for row in manifest:
        splits.setdefault(row["scene"], set()).add(row["split"])
    assert all(len(s) == 1 for s in splits.values())


def test_scenes_stay_inside_one_drive(manifest):
    drives = {}
    for row in manifest:
        drives.setdefault(row["scene"], set()).add(row["drive"])
    assert all(len(d) == 1 for d in drives.values())


def test_manifest_ids_are_unique_and_carry_no_labels(manifest):
    assert len({r["id"] for r in manifest}) == len(manifest) == 3702
    assert set(manifest[0]) == {"id", "split", "scene", "drive"}


def test_road_view_is_an_exact_crop():
    pixels = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    view = VIEWS["road"]
    assert np.array_equal(crop_view(Image.fromarray(pixels), view), pixels[view.top : view.bottom])


def test_centre_of_cached_strip_equals_plain_crop():
    pixels = np.random.default_rng(0).integers(0, 255, (600, 800, 3), dtype=np.uint8)
    view = VIEWS["road"]
    cached = torch.from_numpy(crop_view(Image.fromarray(pixels), view, with_margin=True).copy()).permute(2, 0, 1)[None]
    assert np.array_equal(centre(cached, view)[0].permute(1, 2, 0).numpy(), crop_view(Image.fromarray(pixels), view))


def test_augment_keeps_shape_and_range():
    view = VIEWS["road"]
    out = augment(torch.rand(3, 3, view.cached_height, view.width), view)
    assert out.shape == (3, 3, view.height, view.width)
    assert 0 <= out.min() and out.max() <= 1


def test_within_drive_auc_ignores_drive_identity():
    drive = np.repeat([0, 1], 100)
    label = np.r_[np.repeat([1, 0], [90, 10]), np.repeat([1, 0], [10, 90])]
    assert within_drive_auc(label, 1.0 - drive, drive) == 0.5
    assert within_drive_auc(label, label.astype(float), drive) == 1.0


def test_temperature_recovers_overconfidence():
    rng = np.random.default_rng(0)
    logit = rng.normal(0, 2, 20000)
    label = (rng.random(20000) < sigmoid(logit)).astype(int)
    assert fit_temperature(logit * 3, label) == pytest.approx(3, rel=0.05)


def test_threshold_separates_separable_scores():
    assert 0.4 < best_f1_threshold(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.6, 0.9])) < 0.6


def test_bootstrap_interval_contains_estimate():
    values = np.random.default_rng(0).random(200)
    low, high = group_bootstrap(lambda i: values[i].mean(), np.arange(200) // 4, n=200)
    assert low < values.mean() < high


@pytest.mark.parametrize("pool", ["mean", "lse"])
def test_model_outputs(pool):
    model = PotholeNet("mobilenet_v3_large", pool, pretrained=False).eval()
    frame, patches = model(torch.rand(2, 3, 128, 800))
    assert frame.shape == (2,) and patches.shape == (2, 4, 25)
    flat = patches.flatten(1)
    assert torch.all(frame <= flat.max(1).values) and torch.all(frame >= flat.min(1).values)


def test_lse_pool_reacts_to_a_single_patch():
    patches = torch.full((1, 100), -4.0)
    patches[0, 7] = 8.0
    lse = torch.logsumexp(patches, 1) - np.log(100)
    assert lse.item() > 3 and patches.mean().item() < -3

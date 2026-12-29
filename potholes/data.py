"""Paths, image views, cached arrays and the split manifest."""

from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGES = ROOT / "data/raw/images"
LABELS = ROOT / "data/labels.csv"
ORIGINAL_SPLITS = ROOT / "splits/split_2024.csv"
CACHE = ROOT / "data/cache"
MANIFEST = ROOT / "splits/manifest.csv"
RESULTS = ROOT / "results"
RUNS = ROOT / "runs"

FRAME_W, FRAME_H = 800, 600


@dataclass(frozen=True)
class View:
    """A horizontal band of the 800x600 frame, resized to (height, width).

    `margin` is extra source rows cached above and below the band so that
    training can shift the crop using real pixels.
    """

    top: int
    bottom: int
    height: int
    width: int
    margin: int = 0

    @property
    def cached_height(self) -> int:
        scale = self.height / (self.bottom - self.top)
        return self.height + 2 * round(self.margin * scale)


VIEWS = {
    # Road surface only, native resolution. This is what the shipped model sees.
    "road": View(264, 392, 128, 800, margin=32),
    # Whole frame squashed to 256x256, as in the 2024 notebook.
    "full": View(0, 600, 256, 256),
    # Sky, trees and buildings only. A control: it cannot contain a pothole.
    "scene": View(0, 240, 128, 416),
}


def read_labels() -> dict[str, int]:
    """Read "image id, 0 or 1" rows from Zindi's label file; a header is optional."""
    if not LABELS.exists():
        raise SystemExit(f"{LABELS} not found. See 'Getting the data' in README.md")
    with open(LABELS, newline="") as f:
        return {row[0].removesuffix(".JPG"): int(row[1]) for row in csv.reader(f) if len(row) > 1 and row[1] in ("0", "1")}


def read_original_splits() -> dict[str, tuple[str, int]]:
    """Return {image_id: (2024 split, label)}."""
    labels = read_labels()
    with open(ORIGINAL_SPLITS, newline="") as f:
        return {r["id"]: (r["split"], labels[r["id"]]) for r in csv.DictReader(f)}


def crop_view(image: Image.Image, view: View, with_margin: bool = False) -> np.ndarray:
    """Crop `view` from a frame of any size (the band is relative to its height)."""
    margin = view.margin if with_margin else 0
    sy = image.height / FRAME_H
    box = (0, (view.top - margin) * sy, image.width, (view.bottom + margin) * sy)
    height = view.cached_height if with_margin else view.height
    size = (view.width, height)
    # resize() with a box is exact cropping when no scaling is needed.
    resized = image.convert("RGB").resize(size, Image.Resampling.BILINEAR, box=box)
    return np.asarray(resized)


@dataclass
class Manifest:
    ids: np.ndarray
    label: np.ndarray
    split: np.ndarray
    scene: np.ndarray
    drive: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)


def load_manifest() -> Manifest:
    """Join the committed split file with the (not committed) labels."""
    labels = read_labels()
    with open(MANIFEST, newline="") as f:
        rows = list(csv.DictReader(f))
    return Manifest(
        ids=np.array([r["id"] for r in rows]),
        label=np.array([labels[r["id"]] for r in rows]),
        split=np.array([r["split"] for r in rows]),
        scene=np.array([int(r["scene"]) for r in rows]),
        drive=np.array([int(r["drive"]) for r in rows]),
    )


def load_view(ids: np.ndarray, name: str) -> np.ndarray:
    """uint8 array (N, cached_height, width, 3) for `ids`, cached on disk."""
    view = VIEWS[name]
    path = CACHE / f"{name}.npy"
    id_path = CACHE / f"{name}_ids.npy"
    if path.exists() and id_path.exists() and np.array_equal(np.load(id_path), ids):
        array = np.load(path, mmap_mode="r")
        if array.shape[1:3] == (view.cached_height, view.width):
            return array

    def one(image_id: str) -> np.ndarray:
        with Image.open(IMAGES / f"{image_id}.JPG") as image:
            return crop_view(image, view, with_margin=True)

    with ThreadPoolExecutor(8) as pool:
        array = np.stack(list(pool.map(one, ids)))
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    np.save(id_path, ids)
    return array

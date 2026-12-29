"""Audit the dataset, then build a deduplicated, scene-grouped split.

    python -m potholes.audit

Writes splits/manifest.csv and results/audit.json.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json

import numpy as np
import torch
import torchvision as tv
from PIL import Image
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import CACHE, IMAGES, MANIFEST, RESULTS, read_original_splits
from .model import MEAN, STD, pick_device

BANDS = {"scene": (0, 270), "dashboard": (430, 600), "road": (270, 430)}
SCENE_SIMILARITY = 0.95  # chosen by eye: linked pairs show the same place
N_DRIVES = 10


def embed(ids: np.ndarray) -> dict[str, np.ndarray]:
    """ImageNet ResNet-50 embedding of each band, L2-normalised."""
    path = CACHE / "audit_embeddings.npz"
    if path.exists():
        saved = np.load(path)
        if np.array_equal(saved["ids"], ids):
            return {b: saved[b] for b in BANDS}
    device = pick_device()
    net = tv.models.resnet50(weights=tv.models.ResNet50_Weights.IMAGENET1K_V2)
    net.fc = torch.nn.Identity()
    net.eval().to(device)
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    out: dict[str, list[np.ndarray]] = {b: [] for b in BANDS}
    for start in range(0, len(ids), 64):
        frames = [Image.open(IMAGES / f"{i}.JPG").convert("RGB") for i in ids[start : start + 64]]
        for band, (top, bottom) in BANDS.items():
            x = np.stack([np.asarray(f.crop((0, top, 800, bottom)).resize((480, 160))) for f in frames])
            t = torch.from_numpy(x).to(device).permute(0, 3, 1, 2).float() / 255
            with torch.no_grad():
                out[band].append(net((t - mean) / std).cpu().numpy())
    result = {b: np.concatenate(v) for b, v in out.items()}
    result = {b: v / np.linalg.norm(v, axis=1, keepdims=True) for b, v in result.items()}
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(path, ids=ids, **result)
    return result


def probe(x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> dict[str, float]:
    """5-fold AUC of a linear classifier when `groups` never straddle folds."""
    scores = []
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(x, y, groups):
        model = LogisticRegression(max_iter=1000).fit(x[tr] * 3, y[tr])
        scores.append(roc_auc_score(y[te], model.predict_proba(x[te] * 3)[:, 1]))
    return {"mean": round(float(np.mean(scores)), 4), "std": round(float(np.std(scores)), 4)}


def main() -> None:
    original = read_original_splits()
    all_ids = sorted(original)
    digest = {i: hashlib.md5((IMAGES / f"{i}.JPG").read_bytes()).hexdigest() for i in all_ids}
    copies = collections.defaultdict(list)
    for i in all_ids:
        copies[digest[i]].append(i)
    duplicated = [v for v in copies.values() if len(v) > 1]
    train_hashes = {digest[i] for i in all_ids if original[i][0] == "train"}
    report: dict = {
        "labelled_images": len(all_ids),
        "unique_images": len(copies),
        "duplicate_pairs": len(duplicated),
        "duplicate_pairs_positive": sum(original[v[0]][1] for v in duplicated),
        "duplicate_pairs_with_conflicting_labels": sum(len({original[i][1] for i in v}) > 1 for v in duplicated),
        "images_with_exact_copy_in_2024_train": {
            s: sum(original[i][0] == s and digest[i] in train_hashes for i in all_ids) for s in ("val", "test")
        },
        "size_of_2024_split": dict(collections.Counter(s for s, _ in original.values())),
    }

    ids = np.array(sorted(v[0] for v in copies.values()))
    y = np.array([original[i][1] for i in ids])
    bands = embed(ids)
    similarity = bands["scene"] @ bands["scene"].T
    _, scene = connected_components(csr_matrix(similarity >= SCENE_SIMILARITY))

    # Drives: cluster by dashboard appearance, then keep each scene in one drive.
    raw = KMeans(N_DRIVES, n_init=10, random_state=0).fit_predict(bands["dashboard"])
    drive = np.empty_like(raw)
    for g in np.unique(scene):
        drive[scene == g] = np.bincount(raw[scene == g]).argmax()

    split = np.full(len(ids), "train", dtype="<U5")
    folds = StratifiedGroupKFold(7, shuffle=True, random_state=0).split(ids, y, scene)
    for name in ("test", "val"):
        split[next(folds)[1]] = name

    report["scene_groups"] = int(scene.max() + 1)
    report["split"] = {
        s: {"images": int((split == s).sum()), "potholes": int(y[split == s].sum()), "scenes": len(np.unique(scene[split == s]))}
        for s in ("train", "val", "test")
    }
    report["drives"] = [
        {"drive": int(d), "images": int((drive == d).sum()), "pothole_rate": round(float(y[drive == d].mean()), 3)}
        for d in np.unique(drive)
    ]
    report["linear_probe_auc"] = {
        protocol: {band: probe(x, y, g) for band, x in bands.items()}
        for protocol, g in (("random_split", np.arange(len(y))), ("scene_held_out", scene), ("drive_held_out", drive))
    }

    MANIFEST.parent.mkdir(exist_ok=True)
    with open(MANIFEST, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["id", "split", "scene", "drive"])
        writer.writerows(zip(ids, split, scene, drive))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

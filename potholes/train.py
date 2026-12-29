"""Train one configuration.

    python -m potholes.train --name cnx --backbone convnext_tiny
    python -m potholes.train --name cnx_fold0 --drive-fold 0   # hold out whole drives

Writes runs/<name>/{model.pt, scores.npz, log.json}.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold

from .data import RUNS, VIEWS, Manifest, View, load_manifest, load_view
from .metrics import ranking
from .model import BACKBONES, PotholeNet, pick_device


def to_tensor(batch: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(batch)).to(device).permute(0, 3, 1, 2).float() / 255


def centre(x: torch.Tensor, view: View) -> torch.Tensor:
    top = (view.cached_height - view.height) // 2
    return x[:, :, top : top + view.height]


def augment(x: torch.Tensor, view: View) -> torch.Tensor:
    """Per-sample flip, scale, shift and strong photometric jitter, on the GPU.

    The colour jitter is deliberately heavy: lighting and white balance identify
    the drive, and the drive is a shortcut to the label.
    """
    n, device = len(x), x.device

    def uniform(low: float, high: float) -> torch.Tensor:
        return torch.rand(n, device=device) * (high - low) + low

    scale = uniform(0.85, 1.1)
    flip = torch.where(torch.rand(n, device=device) < 0.5, -1.0, 1.0)
    band = view.height / view.cached_height
    theta = torch.zeros(n, 2, 3, device=device)
    theta[:, 0, 0] = scale * flip
    theta[:, 1, 1] = scale * band
    theta[:, 0, 2] = uniform(-0.08, 0.08)
    theta[:, 1, 2] = uniform(-0.1, 0.1)
    grid = F.affine_grid(theta, [n, 3, view.height, view.width], align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    def per_image(v: torch.Tensor) -> torch.Tensor:
        return v.view(n, 1, 1, 1)

    x = x * per_image(uniform(0.6, 1.4))
    average = x.mean((1, 2, 3), keepdim=True)
    x = (x - average) * per_image(uniform(0.6, 1.4)) + average
    grey = x.mean(1, keepdim=True)
    saturation = torch.where(torch.rand(n, device=device) < 0.2, torch.zeros(n, device=device), uniform(0.4, 1.6))
    x = (x - grey) * per_image(saturation) + grey
    x = x * (1 + (torch.rand(n, 3, 1, 1, device=device) - 0.5) * 0.2)
    return x.clamp(0, 1)


@torch.no_grad()
def predict(model: PotholeNet, images: np.ndarray, index: np.ndarray, view: View, device, batch: int = 64) -> np.ndarray:
    model.eval()
    out = [model(centre(to_tensor(images[index[i : i + batch]], device), view))[0].cpu() for i in range(0, len(index), batch)]
    return torch.cat(out).numpy()


def partition(m: Manifest, drive_fold: int | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices for train, val and test under the chosen protocol."""
    if drive_fold is None:
        return tuple(np.flatnonzero(m.split == s) for s in ("train", "val", "test"))  # type: ignore[return-value]
    outer = StratifiedGroupKFold(5, shuffle=True, random_state=0)
    rest, test = list(outer.split(m.ids, m.label, m.drive))[drive_fold]
    inner = StratifiedGroupKFold(6, shuffle=True, random_state=0)
    tr, va = next(inner.split(rest, m.label[rest], m.scene[rest]))
    return rest[tr], rest[va], test


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--backbone", choices=BACKBONES, default="convnext_tiny")
    p.add_argument("--view", choices=VIEWS, default="road")
    p.add_argument("--pool", choices=("mean", "lse"), default="lse")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--drive-fold", type=int, choices=range(5))
    args = p.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device()
    view = VIEWS[args.view]
    m = load_manifest()
    images = load_view(m.ids, args.view)
    train, val, test = partition(m, args.drive_fold)
    label = torch.from_numpy(m.label).float()

    model = PotholeNet(args.backbone, args.pool).to(device)
    new = [*model.norm.parameters(), *model.head.parameters()]
    optimiser = torch.optim.AdamW(
        [{"params": model.features.parameters(), "lr": args.lr}, {"params": new, "lr": args.lr * 10}], weight_decay=0.05
    )
    steps = len(train) // args.batch
    total, warmup = steps * args.epochs, steps
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * max(0, s - warmup) / (total - warmup))))
    )

    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1.0
    for epoch in range(args.epochs):
        started = time.time()
        model.train()
        order = rng.permutation(train)
        running = 0.0
        for s in range(steps):
            index = np.sort(order[s * args.batch : (s + 1) * args.batch])
            x = augment(to_tensor(images[index], device), view)
            loss = F.binary_cross_entropy_with_logits(model(x)[0], label[index].to(device))
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            schedule.step()
            running += loss.item()
        scores = ranking(m.label[val], predict(model, images, val, view, device), m.drive[val])
        history.append({"epoch": epoch + 1, "loss": running / steps, "seconds": time.time() - started, **scores})
        print(args.name, {k: round(v, 4) for k, v in history[-1].items()}, flush=True)
        if scores["auc"] > best:
            best = scores["auc"]
            torch.save({"state": model.state_dict(), "config": vars(args)}, out / "model.pt")

    model.load_state_dict(torch.load(out / "model.pt", map_location=device)["state"])
    np.savez(
        out / "scores.npz",
        val=val, val_logit=predict(model, images, val, view, device),
        test=test, test_logit=predict(model, images, test, view, device),
    )
    (out / "log.json").write_text(json.dumps({"config": vars(args), "best_val_auc": best, "history": history}, indent=2))


if __name__ == "__main__":
    main()

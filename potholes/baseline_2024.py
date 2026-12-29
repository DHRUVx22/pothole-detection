"""Re-run the 2024 notebook's recipe and score it on honest data.

    python -m potholes.baseline_2024

Frozen ImageNet Xception, 256x256 whole frame scaled to [0, 1], flatten,
dropout 0.4, one sigmoid unit with L2 0.1, Adam 1e-5, 50 epochs. The backbone is
frozen and there was no augmentation, so its features are computed once.
"""

from __future__ import annotations

import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf

from .data import CACHE, IMAGES, RESULTS, load_manifest, read_original_splits
from .evaluate import mean_std
from .metrics import classification, ranking
from .train import partition


def features(ids: list[str]) -> np.ndarray:
    path = CACHE / "xception_features.npy"
    if path.exists() and (saved := np.load(path, mmap_mode="r")).shape[0] == len(ids):
        return saved
    net = tf.keras.applications.Xception(weights="imagenet", include_top=False, input_shape=(256, 256, 3))

    def load(name: tf.Tensor) -> tf.Tensor:
        image = tf.io.decode_jpeg(tf.io.read_file(name), channels=3)
        return tf.image.resize(image, (256, 256)) / 255.0

    files = tf.data.Dataset.from_tensor_slices([str(IMAGES / f"{i}.JPG") for i in ids])
    x = net.predict(files.map(load, num_parallel_calls=8).batch(32).prefetch(2), verbose=2)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, x.reshape(len(ids), -1).astype(np.float16))
    return np.load(path, mmap_mode="r")


def fit_predict(x: np.ndarray, y: np.ndarray, train: np.ndarray, test: np.ndarray) -> np.ndarray:
    tf.keras.utils.set_random_seed(0)
    head = tf.keras.Sequential([
        tf.keras.layers.Input((x.shape[1],)),
        tf.keras.layers.Dropout(0.4),
        tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=tf.keras.regularizers.L2(0.1)),
    ])
    head.compile(loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(1e-5))
    head.fit(np.asarray(x[train], np.float32), y[train], batch_size=32, epochs=50, verbose=0)
    return head.predict(np.asarray(x[test], np.float32), verbose=0).ravel()


def main() -> None:
    original = read_original_splits()
    ids = sorted(original)
    position = {i: k for k, i in enumerate(ids)}
    y = np.array([original[i][1] for i in ids])
    old_split = np.array([original[i][0] for i in ids])
    x = features(ids)

    m = load_manifest()
    where = np.array([position[i] for i in m.ids])
    report = {"notebook_reported": {"accuracy": 0.9370860927152318, "macro_f1": 0.9352392131191946}}

    test = np.flatnonzero(old_split == "test")
    prob = fit_predict(x, y, np.flatnonzero(old_split == "train"), test)
    report["reproduced_on_2024_split"] = {**classification(y[test], prob, 0.5), "auc": ranking(y[test], prob, np.zeros(len(test)))["auc"]}

    new_train, new_test = m.split == "train", m.split == "test"
    prob = fit_predict(x, y, where[new_train], where[new_test])
    report["same_recipe_on_scene_split"] = {
        **classification(m.label[new_test], prob, 0.5),
        **ranking(m.label[new_test], prob, m.drive[new_test]),
    }

    # Same five folds of unseen drives as `train.py --drive-fold`.
    folds = []
    for k in range(5):
        train, _, test = partition(m, k)
        prob = fit_predict(x, y, where[train], where[test])
        folds.append({**classification(m.label[test], prob, 0.5), **ranking(m.label[test], prob, m.drive[test])})
    report["same_recipe_drive_held_out"] = {"folds": folds, **mean_std(folds)}
    (RESULTS / "baseline_2024.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

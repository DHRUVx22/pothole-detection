"""Score finished runs and write results/metrics.json.

    python -m potholes.evaluate --final cnx --seeds cnx cnx_s1 cnx_s2 \
        --compare effv2 mnv3 mnv3_mean mnv3_full mnv3_scene --folds cnx mnv3_mean mnv3_full

--folds takes run prefixes: "cnx" reads cnx_fold0 to cnx_fold4. Temperature and threshold always come from the validation part of each run.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .data import RESULTS, RUNS, load_manifest
from .metrics import (
    best_f1_threshold,
    classification,
    expected_calibration_error,
    fit_temperature,
    group_bootstrap,
    ranking,
    sigmoid,
)


def score_run(name: str, m) -> dict:
    s = np.load(RUNS / name / "scores.npz")
    y_val, y = m.label[s["val"]], m.label[s["test"]]
    temperature = fit_temperature(s["val_logit"], y_val)
    threshold = best_f1_threshold(y_val, sigmoid(s["val_logit"] / temperature))
    prob = sigmoid(s["test_logit"] / temperature)
    return {
        "val": ranking(y_val, s["val_logit"], m.drive[s["val"]]),
        "test": {**ranking(y, prob, m.drive[s["test"]]), **classification(y, prob, threshold)},
        "ece": expected_calibration_error(y, prob),
        "ece_uncalibrated": expected_calibration_error(y, sigmoid(s["test_logit"])),
        "temperature": temperature,
        "threshold": threshold,
        "_index": s["test"],
        "_prob": prob,
    }


def public(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def mean_std(rows: list[dict]) -> dict:
    keys = [k for k, v in rows[0].items() if isinstance(v, float)]
    return {k: {"mean": float(np.nanmean([r[k] for r in rows])), "std": float(np.nanstd([r[k] for r in rows]))} for k in keys}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--final", required=True)
    p.add_argument("--seeds", nargs="*", default=[])
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--folds", nargs="*", default=[])
    args = p.parse_args()
    m = load_manifest()

    final = score_run(args.final, m)
    y, prob, drive = m.label[final["_index"]], final["_prob"], m.drive[final["_index"]]
    scene, t = m.scene[final["_index"]], final["threshold"]
    report = {"final": {"run": args.final, **public(final)}}
    report["final"]["ci95"] = {
        **{k: group_bootstrap(lambda i, k=k: ranking(y[i], prob[i], drive[i])[k], scene) for k in ("auc", "average_precision", "within_drive_auc")},
        **{k: group_bootstrap(lambda i, k=k: classification(y[i], prob[i], t)[k], scene) for k in ("accuracy", "precision", "recall", "f1")},
    }
    if args.seeds:
        report["seeds"] = {"runs": args.seeds, **mean_std([score_run(n, m)["test"] for n in args.seeds])}
    report["comparison"] = {n: public(score_run(n, m)) for n in [args.final, *args.compare]}
    if args.folds:
        report["drive_held_out"] = {}
        for prefix in args.folds:
            folds = [score_run(f"{prefix}_fold{k}", m) for k in range(5)]
            rows = [{**f["test"], "ece": f["ece"]} for f in folds]
            report["drive_held_out"][prefix] = {"folds": rows, **mean_std(rows)}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "comparison"}, indent=2))
    for n, r in report["comparison"].items():
        print(f"{n:18s} val {r['val']['auc']:.4f}  test {r['test']['auc']:.4f}  within-drive {r['test']['within_drive_auc']:.4f}  f1 {r['test']['f1']:.4f}")


if __name__ == "__main__":
    main()

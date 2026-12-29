"""Export a run to a single self-contained ONNX file and verify it.

    python -m potholes.export --run cnx

The graph takes RGB in [0, 1] and returns a calibrated probability plus the raw
patch logits, so callers need no framework and no normalisation constants. Weights are stored as
float16 (halving the file) and cast back to float32 when the model loads.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from .data import ROOT, RUNS, VIEWS, load_manifest, load_view
from .evaluate import score_run
from .metrics import sigmoid
from .model import PotholeNet
from .train import centre, to_tensor

MODEL_DIR = ROOT / "models"


class Calibrated(torch.nn.Module):
    def __init__(self, net: PotholeNet, temperature: float):
        super().__init__()
        self.net, self.temperature = net, temperature

    def forward(self, image):
        frame, patches = self.net(image)
        return torch.sigmoid(frame / self.temperature), patches


def halve_weights(model: onnx.ModelProto) -> onnx.ModelProto:
    """Store large float32 initialisers as float16 followed by a Cast node."""
    casts, kept = [], []
    for w in model.graph.initializer:
        array = numpy_helper.to_array(w)
        if array.dtype != np.float32 or array.size < 256:
            kept.append(w)
            continue
        kept.append(numpy_helper.from_array(array.astype(np.float16), w.name + "_fp16"))
        casts.append(helper.make_node("Cast", [w.name + "_fp16"], [w.name], to=TensorProto.FLOAT))
    nodes = [*casts, *model.graph.node]
    del model.graph.initializer[:], model.graph.node[:]
    model.graph.initializer.extend(kept)
    model.graph.node.extend(nodes)
    return model


def strip_debug_info(model: onnx.ModelProto) -> onnx.ModelProto:
    """Drop the exporter's stack traces, which contain local file paths."""
    graph = model.graph
    for item in (model, graph, *graph.node, *graph.initializer, *graph.value_info, *graph.input, *graph.output, *model.functions):
        for field in ("metadata_props", "doc_string"):
            if field in item.DESCRIPTOR.fields_by_name:
                item.ClearField(field)
    for function in model.functions:
        for node in function.node:
            node.ClearField("metadata_props")
            node.ClearField("doc_string")
    return model


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    args = p.parse_args()

    saved = torch.load(RUNS / args.run / "model.pt", map_location="cpu")
    config = saved["config"]
    view = VIEWS[config["view"]]
    net = PotholeNet(config["backbone"], config["pool"], pretrained=False)
    net.load_state_dict(saved["state"])
    m = load_manifest()
    scored = score_run(args.run, m)
    wrapped = Calibrated(net, scored["temperature"]).eval()

    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / "pothole.onnx"
    example = torch.rand(2, 3, view.height, view.width)
    program = torch.onnx.export(
        wrapped, (example,), dynamo=True, opset_version=18, input_names=["image"],
        output_names=["probability", "patches"], dynamic_shapes={"image": {0: torch.export.Dim("batch")}},
    )
    onnx.save(strip_debug_info(halve_weights(program.model_proto)), path)
    onnx.checker.check_model(str(path))

    # The exported file must reproduce the training code's scores on real frames.
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    pick = np.sort(rng.choice(len(scored["_index"]), 64, replace=False))
    images = load_view(m.ids, config["view"])
    x = centre(to_tensor(images[scored["_index"][pick]], torch.device("cpu")), view).numpy()
    prob = np.concatenate([session.run(["probability"], {"image": x[i : i + 8]})[0] for i in range(0, 64, 8)])
    gap = float(np.abs(prob - scored["_prob"][pick]).max())
    if gap > 0.02:
        raise SystemExit(f"ONNX output differs from PyTorch by {gap:.4f}")

    times = []
    for _ in range(30):
        start = time.perf_counter()
        session.run(None, {"image": x[:1]})
        times.append(time.perf_counter() - start)
    card = {
        "run": args.run, "backbone": config["backbone"], "pool": config["pool"],
        "input": {"name": "image", "shape": ["batch", 3, view.height, view.width], "range": "RGB in [0, 1]"},
        "road_band": {"top": view.top / 600, "bottom": view.bottom / 600},
        "threshold": round(scored["threshold"], 4), "temperature": round(scored["temperature"], 4),
        "file_mb": round(path.stat().st_size / 1e6, 1),
        "parameters_millions": round(sum(p.numel() for p in net.parameters()) / 1e6, 1),
        "cpu_ms_median": round(1000 * float(np.median(times[5:])), 1),
        "max_probability_gap_vs_pytorch": round(gap, 5),
    }
    (MODEL_DIR / "pothole.json").write_text(json.dumps(card, indent=2) + "\n")
    print(json.dumps(card, indent=2))


if __name__ == "__main__":
    main()

"""Rank fixed-count continuous ten-point clips with per-window causal replay."""
import argparse
import json
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
DEMO = HERE.parents[1] / "demo"
sys.path.insert(0, str(DEMO))
from inference import TinyCNN
from train import features, predict

LENGTH = 10
MODES = ("off", "neighbors", "one_step", "kalman")


def score_frame(frame, positions):
    n = len(positions)
    if frame["count"] != n or len(frame["xy"]) != n:
        raise ValueError("The fixed count must match the number of returned coordinates")
    if n == 0:
        return 0.0, True
    target = np.array([(p["x_m"], p["y_m"]) for p in positions])
    distance = np.linalg.norm(target[:, None] - np.asarray(frame["xy"])[None, :], axis=-1)
    truth = np.array([p["zone"] for p in positions]) - 1
    zones = np.array(frame["zones"]) - 1
    steps = abs(truth[:, None] // 3 - zones // 3) + abs(truth[:, None] % 3 - zones % 3)
    outside = (steps > 1).astype(int)
    return float(distance[linear_sum_assignment(distance)].mean()), not outside[linear_sum_assignment(outside)].any()


def load_routes(catalog):
    routes = {}
    for version in ("VER1", "VER2"):
        for r in json.loads((catalog/version/"routes.json").read_text(encoding="utf-8")):
            steps = r["steps"]
            if len(steps) < LENGTH:
                raise ValueError(f"Route shorter than {LENGTH}: {r['id']}")
            routes[version, r["id"]] = steps
    return routes


def tiny_predictions(routes, catalog, decoder):
    outputs = {}
    for (version, _), steps in routes.items():
        for step in steps:
            key = (version, step["clip"])
            if key not in outputs:
                with np.load(catalog/version/"clips"/(step["clip"]+".npz"), allow_pickle=False) as z:
                    csi = z["csi"]
                    if not len(csi) or not np.isfinite(csi).all():
                        raise ValueError(f"Invalid CSI: {key}")
                    y = decoder.predict(csi)
                    outputs[key] = (y["auto"], y["probabilities"])
    return outputs


def unet_predictions(routes, inputs):
    checkpoint = torch.load(HERE/"weights/unet2d.pt", map_location="cpu", weights_only=False)
    with np.load(inputs, allow_pickle=False) as data:
        meta = pd.DataFrame(json.loads(data["metadata"].item()))
        ready = meta.valid.to_numpy() >= 2
        tensors, _ = features(data, meta, None, checkpoint["transforms"])
    cp, zp = predict("UNet2D", checkpoint["branches"]["UNet2D"], tensors, np.flatnonzero(ready))
    keys = {key: i for i, key in enumerate(meta.record_key)}
    outputs = {}
    def ordered_xy(positions):
        return sorted((p["zone"], p["x_m"], p["y_m"]) for p in positions)

    for (version, route), steps in routes.items():
        for point, step in enumerate(steps, 1):
            i = keys[f"{version}/{route}/{point:02}/{step['clip']}"]
            np.testing.assert_allclose(ordered_xy(meta.positions[i]), ordered_xy(step["positions"]), atol=1e-7)
            if int(meta["count"][i]) != step["count"]:
                raise ValueError("Mismatch with the original scene count")
            key = (version, step["clip"])
            value = (int(cp[i].argmax()), zp[i]) if ready[i] else None
            if key not in outputs:
                outputs[key] = value
            elif (value is None) != (outputs[key] is None):
                raise ValueError(f"Inconsistent validity for reused clip {key}")
            elif value is not None:
                np.testing.assert_allclose(value[1], outputs[key][1], atol=1e-5)
    return outputs, tuple(map(tuple, checkpoint["centers"]))


def replay(decoder, steps, signals, gate, method):
    history, errors, near, exact = [], [], [], []
    for step, signal in zip(steps, signals, strict=True):
        if signal is None:
            errors.append(np.hypot(2.5, 2.5))
            near.append(False)
            exact.append(False)
            continue
        auto, prob = signal
        n = step["count"]
        if method == "top_k":
            ix = np.argsort(-prob, kind="stable")[:n]
            frame = dict(count=n, xy=[decoder.coordinates[j] for j in ix], zones=(ix+1).tolist())
        else:
            history.append((auto, prob, n, method))
            frame = decoder.decode_route(history, gate=gate)[-1]
        error, close = score_frame(frame, step["positions"])
        errors.append(error)
        near.append(close)
        exact.append(set(frame["zones"]) == {p["zone"] for p in step["positions"]})
    occupied = [e for e, s in zip(errors, steps) if s["count"] > 0]
    return dict(error_m=float(np.mean(errors)), occupied_error_m=float(np.mean(occupied)) if occupied else np.nan,
                empty=len(steps)-len(occupied), exact=sum(exact), near=sum(near))


def run(args):
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    routes = load_routes(args.catalog)
    decoder = TinyCNN()
    if args.model == "Tiny CNN":
        outputs = tiny_predictions(routes, args.catalog, decoder)
    else:
        outputs, decoder.coordinates = unet_predictions(routes, args.inputs)
    settings = list(product((False, True), MODES))
    if args.model == "U-Net2D":
        settings.append((False, "top_k"))  # Checkpoint's native fixed-count occupancy rule.
    rows = []
    for (version, route), all_steps in routes.items():
        for offset in range(len(all_steps)-LENGTH+1):
            steps = all_steps[offset:offset+LENGTH]
            signals = [outputs[version, s["clip"]] for s in steps]
            for gate, method in settings:
                scores = replay(decoder, steps, signals, gate, method)
                rows.append(dict(model=args.model, version=version, route=route, first=offset+1,
                                 last=offset+LENGTH, gate=gate, method=method, **scores))
        print(args.model, version, route, "complete", flush=True)
    frame = pd.DataFrame(rows).sort_values(["error_m", "near", "exact", "gate", "method"],
                                           ascending=[True, False, False, True, True], kind="stable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False, float_format="%.10f")
    print(frame.head(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path, help="Full PLUTO+_DEMO/data directory with both versions")
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", required=True, choices=("Tiny CNN", "U-Net2D"))
    parser.add_argument("--inputs", type=Path, help="All-route native CSI archive, required for U-Net2D")
    args = parser.parse_args()
    if args.model == "U-Net2D" and args.inputs is None:
        parser.error("U-Net2D requires --inputs")
    run(args)

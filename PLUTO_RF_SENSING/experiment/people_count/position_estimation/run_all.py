from pathlib import Path
import hashlib
import itertools
import json
import random
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PROJECT = ROOT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "machine_learning"), str(ROOT / "deep_learning")]
from csi_input import dataset_snapshot, digest, load_data
from counting import statistics
from machine_learning.classify import candidates, feature_sets
from deep_learning.models import NAMES, build
from deep_learning.run_benchmark import forward, inputs


SEEDS = (42, 43, 44)
RATES = (0.0003, 0.001)
MAX_EPOCHS = 70
PATIENCE = 16


def labels(metadata):
    target = np.zeros((len(metadata), 9), dtype=np.float32)
    points = np.full((len(metadata), 3, 2), np.nan, dtype=np.float32)
    zone_points = np.full((len(metadata), 9, 2), np.nan, dtype=np.float32)
    for index, row in enumerate(metadata.itertuples()):
        scene = json.loads((PROJECT / "dataset" / row.record_key / "scene.json").read_text(encoding="utf-8"))
        planned = scene["planned_positions_m"]
        if len(planned) != row.people_count or len(scene["occupancy"]) != 9:
            raise ValueError(f"Invalid location label: {row.record_key}")
        target[index] = np.asarray(scene["occupancy"], dtype=np.float32)
        for point_index, point in enumerate(planned):
            points[index, point_index] = (point["x_m"], point["y_m"])
            zone_points[index, int(point["zone"]) - 1] = (point["x_m"], point["y_m"])
    return target, points, zone_points


def zone_coordinates(zone_points, train):
    output = np.zeros((9, 2), dtype=np.float32)
    for zone in range(9):
        selected = zone_points[train, zone]
        selected = selected[np.isfinite(selected).all(axis=1)]
        if not len(selected):
            raise ValueError(f"No Train label for zone {zone + 1}")
        output[zone] = selected.mean(axis=0)
    return output


def metric(probability, target, points, people_count, coordinates):
    rows, distances, exact = [], [], []
    for probability_row, target_row, true_points, count in zip(probability, target, points, people_count):
        count = int(count)
        if count == 0:
            continue
        predicted = np.argsort(-probability_row)[:count]
        true = true_points[:count]
        candidates = [
            (
                [np.linalg.norm(coordinates[predicted[i]] - true[order[i]]) for i in range(count)],
                order,
            )
            for order in itertools.permutations(range(count))
        ]
        matching = min(candidates, key=lambda value: sum(value[0]))
        rows.append(float(np.mean(matching[0])))
        distances.extend(matching[0])
        exact.append(bool(np.array_equal(np.sort(predicted), np.flatnonzero(target_row))))
    values = np.asarray(rows, dtype=float)
    individual = np.asarray(distances, dtype=float)
    return dict(
        scenes=int(len(values)),
        people=int(len(individual)),
        mean_distance_m=float(values.mean()),
        median_scene_distance_m=float(np.median(values)),
        rmse_m=float(np.sqrt(np.mean(individual**2))),
        within_0_5m=float(np.mean(individual <= 0.5)),
        within_1_0m=float(np.mean(individual <= 1.0)),
        exact_zone_set=float(np.mean(exact)),
    )


def probability_from_models(models, values):
    columns = []
    for model in models:
        result = model.predict_proba(values)
        columns.append(result[:, 1] if result.shape[1] == 2 else np.zeros(len(values)))
    return np.stack(columns, axis=1)


def classical(features, target, split, points, count, coordinates):
    train, val = split == "train", split == "val"
    output = {}
    for family in ("SVM", "RandomForest", "ExtraTrees", "LogisticRegression"):
        best = None
        for feature_name, values in features.items():
            for candidate_family, parameters, estimator in candidates():
                if candidate_family != family:
                    continue
                models = [clone(estimator).fit(values[train], target[train, zone]) for zone in range(9)]
                probability = probability_from_models(models, values)
                value = metric(probability[val], target[val], points[val], count[val], coordinates)
                key = (-value["mean_distance_m"], value["within_0_5m"], value["exact_zone_set"])
                if best is None or key > best["key"]:
                    best = dict(key=key, feature=feature_name, parameters=parameters, models=models, validation=value)
        probability = probability_from_models(best["models"], features[best["feature"]])
        output[family] = dict(probability=probability, validation=best["validation"], feature=best["feature"], parameters=best["parameters"])
    return output


def train_head(values, target, split, seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    mean, scale = values[train].mean(0), np.maximum(values[train].std(0), 1e-5)
    x = torch.as_tensor(np.clip((values - mean) / scale, -12, 12), device="cuda")
    y = torch.as_tensor(target, device="cuda")
    weight = torch.as_tensor((len(train) - target[train].sum(0)) / np.maximum(target[train].sum(0), 1), device="cuda")
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 9)).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    best, stale = None, 0
    for epoch in range(1, 161):
        model.train(); order = np.random.permutation(train)
        for start in range(0, len(order), 32):
            batch = order[start:start + 32]; optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(x[batch]), y[batch], pos_weight=weight)
            loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_loss = float(F.binary_cross_entropy_with_logits(model(x[val]), y[val], pos_weight=weight))
        state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if best is None or val_loss < best["loss"]:
            best, stale = dict(loss=val_loss, state=state, epoch=epoch), 0
        else: stale += 1
        if stale >= 32: break
    model.load_state_dict(best["state"])
    model.eval()
    with torch.inference_mode(): probability = model(x).sigmoid().cpu().numpy()
    return probability, best


def foundation(data, valid, target, split, points, count, coordinates):
    result = {}
    stats = statistics(data)[valid]
    for name in ("wavesfm", "lwm", "wifo"):
        embedding = data["embedding_" + name][valid]
        best = None
        for variant, values in (("embedding", embedding), ("embedding_plus_stats", np.c_[embedding, stats])):
            probabilities, states = [], []
            for seed in SEEDS:
                probability, state = train_head(values, target, split, seed)
                probabilities.append(probability); states.append(state)
            average = np.mean(probabilities, axis=0); val = split == "val"
            value = metric(average[val], target[val], points[val], count[val], coordinates)
            key = (-value["mean_distance_m"], value["within_0_5m"], value["exact_zone_set"])
            if best is None or key > best["key"]:
                best = dict(key=key, probability=average, variant=variant, validation=value, epochs=[x["epoch"] for x in states])
        result[name] = best
    return result


def train_deep(name, rate, image, stats, target, split, points, count, coordinates, writer):
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    probabilities, states = [], []
    for seed in SEEDS:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        model = build(name, outputs=9).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
        labels = torch.as_tensor(target, device="cuda")
        weight = torch.as_tensor((len(train) - target[train].sum(0)) / np.maximum(target[train].sum(0), 1), device="cuda")
        best, stale = None, 0
        for epoch in range(1, MAX_EPOCHS + 1):
            model.train(); order = np.random.permutation(train); loss_sum = 0.0
            for start in range(0, len(order), 32):
                batch = order[start:start + 32]; optimizer.zero_grad(set_to_none=True)
                logits = forward(model, name, image[batch], stats[batch])
                loss = F.binary_cross_entropy_with_logits(logits, labels[batch], pos_weight=weight)
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step(); loss_sum += float(loss.detach()) * len(batch)
            model.eval()
            with torch.inference_mode():
                value = forward(model, name, image[val], stats[val]).sigmoid().cpu().numpy()
                val_loss = float(F.binary_cross_entropy_with_logits(forward(model, name, image[val], stats[val]), labels[val], pos_weight=weight))
            current = metric(value, target[val], points[val], count[val], coordinates)
            tag = f"{name}/lr_{rate:g}/seed_{seed}"
            writer.add_scalar(tag + "/loss/train", loss_sum / len(train), epoch)
            writer.add_scalar(tag + "/distance/validation_m", current["mean_distance_m"], epoch)
            key = (-current["mean_distance_m"], current["within_0_5m"], -val_loss)
            if best is None or key > best["key"]:
                best, stale = dict(key=key, state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, epoch=epoch), 0
            else: stale += 1
            if stale >= PATIENCE: break
        model.load_state_dict(best["state"]); model.eval()
        with torch.inference_mode():
            probability = torch.cat([forward(model, name, image[x], stats[x]).sigmoid() for x in np.array_split(np.arange(len(target)), max(1, int(np.ceil(len(target) / 32))))]).cpu().numpy()
        probabilities.append(probability); states.append(best)
        del model, optimizer
    average = np.mean(probabilities, axis=0); mask = split == "val"
    return average, dict(validation=metric(average[mask], target[mask], points[mask], count[mask], coordinates), epochs=[x["epoch"] for x in states])


def deep(data, valid, target, split, points, count, coordinates):
    metadata, image, stats, _ = inputs(data)
    if len(metadata) != len(target): raise ValueError("CSI and location rows differ")
    writer = SummaryWriter(str(ROOT / "tensorboard" / "position_estimation"), flush_secs=10)
    result = {}
    for name in NAMES + ("UNet_CSI",):
        candidates = []
        for rate in RATES:
            probability, item = train_deep(name, rate, image, stats, target, split, points, count, coordinates, writer)
            candidates.append(dict(rate=rate, probability=probability, **item))
        chosen = min(candidates, key=lambda x: (x["validation"]["mean_distance_m"], -x["validation"]["within_0_5m"], x["rate"]))
        result[name] = chosen
        for part in ("train", "val", "test", "blind"):
            mask = split == part; value = metric(chosen["probability"][mask], target[mask], points[mask], count[mask], coordinates)
            writer.add_scalar(f"{name}/final/{part}/mean_distance_m", value["mean_distance_m"], 0)
        print(f"{name}: validation distance {chosen['validation']['mean_distance_m']:.3f}m", flush=True)
    writer.close()
    return result


def report_item(probability, target, points, count, split, coordinates, extra):
    result = dict(extra)
    for part in ("train", "val", "test", "blind"):
        mask = split == part
        result[part] = metric(probability[mask], target[mask], points[mask], count[mask], coordinates)
    return result


def plot(report):
    models = list(report["models"])
    figure, axes = plt.subplots(1, 2, figsize=(16, max(6, len(models) * .35)), constrained_layout=True)
    for axis, part in zip(axes, ("test", "blind")):
        values = [report["models"][name][part]["mean_distance_m"] for name in models]
        axis.barh(models, values)
        axis.set(xlabel="Oracle-count matched mean distance (m)", title=part)
        axis.invert_yaxis()
    figure.savefig(HERE / "overview.png", dpi=160); plt.close(figure)


def run():
    if not torch.cuda.is_available(): raise RuntimeError("Select the khj CUDA Python environment")
    before = dataset_snapshot(PROJECT)
    data = load_data(); valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    if metadata.groupby("scene_id").split.nunique().max() != 1: raise ValueError("Scene identity crosses partitions")
    target, points, zone_points = labels(metadata); split = metadata.split.to_numpy(); count = metadata.people_count.to_numpy()
    coordinates = zone_coordinates(zone_points, split == "train")
    sources = [Path(__file__), ROOT / "deep_learning" / "models.py", ROOT / "machine_learning" / "classify.py"]
    signature = digest(dict(cache=str(data["signature"]), sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}, protocol="9-zone multi-label localization; oracle true count selects top-K zones; Hungarian-equivalent minimum matching distance to planned xy coordinates"))
    result_path = HERE / "results.json"
    if result_path.exists():
        saved = json.loads(result_path.read_text(encoding="utf-8"))
        if saved.get("signature") == signature and saved.get("status") == "complete": return saved
    started = time.perf_counter()
    outputs = {}
    for name, item in classical({key: value[valid] for key, value in feature_sets(data).items()}, target, split, points, count, coordinates).items():
        outputs[name] = report_item(item.pop("probability"), target, points, count, split, coordinates, item | {"family": "classical"})
    for name, item in foundation(data, valid, target, split, points, count, coordinates).items():
        outputs[name] = report_item(item.pop("probability"), target, points, count, split, coordinates, item | {"family": "frozen_foundation"})
    for name, item in deep(data, valid, target, split, points, count, coordinates).items():
        outputs[name] = report_item(item.pop("probability"), target, points, count, split, coordinates, item | {"family": "deep_learning"})
    report = dict(status="complete", signature=signature, protocol="Each model predicts nine zone occupancies. Primary location metric gives every nonempty scene its known true people count K, selects the K highest zone scores, then finds the minimum one-to-one Euclidean matching distance against planned xy positions. This isolates location from count error.", coordinate_label="planned_positions_m; labels are operator-confirmed plan positions, not sensor-measured positions", counts=metadata.groupby(["split", "people_count"]).size().rename("records").reset_index().to_dict(orient="records"), zone_coordinates_m=coordinates.tolist(), models=outputs, elapsed_seconds=round(time.perf_counter() - started, 2), original_dataset_unchanged=before == dataset_snapshot(PROJECT))
    if not report["original_dataset_unchanged"]: raise RuntimeError("Original dataset changed")
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    plot(report)
    return report


if __name__ == "__main__":
    run()

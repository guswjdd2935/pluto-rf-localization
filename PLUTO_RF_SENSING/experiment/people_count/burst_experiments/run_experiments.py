"""Scene-disjoint preprocessing/model study for single-burst CSI inference."""
from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
PRE = PROJECT / "preprocessing" / "06_burst_utilization"
sys.path.insert(0, str(HERE))
from models import build_model

CACHE = PRE / "all_burst_csi.npz"
OUTPUT = HERE / "best_burst_model.pt"
REPORT = HERE / "results.json"
TABLE = HERE / "comparison.csv"
SEED = 20261126
FAMILIES = ("MLP", "CNN1D", "DSCNN", "ResNet1D", "PatchTransformer")
PREPROCESSORS = ("logmag_zscore", "relative_logmag", "per_burst_shape", "complex_iq", "magnitude_phase_delta")
MAX_EPOCHS, PATIENCE, BATCH, SAMPLES_PER_EPOCH = 60, 10, 256, 1024
SENTINEL = np.array([-1.0, -1.0], dtype=np.float32)


def scene_stats(x, frame, offsets, split="train"):
    rows = np.flatnonzero((frame.split.to_numpy() == split) & (offsets[1:] > offsets[:-1]))
    means, seconds = [], []
    for row in rows:
        values = x[offsets[row]:offsets[row + 1]].astype(np.float64)
        means.append(values.mean(axis=0))
        seconds.append(np.square(values).mean(axis=0))
    mean = np.mean(means, axis=0)
    variance = np.maximum(np.mean(seconds, axis=0) - np.square(mean), 1e-6)
    return mean.astype(np.float32), np.sqrt(variance).astype(np.float32)


def labels(frame):
    target = np.zeros((len(frame), 9), dtype=np.float32)
    points = np.full((len(frame), 3, 2), np.nan, dtype=np.float32)
    zone_points = np.full((len(frame), 9, 2), np.nan, dtype=np.float32)
    for index, row in enumerate(frame.itertuples()):
        scene = json.loads((PROJECT / "dataset" / row.record_key / "scene.json").read_text(encoding="utf-8"))
        if len(scene["planned_positions_m"]) != int(row.people_count):
            raise ValueError(f"Position label count mismatch: {row.record_key}")
        target[index] = np.asarray(scene["occupancy"], dtype=np.float32)
        for i, point in enumerate(scene["planned_positions_m"]):
            x, y, zone = float(point["x_m"]), float(point["y_m"]), int(point["zone"]) - 1
            points[index, i] = (x, y)
            zone_points[index, zone] = (x, y)
    return target, points, zone_points


def zone_coordinates(zone_points, train_mask):
    result = np.zeros((9, 2), dtype=np.float32)
    for zone in range(9):
        values = zone_points[train_mask, zone]
        values = values[np.isfinite(values).all(axis=1)]
        if not len(values):
            raise ValueError(f"No Train coordinate for zone {zone+1}")
        result[zone] = values.mean(axis=0)
    return result


def make_features(csi, method, frame, offsets):
    amp = np.maximum(np.abs(csi), 1e-12)
    logmag = np.log(amp).astype(np.float32)
    if method == "logmag_zscore":
        raw = logmag[:, None]
    elif method == "relative_logmag":
        raw = (logmag - np.median(logmag, axis=1, keepdims=True))[:, None]
    elif method == "per_burst_shape":
        center = np.mean(logmag, axis=1, keepdims=True)
        scale = np.maximum(np.std(logmag, axis=1, keepdims=True), 1e-4)
        raw = ((logmag - center) / scale)[:, None]
    elif method == "complex_iq":
        raw = np.stack([csi.real, csi.imag], axis=1).astype(np.float32)
    elif method == "magnitude_phase_delta":
        phase_delta = np.angle(csi[:, 1:] * np.conj(csi[:, :-1]))
        phase_delta = np.pad(phase_delta, ((0, 0), (1, 0)), mode="edge")
        raw = np.stack([logmag, np.sin(phase_delta), np.cos(phase_delta)], axis=1).astype(np.float32)
    else:
        raise ValueError(method)
    shaped = raw.transpose(0, 2, 1)
    mean, std = scene_stats(shaped, frame, offsets)
    result = np.clip((shaped - mean[None]) / np.maximum(std[None], 1e-4), -10, 10)
    return result.transpose(0, 2, 1).astype(np.float32), mean, std


def build_dataset():
    archive = np.load(CACHE, allow_pickle=False)
    csi = archive["csi"]
    offsets = archive["offsets"]
    metadata = json.loads(str(archive["metadata"].item()))
    frame = pd.DataFrame(metadata)
    target, points, zone_points = labels(frame)
    people = frame.people_count.to_numpy(dtype=np.int64)
    split = frame.split.to_numpy(dtype=str)
    scene_id = np.concatenate([
        np.full(int(hi-lo), row, dtype=np.int32)
        for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])) if hi > lo
    ])
    burst_y = np.concatenate([
        np.full(int(hi-lo), people[row], dtype=np.int64)
        for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])) if hi > lo
    ])
    burst_zone = np.concatenate([
        np.repeat(target[row:row+1], int(hi-lo), axis=0)
        for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])) if hi > lo
    ])
    burst_split = np.concatenate([
        np.repeat(split[row], int(hi-lo))
        for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])) if hi > lo
    ])
    burst_iq = archive["iq_index"]
    centers = zone_coordinates(zone_points, split == "train")
    event = []
    for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        if hi <= lo:
            continue
        group = {}
        for global_index in range(int(lo), int(hi)):
            trigger_bin = int(burst_iq[global_index]) // 40
            group[trigger_bin] = global_index  # latest approved CSI in each 2 s capture interval
        event.extend(group.values())
    return archive, frame, csi, offsets, target, points, zone_points, people, split, scene_id, burst_y, burst_zone, burst_split, centers, np.asarray(sorted(event), dtype=np.int64)


def topk(probability, count):
    mask = np.zeros(9, dtype=bool)
    if count:
        mask[np.argsort(probability)[-int(count):]] = True
    return mask


def distance_one(actual_count, actual_points, predicted_count, predicted_zones, centers):
    actual = actual_points[:actual_count].astype(float) if actual_count else SENTINEL[None].astype(float)
    predicted = centers[np.flatnonzero(predicted_zones)].astype(float) if predicted_count else SENTINEL[None].astype(float)
    size = max(len(actual), len(predicted))
    if len(actual) < size:
        actual = np.vstack([actual, np.repeat(SENTINEL[None], size-len(actual), axis=0)])
    if len(predicted) < size:
        predicted = np.vstack([predicted, np.repeat(SENTINEL[None], size-len(predicted), axis=0)])
    cost = np.linalg.norm(actual[:, None] - predicted[None, :], axis=2)
    order = min(itertools.permutations(range(size)), key=lambda perm: sum(cost[i, perm[i]] for i in range(size)))
    return np.asarray([cost[i, order[i]] for i in range(size)], dtype=float)


def score(prob_count, prob_zone, ids, y, zones, scene_id, points, centers):
    if not len(ids):
        return {"bursts": 0}
    pred_count = prob_count.argmax(axis=1)
    pred_zone = np.stack([topk(p, c) for p, c in zip(prob_zone, pred_count)])
    truth_zone = zones[ids].astype(bool)
    support = np.bincount(y[ids], minlength=4)
    recall = np.asarray([np.mean(pred_count[y[ids] == c] == c) if support[c] else 0.0 for c in range(4)])
    tp = np.logical_and(pred_zone, truth_zone).sum(axis=0)
    fp = np.logical_and(pred_zone, ~truth_zone).sum(axis=0)
    fn = np.logical_and(~pred_zone, truth_zone).sum(axis=0)
    f1 = 2*tp / np.maximum(2*tp+fp+fn, 1)
    exact = np.all(pred_zone == truth_zone, axis=1)
    distances = [distance_one(int(y[i]), points[scene_id[i]], int(pred_count[j]), pred_zone[j], centers)
                  for j, i in enumerate(ids)]
    flat_distance = np.concatenate(distances)
    return {
        "bursts": int(len(ids)), "scenes": int(len(np.unique(scene_id[ids]))),
        "count_accuracy": float(np.mean(pred_count == y[ids])),
        "count_balanced_accuracy_present": float(recall[support > 0].mean()),
        "count_within_one": float(np.mean(np.abs(pred_count-y[ids]) <= 1)),
        "count_mae": float(np.mean(np.abs(pred_count-y[ids]))),
        "count_support": support.tolist(), "count_recall": recall.tolist(),
        "occupancy_exact": float(exact.mean()),
        "zone_macro_f1": float(f1.mean()),
        "zone_micro_f1": float(2*tp.sum()/max(2*tp.sum()+fp.sum()+fn.sum(), 1)),
        "empty_recall": float(np.mean(pred_count[y[ids] == 0] == 0)) if np.any(y[ids] == 0) else None,
        "sentinel_mean_distance_m": float(np.mean([d.mean() for d in distances])),
        "sentinel_point_distance_m": float(flat_distance.mean()),
        "within_0_5m": float(np.mean(flat_distance <= .5)),
        "within_1m": float(np.mean(flat_distance <= 1.0)),
    }


def infer(model, x, ids, device, batch=2048):
    model.eval()
    counts, zones = [], []
    with torch.inference_mode():
        for start in range(0, len(ids), batch):
            xb = torch.from_numpy(x[ids[start:start+batch]]).to(device)
            a, b = model(xb)
            counts.append(a.softmax(1).cpu().numpy())
            zones.append(b.sigmoid().cpu().numpy())
    return np.concatenate(counts), np.concatenate(zones)


def train_one(family, x, y, zones, scene_id, frame, offsets, event_indices, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    valid_rows = np.flatnonzero(offsets[1:] > offsets[:-1])
    train_scenes = valid_rows[frame.split.to_numpy()[valid_rows] == "train"]
    val_events = event_indices[np.asarray([frame.split.iloc[scene_id[i]] == "val" for i in event_indices])]
    by_class = {c: np.asarray([r for r in train_scenes if int(frame.people_count.iloc[r]) == c]) for c in range(4)}
    if any(not len(scenes) for scenes in by_class.values()):
        raise ValueError("All person-count classes must be present in Train")
    channels = x.shape[1]
    model = build_model(family, channels).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-4)
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    best_state, best_score, best_epoch, stale = None, -1, 0, 0
    val_history = []
    for epoch in range(1, MAX_EPOCHS+1):
        model.train()
        sampled = []
        for _ in range(SAMPLES_PER_EPOCH):
            count = int(rng.integers(0, 4))
            row = int(rng.choice(by_class[count]))
            sampled.append(int(rng.integers(int(offsets[row]), int(offsets[row+1]))))
        rng.shuffle(sampled)
        for start in range(0, len(sampled), BATCH):
            ids = np.asarray(sampled[start:start+BATCH], dtype=np.int64)
            xb = torch.from_numpy(x[ids]).to(device)
            yb = torch.from_numpy(y[ids]).to(device)
            zb = torch.from_numpy(zones[ids]).to(device)
            out_count, out_zone = model(xb)
            loss = ce(out_count, yb) + .7*bce(out_zone, zb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        cp, zp = infer(model, x, val_events, device)
        metric = score(cp, zp, val_events, y, zones, scene_id, POINTS, CENTERS)
        value = .45*metric["count_balanced_accuracy_present"] + .35*metric["occupancy_exact"] + .20*metric["zone_macro_f1"]
        val_history.append({"epoch": epoch, "score": value, "metrics": metric})
        if value > best_score:
            best_score, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, best_state, best_epoch, best_score, val_history


def forward_latency(model, channels, device):
    model.eval()
    x = torch.zeros(1, channels, 256, device=device)
    with torch.inference_mode():
        for _ in range(30):
            model(x)
        vals = []
        for _ in range(200):
            start = time.perf_counter(); model(x)
            vals.append((time.perf_counter()-start)*1000)
    return {"median_ms": float(np.median(vals)), "p95_ms": float(np.percentile(vals, 95))}


def main():
    global POINTS, CENTERS
    started = time.perf_counter()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = build_dataset()
    archive, frame, csi, offsets, target, points, zone_points, people, split, scene_id, y, zones, burst_split, centers, event_ids = data
    POINTS, CENTERS = points, centers
    rows, all_metrics, candidates = [], {}, {}
    best = None
    for prep in PREPROCESSORS:
        x, transform_mean, transform_std = make_features(csi, prep, frame, offsets)
        for family in FAMILIES:
            seed = SEED + PREPROCESSORS.index(prep)*101 + FAMILIES.index(family)
            model, state, epoch, val_score, history = train_one(
                family, x, y, zones, scene_id, frame, offsets, event_ids, device, seed
            )
            lat = forward_latency(model, x.shape[1], device)
            val = history[-1]["metrics"] if history[-1]["epoch"] == epoch else next(h["metrics"] for h in history if h["epoch"] == epoch)
            key = (val_score, -lat["median_ms"])
            row = {"preprocessing": prep, "model": family, "channels": int(x.shape[1]),
                   "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": epoch,
                   "validation_selection_score": val_score, "validation_trigger_metrics": val,
                   "forward_latency": lat}
            rows.append(row)
            candidates[(prep, family)] = (key, state, transform_mean, transform_std, epoch, history)
            if best is None or key > best[0]:
                best = (key, prep, family, state, transform_mean, transform_std, epoch)
            print(f"{prep:22s} {family:18s} val={val_score:.4f} latency={lat['median_ms']:.3f}ms epoch={epoch}", flush=True)
        del x

    _, selected_prep, selected_family, state, norm_mean, norm_std, best_epoch = best
    selected_x, _, _ = make_features(csi, selected_prep, frame, offsets)
    selected = build_model(selected_family, selected_x.shape[1]).to(device)
    selected.load_state_dict(state); selected.eval()
    metrics = {}
    predictions = {}
    for part in ("train", "val", "test", "blind"):
        burst_ids = np.flatnonzero(burst_split == part)
        event = event_ids[np.asarray([frame.split.iloc[scene_id[i]] == part for i in event_ids])]
        cp, zp = infer(selected, selected_x, burst_ids, device)
        cp_event, zp_event = infer(selected, selected_x, event, device)
        metrics[part] = {
            "every_burst": score(cp, zp, burst_ids, y, zones, scene_id, points, centers),
            "latest_accepted_per_2s_capture_bin": score(cp_event, zp_event, event, y, zones, scene_id, points, centers),
        }
        # A short rolling mean over the latest three 2 s outputs, grouped by scene.
        rolling_cp, rolling_zp = cp_event.copy(), zp_event.copy()
        for j, index in enumerate(event):
            same_scene = np.flatnonzero(scene_id[event[:j+1]] == scene_id[index])[-3:]
            rolling_cp[j] = cp_event[same_scene].mean(axis=0)
            rolling_zp[j] = zp_event[same_scene].mean(axis=0)
        metrics[part]["rolling_mean_last_3_outputs"] = score(rolling_cp, rolling_zp, event, y, zones, scene_id, points, centers)
        latest_positions = np.asarray([
            np.flatnonzero(scene_id[event] == sid)[-1]
            for sid in np.unique(scene_id[event])
        ], dtype=np.int64)
        latest_ids = event[latest_positions]
        metrics[part]["last_event_per_scene"] = score(
            cp_event[latest_positions], zp_event[latest_positions], latest_ids,
            y, zones, scene_id, points, centers,
        )
        latest_rolling_cp, latest_rolling_zp = [], []
        for position in latest_positions:
            sid = scene_id[event[position]]
            previous = np.flatnonzero(scene_id[event[:position+1]] == sid)[-3:]
            latest_rolling_cp.append(cp_event[previous].mean(axis=0))
            latest_rolling_zp.append(zp_event[previous].mean(axis=0))
        metrics[part]["last_event_per_scene_mean_last_3"] = score(
            np.asarray(latest_rolling_cp), np.asarray(latest_rolling_zp), latest_ids,
            y, zones, scene_id, points, centers,
        )
        # Offline ceiling: mean predictions from every accepted burst in each scene.
        scene_cp, scene_zp, scene_ids = [], [], []
        for sid in np.unique(scene_id[burst_ids]):
            local = burst_ids[scene_id[burst_ids] == sid]
            scene_cp.append(cp[np.isin(burst_ids, local)].mean(axis=0))
            scene_zp.append(zp[np.isin(burst_ids, local)].mean(axis=0))
            scene_ids.append(int(local[0]))
        scene_ids = np.asarray(scene_ids, dtype=np.int64)
        metrics[part]["offline_scene_mean_all_bursts"] = score(
            np.asarray(scene_cp), np.asarray(scene_zp), scene_ids, y, zones, scene_id, points, centers
        )
        predictions[part] = {"event_count": int(len(event))}

    selected_row = next(r for r in rows if r["preprocessing"] == selected_prep and r["model"] == selected_family)
    bundle = {
        "model_name": "single_burst_csi_experiment",
        "preprocessing": selected_prep, "family": selected_family,
        "state_dict": state, "transform_mean": norm_mean, "transform_std": norm_std,
        "zone_coordinates_m": centers.tolist(), "architecture_channels": int(selected_x.shape[1]),
        "best_epoch": best_epoch, "parameters": selected_row["parameters"],
        "coordinate_note": "Zone representative coordinates only; no within-zone regression.",
    }
    torch.save(bundle, OUTPUT)
    baseline_path = PRE / "deep_occupancy_results.json"
    prior = json.loads(baseline_path.read_text(encoding="utf-8"))
    old_name = prior["selected_model"]
    old_metrics = prior["models"][old_name]["metrics"]
    report = {
        "protocol": "one CSI burst per model input; inherited scene labels; scene-disjoint train/val/test/blind",
        "preprocessing_methods": list(PREPROCESSORS), "model_families": list(FAMILIES),
        "balanced_sampling": "equal person-count class, then equal train scene, then random burst",
        "preprocessing_fit": "train split only; scene-balanced channel statistics",
        "selection": "validation sparse event outputs every 40 raw IQ indices; count balanced accuracy + occupancy exact + zone macro-F1",
        "device": str(device), "records": {p: int(np.sum(split == p)) for p in ("train", "val", "test", "blind")},
        "accepted_csi_bursts": {p: int(np.sum(burst_split == p)) for p in ("train", "val", "test", "blind")},
        "event_bursts_approx_2s": {p: int(np.sum([frame.split.iloc[scene_id[i]] == p for i in event_ids])) for p in ("train", "val", "test", "blind")},
        "candidate_results": rows,
        "selected": {"preprocessing": selected_prep, "model": selected_family,
                     "validation": selected_row["validation_trigger_metrics"],
                     "parameters": selected_row["parameters"], "forward_latency": selected_row["forward_latency"]},
        "metrics": metrics,
        "previous_mantis_tcn_scene_metrics": {p: {k: old_metrics[p][k] for k in
            ("count_accuracy", "count_within_one", "count_mae", "exact_occupancy", "zone_macro_f1", "sentinel_mean_scene_distance_m")}
            for p in ("val", "test", "blind")},
        "checkpoint": str(OUTPUT), "elapsed_seconds": time.perf_counter()-started,
        "limits": ["trigger sample selects the latest accepted CSI in each 40-index bin; live may reject a selected IQ", "offline all-burst mean is an upper bound, not single-burst latency", "coordinates are per-zone train representative points"],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    pd.DataFrame([{k: r[k] for k in ("preprocessing", "model", "channels", "parameters", "best_epoch", "validation_selection_score", "forward_latency")} for r in rows]).to_csv(TABLE, index=False, encoding="utf-8-sig")
    print(json.dumps({"selected": report["selected"], "blind": metrics["blind"], "elapsed_seconds": report["elapsed_seconds"], "checkpoint": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

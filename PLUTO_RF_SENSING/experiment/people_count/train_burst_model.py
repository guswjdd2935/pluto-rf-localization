"""Train/evaluate a scene-disjoint single-burst CSI model."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PRE = PROJECT / "preprocessing" / "06_burst_utilization"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "position_estimation"))
from burst_model import BurstCSIModel, encode_csi, topk_zones
from position_estimation.run_all import labels, zone_coordinates

CACHE = PRE / "all_burst_csi.npz"
OUTPUT = HERE / "checkpoints" / "burst_count_occupancy.pt"
REPORT = HERE / "burst_model_results.json"
SEED, EPOCHS, PATIENCE = 2026, 100, 14
BATCH, SAMPLES_PER_EPOCH = 256, 2048


def make_features(cache):
    meta = json.loads(str(cache["metadata"].item()))
    frame = __import__("pandas").DataFrame(meta)
    targets, _, zone_points = labels(frame)
    zone_centers = zone_coordinates(zone_points, frame.split.to_numpy() == "train")
    counts = frame.people_count.to_numpy(np.int64)
    offsets = cache["offsets"]
    csi = cache["csi"]
    train_rows = np.flatnonzero((frame.split.to_numpy() == "train") & (offsets[1:] > offsets[:-1]))
    log_parts = [np.log(np.maximum(np.abs(csi[offsets[i]:offsets[i + 1]]), 1e-12)) for i in train_rows]
    joined = np.concatenate(log_parts, axis=0)
    mean = joined.mean(axis=0).astype(np.float32)
    std = np.maximum(joined.std(axis=0), 1e-4).astype(np.float32)
    features = encode_csi(csi, mean, std)
    burst_y, burst_z = [], []
    scene_indices = []
    for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        n = int(hi - lo)
        if n == 0:
            continue
        burst_y.extend([counts[row]] * n)
        burst_z.extend([targets[row]] * n)
        scene_indices.extend([row] * n)
    return frame, features, np.asarray(burst_y), np.asarray(burst_z, np.float32), np.asarray(scene_indices), mean, std, zone_centers


def burst_metrics(model, x, y, z, scene, rows, device):
    model.eval()
    count_prob, zone_prob = [], []
    with torch.inference_mode():
        for start in range(0, len(rows), 4096):
            indices = rows[start:start + 4096]
            a, b = model(torch.from_numpy(x[indices, None]).to(device))
            count_prob.append(a.softmax(1).cpu().numpy())
            zone_prob.append(b.sigmoid().cpu().numpy())
    cp, zp = np.concatenate(count_prob), np.concatenate(zone_prob)
    predicted = cp.argmax(1)
    zone_pred = np.stack([topk_zones(p, n) for p, n in zip(zp, predicted)])
    truth_z = z[rows].astype(bool)
    tp = np.logical_and(zone_pred, truth_z).sum(0)
    fp = np.logical_and(zone_pred, ~truth_z).sum(0)
    fn = np.logical_and(~zone_pred, truth_z).sum(0)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    supports = np.bincount(y[rows], minlength=4)
    recalls = np.asarray([np.mean(predicted[y[rows] == c] == c) if supports[c] else 0 for c in range(4)])
    scene_correct, scene_count, scene_exact = [], [], []
    for scene_id in np.unique(scene[rows]):
        local = np.flatnonzero(scene[rows] == scene_id)
        mean_count = cp[local].mean(0)
        mean_zone = zp[local].mean(0)
        count = int(mean_count.argmax())
        mask = topk_zones(mean_zone, count).astype(bool)
        truth = z[rows[local[0]]].astype(bool)
        scene_count.append(count == int(y[rows[local[0]]]))
        scene_exact.append(np.array_equal(mask, truth))
    return {
        "bursts": int(len(rows)), "scenes": int(len(scene_correct) or len(np.unique(scene[rows]))),
        "burst_count_accuracy": float(np.mean(predicted == y[rows])),
        "burst_count_balanced_accuracy_present_classes": float(recalls[supports > 0].mean()),
        "burst_count_within_one": float(np.mean(np.abs(predicted - y[rows]) <= 1)),
        "burst_zone_exact": float(np.mean(np.all(zone_pred == truth_z, axis=1))),
        "burst_zone_macro_f1": float(f1.mean()),
        "scene_count_accuracy_mean_probability": float(np.mean(scene_count)) if scene_count else None,
        "scene_zone_exact_mean_probability": float(np.mean(scene_exact)) if scene_exact else None,
        "count_support": supports.tolist(), "count_recall": recalls.tolist(),
    }


def main():
    started = time.perf_counter()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with np.load(CACHE, allow_pickle=False) as cache:
        frame, x, y, z, scene, mean, std, zone_centers = make_features(cache)
    split = frame.split.to_numpy()
    offsets = np.load(CACHE, allow_pickle=False)["offsets"]
    burst_split = np.concatenate([np.repeat(split[i], offsets[i + 1] - offsets[i]) for i in range(len(split)) if offsets[i + 1] > offsets[i]])
    # scene indices and features share the same record-order concatenation.
    indices = {name: np.flatnonzero(burst_split == name) for name in ("train", "val", "test", "blind")}
    train_rows, val_rows = indices["train"], indices["val"]
    train_scenes = np.unique(scene[train_rows])
    class_scenes = {c: np.asarray([s for s in train_scenes if int(frame.iloc[s].people_count) == c]) for c in range(4)}
    if any(not len(v) for v in class_scenes.values()):
        raise ValueError("Train split must contain all count classes 0..3")
    offsets = np.load(CACHE, allow_pickle=False)["offsets"]
    model = BurstCSIModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    count_loss = nn.CrossEntropyLoss()
    zone_loss = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(SEED)
    best_key, best_epoch, best_state, stale = -1.0, 0, None, 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        sampled = []
        for _ in range(SAMPLES_PER_EPOCH):
            label = int(rng.integers(0, 4))
            row = int(rng.choice(class_scenes[label]))
            lo, hi = map(int, offsets[row:row + 2])
            sampled.append(int(rng.integers(lo, hi)))
        rng.shuffle(sampled)
        losses = []
        for start in range(0, len(sampled), BATCH):
            ix = np.asarray(sampled[start:start + BATCH], dtype=np.int64)
            xb = torch.from_numpy(x[ix, None]).to(device)
            yb = torch.from_numpy(y[ix]).to(device)
            zb = torch.from_numpy(z[ix]).to(device)
            logits, zones = model(xb)
            loss = count_loss(logits, yb) + 0.7 * zone_loss(zones, zb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        val = burst_metrics(model, x, y, z, scene, val_rows, device)
        key = 0.45 * val["burst_count_balanced_accuracy_present_classes"] + 0.35 * val["burst_zone_exact"] + 0.20 * val["burst_zone_macro_f1"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val, "selection_score": key})
        if key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 5 == 0 or epoch == 1:
            print(f"epoch {epoch:03d} loss={np.mean(losses):.4f} val_score={key:.4f} best={best_epoch}", flush=True)
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    metrics = {part: burst_metrics(model, x, y, z, scene, ids, device) for part, ids in indices.items()}
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": "single_burst_csi_count_zone",
        "state_dict": best_state, "log_mean": mean, "log_std": std,
        "zone_coordinates_m": zone_centers.tolist(),
        "input_shape": [1, 256], "outputs": {"count": 4, "zones": 9},
        "best_epoch": best_epoch, "selection": "scene-disjoint validation burst metrics",
        "architecture": "3-stage Conv1D; 18,141 parameters",
    }, OUTPUT)
    report = {
        "model": "single-burst tiny Conv1D; one 256-bin log-magnitude CSI vector per forward pass",
        "split_unit": "scene; all bursts from a scene remain in one split",
        "training_sampling": "balanced count classes, uniform train scene then uniform burst",
        "device": str(device), "best_epoch": best_epoch, "epochs_run": len(history),
        "parameters": sum(p.numel() for p in model.parameters()),
        "metrics": metrics, "history": history,
        "checkpoint": str(OUTPUT), "elapsed_seconds": time.perf_counter() - started,
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"device": str(device), "best_epoch": best_epoch, "parameters": report["parameters"], "metrics": metrics, "checkpoint": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

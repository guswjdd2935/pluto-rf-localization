"""Train a compact 2D U-Net on time-ordered windows of burst CSI."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as exp
from models import BurstUNet

SEEDS = (42, 43, 44)
WINDOW = 32
EPOCHS, PATIENCE, BATCH, SAMPLES_PER_EPOCH = 60, 10, 16, 512
MODEL_PATH = HERE / "unet_burst_window.pt"
REPORT_PATH = HERE / "unet_results.json"


def make_event_windows(offsets, raw_iq_index, length=WINDOW):
    sequences, ends = [], []
    for row, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        if hi <= lo:
            continue
        groups = {}
        for burst in range(int(lo), int(hi)):
            groups.setdefault(int(raw_iq_index[burst]) // 40, []).append(burst)
        previous = []
        for _, current in sorted(groups.items()):
            previous.extend(current)
            if len(previous) >= length:
                seq = np.asarray(previous[-length:], dtype=np.int64)
                sequences.append(seq)
                ends.append(int(seq[-1]))
    return np.asarray(sequences, dtype=np.int64), np.asarray(ends, dtype=np.int64)


def inference(models, x, sequences, device, batch=8):
    all_count, all_zone = [], []
    for model in models:
        model.eval()
    with torch.inference_mode():
        for start in range(0, len(sequences), batch):
            ids = sequences[start:start+batch]
            xb = torch.from_numpy(x[ids][:, :, 0, :][:, None]).to(device)
            count_probs, zone_probs = [], []
            for model in models:
                a, b = model(xb)
                count_probs.append(a.softmax(1).cpu().numpy())
                zone_probs.append(b.sigmoid().cpu().numpy())
            all_count.append(np.mean(count_probs, axis=0))
            all_zone.append(np.mean(zone_probs, axis=0))
    return np.concatenate(all_count), np.concatenate(all_zone)


def fit_seed(seed, x, y, zones, scene_id, frame, offsets, train_scenes, val_seq, val_end, scene_zones, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    classes = {c: np.asarray([r for r in train_scenes if int(frame.people_count.iloc[r]) == c]) for c in range(4)}
    model = BurstUNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    ce, bce = nn.CrossEntropyLoss(), nn.BCEWithLogitsLoss()
    best_state, best_score, best_epoch, stale = None, -1, 0, 0
    for epoch in range(1, EPOCHS+1):
        model.train()
        sample_rows, starts = [], []
        for _ in range(SAMPLES_PER_EPOCH):
            cls = int(rng.integers(0, 4))
            row = int(rng.choice(classes[cls]))
            lo, hi = map(int, offsets[row:row+2])
            start = int(rng.integers(lo, hi-WINDOW+1))
            sample_rows.append(row); starts.append(start)
        order = rng.permutation(len(starts))
        for st in range(0, len(order), BATCH):
            ii = order[st:st+BATCH]
            seq = np.stack([np.arange(starts[j], starts[j]+WINDOW) for j in ii])
            xb = torch.from_numpy(x[seq][:, :, 0, :][:, None]).to(device)
            yb = torch.as_tensor([int(frame.people_count.iloc[sample_rows[j]]) for j in ii], device=device)
            zb = torch.from_numpy(scene_zones[np.asarray([sample_rows[j] for j in ii], dtype=np.int64)]).to(device)
            a, b = model(xb)
            loss = ce(a, yb) + .7*bce(b, zb)
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        cp, zp = inference([model], x, val_seq, device)
        val_metric = exp.score(cp, zp, val_end, y, zones, scene_id, exp.POINTS, exp.CENTERS)
        score = .45*val_metric["count_balanced_accuracy_present"] + .35*val_metric["occupancy_exact"] + .20*val_metric["zone_macro_f1"]
        if score > best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if epoch % 5 == 0:
            print(f"seed={seed} epoch={epoch} val={score:.4f} best={best_epoch}", flush=True)
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, best_state, best_epoch, best_score


def main():
    started = time.perf_counter()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = exp.build_dataset()
    archive, frame, csi, offsets, target, points, zone_points, people, split, scene_id, y, zones, burst_split, centers, event_ids = data
    exp.POINTS, exp.CENTERS = points, centers
    x, norm_mean, norm_std = exp.make_features(csi, "logmag_zscore", frame, offsets)
    seq, ends = make_event_windows(offsets, archive["iq_index"])
    event_splits = np.asarray([frame.split.iloc[scene_id[i]] for i in ends])
    valid_scenes = np.flatnonzero((offsets[1:] - offsets[:-1]) >= WINDOW)
    train_scenes = valid_scenes[split[valid_scenes] == "train"]
    val_mask = event_splits == "val"
    val_seq, val_end = seq[val_mask], ends[val_mask]
    models, states, epochs, seed_scores = [], [], [], []
    for seed in SEEDS:
        model, state, epoch, score = fit_seed(seed, x, y, zones, scene_id, frame,
            offsets, train_scenes, val_seq, val_end, target, device)
        models.append(model); states.append(state); epochs.append(epoch); seed_scores.append(score)

    metrics, ensemble_probabilities = {}, {}
    for part in ("train", "val", "test", "blind"):
        mask = event_splits == part
        part_seq, part_end = seq[mask], ends[mask]
        cp, zp = inference(models, x, part_seq, device)
        metrics[part] = {"every_2s_window": exp.score(cp, zp, part_end, y, zones, scene_id, points, centers)}
        scene_latest = np.asarray([np.flatnonzero(scene_id[part_end] == sid)[-1]
            for sid in np.unique(scene_id[part_end])], dtype=np.int64)
        latest_end = part_end[scene_latest]
        metrics[part]["last_window_per_scene"] = exp.score(cp[scene_latest], zp[scene_latest], latest_end, y, zones, scene_id, points, centers)
        smooth_cp, smooth_zp = [], []
        for j in scene_latest:
            same = np.flatnonzero(scene_id[part_end[:j+1]] == scene_id[part_end[j]])[-3:]
            smooth_cp.append(cp[same].mean(0)); smooth_zp.append(zp[same].mean(0))
        metrics[part]["last_window_per_scene_mean_last_3"] = exp.score(np.asarray(smooth_cp), np.asarray(smooth_zp), latest_end, y, zones, scene_id, points, centers)
        ensemble_probabilities[part] = {"window_count": int(len(part_end))}

    torch.save({"model_name": "burst_window_unet_count_zone", "states": states,
        "seeds": list(SEEDS), "preprocessing": "logmag_zscore", "transform_mean": norm_mean,
        "transform_std": norm_std, "window_bursts": WINDOW,
        "zone_coordinates_m": centers.tolist(), "best_epochs": epochs}, MODEL_PATH)
    prior = json.loads((exp.PRE / "deep_occupancy_results.json").read_text(encoding="utf-8"))
    old = prior["models"][prior["selected_model"]]["metrics"]
    report = {
        "model": "compact 2D U-Net with skip connections; count and 9-zone heads",
        "input": "32 consecutive accepted burst CSI x 256 pooled tones, standardized log magnitude",
        "window_hop": "latest 32 accepted CSI available at each 40 raw-IQ index (~2 s) boundary",
        "sampling": "balanced count class, then train scene, then random contiguous 32-burst window",
        "split_unit": "scene; Train/Validation/Test/Blind remain disjoint",
        "device": str(device), "seeds": list(SEEDS), "best_epochs": epochs,
        "parameters_per_member": sum(p.numel() for p in models[0].parameters()),
        "validation_selection": "balanced count recall + occupancy exact + zone macro-F1",
        "valid_windows": ensemble_probabilities, "metrics": metrics,
        "previous_mantis_tcn_scene_metrics": {part: {k: old[part][k] for k in ("count_accuracy", "count_within_one", "count_mae", "exact_occupancy", "zone_macro_f1", "sentinel_mean_scene_distance_m")} for part in ("val", "test", "blind")},
        "checkpoint": str(MODEL_PATH), "elapsed_seconds": time.perf_counter()-started,
        "limitations": ["Uses previously approved all-burst CSI; raw preamble/CFO/CSI extraction is unchanged.", "One event output still requires extracting up to 32 valid CSI bursts.", "Positions are train-derived zone representative coordinates."],
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"metrics": {p: report["metrics"][p]["last_window_per_scene"] for p in ("val", "test", "blind")}, "parameters": report["parameters_per_member"], "device": str(device), "elapsed_seconds": report["elapsed_seconds"], "checkpoint": str(MODEL_PATH)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

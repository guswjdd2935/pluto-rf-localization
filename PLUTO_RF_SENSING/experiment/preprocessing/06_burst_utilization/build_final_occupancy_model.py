from __future__ import annotations

import gzip
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path[:0] = [str(PEOPLE), str(PEOPLE / "deep_learning"), str(PROJECT / "preprocessing" / "05_csi_comparison")]

from csi_input import load_data
from deep_learning.models import build
from deep_learning.run_benchmark import forward
from position_estimation.run_all import SEEDS, labels, metric, zone_coordinates
from run_all_burst import scene_features
from run_deep_location import make_binned_log_amplitude


def train_tcn_ensemble(image, stats, target, split, points, people_count, coordinates):
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "val")
    y = torch.as_tensor(target, device="cuda")
    weight = torch.as_tensor(
        (len(train) - target[train].sum(0)) / np.maximum(target[train].sum(0), 1),
        device="cuda",
    )
    states, epochs = [], []
    probabilities = []
    for seed in SEEDS:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = build("TCN", outputs=9).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        best, stale = None, 0
        for epoch in range(1, 71):
            model.train()
            order = np.random.permutation(train)
            for start in range(0, len(order), 32):
                batch = order[start : start + 32]
                optimizer.zero_grad(set_to_none=True)
                logits = forward(model, "TCN", image[batch], stats[batch])
                loss = F.binary_cross_entropy_with_logits(logits, y[batch], pos_weight=weight)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                val_logits = forward(model, "TCN", image[val], stats[val])
                val_probability = val_logits.sigmoid().cpu().numpy()
                val_loss = float(F.binary_cross_entropy_with_logits(val_logits, y[val], pos_weight=weight))
            val_metric = metric(val_probability, target[val], points[val], people_count[val], coordinates)
            key = (-val_metric["mean_distance_m"], val_metric["within_0_5m"], -val_loss)
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if best is None or key > best["key"]:
                best = {"key": key, "state": state, "epoch": epoch}
                stale = 0
            else:
                stale += 1
            if stale >= 16:
                break
        model.load_state_dict(best["state"])
        model.eval()
        with torch.inference_mode():
            probability = torch.cat(
                [forward(model, "TCN", image[x], stats[x]).sigmoid() for x in np.array_split(np.arange(len(target)), max(1, int(np.ceil(len(target) / 32))))]
            ).cpu().numpy()
        states.append({"seed": seed, "epoch": best["epoch"], "state": best["state"]})
        epochs.append(best["epoch"])
        probabilities.append(probability)
        del model, optimizer
    return states, epochs, np.mean(probabilities, axis=0)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to reproduce the selected TCN ensemble")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)

    data = load_data()
    all_metadata = data["metadata"].copy().reset_index(drop=True)
    valid_mask = all_metadata.status.eq("ok").to_numpy()
    metadata = all_metadata.loc[valid_mask].reset_index(drop=True)
    split = metadata.split.to_numpy()
    people_count = metadata.people_count.to_numpy(dtype=int)
    target, points, zone_points = labels(metadata)
    coordinates = zone_coordinates(zone_points, split == "train")

    cache = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    binned, _ = make_binned_log_amplitude(cache, all_metadata)
    train_all = (all_metadata.status.eq("ok") & all_metadata.split.eq("train")).to_numpy()
    image_mean = float(binned[train_all].mean())
    image_std = max(float(binned[train_all].std()), 1e-6)
    image_np = np.clip((binned[valid_mask] - image_mean) / image_std, -12, 12).astype(np.float32)

    all_stats, _ = scene_features(cache["csi"], cache["offsets"])
    stats_np = all_stats[valid_mask]
    train = split == "train"
    stats_mean = stats_np[train].mean(axis=0)
    stats_std = np.maximum(stats_np[train].std(axis=0), 1e-5)
    stats_np = np.clip((stats_np - stats_mean) / stats_std, -12, 12).astype(np.float32)
    image = torch.as_tensor(image_np[:, None], device="cuda")
    stats = torch.as_tensor(stats_np, device="cuda")

    tcn_states, tcn_epochs, tcn_probability = train_tcn_ensemble(
        image, stats, target, split, points, people_count, coordinates
    )
    reference = np.load(HERE / "deep_location_probabilities.npz", allow_pickle=True)
    reference_index = {str(key): i for i, key in enumerate(reference["record_key"].astype(str))}
    reference_rows = np.asarray([reference_index[str(key)] for key in metadata.record_key.astype(str)])
    max_probability_difference = float(np.max(np.abs(tcn_probability - reference["TCN"][reference_rows])))

    with gzip.open(PEOPLE / "deep_learning" / "best_model.pt.gz", "rb") as handle:
        count_model = torch.load(handle, map_location="cpu", weights_only=True)
    if count_model["name"] != "Mantis_2026":
        raise ValueError(f"Expected selected Mantis_2026 count model, found {count_model['name']}")

    evaluation = json.loads((HERE / "deep_occupancy_results.json").read_text(encoding="utf-8"))
    if evaluation["selected_model"] != "deep_count_topk__Mantis_2026__TCN":
        raise ValueError(f"Unexpected selected pipeline: {evaluation['selected_model']}")
    selected_metrics = evaluation["models"][evaluation["selected_model"]]["metrics"]
    bundle = {
        "format": "pluto_rf_occupancy_ensemble",
        "format_version": 1,
        "model_name": "Mantis_2026_count__TCN_occupancy",
        "inference": {
            "count": "average softmax probabilities across 3 Mantis_2026 seeds; argmax gives K in 0..3",
            "occupancy": "average sigmoid probabilities across 3 TCN seeds; choose the K highest scoring zones",
            "empty_position_sentinel": [-1.0, -1.0],
            "zone_coordinates_m": coordinates.tolist(),
        },
        "count_model": count_model,
        "occupancy_model": {
            "name": "TCN",
            "outputs": 9,
            "states": tcn_states,
            "epochs": tcn_epochs,
            "transforms": {
                "image_log_mean": image_mean,
                "image_log_std": image_std,
                "stats_mean": stats_mean.tolist(),
                "stats_std": stats_std.tolist(),
                "image": "all approved bursts sorted by time, split into 32 equal-count bins; mean log-amplitude per bin",
                "statistics": "72 scene features calculated from all approved burst CSI",
            },
        },
        "validation_test_blind_metrics": selected_metrics,
        "reproduction_check": {
            "reference_probability_max_abs_difference": max_probability_difference,
            "tcn_epochs": tcn_epochs,
            "tcn_learning_rate": 0.001,
        },
    }
    output = HERE / "final_occupancy_model.pt"
    torch.save(bundle, output)
    print(json.dumps({"output": str(output), "bytes": output.stat().st_size, "tcn_epochs": tcn_epochs, "max_probability_difference": max_probability_difference, "blind": selected_metrics["blind"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

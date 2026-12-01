"""Replay measured demo CSI through the three frozen RF encoders on CUDA."""
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import product

import numpy as np
import pandas as pd
import torch

from compare_location_modes import FILTERS, HERE, ROOT, TinyCNN, load_windows, score

PROJECT = ROOT.parent / "experiment"
PEOPLE = PROJECT / "people_count"
PRE = PROJECT / "preprocessing/06_burst_utilization"
sys.path[:0] = [str(PEOPLE), str(PRE)]
from counting import NAMES, SEEDS, new_head, statistics
from csi_input import load_data
from foundation import encode_lwm, encode_waves, encode_wifo, load_state, official_lwm, rms_align
from position_estimation.run_all import labels, train_head, zone_coordinates
from run_all_burst import scene_features
from evaluate_mantis import replay, summarize


def demo_windows():
    routes, clips, indices = [], [], {}
    for version in ("VER1", "VER2"):
        manifest = json.loads((ROOT/"data"/version/"routes.json").read_text(encoding="utf-8"))
        for route in manifest:
            ids = []
            for step, (csi, _, _, _) in zip(route["steps"], load_windows(version, route)):
                key = version, step["clip"]
                if key not in indices:
                    indices[key] = len(clips)
                    clips.append(csi)
                ids.append(indices[key])
            routes.append((version, route, ids))
    return routes, clips


def prepare_windows(clips):
    count_inputs, location_inputs, used = [], [], []
    for csi in clips:
        n = min(len(csi), 32)
        ix = np.linspace(0, len(csi)-1, n).round().astype(int)
        count_inputs.append(np.pad(csi[ix], ((0, 32-n), (0, 0)), mode="edge"))
        used.append(n)
        # Preserve the original all-burst log-amplitude binning for full windows.
        # For a short window, nearest measured bursts fill the 32 chronological slots.
        source = csi if len(csi) >= 32 else csi[np.linspace(0, n-1, 32).round().astype(int)]
        bins = np.array_split(np.log(np.maximum(np.abs(source), 1e-12)), 32)
        profile = np.stack([b.mean(0) for b in bins])
        location_inputs.append(np.exp(np.clip(profile, -80, 40)).astype(np.complex64))
    count_inputs = np.stack(count_inputs)
    count_stats = statistics(dict(csi=count_inputs, metadata=pd.DataFrame({"used_bursts": used})))
    location_stats, _ = scene_features(np.concatenate(clips), np.cumsum([0] + list(map(len, clips))))
    return count_inputs, count_stats, np.stack(location_inputs), location_stats


@torch.inference_mode()
def embed(name, values, encoder, mean, std):
    values = values if name == "wavesfm" else rms_align(values)
    features = []
    for offset in range(0, len(values), 4):
        batch = torch.as_tensor(values[offset:offset+4], device="cuda")
        if name == "wavesfm":
            y = encode_waves(batch, encoder, mean, std)
        elif name == "lwm":
            y = encode_lwm(batch, encoder)
        else:
            y = encode_wifo(batch, encoder)
        features.append(y.cpu().numpy())
    values = np.concatenate(features)
    assert np.isfinite(values).all()
    return values


@torch.inference_mode()
def count_probs(checkpoint, embedding, stats):
    features = embedding
    if checkpoint["variant"] == "embedding_plus_stats":
        features = np.c_[embedding, stats]
    outputs = []
    for seed in checkpoint["seeds"]:
        net = new_head(seed["input_width"]).cuda().eval()
        net.load_state_dict(seed["state"])
        x = np.clip((features-seed["mean"].numpy())/seed["scale"].numpy(), -12, 12)
        outputs.append(net(torch.as_tensor(x, device="cuda")).softmax(1).cpu().numpy())
    return np.mean(outputs, axis=0)


def get_outputs(clips, decoder, routes):
    raw, stats, location, loc_stats = prepare_windows(clips)
    data = load_data()
    meta = data["metadata"]
    valid = meta.status.eq("ok").to_numpy()
    fit = valid & meta.split.isin(["train", "val"]).to_numpy()
    fit_meta = meta.loc[fit].reset_index(drop=True)
    split = fit_meta.split.to_numpy()
    source_ids = {s["source_scene"] for _, route, _ in routes for s in route["steps"]}
    assert source_ids.isdisjoint(fit_meta.scene_id)
    target, _, positions = labels(fit_meta)
    assert np.allclose(zone_coordinates(positions, split == "train"), decoder.coordinates)
    original = json.loads((PRE/"foundation_location_results.json").read_text(encoding="utf-8"))
    saved = torch.load(PEOPLE/"count_heads.pt", weights_only=True, map_location="cpu")
    count_transform = saved["transforms"]
    # Reference validation windows independently check encoder and head transformations.
    anchors = np.flatnonzero(valid & meta.split.eq("val").to_numpy() & meta.used_bursts.eq(32).to_numpy())[:4]
    assert len(anchors) == 4
    count_input = np.concatenate((data["csi"][anchors], raw))
    count_stats = np.concatenate((statistics(dict(csi=data["csi"][anchors],
                              metadata=meta.iloc[anchors].reset_index(drop=True))), stats))
    saved_counts = pd.read_csv(PEOPLE/"predictions.csv")
    outputs = {}
    with np.load(PRE/"foundation_all_burst_embeddings.npz") as cache, np.load(PRE/"foundation_location_probabilities.npz") as ref:
        for name in NAMES:
            selection = original["models"][name]
            assert (selection["input"], selection["variant"]) == ("amplitude_mean", "embedding_plus_all_burst_stats")
            encoder = official_lwm("cuda") if name == "lwm" else load_state(name, "cuda")
            embedding = embed(name, count_input, encoder, count_transform["log_amplitude_train_mean"],
                              count_transform["log_amplitude_train_std"])
            counts = count_probs(saved["models"][name], embedding, count_stats)
            expected = saved_counts.loc[saved_counts.model.eq(name)].set_index("record_key")
            expected = expected.loc[meta.iloc[anchors].record_key, [f"p_{i}" for i in range(4)]].to_numpy()
            np.testing.assert_allclose(counts[:len(anchors)], expected, atol=1e-4, rtol=1e-4)
            loc_embedding = embed(name, location, encoder,
                                  float(cache["transform_amplitude_mean"]), float(cache["transform_amplitude_std"]))
            del encoder
            # Recreate only the selected zone head. Demo rows have no labels and never
            # enter the optimizer or validation. The original helper also returns inference rows.
            prior = np.c_[cache["amplitude_mean_"+name][fit], cache["stats"][fit]]
            x = np.vstack((prior, np.c_[loc_embedding, loc_stats]))
            y = np.vstack((target, np.zeros((len(clips), 9), np.float32)))
            parts = np.concatenate((split, np.repeat("predict", len(clips))))
            probs, epochs = [], []
            for seed in SEEDS:
                pred, state = train_head(x, y, parts, seed)
                probs.append(pred)
                epochs.append(state["epoch"])
            probs = np.mean(probs, axis=0)
            prior_probs = ref[name+"__amplitude_mean__embedding_plus_all_burst_stats"]
            old_val = prior_probs[meta.loc[valid, "split"].eq("val").to_numpy()]
            new_val = probs[:len(split)][split == "val"]
            error = np.abs(old_val-new_val)
            assert np.isfinite(probs).all()
            np.testing.assert_allclose(new_val, old_val, atol=1e-4, rtol=1e-4)
            print(f"{name} location epochs {epochs}, archived {selection['epochs']}, validation MAE {error.mean():.8f}, max {error.max():.8f}", flush=True)
            outputs[name] = list(zip(counts[len(anchors):].argmax(1).tolist(), probs[len(split):]))
    return outputs


def main():
    torch.set_num_threads(4)
    assert torch.cuda.is_available()
    print(torch.cuda.get_device_name(), flush=True)
    decoder = TinyCNN()
    routes, clips = demo_windows()
    outputs = get_outputs(clips, decoder, routes)
    totals = defaultdict(Counter)
    count_hits = Counter()
    for version, route, ids in routes:
        steps = route["steps"]
        for name in NAMES:
            for i, step in zip(ids, steps):
                count_hits[version, name, step["count"]] += int(outputs[name][i][0] == step["count"])
        for name, gate, mode, method in product(NAMES, ("on", "off"), ("auto", "fixed"), FILTERS):
            sequence = [outputs[name][i] for i in ids]
            for stage, frames in replay(decoder, steps, sequence, gate, mode, method):
                for step, i, frame in zip(steps, ids, frames):
                    s = score(step, frame)
                    s.update(attempts=1, true_people=step["count"])
                    subsets = ("all", "shared") if len(clips[i]) >= 32 else ("all",)
                    for subset in subsets:
                        for group in (route["id"], "ALL"):
                            totals[version, group, name, subset, gate, mode, method, stage].update(s)
        print(version, route["id"], flush=True)
    rows = [summarize(key, value) for key, value in sorted(totals.items())]
    expected_points = Counter()
    for version, route, ids in routes:
        for group in (route["id"], "ALL"):
            expected_points[version, group, "all"] += len(ids)
            expected_points[version, group, "shared"] += sum(len(clips[i]) >= 32 for i in ids)
    expected_conditions = len(NAMES) * 2 * 2 * len(FILTERS) * 2
    assert len(rows) == sum(n > 0 for n in expected_points.values()) * expected_conditions
    assert all(r["points"] == expected_points[r["version"], r["route"], r["subset"]] for r in rows)
    for version, name in product(("VER1", "VER2"), NAMES):
        print(f"{version} {name} exact by true count 0..3:", [count_hits[version, name, n] for n in range(4)])
    with (HERE/"foundation_comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

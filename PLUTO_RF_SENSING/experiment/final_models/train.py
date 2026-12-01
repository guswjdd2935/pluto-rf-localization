"""Retrain both final architectures and score each observation independently."""
import argparse
from collections import Counter
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from unet2d import UNet2D

HERE = Path(__file__).resolve().parent
PEOPLE = HERE.parent / "people_count"
sys.path.insert(0, str(PEOPLE))
from counting import statistics
from deep_learning.models import build

SEEDS = (42, 43, 44)
CUTOFF = math.hypot(2.5, 2.5)
NAMES = ("Mantis_2026", "TCN", "UNet2D")


def features(data, meta, train, norm=None):
    small = data["small"]
    valid = meta.valid.to_numpy() >= 2
    stats = statistics(dict(csi=small, metadata=meta.rename(columns={"valid": "used_bursts"})))
    log = np.zeros((len(meta), 32, 256), np.float32)
    for i in np.flatnonzero(valid):
        n = int(meta.valid.iloc[i])
        index = np.linspace(0, n-1, 32).round().astype(int)
        log[i] = np.log(np.maximum(abs(small[i, index]), 1e-12))
    band, spread = data["band"], data["spread"]
    center = band[train].mean(axis=0) if norm is None else norm["center"]
    floor = max(float(np.median(abs(center)))*.05, 1e-12)
    base = np.maximum(abs(center), floor) * np.exp(1j*np.angle(center))
    h = band / base
    amp = np.log10(abs(h) + 1e-12)
    rms = np.sqrt(np.mean(abs(h)**2, axis=1, keepdims=True)) + 1e-12
    five = np.stack((amp, amp-amp.mean(1, keepdims=True), h.real/rms, h.imag/rms,
                     np.log10(spread+1e-12)), axis=1)
    if norm is None:
        norm = dict(center=center, five_mean=five[train].mean(0), five_std=np.maximum(five[train].std(0), 1e-5),
                    log_mean=float(log[train].mean()), log_std=max(float(log[train].std()), 1e-6),
                    stats_mean=stats[train].mean(0), stats_std=np.maximum(stats[train].std(0), 1e-5))
    five = np.clip((five-norm["five_mean"])/norm["five_std"], -8, 8)
    # 636 measured tones on each side of DC, plus 156 neutral input columns at either edge.
    five = np.pad(five, ((0, 0), (0, 0), (156, 156)))
    log = np.clip((log-norm["log_mean"])/norm["log_std"], -12, 12)[:, None]
    stats = np.clip((stats-norm["stats_mean"])/norm["stats_std"], -12, 12)
    assert five.shape[1:] == (5, 1584) and all(np.isfinite(a).all() for a in (log, stats, five))
    return tuple(torch.as_tensor(a, device="cuda", dtype=torch.float32) for a in (log, stats, five)), norm


def network(name):
    if name == "UNet2D":
        return UNet2D().cuda()
    return build(name, outputs=4 if name == "Mantis_2026" else 9).cuda()


def logits(name, model, inputs, ids):
    log, stats, image = inputs
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name != "Mantis_2026"):
        if name == "UNet2D":
            count, occ = model(image[ids])
            return count.float(), occ.float()
        pred = model(log[ids], stats[ids]).float()
        return (pred, None) if name == "Mantis_2026" else (None, pred)


def fit(name, seed, inputs, y, z, train, val):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    rng = np.random.default_rng(seed)
    model = network(name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4 if name != "TCN" else 1e-3, weight_decay=.01)
    count_weights = len(train) / (4 * torch.bincount(y[train], minlength=4).clamp_min(1))
    pos = z[train].sum(0)
    zone_weights = (len(train)-pos) / pos.clamp_min(1)

    def loss(ids, training):
        c, o = logits(name, model, inputs, ids)
        cost = 0
        if c is not None:
            cost += F.cross_entropy(c, y[ids], weight=count_weights if training else None,
                                    label_smoothing=.05 if training else 0)
        if o is not None:
            cost += (.7 if c is not None else 1.) * F.binary_cross_entropy_with_logits(
                o, z[ids], pos_weight=zone_weights if training else None)
        return cost

    best_loss = float("inf")
    best_epoch, state = 0, None
    for epoch in range(1, 46):
        model.train()
        for ids in np.array_split(rng.permutation(train), math.ceil(len(train)/12)):
            optimizer.zero_grad(set_to_none=True)
            value = loss(ids, True)
            value.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            value = sum(float(loss(ids, False)) * len(ids) for ids in np.array_split(val, math.ceil(len(val)/12))) / len(val)
        if value < best_loss:
            best_loss, best_epoch = value, epoch
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        if epoch - best_epoch >= 9:
            break
    if state is None:
        raise ValueError("Nonfinite validation loss")
    print(name, seed, "best epoch", best_epoch, "validation loss", round(best_loss, 4), flush=True)
    return dict(seed=seed, epoch=best_epoch, validation_loss=best_loss, weights=state)


@torch.inference_mode()
def predict(name, states, inputs, valid):
    model = network(name).eval()
    count = np.zeros((len(inputs[0]), 4), np.float64)
    zone = np.zeros((len(inputs[0]), 9), np.float64)
    for state in states:
        model.load_state_dict(state["weights"])
        for ids in np.array_split(valid, math.ceil(len(valid)/12)):
            c, o = logits(name, model, inputs, ids)
            if c is not None:
                count[ids] += c.softmax(1).cpu().numpy()/len(states)
            if o is not None:
                zone[ids] += o.sigmoid().cpu().numpy()/len(states)
    return count, zone


def evaluate(meta, cp, zp, centers, name):
    rows = []
    for i, r in enumerate(meta.itertuples()):
        emit = r.valid >= 2
        n = r.count
        m = int(cp[i].argmax()) if emit else 0
        selected = np.argsort(-zp[i], kind="stable")[:m]
        true_z = [p["zone"]-1 for p in r.positions]
        true_xy = np.array([[p["x_m"], p["y_m"]] for p in r.positions]).reshape(-1, 2)
        matched = min(n, m)
        a, b = (true_xy, centers[selected]) if n <= m else (centers[selected], true_xy)
        distance = min(sum(np.linalg.norm(point-b[j]) for point,j in zip(a,perm))
                       for perm in permutations(range(len(b)), matched))
        near = emit and n == m and any(all(abs(k//3-j//3)+abs(k%3-j%3) <= 1
                                         for k,j in zip(true_z,perm)) for perm in permutations(selected))
        ospa = (distance + CUTOFF*abs(n-m))/max(n,m,1) if emit else CUTOFF
        rows.append(dict(model=name, split=r.split, record_key=r.record_key, usable_bursts=r.valid,
                         true_count=n, pred_count=m if emit else None, true_zones=" ".join(str(k+1) for k in true_z),
                         pred_zones=" ".join(str(k+1) for k in selected), output=int(emit),
                         count_exact=int(emit and m==n), count_pm1=int(emit and abs(m-n)<=1),
                         zone_exact=int(emit and set(true_z)==set(selected) and n==m), zone_near=int(near),
                         matched=matched, distance_sum_m=float(distance), ospa_m=float(ospa)))
    return rows


def summary(g):
    correct = g.loc[g.count_exact.eq(1)]
    matched = int(g.matched.sum())
    return dict(outputs=int(g.output.sum()), count_exact=g.count_exact.mean(), count_pm1=g.count_pm1.mean(),
                count_correct_windows=len(correct), count_correct_empty_windows=int(correct.true_count.eq(0).sum()),
                location_error_given_correct_count_m=correct.ospa_m.mean(),
                zone_exact=g.zone_exact.mean(), zone_near=g.zone_near.mean(), ospa_m=g.ospa_m.mean(),
                matched_people=matched, true_people=int(g.true_count.sum()),
                matched_person_m=g.distance_sum_m.sum()/matched if matched else np.nan)


def summarize_predictions(frame, demo=False):
    groups = list(frame.groupby(["model", "split"], sort=False))
    if demo:
        for name, model_rows in frame.groupby("model", sort=False):
            groups.append(((name, "ALL"), model_rows))
            groups.append(((name, "VER2"), model_rows[model_rows.split.str.startswith("VER2/")]))
    result = []
    for (name, part), g in groups:
        row = dict(model=name, split=part, scenes=g.record_key.nunique())
        if "start_s" in frame:
            row["windows"] = len(g)
        if demo:
            row.update(fixed_ospa_m=g.fixed_ospa_m.mean(), fixed_zone_exact=g.fixed_zone_exact.mean(),
                       fixed_zone_near=g.fixed_zone_near.mean())
        result.append(dict(row, **summary(g)))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path, help="Evaluate these saved weights without fitting")
    parser.add_argument("--demo", action="store_true",
                        help="Score demo routes, additionally decoding occupied zones with the supplied count")
    args = parser.parse_args()
    if args.demo and not args.weights:
        parser.error("--demo requires frozen --weights")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with np.load(args.inputs, allow_pickle=False) as data:
        meta = pd.DataFrame(json.loads(data["metadata"].item()))
        windows = (meta[["start_s", "end_s"]].drop_duplicates().sort_values("start_s").values.tolist()
                   if "start_s" in meta else [[3, 5]])
        if meta.groupby("record_key").split.nunique().max() != 1:
            raise ValueError("A recording occurs in multiple splits")
        split = meta.split.to_numpy()
        valid = meta.valid.to_numpy() >= 2
        train = np.flatnonzero((split=="train") & valid)
        val = np.flatnonzero((split=="val") & valid)
        if not args.weights and (not len(train) or not len(val)):
            raise ValueError("Fitting requires separate nonempty train and validation splits")
        reference = (torch.load(args.weights/"mantis_tcn.pt", map_location="cpu", weights_only=False)
                     if args.weights else None)
        inputs, transforms = features(data, meta, train, reference["transforms"] if reference else None)
    target = np.zeros((len(meta), 9), np.float32)
    samples = [[] for _ in range(9)]
    for i, positions in enumerate(meta.positions):
        for p in positions:
            j = p["zone"]-1
            target[i,j] = 1
            if i in train:
                samples[j].append([p["x_m"],p["y_m"]])
    centers = reference["centers"] if reference else np.array([np.mean(v, axis=0) for v in samples])
    assert np.isfinite(centers).all()
    y = torch.as_tensor(meta["count"].to_numpy(), device="cuda", dtype=torch.long)
    z = torch.as_tensor(target, device="cuda")
    print("Eligible/total", Counter(zip(split, valid)), torch.cuda.get_device_name(), flush=True)
    predictions = {}
    for family, branches in (("Mantis+TCN", NAMES[:2]), ("UNet2D", NAMES[2:])):
        checkpoint = (args.weights or args.output) / ("mantis_tcn.pt" if family=="Mantis+TCN" else "unet2d.pt")
        if not args.weights:
            states = {name:[fit(name, seed, inputs, y, z, train, val) for seed in SEEDS] for name in branches}
            torch.save(dict(architecture=family, branches=states, transforms=transforms, centers=centers,
                            active_subcarriers=1272, training_windows_s=windows, duration_s=2), checkpoint)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (saved["architecture"] != family or not np.array_equal(centers, saved["centers"])
                or not all(np.array_equal(v, saved["transforms"][k]) for k,v in transforms.items())):
            raise ValueError(f"Incompatible checkpoint or input transforms: {checkpoint}")
        for name in branches:
            predictions[name] = predict(name, saved["branches"][name], inputs, np.flatnonzero(valid))
    rows = []
    for name, (cp, zp) in (("Mantis+TCN", (predictions["Mantis_2026"][0], predictions["TCN"][1])),
                           ("UNet2D", predictions["UNet2D"])):
        automatic = evaluate(meta, cp, zp, centers, name)
        if args.demo:
            known_count = np.eye(4)[meta["count"].to_numpy()]
            fixed = evaluate(meta, known_count, zp, centers, name)
            for row, oracle in zip(automatic, fixed, strict=True):
                for key in ("pred_zones", "zone_exact", "zone_near", "ospa_m", "matched", "distance_sum_m"):
                    row["fixed_" + key] = oracle[key]
        rows.extend(automatic)
    frame = pd.DataFrame(rows)
    if "start_s" in meta:
        for field in ("start_s", "end_s", "sampled_bursts"):
            frame[field] = np.tile(meta[field], 2)
    frame["pred_count"] = frame["pred_count"].astype("Int64")
    frame.to_csv(args.output/"predictions.csv", index=False, encoding="utf-8")
    result = summarize_predictions(frame, demo=args.demo)
    result.to_csv(args.output/"results.csv",index=False,float_format="%.8f")
    print(result.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

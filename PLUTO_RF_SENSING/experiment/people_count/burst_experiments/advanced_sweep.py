"""Scene-disjoint sweep of CSI preprocessing and compact temporal deep models."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_experiments as exp
from train_unet import make_event_windows

SEED = 20261126
EPOCHS, PATIENCE, BATCH, SAMPLES = 24, 6, 32, 384
PREPROCESSORS = ("logmag", "relative", "detrended", "phase_delta")
ARCHITECTURES = ("temporal_cnn", "frame_transformer", "residual_2d")
OUT_JSON = HERE / "advanced_sweep.json"
OUT_CSV = HERE / "advanced_sweep.csv"
OUT_MODEL = HERE / "advanced_best.pt"


class Residual1D(nn.Module):
    def __init__(self, width, dilation=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, bias=False),
            nn.GroupNorm(8, width), nn.GELU(),
            nn.Conv1d(width, width, 3, padding=1, bias=False), nn.GroupNorm(8, width),
        )

    def forward(self, x):
        return F.gelu(x + self.net(x))


class TemporalCNN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Conv1d(channels, 24, 9, stride=2, padding=4, bias=False),
            nn.GroupNorm(6, 24), nn.GELU(),
            nn.Conv1d(24, 48, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 48), nn.GELU(),
            nn.Conv1d(48, 64, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(64, 64, 3, padding=1), nn.GELU(),
            Residual1D(64, 1), Residual1D(64, 2), Residual1D(64, 4),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        self.head = Heads(64)

    def forward(self, x):
        b, t, c, f = x.shape
        z = self.frame(x.reshape(b*t, c, f)).reshape(b, t, 64).transpose(1, 2)
        return self.head(self.temporal(z))


class FrameTransformer(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Conv1d(channels, 32, 7, stride=2, padding=3), nn.GELU(),
            nn.Conv1d(32, 64, 5, stride=2, padding=2), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, 64),
        )
        layer = nn.TransformerEncoderLayer(64, 4, 128, .15, activation="gelu", batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.pos = nn.Parameter(torch.zeros(1, 32, 64))
        self.head = Heads(128)

    def forward(self, x):
        b, t, c, f = x.shape
        z = self.frame(x.reshape(b*t, c, f)).reshape(b, t, 64)
        z = self.temporal(z + self.pos)
        return self.head(torch.cat([z.mean(1), z.std(1, correction=0)], dim=1))


class Residual2D(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(channels, 24, 3, padding=1), nn.GroupNorm(6, 24), nn.GELU())
        self.down1 = nn.Sequential(nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.GroupNorm(8, 48), nn.GELU())
        self.block1 = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.GroupNorm(8, 48), nn.GELU(), nn.Conv2d(48, 48, 3, padding=1, bias=False), nn.GroupNorm(8, 48))
        self.down2 = nn.Sequential(nn.Conv2d(48, 96, 3, stride=2, padding=1), nn.GroupNorm(8, 96), nn.GELU())
        self.block2 = nn.Sequential(nn.Conv2d(96, 96, 3, padding=2, dilation=2, bias=False), nn.GroupNorm(8, 96), nn.GELU(), nn.Conv2d(96, 96, 3, padding=1, bias=False), nn.GroupNorm(8, 96))
        self.head = Heads(192)

    def forward(self, x):
        z = self.stem(x.transpose(1, 2))
        z = self.down1(z)
        z = F.gelu(self.block1(z) + z)
        z2 = self.down2(z)
        z2 = F.gelu(self.block2(z2) + z2)
        pooled = torch.cat([z2.mean((2, 3)), z2.amax((2, 3))[:,:48]], dim=1) if False else torch.cat([z2.mean((2, 3)), z2.amax((2, 3))], dim=1)
        return self.head(pooled)


class Heads(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(width, 96), nn.GELU(), nn.Dropout(.2))
        self.count, self.zone = nn.Linear(96, 4), nn.Linear(96, 9)

    def forward(self, x):
        x = self.shared(x)
        return self.count(x), self.zone(x)


def make_model(name, channels):
    return {"temporal_cnn": TemporalCNN, "frame_transformer": FrameTransformer, "residual_2d": Residual2D}[name](channels)


def features(csi, offsets, frame, method):
    mag = np.log(np.maximum(np.abs(csi), 1e-10)).astype(np.float32)
    if method == "logmag":
        raw = mag[:, None]
    elif method == "relative":
        med = np.median(mag, axis=1, keepdims=True)
        scale = np.maximum(np.quantile(mag, .75, axis=1, keepdims=True)-np.quantile(mag, .25, axis=1, keepdims=True), .05)
        raw = ((mag-med)/scale)[:, None]
    elif method == "detrended":
        smooth = F.avg_pool1d(torch.from_numpy(mag[:, None]), 17, stride=1, padding=8, count_include_pad=False).squeeze(1).numpy()
        raw = np.stack([mag, mag-smooth], axis=1)
    elif method == "phase_delta":
        phase = np.angle(csi[:, 1:] * np.conj(csi[:, :-1]))
        phase = np.pad(phase, ((0, 0), (1, 0)), mode="edge")
        raw = np.stack([mag, np.sin(phase), np.cos(phase)], axis=1).astype(np.float32)
    else:
        raise ValueError(method)
    train_rows = np.flatnonzero((frame.split.to_numpy() == "train") & (offsets[1:] > offsets[:-1]))
    train_ids = np.concatenate([np.arange(offsets[r], offsets[r+1]) for r in train_rows])
    mean = raw[train_ids].mean(axis=(0, 2), keepdims=True)
    std = np.maximum(raw[train_ids].std(axis=(0, 2), keepdims=True), .03)
    # Preserve tone-specific response shape for non-relative inputs.
    if method in ("logmag", "detrended", "phase_delta"):
        mean = raw[train_ids].mean(axis=0, keepdims=True)
        std = np.maximum(raw[train_ids].std(axis=0, keepdims=True), .03)
    return np.clip((raw-mean)/std, -8, 8).astype(np.float32), mean.astype(np.float32), std.astype(np.float32)


def aug(x):
    # Gain drift, measurement noise, and short frequency masking are plausible sensor variation.
    b = len(x)
    x = x + torch.randn((b, 1, 1, 1), device=x.device) * .20
    x = x + torch.randn_like(x) * .025
    for i in range(b):
        if torch.rand((), device=x.device) < .25:
            start = int(torch.randint(0, 248, (), device=x.device))
            x[i, :, :, start:start+8] *= 0
    return x


def evaluate(model, x, seq, ends, y, zones, scene_id, points, centers, device):
    model.eval()
    counts, occupied = [], []
    with torch.inference_mode():
        for start in range(0, len(seq), 16):
            ids = seq[start:start+16]
            xb = torch.from_numpy(x[ids]).to(device)
            a, b = model(xb)
            counts.append(a.softmax(1).cpu().numpy())
            occupied.append(b.sigmoid().cpu().numpy())
    cp, zp = np.concatenate(counts), np.concatenate(occupied)
    return exp.score(cp, zp, ends, y, zones, scene_id, points, centers), cp, zp


def objective(m):
    return (.20*m["count_balanced_accuracy_present"] + .25*m["occupancy_exact"] + .15*m["zone_macro_f1"] + .20*m["within_1m"] + .20*max(0., 1.-m["sentinel_mean_distance_m"]/2.0))


def main():
    started = time.perf_counter()
    torch.manual_seed(SEED); np.random.seed(SEED)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    archive, frame, csi, offsets, target, points, zone_points, people, split, scene_id, y, zones, burst_split, centers, _ = exp.build_dataset()
    exp.POINTS, exp.CENTERS = points, centers
    seq, ends = make_event_windows(offsets, archive["iq_index"])
    event_split = np.asarray([frame.split.iloc[scene_id[i]] for i in ends])
    train_rows = np.flatnonzero((split == "train") & ((offsets[1:] - offsets[:-1]) >= 32))
    class_rows = {k: train_rows[people[train_rows] == k] for k in range(4)}
    if any(not len(v) for v in class_rows.values()):
        raise ValueError("A count class is missing in train split")
    val_mask = event_split == "val"
    val_seq, val_end = seq[val_mask], ends[val_mask]
    rows, best = [], None
    for prep in PREPROCESSORS:
        x, mean, std = features(csi, offsets, frame, prep)
        for arch in ARCHITECTURES:
            model = make_model(arch, x.shape[1]).to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=3e-4)
            rng = np.random.default_rng(SEED)
            best_score, best_state, best_epoch, stale = -1., None, 0, 0
            for epoch in range(1, EPOCHS+1):
                model.train()
                picks = []
                for _ in range(SAMPLES):
                    cls = int(rng.integers(0, 4)); row = int(rng.choice(class_rows[cls]))
                    lo, hi = map(int, offsets[row:row+2])
                    st = int(rng.integers(lo, hi-32+1))
                    picks.append((row, st))
                rng.shuffle(picks)
                for start in range(0, len(picks), BATCH):
                    batch = picks[start:start+BATCH]
                    ids = np.stack([np.arange(st, st+32) for _, st in batch])
                    xb = torch.from_numpy(x[ids]).to(device)
                    xb = aug(xb)
                    yb = torch.as_tensor([people[r] for r, _ in batch], device=device, dtype=torch.long)
                    zb = torch.from_numpy(target[np.asarray([r for r, _ in batch])]).to(device)
                    out_c, out_z = model(xb)
                    loss = F.cross_entropy(out_c, yb) + .8*F.binary_cross_entropy_with_logits(out_z, zb)
                    optimizer.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
                val_metric, _, _ = evaluate(model, x, val_seq, val_end, y, zones, scene_id, points, centers, device)
                current = objective(val_metric)
                if current > best_score:
                    best_score, best_epoch, stale = current, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= PATIENCE:
                    break
            model.load_state_dict(best_state)
            metrics = {}
            predictions = {}
            for part in ("val", "test", "blind"):
                mask = event_split == part
                metrics[part], cp, zp = evaluate(model, x, seq[mask], ends[mask], y, zones, scene_id, points, centers, device)
                predictions[part] = (cp, zp, ends[mask])
                part_ids = np.unique(scene_id[ends[mask]])
                latest = np.asarray([np.flatnonzero(scene_id[ends[mask]] == sid)[-1] for sid in part_ids])
                metrics[part+"_latest"] = exp.score(cp[latest], zp[latest], ends[mask][latest], y, zones, scene_id, points, centers)
            rec = {"preprocessor": prep, "architecture": arch, "parameters": sum(p.numel() for p in model.parameters()), "best_epoch": best_epoch, "validation_score": best_score, "metrics": metrics}
            rows.append(rec)
            print(f"{prep}/{arch}: val={best_score:.4f} acc={metrics['val_latest']['count_accuracy']:.3f} occupancy={metrics['val_latest']['occupancy_exact']:.3f} dist={metrics['val_latest']['sentinel_mean_distance_m']:.3f}m epoch={best_epoch}", flush=True)
            if best is None or best_score > best["validation_score"]:
                best = {**rec, "state": best_state, "mean": mean, "std": std}
            del model, optimizer
    result = {
        "status": "complete", "purpose": "scene-disjoint preprocessing x temporal deep-model sweep",
        "data": "84,550 accepted burst CSI cached with existing fixed preamble/CFO/PDP-LMMSE pipeline",
        "window": "32 consecutive accepted CSI records; evaluations sampled at approximately 2-second raw-IQ intervals",
        "preprocessors": list(PREPROCESSORS), "architectures": list(ARCHITECTURES),
        "selection": "Validation composite only; Test and Blind reported after selection",
        "augmentation": ["random log-gain offset", "low complex-free feature noise", "8-tone frequency dropout"],
        "device": str(device), "seed": SEED, "elapsed_seconds": time.perf_counter()-started,
        "best": {k:v for k,v in best.items() if k not in ("state", "mean", "std")}, "runs": rows,
    }
    torch.save({"model_name": best["architecture"], "preprocessor": best["preprocessor"], "state": best["state"], "mean": best["mean"], "std": best["std"], "window_bursts": 32, "zone_coordinates_m": centers.tolist()}, OUT_MODEL)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    import pandas as pd
    flat=[]
    for r in rows:
        z={"preprocessor":r["preprocessor"],"architecture":r["architecture"],"parameters":r["parameters"],"best_epoch":r["best_epoch"],"validation_score":r["validation_score"]}
        for part in ("val_latest","test_latest","blind_latest"):
            for k in ("count_accuracy","count_within_one","count_mae","occupancy_exact","zone_macro_f1","sentinel_mean_distance_m","within_1m"):
                z[f"{part}_{k}"]=r["metrics"][part][k]
        flat.append(z)
    pd.DataFrame(flat).sort_values("validation_score",ascending=False).to_csv(OUT_CSV,index=False,encoding="utf-8-sig")
    print(json.dumps({"best":result["best"],"elapsed_seconds":result["elapsed_seconds"],"device":str(device),"checkpoint":str(OUT_MODEL)},ensure_ascii=False,indent=2),flush=True)


if __name__ == "__main__":
    main()

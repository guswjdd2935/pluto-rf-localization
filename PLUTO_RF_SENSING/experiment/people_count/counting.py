from pathlib import Path
import hashlib
import json
import random
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from csi_input import HERE, PROJECT, dataset_snapshot, digest, load_data, prepare_data
from foundation import ASSETS, download_assets, extract_features


NAMES = ("wavesfm", "lwm", "wifo")
SEEDS = (42, 43, 44)


def scores(truth, probabilities):
    predicted = probabilities.argmax(axis=1)
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (truth.astype(int), predicted), 1)
    support = confusion.sum(axis=1)
    true_positive = confusion.diagonal()
    recall = np.divide(
        true_positive, support, out=np.zeros(4, dtype=float), where=support > 0
    )
    precision = np.divide(
        true_positive,
        confusion.sum(axis=0),
        out=np.zeros(4, dtype=float),
        where=confusion.sum(axis=0) > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(4, dtype=float),
        where=precision + recall > 0,
    )
    present = support > 0
    return dict(
        records=len(truth),
        accuracy=float(np.mean(predicted == truth)),
        balanced_accuracy=float(recall[present].mean()),
        macro_f1=float(f1[present].mean()),
        mae=float(np.mean(abs(predicted - truth))),
        within_one=float(np.mean(abs(predicted - truth) <= 1)),
        support=support.tolist(),
        recall=recall.tolist(),
        confusion=confusion.tolist(),
    )


def statistics(data):
    values = []
    for index, row in data["metadata"].iterrows():
        count = int(row.used_bursts)
        if not count:
            values.append(np.zeros(72, dtype=np.float32))
            continue
        channel = data["csi"][index, :count]
        amplitude = np.maximum(abs(channel), 1e-12)
        log = np.log(amplitude)
        spectral_mean = log.mean(axis=0).reshape(32, 8).mean(axis=1)
        spectral_std = log.std(axis=0).reshape(32, 8).mean(axis=1)
        basic = np.r_[
            np.quantile(log, [0.1, 0.5, 0.9]),
            log.mean(),
            log.std(),
            amplitude.std() / max(float(amplitude.mean()), 1e-12),
            np.mean(abs(np.diff(channel[:, :128], axis=1)))
            / max(float(amplitude.mean()), 1e-12),
            np.mean(abs(np.angle(channel[:, 1:128] * np.conj(channel[:, :127])))),
        ]
        values.append(np.r_[basic, spectral_mean, spectral_std])
    return np.asarray(values, dtype=np.float32)


def new_head(width):
    return nn.Sequential(
        nn.Linear(width, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 4)
    )


def train_head(features, labels, split, writer, tag, seed, epochs=240, patience=40):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    mean = features[train].mean(axis=0)
    scale = np.maximum(features[train].std(axis=0), 1e-5)
    x = torch.as_tensor(np.clip((features - mean) / scale, -12, 12), device="cuda")
    y = torch.as_tensor(labels, dtype=torch.long, device="cuda")
    counts = np.bincount(labels[train], minlength=4)
    weight = torch.as_tensor(
        len(train) / (4 * counts), device="cuda", dtype=torch.float32
    )
    model = new_head(x.shape[1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    best_score, best, best_epoch, stale = None, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        order = np.random.permutation(train)
        for start in range(0, len(order), 32):
            batch = order[start : start + 32]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x[batch]), y[batch], weight=weight)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
        model.eval()
        with torch.inference_mode():
            train_probability = model(x[train]).softmax(dim=1).cpu().numpy()
            logits = model(x[val])
            val_probability = logits.softmax(dim=1).cpu().numpy()
            val_loss = float(F.cross_entropy(logits, y[val]))
        validation = scores(labels[val], val_probability)
        training = scores(labels[train], train_probability)
        writer.add_scalar(f"{tag}/loss/train", loss_sum / len(train), epoch)
        writer.add_scalar(f"{tag}/loss/validation", val_loss, epoch)
        writer.add_scalar(
            f"{tag}/balanced_accuracy/train", training["balanced_accuracy"], epoch
        )
        writer.add_scalar(
            f"{tag}/balanced_accuracy/validation",
            validation["balanced_accuracy"],
            epoch,
        )
        writer.add_scalar(f"{tag}/macro_f1/validation", validation["macro_f1"], epoch)
        current = (validation["balanced_accuracy"], validation["macro_f1"], -val_loss)
        if best_score is None or current > best_score:
            best_score, best_epoch, stale = current, epoch, 0
            best = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best)
    model.eval()
    with torch.inference_mode():
        probability = model(x).softmax(dim=1).cpu().numpy()
    return probability, dict(
        state=best,
        mean=torch.from_numpy(mean),
        scale=torch.from_numpy(scale),
        input_width=features.shape[1],
        best_epoch=best_epoch,
        seed=seed,
    )


def draw_confusion(matrix, title):
    fig, ax = plt.subplots(figsize=(4.5, 4))
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    for row in range(4):
        for col in range(4):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > matrix.max() * 0.55 else "black",
            )
    ax.set(
        xticks=range(4),
        yticks=range(4),
        xlabel="Predicted people",
        ylabel="True people",
        title=title,
    )
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def route_metrics(metadata, probabilities):
    metadata = metadata.copy()
    orders = [
        json.loads(
            (PROJECT / "dataset" / row.record_key / "scene.json").read_text(
                encoding="utf-8"
            )
        )["order"]
        for row in metadata.itertuples()
    ]
    metadata["planned_route"] = (
        metadata.block + "_R" + ((np.array(orders) - 1) // 10 + 1).astype(str)
    )
    rows = []
    mixed_approvals, incomplete = [], []
    for route, group in metadata.groupby("planned_route"):
        labels = group.people_count.unique()
        if len(labels) != 1:
            raise ValueError("Planned route contains different count labels")
        if len(group) != 10 or group.scene_id.nunique() != 10:
            incomplete.append(dict(planned_route=route, waypoints=len(group)))
            continue
        if group.route_id.nunique() > 1:
            mixed_approvals.append(route)
        rows.append((int(labels[0]), probabilities[group.index].mean(axis=0)))
    if not rows:
        return None
    result = scores(np.array([r[0] for r in rows]), np.array([r[1] for r in rows]))
    result.update(
        unit="Mean probability over ten planned waypoints, grouped by block and scenario order",
        routes_with_mixed_capture_approvals=mixed_approvals,
        incomplete_routes_excluded=incomplete,
    )
    return result


def run(workers=6, force=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Select Python environment khj: CUDA PyTorch is required")
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    before = dataset_snapshot(PROJECT)
    provenance = download_assets()
    prepare_data(workers=workers)
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    scene_splits = metadata.groupby("scene_id").split.nunique()
    if scene_splits.max() != 1:
        raise ValueError("Scene identity leaks between data partitions")
    signature = digest(
        dict(
            data=str(data["signature"]),
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in HERE.glob("*.py")
            },
            weights=provenance["weights"],
            seeds=SEEDS,
        )
    )
    report_path = HERE / "results.json"
    if report_path.exists() and not force:
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved.get("signature") == signature and saved.get("status") == "complete":
            print("Loaded completed three-model evaluation", flush=True)
            return saved
    feature_signature = digest(
        dict(
            data=str(data["signature"]),
            source=hashlib.sha256((HERE / "foundation.py").read_bytes()).hexdigest(),
            weights=provenance["weights"],
        )
    )
    if str(data.get("feature_signature", "")) == feature_signature:
        embeddings = {name: data["embedding_" + name] for name in NAMES}
        transforms = json.loads(str(data["transforms"]))
        print("Loaded GPU embedding cache", flush=True)
    else:
        embeddings, transforms = extract_features(data, device="cuda", batch_size=4)
        with np.load(HERE / "data_cache.npz", allow_pickle=False) as z:
            saved = {key: z[key] for key in z.files}
        saved.update({"embedding_" + name: value for name, value in embeddings.items()})
        saved.update(
            feature_signature=np.array(feature_signature),
            transforms=np.array(json.dumps(transforms)),
        )
        temporary_cache = HERE / "data_cache.tmp.npz"
        np.savez_compressed(temporary_cache, **saved)
        temporary_cache.replace(HERE / "data_cache.npz")
    labels = metadata.people_count.to_numpy(dtype=int)
    split = metadata.split.to_numpy()
    stats = statistics(data)[valid]
    report = dict(
        status="running",
        signature=signature,
        device=torch.cuda.get_device_name(0),
        torch=torch.__version__,
        cfo_method="joint_profile",
        csi_method="pdp_lmmse",
        protocol="Frozen pretrained backbones; three-seed GPU MLP heads; class-weighted training; validation-only selection of epoch and stats augmentation; original scene-disjoint splits",
        input=dict(
            max_bursts_per_record=32,
            frequency_bins=256,
            reduced_from=1272,
            pooling="Contiguous complex means, 128 bins per signed band; DC gap not pooled across",
            temporal="Separate received bursts in order; never concatenated as continuous IQ",
            lwm="Per-burst RMS and global-phase normalization; one measured antenna, three zero-padded rows; mean/std of 32 CLS embeddings",
            wifo="Same normalization; temporal CSI, one measured antenna with three zero-padded rows; no fabricated antenna measurements",
            wavesfm="Log magnitude, scalar normalization fitted on Train only, bilinear resize to 224x224",
            fewer_than_32="Repeat last available CSI only to fit model input size; used_bursts records actual observations",
        ),
        models={},
        transforms=transforms,
        source_models=provenance,
        selected_records=int(valid.sum()),
        excluded=data["metadata"].loc[~valid].to_dict(orient="records"),
        selected_bursts=int(data["metadata"].used_bursts.sum()),
        approved_detection_bursts=76763,
        counts=metadata.groupby(["split", "people_count"])
        .size()
        .rename("records")
        .reset_index()
        .to_dict(orient="records"),
        warnings=[
            "A 32-burst-per-record experiment, not all 76763 accepted bursts",
            "RF foundation transfer does not establish zero-shot people-count capability",
            "Blind has people counts 1,2,3 only; no zero-person blind validation",
            "Blind route steps are dependent; route-level metrics are also reported",
            "Labels follow operator-confirmed planned counts",
        ],
    )
    predictions = []
    heads = dict(protocol=report["protocol"], transforms=transforms, models={})
    for name in NAMES:
        log_dir = HERE / "tensorboard" / name
        log_dir.mkdir(parents=True, exist_ok=True)
        for old_event in log_dir.glob("events.out.tfevents.*"):
            old_event.unlink()
        writer = SummaryWriter(str(log_dir), flush_secs=10)
        writer.add_text("protocol", report["protocol"])
        writer.add_text("input_adaptation", json.dumps(report["input"], indent=2))
        base = embeddings[name][valid]
        variants = {}
        for variant, features in (
            ("embedding", base),
            ("embedding_plus_stats", np.concatenate([base, stats], axis=1)),
        ):
            probabilities, states = [], []
            for seed in SEEDS:
                probability, state = train_head(
                    features, labels, split, writer, f"{variant}/seed_{seed}", seed
                )
                probabilities.append(probability)
                states.append(state)
            mean_probability = np.mean(probabilities, axis=0)
            validation = scores(
                labels[split == "val"], mean_probability[split == "val"]
            )
            variants[variant] = (mean_probability, states, validation)
            writer.add_scalar(
                f"selection/{variant}/validation_balanced_accuracy",
                validation["balanced_accuracy"],
                0,
            )
            print(
                f"{name} / {variant}: validation balanced accuracy {validation['balanced_accuracy']:.3f}",
                flush=True,
            )
        selected = max(
            variants,
            key=lambda v: (
                variants[v][2]["balanced_accuracy"],
                variants[v][2]["macro_f1"],
                v == "embedding",
            ),
        )
        probability, states, validation = variants[selected]
        heads["models"][name] = dict(variant=selected, seeds=states)
        item = dict(
            selected_variant=selected,
            seeds=list(SEEDS),
            selected_epochs=[s["best_epoch"] for s in states],
            validation_variants={key: value[2] for key, value in variants.items()},
        )
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            item[part] = scores(labels[mask], probability[mask])
            for key in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "mae",
                "within_one",
            ):
                writer.add_scalar(f"final/{part}/{key}", item[part][key], 0)
            for people in range(4):
                if item[part]["support"][people]:
                    writer.add_scalar(
                        f"final/{part}/recall_{people}_people",
                        item[part]["recall"][people],
                        0,
                    )
            fig = draw_confusion(np.array(item[part]["confusion"]), f"{name}: {part}")
            writer.add_figure(f"final/{part}/confusion", fig, global_step=0, close=True)
        blind_mask = split == "blind"
        blind_metadata = metadata.loc[blind_mask].reset_index(drop=True)
        item["blind_routes"] = route_metrics(blind_metadata, probability[blind_mask])
        if item["blind_routes"]:
            writer.add_scalar(
                "final/blind_routes/accuracy", item["blind_routes"]["accuracy"], 0
            )
            writer.add_scalar(
                "final/blind_routes/macro_f1", item["blind_routes"]["macro_f1"], 0
            )
        for index, row in metadata.iterrows():
            predictions.append(
                dict(
                    model=name,
                    record_id=int(row.record_id),
                    record_key=row.record_key,
                    scene_id=row.scene_id,
                    split=row.split,
                    block=row.block,
                    route_id=row.route_id,
                    actual=int(labels[index]),
                    predicted=int(probability[index].argmax()),
                    **{f"p_{i}": float(probability[index, i]) for i in range(4)},
                )
            )
        writer.add_text("final/selected_variant", selected)
        writer.flush()
        writer.close()
        report["models"][name] = item
        print(
            f"{name}: Test {item['test']['accuracy']:.3f}; Blind {item['blind']['accuracy']:.3f}",
            flush=True,
        )
    pd.DataFrame(predictions).to_csv(
        HERE / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    torch.save(heads, HERE / "count_heads.pt")
    fig, axes = plt.subplots(3, 2, figsize=(11, 13), constrained_layout=True)
    for row, name in enumerate(NAMES):
        for col, part in enumerate(("test", "blind")):
            metric = report["models"][name][part]
            matrix = np.array(metric["confusion"])
            ax = axes[row, col]
            ax.imshow(matrix, cmap="Blues", vmin=0)
            for i in range(4):
                for j in range(4):
                    ax.text(
                        j,
                        i,
                        str(matrix[i, j]),
                        ha="center",
                        va="center",
                        color=(
                            "white" if matrix[i, j] > matrix.max() * 0.55 else "black"
                        ),
                    )
            ax.set(
                title=f"{name} / {part}: acc={metric['accuracy']:.1%}, bacc={metric['balanced_accuracy']:.1%}",
                xticks=range(4),
                yticks=range(4),
                xlabel="Predicted people",
                ylabel="True people",
            )
    fig.suptitle(
        "Frozen RF foundation features + trained count heads / scene-level evaluation\nBlind has no zero-person examples"
    )
    fig.savefig(HERE / "evaluation.png", dpi=160)
    plt.close(fig)
    if before != dataset_snapshot(PROJECT):
        raise RuntimeError("Original dataset changed")
    report.update(
        status="complete",
        elapsed_seconds=round(time.perf_counter() - started, 2),
        original_dataset_unchanged=True,
        gpu_peak_memory_mb=round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def predict_cached(name="wavesfm", split=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Select the khj CUDA Python environment")
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    saved = torch.load(HERE / "count_heads.pt", map_location="cpu", weights_only=True)
    selected = saved["models"][name]
    features = data["embedding_" + name][valid]
    if selected["variant"] == "embedding_plus_stats":
        features = np.concatenate([features, statistics(data)[valid]], axis=1)
    probabilities = []
    for state in selected["seeds"]:
        model = new_head(state["input_width"]).cuda()
        model.load_state_dict(state["state"], strict=True)
        model.eval()
        mean, scale = state["mean"].numpy(), state["scale"].numpy()
        x = torch.as_tensor(np.clip((features - mean) / scale, -12, 12), device="cuda")
        with torch.inference_mode():
            probabilities.append(model(x).softmax(dim=1).cpu().numpy())
    probability = np.mean(probabilities, axis=0)
    metadata["predicted"] = probability.argmax(axis=1)
    for index in range(4):
        metadata[f"p_{index}"] = probability[:, index]
    return (
        metadata
        if split is None
        else metadata[metadata.split == split].reset_index(drop=True)
    )


if __name__ == "__main__":
    run()

from pathlib import Path
import gzip
import hashlib
import json
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from counting import draw_confusion, route_metrics, scores, statistics
from csi_input import PROJECT, dataset_snapshot, digest, load_data
from models import NAMES, REFERENCES, build, prepare_reference
import matplotlib.pyplot as plt


CONFIG = dict(
    seeds=[42, 43, 44],
    learning_rates=[0.0003, 0.001],
    epochs=80,
    patience=18,
    batch_size=32,
    weight_decay=0.01,
    label_smoothing=0.05,
    statistics_branch=72,
    initialization="random, no pretrained weights",
    precision="CUDA bfloat16 autocast except official Mantis scalar encoders use float32",
)


def inputs(data, transforms=None):
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    channel = data["csi"][valid].copy()
    for index, row in metadata.iterrows():
        count = int(row.used_bursts)
        if count < 32:
            channel[index, count:] = channel[index, count - 1]
    log = np.log(np.maximum(abs(channel), 1e-12))
    stats = statistics(data)[valid]
    train = metadata.split.eq("train").to_numpy()
    if transforms is None:
        transforms = dict(
            log_mean=float(log[train].mean()),
            log_std=max(float(log[train].std()), 1e-6),
            stats_mean=stats[train].mean(axis=0).tolist(),
            stats_std=np.maximum(stats[train].std(axis=0), 1e-5).tolist(),
        )
    image = np.clip(
        (log - transforms["log_mean"]) / transforms["log_std"], -12, 12
    ).astype(np.float32)[:, None]
    stats = np.clip(
        (stats - np.asarray(transforms["stats_mean"], np.float32))
        / np.asarray(transforms["stats_std"], np.float32),
        -12,
        12,
    ).astype(np.float32)
    if not np.isfinite(image).all() or not np.isfinite(stats).all():
        raise ValueError("Nonfinite network inputs")
    return (
        metadata,
        torch.as_tensor(image, device="cuda"),
        torch.as_tensor(stats, device="cuda"),
        transforms,
    )


def forward(model, name, image, stats):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=name != "Mantis_2026"):
        return model(image, stats).float()


def evaluate(model, name, image, stats, labels, ids):
    model.eval()
    with torch.inference_mode():
        logits = torch.cat(
            [
                forward(model, name, image[batch], stats[batch])
                for batch in np.array_split(ids, max(1, int(np.ceil(len(ids) / 32))))
            ]
        )
        probability = logits.softmax(dim=1).cpu().numpy()
        loss = float(F.cross_entropy(logits, labels[ids]))
    return probability, loss


def fit(name, lr, seed, image, stats, labels, split, writer):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = build(name).cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=CONFIG["weight_decay"]
    )
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    truth = labels.cpu().numpy()
    weight = torch.as_tensor(
        len(train) / (4 * np.bincount(truth[train], minlength=4)),
        device="cuda",
        dtype=torch.float32,
    )
    tag = f"lr_{lr:g}/seed_{seed}"
    best_key, best_state, best_epoch, stale = None, None, 0, 0
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        order, loss_sum, train_correct = np.random.permutation(train), 0.0, 0
        for start in range(0, len(order), CONFIG["batch_size"]):
            batch = order[start : start + CONFIG["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            logits = forward(model, name, image[batch], stats[batch])
            loss = F.cross_entropy(
                logits,
                labels[batch],
                weight=weight,
                label_smoothing=CONFIG["label_smoothing"],
            )
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite training loss: {name}, epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            loss_sum += float(loss.detach()) * len(batch)
            train_correct += int((logits.argmax(dim=1) == labels[batch]).sum())
        probability, val_loss = evaluate(model, name, image, stats, labels, val)
        metric = scores(truth[val], probability)
        writer.add_scalar(tag + "/loss/train", loss_sum / len(train), epoch)
        writer.add_scalar(tag + "/loss/validation", val_loss, epoch)
        writer.add_scalar(
            tag + "/accuracy/train_online", train_correct / len(train), epoch
        )
        writer.add_scalar(
            tag + "/balanced_accuracy/validation", metric["balanced_accuracy"], epoch
        )
        writer.add_scalar(tag + "/macro_f1/validation", metric["macro_f1"], epoch)
        key = (metric["balanced_accuracy"], metric["macro_f1"], -val_loss)
        if best_key is None or key > best_key:
            best_key, best_epoch, stale = key, epoch, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
        if epoch % 20 == 0:
            print(
                f"{name}: lr={lr:g}, seed={seed}, epoch={epoch}, val_bacc={metric['balanced_accuracy']:.3f}",
                flush=True,
            )
        if stale >= CONFIG["patience"]:
            break
    model.load_state_dict(best_state, strict=True)
    probability, loss = evaluate(model, name, image, stats, labels, val)
    result = dict(state=best_state, seed=seed, best_epoch=best_epoch)
    del model, optimizer
    return result, probability, loss


def latency(model, name, image, stats):
    model.eval()
    with torch.inference_mode():
        for _ in range(10):
            forward(model, name, image[:1], stats[:1])
        torch.cuda.synchronize()
        times = []
        for _ in range(30):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(
                enable_timing=True
            )
            begin.record()
            forward(model, name, image[:1], stats[:1])
            end.record()
            end.synchronize()
            times.append(begin.elapsed_time(end))
    return float(np.median(times))


def predict_saved(split=None):
    if not torch.cuda.is_available():
        raise RuntimeError("Use the khj CUDA Python environment")
    with gzip.open(HERE / "best_model.pt.gz", "rb") as handle:
        saved = torch.load(handle, map_location="cpu", weights_only=True)
    data = load_data()
    metadata, image, stats, _ = inputs(data, saved["transforms"])
    labels = torch.as_tensor(
        metadata.people_count.to_numpy(), device="cuda", dtype=torch.long
    )
    probabilities = []
    for state in saved["seeds"]:
        model = build(saved["name"]).cuda()
        model.load_state_dict(state["state"], strict=True)
        probabilities.append(
            evaluate(
                model, saved["name"], image, stats, labels, np.arange(len(metadata))
            )[0]
        )
        del model
    probability = np.mean(probabilities, axis=0)
    metadata["predicted"] = probability.argmax(axis=1)
    for people in range(4):
        metadata[f"p_{people}"] = probability[:, people]
    return (
        metadata
        if split is None
        else metadata[metadata.split == split].reset_index(drop=True)
    )


def plot_report(report):
    names = list(report["models"])
    figure, axes = plt.subplots(3, 2, figsize=(15, 17), constrained_layout=True)
    position = np.arange(len(names))
    for offset, part, color in [
        (-0.18, "test", "tab:blue"),
        (0.18, "blind", "tab:orange"),
    ]:
        values = [
            report["models"][name][part]["balanced_accuracy"] * 100 for name in names
        ]
        axes[0, 0].barh(position + offset, values, height=0.34, label=part, color=color)
    axes[0, 0].set(
        yticks=position,
        yticklabels=names,
        xlabel="Balanced accuracy (%)",
        title="Three-seed ensemble / same scene partitions",
        xlim=(0, 100),
    )
    axes[0, 0].legend()
    for name in names:
        metric = report["models"][name]
        axes[0, 1].scatter(
            metric["parameters_per_member"],
            metric["test"]["balanced_accuracy"] * 100,
            s=45,
        )
        axes[0, 1].annotate(
            name,
            (
                metric["parameters_per_member"],
                metric["test"]["balanced_accuracy"] * 100,
            ),
            fontsize=7,
            xytext=(3, 3),
            textcoords="offset points",
        )
    axes[0, 1].set(
        xscale="log",
        xlabel="Parameters per ensemble member (log scale)",
        ylabel="Test balanced accuracy (%)",
        title="Capacity versus observed performance",
    )
    axes[1, 0].barh(
        names, [report["models"][name]["member_latency_ms"] for name in names]
    )
    axes[1, 0].set(
        xscale="log",
        xlabel="GPU forward-only latency, batch 1 (ms, log scale)",
        title="One member; excludes CSI preprocessing and host-to-GPU transfer",
    )
    chosen = report["selected_model"]
    for offset, part, color in [
        (-0.18, "test", "tab:blue"),
        (0.18, "blind", "tab:orange"),
    ]:
        metric = report["models"][chosen][part]
        values = [
            metric["recall"][i] * 100 if metric["support"][i] else np.nan
            for i in range(4)
        ]
        axes[1, 1].bar(
            np.arange(4) + offset, values, width=0.34, label=part, color=color
        )
    axes[1, 1].text(0.18, 3, "N/A", ha="center", fontsize=8)
    axes[1, 1].set(
        xticks=range(4),
        xlabel="True people",
        ylabel="Recall (%)",
        title=f"Validation-selected: {chosen}; Blind has no 0-person class",
        ylim=(0, 105),
    )
    axes[1, 1].legend()
    for column, part in enumerate(("test", "blind")):
        metric = report["models"][chosen][part]
        matrix = np.array(metric["confusion"])
        masked = np.ma.array(
            matrix,
            mask=np.repeat((np.array(metric["support"]) == 0)[:, None], 4, axis=1),
        )
        axes[2, column].imshow(masked, cmap="Blues", vmin=0)
        for row in range(4):
            for col in range(4):
                text = str(matrix[row, col]) if metric["support"][row] else "N/A"
                axes[2, column].text(
                    col,
                    row,
                    text,
                    ha="center",
                    va="center",
                    color=(
                        "white" if matrix[row, col] > matrix.max() * 0.55 else "black"
                    ),
                )
        axes[2, column].set(
            xticks=range(4),
            yticks=range(4),
            xlabel="Predicted people",
            ylabel="True people",
            title=f"{chosen} / {part}: accuracy {metric['accuracy']:.1%}",
        )
    figure.suptitle(
        "CNN / Transformer / 2026 Mantis architecture comparison\nRandom initialization, shared CSI-statistics branch, validation-only selection"
    )
    figure.savefig(HERE / "overview.png", dpi=150)
    plt.close(figure)


def run(force=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Select the khj CUDA Python environment")
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    sources = prepare_reference()
    before = dataset_snapshot(PROJECT)
    protected_files = [
        ROOT / name
        for name in (
            "data_cache.npz",
            "results.json",
            "predictions.csv",
            "count_heads.pt",
        )
    ] + [ROOT / "machine_learning" / name for name in ("results.json", "models.joblib")]
    protected = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in protected_files
    }
    signature = digest(
        dict(
            protected=protected,
            config=CONFIG,
            sources={
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in [
                    Path(__file__),
                    HERE / "models.py",
                    sources,
                    ROOT / "counting.py",
                    ROOT / "csi_input.py",
                ]
            },
        )
    )
    report_path = HERE / "results.json"
    if not force and report_path.exists():
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved.get("status") == "complete" and saved.get("signature") == signature:
            print("Loaded completed ten-model benchmark", flush=True)
            return saved
    started = time.perf_counter()
    data = load_data()
    metadata, image, stats, transforms = inputs(data)
    if metadata.groupby("scene_id").split.nunique().max() != 1:
        raise ValueError("Scene identity crosses splits")
    labels = torch.as_tensor(
        metadata.people_count.to_numpy(), device="cuda", dtype=torch.long
    )
    truth, split = labels.cpu().numpy(), metadata.split.to_numpy()
    val = np.flatnonzero(split == "val")
    ml = json.loads(
        (ROOT / "machine_learning/results.json").read_text(encoding="utf-8")
    )
    baseline = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    report = dict(
        status="running",
        signature=signature,
        client_date="2026-11-23",
        device=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        config=CONFIG,
        transforms=transforms,
        selected_records=len(metadata),
        selected_bursts=int(metadata.used_bursts.sum()),
        models={},
        references=REFERENCES,
        protocol="Train each architecture from random initialization; 2 learning rates x 3 seeds; class-weighted cross-entropy; Train-only normalization; epoch/LR/family selection on Validation; same original scene-disjoint partitions",
        adaptations=dict(
            common="Log-magnitude CSI (32 received bursts x 256 pooled tones) plus the same 72 Train-standardized CSI statistics for every neural classifier",
            CNN="Spectral mean/std across bursts; depthwise and residual 1D variants; GroupNorm and common classification head",
            TCN="Dilated residual temporal convs over 32 frequency bands",
            transformer="Time tokens in small/large vanilla models; classification heads replace forecasting heads in PatchTST/iTransformer-style adapters",
            ConvNeXtV2_Tiny="Published Tiny stage widths/depths and GRN, single CSI image channel, new shared head, random initialization rather than ImageNet pretraining",
            Mantis_2026="Official MantisV1 core architecture, 256-point mean/std CSI spectra as two univariate inputs; flatten two CLS vectors; no pretrained weights; optional Hub loading mixin omitted only",
        ),
        counts=metadata.groupby(["split", "people_count"])
        .size()
        .rename("records")
        .reset_index()
        .to_dict(orient="records"),
        baseline_wavesfm=baseline["models"]["wavesfm"],
        baseline_classical=ml["models"],
        warnings=[
            "Only the existing 32-burst-per-record CSI subset; not all approved bursts",
            "Test/Blind were inspected in previous experiments; this is an exploratory comparison",
            "No 0-person Blind examples: recall is not evaluable there",
            "Timing is GPU forward-only for one ensemble member, not full RF preprocessing or three-member deployment latency",
            "Custom CSI adapters are not claims of reproducing published benchmark scores",
            "All ten models start from random weights, including the Mantis architecture",
        ],
    )
    predictions = []
    best_key, best_states = None, None
    for name in NAMES:
        model_started = time.perf_counter()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        logdir = ROOT / "tensorboard" / "deep_learning" / name
        logdir.mkdir(parents=True, exist_ok=True)
        for old in logdir.glob("events.out.tfevents.*"):
            old.unlink()
        writer = SummaryWriter(str(logdir), flush_secs=10)
        writer.add_text("protocol", report["protocol"])
        writer.add_text("initialization", CONFIG["initialization"])
        candidates = []
        for lr in CONFIG["learning_rates"]:
            states, probabilities = [], []
            for seed in CONFIG["seeds"]:
                state, probability, loss = fit(
                    name, lr, seed, image, stats, labels, split, writer
                )
                states.append(state)
                probabilities.append(probability)
            probability = np.mean(probabilities, axis=0)
            metric = scores(truth[val], probability)
            loss = float(
                -np.log(
                    np.maximum(probability[np.arange(len(val)), truth[val]], 1e-12)
                ).mean()
            )
            candidates.append(dict(lr=lr, states=states, validation=metric, loss=loss))
            writer.add_scalar(
                f"selection/lr_{lr:g}/validation_balanced_accuracy",
                metric["balanced_accuracy"],
                0,
            )
            print(
                f"{name}: LR {lr:g} validation bacc={metric['balanced_accuracy']:.3f}",
                flush=True,
            )
        chosen = max(
            candidates,
            key=lambda item: (
                item["validation"]["balanced_accuracy"],
                item["validation"]["macro_f1"],
                -item["loss"],
                -item["lr"],
            ),
        )
        probabilities, seed_metrics = [], []
        parameters, delay = 0, None
        for state in chosen["states"]:
            model = build(name).cuda()
            model.load_state_dict(state["state"], strict=True)
            probability, _ = evaluate(
                model, name, image, stats, labels, np.arange(len(metadata))
            )
            probabilities.append(probability)
            seed_metrics.append(
                {
                    part: scores(truth[split == part], probability[split == part])[
                        "accuracy"
                    ]
                    for part in ("val", "test", "blind")
                }
            )
            if delay is None:
                parameters = sum(parameter.numel() for parameter in model.parameters())
                delay = latency(model, name, image, stats)
            del model
        probability = np.mean(probabilities, axis=0)
        item = dict(
            selected_lr=chosen["lr"],
            selected_epochs=[state["best_epoch"] for state in chosen["states"]],
            parameters_per_member=parameters,
            fp32_mb_per_member=parameters * 4 / 1e6,
            member_latency_ms=delay,
            seed_accuracies=seed_metrics,
            validation_candidates=[
                {key: value for key, value in candidate.items() if key != "states"}
                for candidate in candidates
            ],
        )
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            item[part] = scores(truth[mask], probability[mask])
            for metric in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "mae",
                "within_one",
            ):
                writer.add_scalar(f"final/{part}/{metric}", item[part][metric], 0)
            for people in range(4):
                if item[part]["support"][people]:
                    writer.add_scalar(
                        f"final/{part}/recall_{people}_people",
                        item[part]["recall"][people],
                        0,
                    )
            if part in ("test", "blind"):
                writer.add_figure(
                    f"final/{part}/confusion",
                    draw_confusion(
                        np.array(item[part]["confusion"]),
                        f"{name}: {part}; zero row may mean no support",
                    ),
                    global_step=0,
                    close=True,
                )
        mask = split == "blind"
        item["blind_routes"] = route_metrics(
            metadata.loc[mask].reset_index(drop=True), probability[mask]
        )
        item.update(
            training_seconds=round(time.perf_counter() - model_started, 2),
            peak_cuda_allocated_mb=round(
                torch.cuda.max_memory_allocated() / 1024**2, 1
            ),
        )
        for key in (
            "parameters_per_member",
            "member_latency_ms",
            "training_seconds",
            "peak_cuda_allocated_mb",
        ):
            writer.add_scalar("size_speed/" + key, item[key], 0)
        writer.flush()
        writer.close()
        report["models"][name] = item
        key = (
            item["val"]["balanced_accuracy"],
            item["val"]["macro_f1"],
            -chosen["loss"],
            -parameters,
        )
        if best_key is None or key > best_key:
            best_key, best_states = key, chosen["states"]
            report["selected_model"] = name
        for index, row in metadata.iterrows():
            predictions.append(
                dict(
                    model=name,
                    record_id=int(row.record_id),
                    scene_id=row.scene_id,
                    split=row.split,
                    actual=int(truth[index]),
                    predicted=int(probability[index].argmax()),
                    **{
                        f"p_{people}": float(probability[index, people])
                        for people in range(4)
                    },
                )
            )
        print(
            f"FINISHED {name}: params={parameters:,}, Test={item['test']['accuracy']:.3f}, Blind={item['blind']['accuracy']:.3f}, forward={delay:.2f}ms",
            flush=True,
        )
        del candidates, states, chosen
    with gzip.open(HERE / "best_model.pt.gz", "wb", compresslevel=3) as handle:
        torch.save(
            dict(
                name=report["selected_model"],
                seeds=best_states,
                transforms=transforms,
                config=CONFIG,
                source_zip_sha256=hashlib.sha256(sources.read_bytes()).hexdigest(),
            ),
            handle,
        )
    pd.DataFrame(predictions).to_csv(
        HERE / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    plot_report(report)
    if before != dataset_snapshot(PROJECT) or protected != {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in protected_files
    }:
        raise RuntimeError("Original dataset or previous experiment results changed")
    report.update(
        status="complete",
        original_dataset_unchanged=True,
        previous_results_unchanged=True,
        elapsed_seconds=round(time.perf_counter() - started, 2),
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("Selected by Validation:", report["selected_model"], flush=True)
    return report


if __name__ == "__main__":
    run()

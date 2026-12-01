from pathlib import Path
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
from counting import draw_confusion, new_head, route_metrics, scores, statistics
from csi_input import PROJECT, dataset_snapshot, digest, load_data
from foundation import load_state, transformer_blocks
import matplotlib.pyplot as plt


CONFIG = dict(
    seeds=[42, 43, 44],
    tail_lrs=[1e-5, 3e-5, 1e-4],
    head_lr=2e-4,
    weight_decay=0.01,
    batch_size=32,
    epochs=100,
    patience=20,
    trainable_block=7,
    train_final_norm=True,
    selection="validation balanced accuracy, macro-F1, then cross-entropy",
)


def frozen_prefix(channel, state, transforms):
    image = (
        torch.log(channel.abs().clamp_min(1e-12))
        - transforms["log_amplitude_train_mean"]
    ) / transforms["log_amplitude_train_std"]
    image = F.interpolate(
        image.unsqueeze(1), (224, 224), mode="bilinear", align_corners=False
    )
    prefix = "vis_patch_embed.0.proj"
    x = (
        F.conv2d(image, state[prefix + ".weight"], state[prefix + ".bias"], stride=16)
        .flatten(2)
        .transpose(1, 2)
    )
    x = torch.cat(
        [state["cls_token"].expand(len(x), -1, -1), x + state["vis_pos_embed"][:, 1:]],
        dim=1,
    )
    x = x * state["mod_ln_scale.vision"] + state["mod_ln_bias.vision"]
    for index in range(7):
        prefix = f"blocks.{index}"
        y = F.layer_norm(
            x,
            (256,),
            state[prefix + ".norm1.weight"],
            state[prefix + ".norm1.bias"],
            1e-5,
        )
        q, k, v = (
            F.linear(
                y, state[prefix + ".attn.qkv.weight"], state[prefix + ".attn.qkv.bias"]
            )
            .reshape(len(x), x.shape[1], 3, 8, 32)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape)
        x = x + F.linear(
            y, state[prefix + ".attn.proj.weight"], state[prefix + ".attn.proj.bias"]
        )
        y = F.layer_norm(
            x,
            (256,),
            state[prefix + ".norm2.weight"],
            state[prefix + ".norm2.bias"],
            1e-5,
        )
        y = F.gelu(
            F.linear(
                y, state[prefix + ".mlp.fc1.weight"], state[prefix + ".mlp.fc1.bias"]
            )
        )
        x = x + F.linear(
            y, state[prefix + ".mlp.fc2.weight"], state[prefix + ".mlp.fc2.bias"]
        )
    return x


class LastBlockCount(nn.Module):
    def __init__(self, pretrained, baseline, variant):
        super().__init__()
        self.variant = variant
        self.tail = nn.ParameterDict(
            {
                key.replace(".", "__"): nn.Parameter(value.clone())
                for key, value in pretrained.items()
                if key.startswith("blocks.7.") or key.startswith("norm.")
            }
        )
        self.head = new_head(baseline["input_width"])
        self.head.load_state_dict(baseline["state"], strict=True)
        self.register_buffer("mean", baseline["mean"].clone())
        self.register_buffer("scale", baseline["scale"].clone())

    def embedding(self, prefix):
        state = {
            key.replace("__", ".").replace("blocks.7.", "blocks.0."): value
            for key, value in self.tail.items()
        }
        return transformer_blocks(prefix, state)[:, 0]

    def forward(self, prefix, stats):
        embedding = self.embedding(prefix)
        features = (
            torch.cat([embedding, stats], dim=1)
            if self.variant == "embedding_plus_stats"
            else embedding
        )
        return self.head(((features - self.mean) / self.scale).clamp(-12, 12))


def evaluate(model, prefix, stats, labels, ids):
    model.eval()
    with torch.no_grad():
        logits = torch.cat(
            [
                model(prefix[batch], stats[batch])
                for batch in np.array_split(ids, max(1, int(np.ceil(len(ids) / 32))))
            ]
        )
        probability = logits.softmax(1).cpu().numpy()
        loss = float(F.cross_entropy(logits, labels[ids]))
    return probability, loss


def fit(pretrained, baseline, variant, prefix, stats, labels, split, lr, seed, writer):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = LastBlockCount(pretrained, baseline, variant).cuda()
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    truth = labels.cpu().numpy()
    weight = torch.as_tensor(
        len(train) / (4 * np.bincount(truth[train], minlength=4)),
        device="cuda",
        dtype=torch.float32,
    )
    optimizer = torch.optim.AdamW(
        [
            dict(params=model.tail.parameters(), lr=lr),
            dict(params=model.head.parameters(), lr=CONFIG["head_lr"]),
        ],
        weight_decay=CONFIG["weight_decay"],
    )
    initial_probability, initial_loss = evaluate(model, prefix, stats, labels, val)
    metric = scores(truth[val], initial_probability)
    best_key = (metric["balanced_accuracy"], metric["macro_f1"], -initial_loss)
    best_state = {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }
    best_epoch, stale = 0, 0
    tag = f"lr_{lr:g}/seed_{seed}"
    for epoch in range(1, CONFIG["epochs"] + 1):
        model.train()
        order, loss_total = np.random.permutation(train), 0.0
        for start in range(0, len(order), CONFIG["batch_size"]):
            batch = order[start : start + CONFIG["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(
                model(prefix[batch], stats[batch]), labels[batch], weight=weight
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += float(loss.detach()) * len(batch)
        probability, val_loss = evaluate(model, prefix, stats, labels, val)
        metric = scores(truth[val], probability)
        writer.add_scalar(tag + "/loss/train", loss_total / len(train), epoch)
        writer.add_scalar(tag + "/loss/validation", val_loss, epoch)
        for key in ("balanced_accuracy", "macro_f1"):
            writer.add_scalar(tag + "/validation/" + key, metric[key], epoch)
        writer.add_scalar(
            tag + "/validation/recall_2_people", metric["recall"][2], epoch
        )
        current = (metric["balanced_accuracy"], metric["macro_f1"], -val_loss)
        if current > best_key:
            best_key, best_epoch, stale = current, epoch, 0
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            stale += 1
        if epoch % 20 == 0:
            print(
                f"lr={lr:g} seed={seed} epoch={epoch} val_bacc={metric['balanced_accuracy']:.3f}",
                flush=True,
            )
        if stale >= CONFIG["patience"]:
            break
    model.load_state_dict(best_state, strict=True)
    val_probability, val_loss = evaluate(model, prefix, stats, labels, val)
    return (
        dict(state=best_state, best_epoch=best_epoch, seed=seed),
        val_probability,
        val_loss,
    )


def run(force=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Use the khj CUDA Python environment")
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    before = dataset_snapshot(PROJECT)
    baseline_files = [
        ROOT / name
        for name in (
            "results.json",
            "predictions.csv",
            "count_heads.pt",
            "data_cache.npz",
        )
    ]
    protected = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in baseline_files
    }
    signature = digest(
        dict(
            baseline=protected,
            config=CONFIG,
            source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            foundation=hashlib.sha256(
                (ROOT / "foundation.py").read_bytes()
            ).hexdigest(),
        )
    )
    report_path = HERE / "results.json"
    if not force and report_path.exists():
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            previous.get("status") == "complete"
            and previous.get("signature") == signature
        ):
            print("Loaded completed WavesFM fine-tuning", flush=True)
            return previous
    started = time.perf_counter()
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    if metadata.groupby("scene_id").split.nunique().max() != 1:
        raise ValueError("Scene split leakage")
    baseline_report = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    baseline_heads = torch.load(
        ROOT / "count_heads.pt", map_location="cpu", weights_only=True
    )
    variant = baseline_heads["models"]["wavesfm"]["variant"]
    baselines = {
        item["seed"]: item for item in baseline_heads["models"]["wavesfm"]["seeds"]
    }
    transforms = baseline_report["transforms"]
    pretrained = load_state("wavesfm", "cuda")
    ids = np.flatnonzero(valid)
    with torch.no_grad():
        prefix = torch.cat(
            [
                frozen_prefix(
                    torch.as_tensor(data["csi"][batch], device="cuda"),
                    pretrained,
                    transforms,
                )
                for batch in np.array_split(ids, int(np.ceil(len(ids) / 8)))
            ]
        )
    stats = torch.as_tensor(statistics(data)[valid], device="cuda")
    labels = torch.as_tensor(
        metadata.people_count.to_numpy(), dtype=torch.long, device="cuda"
    )
    truth, split = labels.cpu().numpy(), metadata.split.to_numpy()
    check_model = LastBlockCount(pretrained, baselines[42], variant).cuda().eval()
    with torch.no_grad():
        parity = float(
            (
                check_model.embedding(prefix[:8])
                - torch.as_tensor(data["embedding_wavesfm"][ids[:8]], device="cuda")
            )
            .abs()
            .max()
        )
    if parity > 3e-5:
        raise ValueError(f"Frozen-prefix reconstruction mismatch: {parity}")
    del check_model
    log_dir = ROOT / "tensorboard" / "wavesfm_finetune"
    log_dir.mkdir(parents=True, exist_ok=True)
    for event in log_dir.glob("events.out.tfevents.*"):
        event.unlink()
    writer = SummaryWriter(str(log_dir), flush_secs=10)
    writer.add_text(
        "protocol",
        "Train last encoder block and final norm plus warm-started count head; preceding seven blocks frozen. Epoch/LR selected only using Validation. Baseline Test/Blind had been inspected previously; follow-up comparison is exploratory.",
    )
    candidates = []
    val_ids = np.flatnonzero(split == "val")
    for lr in CONFIG["tail_lrs"]:
        states, probabilities = [], []
        for seed in CONFIG["seeds"]:
            state, probability, loss = fit(
                pretrained,
                baselines[seed],
                variant,
                prefix,
                stats,
                labels,
                split,
                lr,
                seed,
                writer,
            )
            states.append(state)
            probabilities.append(probability)
        probability = np.mean(probabilities, axis=0)
        validation = scores(truth[val_ids], probability)
        validation_loss = float(
            -np.log(
                np.maximum(probability[np.arange(len(val_ids)), truth[val_ids]], 1e-12)
            ).mean()
        )
        candidates.append(
            dict(
                lr=lr,
                states=states,
                validation=validation,
                validation_loss=validation_loss,
            )
        )
        writer.add_scalar(
            f"selection/lr_{lr:g}/validation_balanced_accuracy",
            validation["balanced_accuracy"],
            0,
        )
        print(
            f"LR candidate {lr:g}: validation balanced accuracy {validation['balanced_accuracy']:.3f}",
            flush=True,
        )
    selected = max(
        candidates,
        key=lambda c: (
            c["validation"]["balanced_accuracy"],
            c["validation"]["macro_f1"],
            -c["validation_loss"],
            -c["lr"],
        ),
    )
    all_probability, tail_changes = [], []
    for state in selected["states"]:
        model = LastBlockCount(pretrained, baselines[state["seed"]], variant).cuda()
        model.load_state_dict(state["state"], strict=True)
        probability, _ = evaluate(
            model, prefix, stats, labels, np.arange(len(metadata))
        )
        all_probability.append(probability)
        tail_changes.append(
            float(
                sum(
                    (parameter.detach() - pretrained[key.replace("__", ".")])
                    .square()
                    .sum()
                    for key, parameter in model.tail.items()
                ).sqrt()
            )
        )
    probability = np.mean(all_probability, axis=0)
    report = dict(
        status="complete",
        signature=signature,
        client_date="2026-11-23",
        device=torch.cuda.get_device_name(),
        config=CONFIG,
        protocol="Last encoder block 7, final norm, and classifier trained; first seven blocks frozen; three seeds; LR/epochs selected on Validation only; prior Test/Blind inspected, so follow-up comparison is exploratory",
        baseline_sha256=protected,
        selected_variant=variant,
        selected_lr=selected["lr"],
        selected_epochs=[s["best_epoch"] for s in selected["states"]],
        tail_weight_change_l2=tail_changes,
        prefix_parity_max_absolute=parity,
        selected_records=len(metadata),
        selected_bursts=int(metadata.used_bursts.sum()),
        validation_candidates=[
            {key: value for key, value in c.items() if key != "states"}
            for c in candidates
        ],
        baseline=baseline_report["models"]["wavesfm"],
        metrics={},
    )
    for part in ("train", "val", "test", "blind"):
        mask = split == part
        metric = scores(truth[mask], probability[mask])
        report["metrics"][part] = metric
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "mae", "within_one"):
            writer.add_scalar(f"final/{part}/{key}", metric[key], 0)
            writer.add_scalar(
                f"baseline/{part}/{key}", report["baseline"][part][key], 0
            )
        for people in range(4):
            if metric["support"][people]:
                writer.add_scalar(
                    f"final/{part}/recall_{people}_people", metric["recall"][people], 0
                )
        writer.add_figure(
            f"final/{part}/confusion",
            draw_confusion(
                np.array(metric["confusion"]), f"WavesFM fine-tuned: {part}"
            ),
            global_step=0,
            close=True,
        )
    blind = split == "blind"
    report["metrics"]["blind_routes"] = route_metrics(
        metadata.loc[blind].reset_index(drop=True), probability[blind]
    )
    writer.add_scalar(
        "final/blind_routes/accuracy", report["metrics"]["blind_routes"]["accuracy"], 0
    )
    writer.flush()
    writer.close()
    predictions = metadata[
        ["record_id", "record_key", "scene_id", "split", "block", "people_count"]
    ].copy()
    predictions["predicted"] = probability.argmax(1)
    for people in range(4):
        predictions[f"p_{people}"] = probability[:, people]
    predictions.to_csv(HERE / "predictions.csv", index=False, encoding="utf-8-sig")
    torch.save(
        dict(
            config=CONFIG,
            transforms=transforms,
            variant=variant,
            seeds=selected["states"],
            pretrained_sha256=hashlib.sha256(
                (ROOT / "models" / "wavesfm.pt").read_bytes()
            ).hexdigest(),
        ),
        HERE / "last_block.pt",
    )
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    for row, part in enumerate(("test", "blind")):
        for col, (title, result) in enumerate(
            (
                ("Frozen baseline", report["baseline"]),
                ("Last block fine-tuned", report["metrics"]),
            )
        ):
            matrix = np.array(result[part]["confusion"])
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
                title=f"{title} / {part}\nacc={result[part]['accuracy']:.1%}, bacc={result[part]['balanced_accuracy']:.1%}",
                xticks=range(4),
                yticks=range(4),
                xlabel="Predicted people",
                ylabel="True people",
            )
    fig.suptitle(
        "WavesFM: same scenes and CSI; validation-selected learning rate and epoch\nBlind has no zero-person examples; previously inspected holdouts"
    )
    fig.savefig(HERE / "comparison.png", dpi=160)
    plt.close(fig)
    if before != dataset_snapshot(PROJECT) or protected != {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in baseline_files
    }:
        raise RuntimeError("Original data or frozen baseline changed")
    report.update(
        original_dataset_unchanged=True,
        frozen_baseline_unchanged=True,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        gpu_peak_memory_mb=round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                part: report["metrics"][part]["accuracy"]
                for part in ("val", "test", "blind")
            }
        ),
        flush=True,
    )
    return report


if __name__ == "__main__":
    run()

from pathlib import Path
import gzip
import json
import sys
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from csi_input import load_data
from counting import scores
from models import build
from run_benchmark import CONFIG, evaluate, fit, inputs, latency


NAME = "UNet_CSI"


def run():
    if not torch.cuda.is_available():
        raise RuntimeError("Select the khj CUDA Python environment")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    started = time.perf_counter()
    data = load_data()
    metadata, image, stats, transforms = inputs(data)
    labels = torch.as_tensor(metadata.people_count.to_numpy(), device="cuda", dtype=torch.long)
    truth, split = labels.cpu().numpy(), metadata.split.to_numpy()
    val = np.flatnonzero(split == "val")
    logdir = HERE.parent / "tensorboard" / "deep_learning" / NAME
    logdir.mkdir(parents=True, exist_ok=True)
    for path in logdir.glob("events.out.tfevents.*"):
        path.unlink()
    writer = SummaryWriter(str(logdir), flush_secs=10)
    candidates = []
    for lr in CONFIG["learning_rates"]:
        states, probabilities = [], []
        for seed in CONFIG["seeds"]:
            state, probability, loss = fit(NAME, lr, seed, image, stats, labels, split, writer)
            states.append(state)
            probabilities.append(probability)
        probability = np.mean(probabilities, axis=0)
        metric = scores(truth[val], probability)
        loss = float(-np.log(np.maximum(probability[np.arange(len(val)), truth[val]], 1e-12)).mean())
        candidates.append(dict(lr=lr, states=states, validation=metric, loss=loss))
        writer.add_scalar(f"selection/lr_{lr:g}/validation_balanced_accuracy", metric["balanced_accuracy"], 0)
    chosen = max(candidates, key=lambda x: (x["validation"]["balanced_accuracy"], x["validation"]["macro_f1"], -x["loss"], -x["lr"]))
    probabilities, parameters, delay = [], 0, None
    for state in chosen["states"]:
        model = build(NAME).cuda()
        model.load_state_dict(state["state"], strict=True)
        probability, _ = evaluate(model, NAME, image, stats, labels, np.arange(len(metadata)))
        probabilities.append(probability)
        if delay is None:
            parameters = sum(p.numel() for p in model.parameters())
            delay = latency(model, NAME, image, stats)
        del model
    probability = np.mean(probabilities, axis=0)
    report = dict(
        status="complete", name=NAME,
        input="Train-standardized log-magnitude CSI image: 32 bursts x 256 tones; 72 CSI statistics branch",
        architecture="Three-level 2D U-Net encoder-decoder with skip connections; global pooled decoder representation for four-person-count classification",
        selected_lr=chosen["lr"], selected_epochs=[x["best_epoch"] for x in chosen["states"]],
        validation_candidates=[{k: v for k, v in x.items() if k != "states"} for x in candidates],
        parameters_per_member=parameters, member_latency_ms=delay,
        training_seconds=round(time.perf_counter() - started, 2), transforms=transforms,
    )
    for part in ("train", "val", "test", "blind"):
        mask = split == part
        report[part] = scores(truth[mask], probability[mask])
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "mae", "within_one"):
            writer.add_scalar(f"final/{part}/{key}", report[part][key], 0)
    writer.flush()
    writer.close()
    with gzip.open(HERE / "unet_model.pt.gz", "wb", compresslevel=3) as handle:
        torch.save(dict(name=NAME, seeds=chosen["states"], transforms=transforms), handle)
    metadata = metadata.assign(predicted=probability.argmax(axis=1))
    for index in range(4):
        metadata[f"p_{index}"] = probability[:, index]
    metadata.to_csv(HERE / "unet_predictions.csv", index=False, encoding="utf-8-sig")
    (HERE / "unet_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({part: report[part]["accuracy"] for part in ("val", "test", "blind")}, ensure_ascii=False))
    return report


if __name__ == "__main__":
    run()

from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.tensorboard import SummaryWriter

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path.insert(0, str(PEOPLE))
sys.path.insert(0, str(PEOPLE / "deep_learning"))
sys.path.insert(0, str(PROJECT / "preprocessing" / "05_csi_comparison"))
from csi_input import load_data
from deep_learning.models import NAMES
from position_estimation.run_all import labels, metric, train_deep, zone_coordinates
from run_all_burst import scene_features


def make_binned_log_amplitude(cache, metadata):
    all_meta = json.loads(str(cache["metadata"]))
    key_to_row = {str(row["record_key"]): i for i, row in enumerate(all_meta)}
    csi, offsets, seconds = cache["csi"], cache["offsets"], cache["seconds"]
    output = np.zeros((len(metadata), 32, 256), dtype=np.float32)
    used = np.zeros(len(metadata), dtype=np.int16)
    for i, row in enumerate(metadata.itertuples()):
        j = key_to_row[str(row.record_key)]
        lo, hi = offsets[j:j + 2]
        signal = csi[lo:hi]
        if not len(signal):
            continue
        order = np.argsort(seconds[lo:hi], kind="stable")
        log_amp = np.log(np.maximum(np.abs(signal[order]), 1e-12))
        bins = np.array_split(log_amp, 32)
        profile = np.stack([part.mean(axis=0) for part in bins])
        output[i] = profile.astype(np.float32)
        used[i] = 32
    return output, used


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    baseline_data = load_data()
    baseline_metadata = baseline_data["metadata"].copy().reset_index(drop=True)
    valid = baseline_metadata.status.eq("ok").to_numpy()
    metadata = baseline_metadata.loc[valid].reset_index(drop=True)
    split = metadata.split.to_numpy()
    people_count = metadata.people_count.to_numpy(dtype=int)
    target, points, zone_points = labels(metadata)
    coordinates = zone_coordinates(zone_points, split == "train")

    cache = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    binned_log, used = make_binned_log_amplitude(cache, baseline_metadata)
    train = (baseline_metadata.status.eq("ok") & baseline_metadata.split.eq("train")).to_numpy()
    valid = baseline_metadata.status.eq("ok").to_numpy()
    image_mean = float(binned_log[train].mean())
    image_std = max(float(binned_log[train].std()), 1e-6)
    image_np = np.clip((binned_log[valid] - image_mean) / image_std, -12, 12).astype(np.float32)
    all_stats, _ = scene_features(cache["csi"], cache["offsets"])
    stats_np = all_stats[valid]
    stats_mean = stats_np[baseline_metadata.loc[valid, "split"].eq("train").to_numpy()].mean(axis=0)
    stats_std = np.maximum(stats_np[baseline_metadata.loc[valid, "split"].eq("train").to_numpy()].std(axis=0), 1e-5)
    stats_np = np.clip((stats_np - stats_mean) / stats_std, -12, 12).astype(np.float32)
    image = torch.as_tensor(image_np[:, None], device="cuda")
    stats = torch.as_tensor(stats_np, device="cuda")
    transforms = dict(
        image_log_mean=image_mean, image_log_std=image_std,
        stats_mean=stats_mean.tolist(), stats_std=stats_std.tolist(),
        image="mean log-amplitude over all accepted bursts within each of 32 chronological equal-count bins",
        statistics="72-feature scene summary over all accepted burst CSI, including measured phase-difference statistic",
    )

    previous = json.loads((PEOPLE / "position_estimation" / "results.json").read_text(encoding="utf-8"))
    names = list(NAMES) + ["UNet_CSI"]
    results, predictions = {}, {}
    logdir = HERE / "deep_location_tensorboard"
    logdir.mkdir(parents=True, exist_ok=True)
    for event in logdir.glob("events.out.tfevents.*"):
        event.unlink()
    writer = SummaryWriter(str(logdir), flush_secs=10)
    writer.add_text("input", "All approved bursts; time-ordered 32 equal-count bins; per-bin mean log-amplitude; one scene-level occupancy target")
    for name in names:
        baseline = previous["models"][name]
        rate = float(baseline["rate"])
        probability, training = train_deep(
            name, rate, image, stats, target, split, points, people_count, coordinates, writer
        )
        metrics = {}
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            metrics[part] = metric(probability[mask], target[mask], points[mask], people_count[mask], coordinates)
            writer.add_scalar(f"{name}/all_burst/final/{part}_distance_m", metrics[part]["mean_distance_m"], 0)
        results[name] = dict(rate=rate, validation_epochs=training["epochs"], validation=metrics["val"], metrics=metrics)
        predictions[name] = probability
        print(f"{name}: val {metrics['val']['mean_distance_m']:.3f}m; test {metrics['test']['mean_distance_m']:.3f}m; blind {metrics['blind']['mean_distance_m']:.3f}m", flush=True)
    writer.flush()
    writer.close()

    selected = min(names, key=lambda name: (
        results[name]["validation"]["mean_distance_m"],
        -results[name]["validation"]["within_0_5m"],
        -results[name]["validation"]["exact_zone_set"],
    ))
    comparison = []
    for name in names:
        old = previous["models"][name]
        row = dict(model=name, rate=results[name]["rate"], validation_epochs=results[name]["validation_epochs"])
        for part in ("validation", "test", "blind"):
            new_part = results[name]["metrics"]["val" if part == "validation" else part]
            old_part = old[part]
            row[f"{part}_before_distance_m"] = old_part["mean_distance_m"]
            row[f"{part}_after_distance_m"] = new_part["mean_distance_m"]
            row[f"{part}_delta_m"] = new_part["mean_distance_m"] - old_part["mean_distance_m"]
            row[f"{part}_before_within_1m"] = old_part["within_1_0m"]
            row[f"{part}_after_within_1m"] = new_part["within_1_0m"]
            row[f"{part}_before_exact_zones"] = old_part["exact_zone_set"]
            row[f"{part}_after_exact_zones"] = new_part["exact_zone_set"]
        comparison.append(row)
    blind_rows = []
    blind_indices = np.flatnonzero(split == "blind")
    probability = predictions[selected]
    for idx in blind_indices:
        count = int(people_count[idx])
        zones = np.argsort(-probability[idx])[:count]
        blind_rows.append(dict(
            scene_id=metadata.iloc[idx].scene_id, people_count=count,
            true_zones=",".join(str(int(x + 1)) for x in np.flatnonzero(target[idx])),
            predicted_zones=",".join(str(int(x + 1)) for x in zones),
            zone_scores=",".join(f"{probability[idx, x]:.4f}" for x in zones),
        ))
    report = dict(
        status="complete", input="all approved burst CSI; time-ordered 32 equal-count bins; within-bin mean log amplitude",
        input_bursts=int(len(cache["csi"])), scenes=int(len(metadata)),
        model_names=names, selected_by_validation=selected, selected_baseline_rate=results[selected]["rate"],
        selection_protocol="lowest validation mean matched Euclidean position error, tie-break higher <=0.5m then exact zone set; baseline learning rates frozen from previous validation; Blind not used for tuning",
        transforms=transforms, max_gpu_memory_mb=float(torch.cuda.max_memory_allocated() / 1024**2),
        models=results, comparisons=comparison, elapsed_seconds=round(time.perf_counter() - started, 1),
    )
    np.savez_compressed(
        HERE / "deep_location_probabilities.npz",
        **predictions,
        record_key=metadata.record_key.astype(str).to_numpy(),
        split=metadata.split.astype(str).to_numpy(),
    )
    (HERE / "deep_location_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(comparison).to_csv(HERE / "deep_location_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(blind_rows).to_csv(HERE / "deep_location_blind_predictions.csv", index=False, encoding="utf-8-sig")
    write_report(report, previous)
    print(json.dumps({"selected": selected, "old_validation": previous["models"][selected]["validation"], "new_validation": results[selected]["metrics"]["val"], "old_test": previous["models"][selected]["test"], "new_test": results[selected]["metrics"]["test"], "old_blind": previous["models"][selected]["blind"], "new_blind": results[selected]["metrics"]["blind"], "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False, indent=2), flush=True)


def write_report(report, previous):
    rows = []
    for name in report["model_names"]:
        old, new = previous["models"][name], report["models"][name]["metrics"]
        rows.append(f"| {name} | {old['validation']['mean_distance_m']:.3f} | {new['val']['mean_distance_m']:.3f} | {old['test']['mean_distance_m']:.3f} | {new['test']['mean_distance_m']:.3f} | {old['blind']['mean_distance_m']:.3f} | {new['blind']['mean_distance_m']:.3f} | {old['blind']['within_1_0m']:.1%} | {new['blind']['within_1_0m']:.1%} |")
    name = report["selected_by_validation"]
    old, new = previous["models"][name], report["models"][name]["metrics"]
    text = f"""# 딥러닝 위치 추정: 전체 버스트 시간구간 입력

입력은 승인된 모든 CSI를 시간순으로 정렬하고 32개 동일 버스트 수 구간으로 묶은 뒤, 각 구간의 log-amplitude 평균으로 만들었습니다. 11개 신경망의 구조와 learning rate는 기존 위치 실험에서 Validation으로 고른 설정을 사용했습니다. 각 모델은 같은 3개 seed로 재학습했고 Blind는 선택이나 조정에 사용하지 않았습니다. 위치 평가는 기존과 동일하게 실제 인원 수 K개 구역을 뽑고 계획 좌표까지의 최소 매칭 거리를 계산했습니다.

| 모델 | 전 Val(m) | 후 Val(m) | 전 Test(m) | 후 Test(m) | 전 Blind(m) | 후 Blind(m) | 전 Blind 1m 이내 | 후 Blind 1m 이내 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Validation에서 선택된 모델은 **{name}**입니다. 평균 거리는 Validation {old['validation']['mean_distance_m']:.3f}m → {new['val']['mean_distance_m']:.3f}m, Test {old['test']['mean_distance_m']:.3f}m → {new['test']['mean_distance_m']:.3f}m, Blind {old['blind']['mean_distance_m']:.3f}m → {new['blind']['mean_distance_m']:.3f}m입니다. Blind RMSE는 {old['blind']['rmse_m']:.3f}m → {new['blind']['rmse_m']:.3f}m, 정확한 구역 집합 비율은 {old['blind']['exact_zone_set']:.1%} → {new['blind']['exact_zone_set']:.1%}입니다.

이전 위치 결과는 프로젝트의 다른 평가에서 이미 확인한 Blind 데이터를 사용했습니다. 또한 레이블은 측정 위치가 아닌 계획 좌표입니다.
"""
    (HERE / "DEEP_LOCATION_REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

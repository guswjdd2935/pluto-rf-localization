from pathlib import Path
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path.insert(0, str(PEOPLE))
sys.path.insert(0, str(HERE))
from csi_input import load_data
from foundation import extract_features
from position_estimation.run_all import labels, metric, train_head, zone_coordinates
from run_all_burst import scene_features
from run_deep_location import make_binned_log_amplitude


SEEDS = (42, 43, 44)


def make_phase_aligned_complex(cache, metadata):
    all_meta = json.loads(str(cache["metadata"]))
    key_to_row = {str(row["record_key"]): i for i, row in enumerate(all_meta)}
    csi, offsets, seconds = cache["csi"], cache["offsets"], cache["seconds"]
    output = np.zeros((len(metadata), 32, 256), dtype=np.complex64)
    used = np.zeros(len(metadata), dtype=np.int16)
    for i, row in enumerate(metadata.itertuples()):
        j = key_to_row[str(row.record_key)]
        lo, hi = offsets[j:j + 2]
        value = csi[lo:hi]
        if not len(value):
            continue
        order = np.argsort(seconds[lo:hi], kind="stable")
        value = value[order]
        for bin_index, indexes in enumerate(np.array_split(np.arange(len(value)), 32)):
            group = value[indexes]
            phase = np.angle(group.mean(axis=-1, keepdims=True))
            output[i, bin_index] = (group * np.exp(-1j * phase)).mean(axis=0)
        used[i] = 32
    return output, used


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required")
    torch.set_num_threads(4)
    torch.cuda.empty_cache()
    start = time.perf_counter()
    old_data = load_data()
    old_metadata = old_data["metadata"].copy().reset_index(drop=True)
    valid = old_metadata.status.eq("ok").to_numpy()
    metadata = old_metadata.loc[valid].reset_index(drop=True)
    split = metadata.split.to_numpy()
    people_count = metadata.people_count.to_numpy(dtype=int)
    target, points, zone_points = labels(metadata)
    coordinates = zone_coordinates(zone_points, split == "train")

    cache = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    profile, used = make_binned_log_amplitude(cache, old_metadata)
    csi_inputs = {
        "amplitude_mean": np.exp(np.clip(profile, -80, 40)).astype(np.complex64),
        "phase_aligned_complex_mean": make_phase_aligned_complex(cache, old_metadata)[0],
    }
    model_metadata = old_metadata.copy()
    model_metadata["used_bursts"] = used
    embeddings, embedding_transforms = {}, {}
    for input_name, csi in csi_inputs.items():
        extracted, transforms = extract_features({"csi": csi, "metadata": model_metadata}, device="cuda", batch_size=4)
        for name, value in extracted.items():
            embeddings[f"{input_name}_{name}"] = value
        embedding_transforms[input_name] = transforms
    all_stats, _ = scene_features(cache["csi"], cache["offsets"])
    stats = all_stats[valid]
    np.savez_compressed(
        HERE / "foundation_all_burst_embeddings.npz",
        **{name: value for name, value in embeddings.items()},
        stats=all_stats,
        transform_amplitude_mean=np.array(embedding_transforms["amplitude_mean"]["log_amplitude_train_mean"]),
        transform_amplitude_std=np.array(embedding_transforms["amplitude_mean"]["log_amplitude_train_std"]),
        transform_phase_mean=np.array(embedding_transforms["phase_aligned_complex_mean"]["log_amplitude_train_mean"]),
        transform_phase_std=np.array(embedding_transforms["phase_aligned_complex_mean"]["log_amplitude_train_std"]),
    )

    baseline = json.loads((PEOPLE / "position_estimation" / "results.json").read_text(encoding="utf-8"))
    output, comparisons, blind_predictions, probability_outputs = {}, [], {}, {}
    for name in ("wavesfm", "lwm", "wifo"):
        best = None
        candidate_results = {}
        for input_name in ("amplitude_mean", "phase_aligned_complex_mean"):
            embedding = embeddings[f"{input_name}_{name}"][valid]
            variants = {"embedding": embedding, "embedding_plus_all_burst_stats": np.c_[embedding, stats]}
            for variant, values in variants.items():
                probabilities, epochs = [], []
                for seed in SEEDS:
                    probability, state = train_head(values, target, split, seed)
                    probabilities.append(probability)
                    epochs.append(int(state["epoch"]))
                mean_probability = np.mean(probabilities, axis=0)
                probability_outputs[f"{name}__{input_name}__{variant}"] = mean_probability
                val_mask = split == "val"
                validation = metric(mean_probability[val_mask], target[val_mask], points[val_mask], people_count[val_mask], coordinates)
                key = (-validation["mean_distance_m"], validation["within_0_5m"], validation["exact_zone_set"])
                candidate = dict(input=input_name, variant=variant, epochs=epochs, validation=validation, metrics={})
                for part in ("train", "val", "test", "blind"):
                    mask = split == part
                    candidate["metrics"][part] = metric(mean_probability[mask], target[mask], points[mask], people_count[mask], coordinates)
                candidate_results[f"{input_name}/{variant}"] = candidate
                if best is None or key > best["key"]:
                    best = dict(key=key, input=input_name, variant=variant, probability=mean_probability, validation=validation, epochs=epochs)
        model_metrics = {}
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            model_metrics[part] = metric(best["probability"][mask], target[mask], points[mask], people_count[mask], coordinates)
        baseline_metrics = baseline["models"][name]
        output[name] = dict(input=best["input"], variant=best["variant"], epochs=best["epochs"], validation=model_metrics["val"], metrics=model_metrics, candidates=candidate_results)
        for part in ("validation", "test", "blind"):
            new_metric = model_metrics["val" if part == "validation" else part]
            old_metric = baseline_metrics[part]
            comparisons.append(dict(
                model=name, selected_input=best["input"], selected_variant=best["variant"], split=part,
                before_mean_distance_m=old_metric["mean_distance_m"], after_mean_distance_m=new_metric["mean_distance_m"],
                distance_delta_m=new_metric["mean_distance_m"] - old_metric["mean_distance_m"],
                before_within_0_5m=old_metric["within_0_5m"], after_within_0_5m=new_metric["within_0_5m"],
                before_within_1_0m=old_metric["within_1_0m"], after_within_1_0m=new_metric["within_1_0m"],
                before_exact_zone_set=old_metric["exact_zone_set"], after_exact_zone_set=new_metric["exact_zone_set"],
            ))
        mean_probability = best["probability"]
        rows = []
        for index in np.flatnonzero(split == "blind"):
            count = people_count[index]
            zones = np.argsort(-mean_probability[index])[:count]
            rows.append(dict(
                scene_id=metadata.iloc[index].scene_id,
                people_count=int(count),
                true_zones=",".join(str(int(x + 1)) for x in np.flatnonzero(target[index])),
                predicted_zones=",".join(str(int(x + 1)) for x in zones),
                scores=",".join(f"{mean_probability[index, x]:.4f}" for x in zones),
            ))
        blind_predictions[name] = rows
        print(f"{name}: {best['input']} + {best['variant']}; val {model_metrics['val']['mean_distance_m']:.3f}m; test {model_metrics['test']['mean_distance_m']:.3f}m; blind {model_metrics['blind']['mean_distance_m']:.3f}m", flush=True)

    selected = min(output, key=lambda name: (
        output[name]["validation"]["mean_distance_m"],
        -output[name]["validation"]["within_0_5m"],
        -output[name]["validation"]["exact_zone_set"],
    ))
    report = dict(
        status="complete", foundation_models=list(output),
        input="All approved bursts; compared magnitude-only mean-log-amplitude bins and common-phase-aligned complex CSI means; optional all-burst CSI statistics are concatenated to embeddings",
        supervised_head="Train-only 128-unit MLP, 9 zone occupancy logits; 3 seeds; validation selects embedding-only versus embedding+statistics",
        location_protocol="Known true people count selects top-K predicted zones; minimum one-to-one distance to planned positions",
        selected_by_validation=selected, models=output,
        baseline_models={name: {part: baseline["models"][name][part] for part in ("validation", "test", "blind")} for name in output},
        comparisons=comparisons, blind_predictions=blind_predictions,
        elapsed_seconds=round(time.perf_counter() - start, 1),
    )
    (HERE / "foundation_location_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(
        HERE / "foundation_location_probabilities.npz",
        **probability_outputs,
        record_key=metadata.record_key.astype(str).to_numpy(),
        split=metadata.split.astype(str).to_numpy(),
    )
    pd.DataFrame(comparisons).to_csv(HERE / "foundation_location_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([row | {"model": name} for name, rows in blind_predictions.items() for row in rows]).to_csv(HERE / "foundation_location_blind_predictions.csv", index=False, encoding="utf-8-sig")
    write_report(report)
    print(json.dumps({"selected": selected, "models": {name: {part: output[name]["metrics"][part] for part in ("val", "test", "blind")} for name in output}}, ensure_ascii=False, indent=2), flush=True)


def write_report(report):
    rows = []
    candidate_rows = []
    for name, result in report["models"].items():
        old, new = report["baseline_models"][name], result["metrics"]
        rows.append(f"| {name} | {result['input']} / {result['variant']} | {old['validation']['mean_distance_m']:.3f} | {new['val']['mean_distance_m']:.3f} | {old['test']['mean_distance_m']:.3f} | {new['test']['mean_distance_m']:.3f} | {old['blind']['mean_distance_m']:.3f} | {new['blind']['mean_distance_m']:.3f} | {old['blind']['within_1_0m']:.1%} | {new['blind']['within_1_0m']:.1%} |")
        for candidate, values in result["candidates"].items():
            candidate_rows.append(f"| {name} | {candidate} | {values['metrics']['val']['mean_distance_m']:.3f} | {values['metrics']['test']['mean_distance_m']:.3f} | {values['metrics']['blind']['mean_distance_m']:.3f} |")
    selected = report["selected_by_validation"]
    result = report["models"][selected]
    text = f"""# RF 파운데이션 모델 위치 추정

저장된 WavesFM, LWM, WiFo 가중치를 고정한 채 전체 승인 버스트의 시간구간 CSI 입력으로 embedding을 추출했습니다. 각 embedding에 대해 `embedding`과 `embedding + all-burst CSI statistics` 두 입력을 비교했고, Train만으로 9개 구역 multi-label MLP를 학습했습니다. 입력 변형은 Validation 위치 거리로 골랐으며, Test/Blind는 선택에 쓰지 않았습니다.

위치 지표는 기존과 같이 실제 인원 수 K개 구역을 선택하고, Train에서 계산한 구역 중심 좌표와 계획 위치 사이의 최소 일대일 거리를 평가합니다.

| 사전학습 모델 | Validation 선택 입력 | 전 Val(m) | 후 Val(m) | 전 Test(m) | 후 Test(m) | 전 Blind(m) | 후 Blind(m) | 전 Blind 1m 이내 | 후 Blind 1m 이내 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## 비교한 12개 입력 조합

각 모델에서 두 표현 방식과 embedding 단독/통계 결합을 모두 평가했습니다. 선택은 Validation 거리 기준이며 아래 Test/Blind 열은 선택 후에 확인한 참고값입니다.

| 모델 | 입력 / 특징 | Validation 거리(m) | Test 거리(m) | Blind 거리(m) |
|---|---|---:|---:|---:|
{chr(10).join(candidate_rows)}

Validation에서 선택된 파운데이션 모델은 **{selected} / {result['input']} / {result['variant']}**입니다. 전체 승인 CSI 사용 후 Blind 평균 거리는 {report['baseline_models'][selected]['blind']['mean_distance_m']:.3f}m → {result['metrics']['blind']['mean_distance_m']:.3f}m입니다.

기존 파운데이션 모델도 같은 Blind 세트에서 이전 평가를 했으므로, 이 비교를 독립적인 신규 벤치마크로 해석하면 안 됩니다. 좌표 레이블은 실측 위치가 아닌 계획 좌표입니다.
"""
    (HERE / "FOUNDATION_LOCATION_REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

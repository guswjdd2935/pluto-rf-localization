from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path.insert(0, str(PEOPLE))
from machine_learning.classify import candidates
from position_estimation.run_all import labels, metric, probability_from_models, zone_coordinates
from run_count_variants import binned_features


def features(csi, offsets):
    statistics, spectra = [], []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        channel = csi[lo:hi]
        if not len(channel):
            statistics.append(np.zeros(72, dtype=np.float32))
            spectra.append(np.zeros(512, dtype=np.float32))
            continue
        amplitude = np.maximum(np.abs(channel), 1e-12)
        log = np.log(amplitude)
        mean = log.mean(axis=0).reshape(32, 8).mean(axis=1)
        std = log.std(axis=0).reshape(32, 8).mean(axis=1)
        basic = np.r_[
            np.quantile(log, [0.1, 0.5, 0.9]), log.mean(), log.std(),
            amplitude.std() / max(float(amplitude.mean()), 1e-12),
            np.mean(np.abs(np.diff(channel[:, :128], axis=1))) / max(float(amplitude.mean()), 1e-12),
            np.mean(np.abs(np.angle(channel[:, 1:128] * np.conj(channel[:, :127])))),
        ]
        statistics.append(np.r_[basic, mean, std])
        q25, median, q75 = np.quantile(log, [0.25, 0.5, 0.75], axis=0)
        spectra.append(np.r_[median, q75 - q25])
    statistics = np.asarray(statistics, dtype=np.float32)
    spectra = np.asarray(spectra, dtype=np.float32)
    return {"power": statistics[:, :8], "statistics": statistics, "spectrum": np.c_[statistics, spectra]}


def main():
    bundle = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    csi = bundle["csi"]
    offsets = bundle["offsets"]
    metadata = pd.DataFrame(json.loads(str(bundle["metadata"])))
    valid = metadata.used_bursts.to_numpy() > 0
    metadata = metadata.loc[valid].reset_index(drop=True)
    split = metadata.split.to_numpy()
    people_count = metadata.people_count.to_numpy(dtype=int)
    features_by_name = {key: value[valid] for key, value in features(csi, offsets).items()}
    target, points, zone_points = labels(metadata)
    coordinates = zone_coordinates(zone_points, split == "train")
    val = split == "val"
    feature_variants = {
        "all_burst_pool": {k: v[valid] for k, v in features(csi, offsets).items()},
        "timebin_median": binned_features(bundle, metadata, "timebin_median"),
        "timebin_mean": binned_features(bundle, metadata, "timebin_mean"),
    }
    baseline = json.loads((PEOPLE / "position_estimation" / "results.json").read_text(encoding="utf-8"))
    output, candidate_log, probability_outputs = {}, [], {}
    all_candidates = list(candidates())
    with threadpool_limits(4):
        for family in ("SVM", "RandomForest", "ExtraTrees", "LogisticRegression"):
            best = None
            for preprocessing, feature_sets in feature_variants.items():
                for feature_name, values in feature_sets.items():
                    for candidate_family, parameters, estimator in all_candidates:
                        if candidate_family != family:
                            continue
                        models = []
                        for zone in range(9):
                            model = clone(estimator).fit(values[split == "train"], target[split == "train", zone])
                            models.append(model)
                        probability = probability_from_models(models, values)
                        validation = metric(probability[val], target[val], points[val], people_count[val], coordinates)
                        key = (-validation["mean_distance_m"], validation["within_0_5m"], validation["exact_zone_set"])
                        candidate_log.append(dict(family=family, preprocessing=preprocessing, feature=feature_name, parameters=parameters, validation=validation))
                        if best is None or key > best["key"]:
                            best = dict(key=key, preprocessing=preprocessing, feature=feature_name, parameters=parameters, models=models, probability=probability, validation=validation)
            result = dict(preprocessing=best["preprocessing"], feature=best["feature"], parameters=best["parameters"], validation=best["validation"], metrics={})
            for part in ("train", "val", "test", "blind"):
                mask = split == part
                result["metrics"][part] = metric(best["probability"][mask], target[mask], points[mask], people_count[mask], coordinates)
            output[family] = result
            probability_outputs[family] = best["probability"]
            print(f"{family}: val mean distance {result['validation']['mean_distance_m']:.3f} m ({best['feature']})", flush=True)

    chosen = min(output, key=lambda family: (output[family]["validation"]["mean_distance_m"], -output[family]["validation"]["within_0_5m"], -output[family]["validation"]["exact_zone_set"]))
    comparison = []
    for family, result in output.items():
        old = baseline["models"][family]
        row = dict(model=family, feature=result["feature"])
        for part in ("validation", "test", "blind"):
            old_metric = old[part]
            new_metric = result["metrics"]["val" if part == "validation" else part]
            row[f"{part}_before_distance_m"] = old_metric["mean_distance_m"]
            row[f"{part}_after_distance_m"] = new_metric["mean_distance_m"]
            row[f"{part}_delta_m"] = new_metric["mean_distance_m"] - old_metric["mean_distance_m"]
            row[f"{part}_before_within_0_5m"] = old_metric["within_0_5m"]
            row[f"{part}_after_within_0_5m"] = new_metric["within_0_5m"]
            row[f"{part}_before_exact_zones"] = old_metric["exact_zone_set"]
            row[f"{part}_after_exact_zones"] = new_metric["exact_zone_set"]
        comparison.append(row)

    # Save blind scene predictions for the model chosen by Validation only.
    feature_name = output[chosen]["feature"]
    preprocessing = output[chosen]["preprocessing"]
    values = feature_variants[preprocessing][feature_name]
    # Refit the selected Validation configuration, then emit per-zone ranking and coordinates.
    estimator = next(clone(e) for f, p, e in all_candidates if f == chosen and p == output[chosen]["parameters"])
    models = [clone(estimator).fit(values[split == "train"], target[split == "train", z]) for z in range(9)]
    probability = probability_from_models(models, values)
    blind_rows = []
    for idx in np.flatnonzero(split == "blind"):
        count = int(people_count[idx])
        selected = np.argsort(-probability[idx])[:count]
        scene = json.loads((PROJECT / "dataset" / metadata.iloc[idx].record_key / "scene.json").read_text(encoding="utf-8"))
        actual = scene["planned_positions_m"]
        blind_rows.append(dict(
            scene_id=metadata.iloc[idx].scene_id, people_count=count,
            actual_zones=",".join(str(x["zone"]) for x in actual),
            predicted_zones=",".join(str(int(x + 1)) for x in selected),
            predicted_zone_scores=",".join(f"{probability[idx, x]:.4f}" for x in selected),
        ))
    pd.DataFrame(comparison).to_csv(HERE / "all_burst_location_comparison.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(
        HERE / "classical_location_probabilities.npz",
        **probability_outputs,
        record_key=metadata.record_key.astype(str).to_numpy(),
        split=metadata.split.astype(str).to_numpy(),
    )
    pd.DataFrame(blind_rows).to_csv(HERE / "all_burst_location_blind_predictions.csv", index=False, encoding="utf-8-sig")
    report = dict(
        status="complete", method="All approved bursts; per-scene median/quantile CSI feature pooling; existing 9-zone top-K location protocol",
        input_csi_bursts=int(len(csi)), scenes=int(len(metadata)), blind_scene_count=int(np.sum(split == "blind")),
        coordinates_source="planned_positions_m; Train-only zone-centroid coordinates",
        model_selection="feature and hyperparameters selected by Validation scene-level matched Euclidean distance; Blind not used for selection",
        selected_model=chosen, selected_feature=output[chosen]["feature"],
        selected_preprocessing=output[chosen]["preprocessing"],
        all_burst_models=output, baseline_models={k: {s: baseline["models"][k][s] for s in ("validation", "test", "blind")} for k in output},
        comparison=comparison, candidates_evaluated=len(candidate_log),
    )
    (HERE / "all_burst_location_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(report)
    print(json.dumps({"selected": chosen, "feature": output[chosen]["feature"], "validation": output[chosen]["validation"], "test": output[chosen]["metrics"]["test"], "blind": output[chosen]["metrics"]["blind"]}, ensure_ascii=False, indent=2), flush=True)


def write_report(report):
    lines = []
    for family, result in report["all_burst_models"].items():
        old = report["baseline_models"][family]
        blind = result["metrics"]["blind"]
        lines.append(
            f"| {family} | {result['preprocessing']} / {result['feature']} | {old['blind']['mean_distance_m']:.3f} | {blind['mean_distance_m']:.3f} | "
            f"{blind['mean_distance_m']-old['blind']['mean_distance_m']:+.3f} | {old['blind']['within_1_0m']:.1%} | "
            f"{blind['within_1_0m']:.1%} | {old['blind']['exact_zone_set']:.1%} | {blind['exact_zone_set']:.1%} |"
        )
    family = report["selected_model"]
    new = report["all_burst_models"][family]["metrics"]
    old = report["baseline_models"][family]
    text = f"""# 전체 버스트 CSI 위치 추정 비교

기존 position estimation의 9구역, Train/Validation/Test/Blind 분할, Train에서 계산한 구역 중심, 실제 인원 수만큼 상위 구역을 선택하는 규칙을 유지했습니다. 위치 오류는 예측 구역 중심과 `planned_positions_m` 좌표의 최소 일대일 매칭 유클리드 거리로 계산했습니다. 0명 장면은 위치가 없어 거리 평균에서 제외됩니다.

## Blind 결과

| 모델 | 특징 | 전 평균 거리(m) | 후 평균 거리(m) | 변화(m) | 전 1m 이내 | 후 1m 이내 | 전 구역 조합 정확도 | 후 구역 조합 정확도 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(lines)}

Validation에서 선택된 모델은 **{family} / {report['all_burst_models'][family]['preprocessing']} / {report['all_burst_models'][family]['feature']}**입니다. 이 모델의 Validation 평균 거리는 {old['validation']['mean_distance_m']:.3f}m → {new['val']['mean_distance_m']:.3f}m, Test는 {old['test']['mean_distance_m']:.3f}m → {new['test']['mean_distance_m']:.3f}m, Blind는 {old['blind']['mean_distance_m']:.3f}m → {new['blind']['mean_distance_m']:.3f}m입니다.

Blind 위치 평가는 {new['blind']['scenes']}개 비어 있지 않은 장면, {new['blind']['people']}명 위치에 대한 것입니다. `all_burst_location_blind_predictions.csv`에 Blind별 실제/예측 구역을 저장했습니다. 좌표 라벨은 실측 위치가 아니라 운영자가 확인한 계획 좌표입니다.
"""
    (HERE / "ALL_BURST_LOCATION_REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

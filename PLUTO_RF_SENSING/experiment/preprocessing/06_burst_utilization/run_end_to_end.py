from pathlib import Path
import itertools
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path.insert(0, str(PEOPLE))
sys.path.insert(0, str(HERE))
from csi_input import load_data
from machine_learning.classify import feature_sets, candidates
from position_estimation.run_all import labels, metric, probability_from_models, zone_coordinates
from run_count_variants import binned_features


def estimator_for(family, parameters, candidates_list):
    return next(clone(model) for name, params, model in candidates_list if name == family and params == parameters)


def end_to_end(count_probability, zone_probability, true_people, true_points, coordinates, indexes):
    true_position_distances, missed, extras, matched, total_true, total_pred = [], 0, 0, 0, 0, 0
    count_true, count_pred = [], []
    for i in indexes:
        pred_count = int(count_probability[i].argmax())
        truth_count = int(true_people[i])
        count_true.append(truth_count)
        count_pred.append(pred_count)
        predicted_zones = np.argsort(-zone_probability[i])[:pred_count]
        predicted_xy = coordinates[predicted_zones]
        true_xy = true_points[i, :truth_count]
        total_true += truth_count
        total_pred += pred_count
        missed += max(0, truth_count - pred_count)
        extras += max(0, pred_count - truth_count)
        if truth_count and pred_count:
            cost = np.linalg.norm(predicted_xy[:, None, :] - true_xy[None, :, :], axis=2)
            pred_indices, true_indices = linear_sum_assignment(cost)
            distances = cost[pred_indices, true_indices]
            true_position_distances.extend(distances.tolist())
            matched += len(distances)
    count_true = np.asarray(count_true, dtype=int)
    count_pred = np.asarray(count_pred, dtype=int)
    distance = np.asarray(true_position_distances, dtype=float)
    return dict(
        scenes=len(indexes), count_accuracy=float(np.mean(count_true == count_pred)),
        count_within_one=float(np.mean(np.abs(count_true - count_pred) <= 1)),
        count_mae=float(np.mean(np.abs(count_true - count_pred))),
        true_people=int(total_true), predicted_people=int(total_pred),
        matched_positions=int(matched), missing_positions=int(missed), extra_positions=int(extras),
        person_position_coverage=float(matched / total_true) if total_true else None,
        mean_matched_distance_m=float(distance.mean()) if len(distance) else None,
        median_matched_distance_m=float(np.median(distance)) if len(distance) else None,
        rmse_matched_distance_m=float(np.sqrt(np.mean(distance ** 2))) if len(distance) else None,
        matched_within_0_5m=float(np.mean(distance <= .5)) if len(distance) else None,
        matched_within_1_0m=float(np.mean(distance <= 1.0)) if len(distance) else None,
    )


def main():
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    split = metadata.split.to_numpy()
    people = metadata.people_count.to_numpy(dtype=int)
    count_features_base = {k: v[valid] for k, v in feature_sets(data).items()}
    count_bundle = joblib.load(PEOPLE / "machine_learning" / "models.joblib")
    old_count_summary = json.loads((PEOPLE / "machine_learning" / "results.json").read_text(encoding="utf-8"))
    new_count_summary = json.loads((HERE / "count_preprocessing_results.json").read_text(encoding="utf-8"))
    new_count_family = new_count_summary["selected_family"]
    new_count_method = new_count_summary["selected_method"]
    cache = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    count_features_new = binned_features(cache, metadata, new_count_method)

    all_candidates = list(candidates())
    old_count_family = old_count_summary["selected_family"]
    old_count_spec = count_bundle["models"][old_count_family]
    old_count = clone(old_count_spec["estimator"]).fit(
        count_features_base[old_count_spec["features"]][split == "train"], people[split == "train"]
    )
    old_count_probability = old_count.predict_proba(count_features_base[old_count_spec["features"]])
    new_count_spec = count_bundle["models"][new_count_family]
    new_count = clone(new_count_spec["estimator"]).fit(
        count_features_new[new_count_spec["features"]][split == "train"], people[split == "train"]
    )
    new_count_probability = new_count.predict_proba(count_features_new[new_count_spec["features"]])

    target, points, zone_points = labels(metadata)
    coordinates = zone_coordinates(zone_points, split == "train")
    baseline_position = json.loads((PEOPLE / "position_estimation" / "results.json").read_text(encoding="utf-8"))
    old_pos_family = min(
        (f for f in baseline_position["models"] if baseline_position["models"][f]["family"] == "classical"),
        key=lambda f: baseline_position["models"][f]["validation"]["mean_distance_m"],
    )
    old_pos_spec = baseline_position["models"][old_pos_family]
    base_features = {k: v[valid] for k, v in feature_sets(data).items()}
    old_pos_estimator = estimator_for(old_pos_family, old_pos_spec["parameters"], all_candidates)
    old_pos_models = [clone(old_pos_estimator).fit(base_features[old_pos_spec["feature"]][split == "train"], target[split == "train", z]) for z in range(9)]
    old_zone_probability = probability_from_models(old_pos_models, base_features[old_pos_spec["feature"]])

    new_pos_summary = json.loads((HERE / "all_burst_location_results.json").read_text(encoding="utf-8"))
    new_pos_family = new_pos_summary["selected_model"]
    new_pos_spec = new_pos_summary["all_burst_models"][new_pos_family]
    from run_location import features as pooled_features
    variants = {
        "all_burst_pool": {k: v[valid] for k, v in pooled_features(cache["csi"], cache["offsets"]).items()},
        "timebin_median": binned_features(cache, metadata, "timebin_median"),
        "timebin_mean": binned_features(cache, metadata, "timebin_mean"),
    }
    new_pos_features = variants[new_pos_spec["preprocessing"]][new_pos_spec["feature"]]
    new_pos_estimator = estimator_for(new_pos_family, new_pos_spec["parameters"], all_candidates)
    new_pos_models = [clone(new_pos_estimator).fit(new_pos_features[split == "train"], target[split == "train", z]) for z in range(9)]
    new_zone_probability = probability_from_models(new_pos_models, new_pos_features)

    result = {
        "baseline": {"count_model": old_count_family, "count_input": "existing uniformly selected 32 bursts", "position_model": old_pos_family, "position_input": "existing 32-burst CSI cache", "splits": {}},
        "new": {"count_model": new_count_family, "count_preprocessing": new_count_method, "count_feature": new_count_spec["features"], "position_model": new_pos_family, "position_preprocessing": new_pos_spec["preprocessing"], "position_feature": new_pos_spec["feature"], "splits": {}},
        "protocol": "count predicts K; location model ranks nine zones and emits predicted K zones; Hungarian assignment matches predicted zone centroids to planned person coordinates. Missing/extra positions are reported separately.",
    }
    for part in ("val", "test", "blind"):
        indexes = np.flatnonzero(split == part)
        result["baseline"]["splits"][part] = end_to_end(old_count_probability, old_zone_probability, people, points, coordinates, indexes)
        result["new"]["splits"][part] = end_to_end(new_count_probability, new_zone_probability, people, points, coordinates, indexes)
    (HERE / "end_to_end_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(result)
    print(json.dumps({"baseline_blind": result["baseline"]["splits"]["blind"], "new_blind": result["new"]["splits"]["blind"]}, ensure_ascii=False, indent=2), flush=True)


def write_report(result):
    rows = []
    for part in ("test", "blind"):
        before, after = result["baseline"]["splits"][part], result["new"]["splits"][part]
        rows.append(f"| {part} | {before['count_accuracy']:.1%} | {after['count_accuracy']:.1%} | {before['mean_matched_distance_m']:.3f} | {after['mean_matched_distance_m']:.3f} | {before['person_position_coverage']:.1%} | {after['person_position_coverage']:.1%} | {before['missing_positions']} | {after['missing_positions']} | {before['extra_positions']} | {after['extra_positions']} |")
    text = f"""# 인원 수 예측과 위치 추정 연결 평가

이 평가는 각 장면의 인원 수를 먼저 예측하고, 9개 구역 점수 중 예측 인원 수 K개를 위치로 선택합니다. 선택 구역의 Train-only 중심 좌표와 계획 위치를 Hungarian 최소거리 매칭합니다. 위치 누락/과다를 별도로 세고, 거리 평균은 실제 사람과 짝지어진 예측 위치만 대상으로 합니다.

- 기존 pipeline: {result['baseline']['count_model']} + 기존 32버스트 입력; 위치 {result['baseline']['position_model']} + 기존 CSI 입력.
- 새 pipeline: count {result['new']['count_model']} / {result['new']['count_preprocessing']} / {result['new']['count_feature']}; 위치 {result['new']['position_model']} / {result['new']['position_preprocessing']} / {result['new']['position_feature']}.
- 모델/전처리 선택은 Validation 결과에서 했습니다. Blind는 최종 비교에만 사용했습니다.

| split | 전 count 정확도 | 후 count 정확도 | 전 매칭거리(m) | 후 매칭거리(m) | 전 위치 coverage | 후 위치 coverage | 전 누락 위치 | 후 누락 위치 | 전 과다 위치 | 후 과다 위치 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

매칭 거리만 보면 전체 오차를 설명하지 못하므로 coverage와 누락/과다 위치 수를 함께 봐야 합니다. 이 end-to-end 지표는 예측 인원 수 오류의 영향을 포함합니다. 별도 위치 보고서의 oracle-count 거리 지표는 실제 K를 사용해 위치 분류만 평가합니다.
"""
    (HERE / "END_TO_END_REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

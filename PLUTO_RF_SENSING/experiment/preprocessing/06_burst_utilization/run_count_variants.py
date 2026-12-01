from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path.insert(0, str(PEOPLE))
from csi_input import load_data
from counting import scores
from machine_learning.classify import feature_sets


def profile_features(profile):
    # profile is 32 temporal bins by 256 log-amplitude tones.
    amplitude = np.exp(np.clip(profile, -80, 40))
    basic = np.r_[
        np.quantile(profile, [0.1, 0.5, 0.9]), profile.mean(), profile.std(),
        amplitude.std() / max(float(amplitude.mean()), 1e-12),
        np.mean(np.abs(np.diff(amplitude[:, :128], axis=1))) / max(float(amplitude.mean()), 1e-12),
        0.0,
    ]
    spectral_mean = profile.mean(axis=0).reshape(32, 8).mean(axis=1)
    spectral_std = profile.std(axis=0).reshape(32, 8).mean(axis=1)
    q25, median, q75 = np.quantile(profile, [0.25, 0.5, 0.75], axis=0)
    return np.r_[basic, spectral_mean, spectral_std], np.r_[median, q75 - q25]


def binned_features(cache, metadata, method):
    csi, offsets, seconds = cache["csi"], cache["offsets"], cache["seconds"]
    keys = metadata.record_key.astype(str).tolist()
    rows = {str(row["record_key"]): i for i, row in enumerate(json.loads(str(cache["metadata"]))) }
    output = {"power": [], "statistics": [], "spectrum": []}
    for key in keys:
        index = rows[key]
        lo, hi = offsets[index:index + 2]
        value = csi[lo:hi]
        time = seconds[lo:hi]
        if not len(value):
            stat, spec = np.zeros(72), np.zeros(512)
        else:
            order = np.argsort(time, kind="stable")
            log = np.log(np.maximum(np.abs(value[order]), 1e-12))
            bins = np.array_split(log, 32)
            if method == "timebin_mean":
                profile = np.stack([part.mean(axis=0) for part in bins])
            else:
                profile = np.stack([np.median(part, axis=0) for part in bins])
            stat, spec = profile_features(profile)
        output["power"].append(stat[:8])
        output["statistics"].append(stat)
        output["spectrum"].append(np.r_[stat, spec])
    return {key: np.asarray(value, dtype=np.float32) for key, value in output.items()}


def main():
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    labels = metadata.people_count.to_numpy(dtype=int)
    split = metadata.split.to_numpy()
    baseline_features = {k: v[valid] for k, v in feature_sets(data).items()}
    cache = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    methods = {
        "uniform_32_baseline": baseline_features,
        "all_burst_pool": None,
        "timebin_median": binned_features(cache, metadata, "timebin_median"),
        "timebin_mean": binned_features(cache, metadata, "timebin_mean"),
    }
    rows_cache = {str(row["record_key"]): i for i, row in enumerate(json.loads(str(cache["metadata"]))) }
    csi, offsets = cache["csi"], cache["offsets"]
    pool_rows = {"power": [], "statistics": [], "spectrum": []}
    from run_all_burst import scene_features
    all_stats, all_spectrum = scene_features(csi, offsets)
    valid_burst = np.array([rows_cache[key] for key in metadata.record_key.astype(str)])
    all_stats, all_spectrum = all_stats[valid_burst], all_spectrum[valid_burst]
    methods["all_burst_pool"] = {
        "power": all_stats[:, :8], "statistics": all_stats,
        "spectrum": np.c_[all_stats, all_spectrum],
    }
    family_bundle = joblib.load(PEOPLE / "machine_learning" / "models.joblib")
    original_results = json.loads((PEOPLE / "machine_learning" / "results.json").read_text(encoding="utf-8"))
    outcome = {}
    comparison = []
    with threadpool_limits(4):
        for family, saved in family_bundle["models"].items():
            feature_name = saved["features"]
            best = None
            for method, sets in methods.items():
                values = sets[feature_name]
                estimator = clone(saved["estimator"])
                estimator.fit(values[split == "train"], labels[split == "train"])
                probability = estimator.predict_proba(values)
                val_mask = split == "val"
                metric = scores(labels[val_mask], probability[val_mask])
                key = (metric["balanced_accuracy"], metric["macro_f1"], -metric["mae"])
                if best is None or key > best["key"]:
                    best = dict(key=key, method=method, metric=metric, estimator=estimator, probability=probability)
            metrics = {}
            for part in ("train", "val", "test", "blind"):
                mask = split == part
                metrics[part] = scores(labels[mask], best["probability"][mask])
            outcome[family] = dict(feature_set=feature_name, selected_method=best["method"], metrics=metrics)
            for part in ("val", "test", "blind"):
                before = original_results["models"][family][part]
                after = metrics[part]
                comparison.append(dict(
                    model=family, selected_method=best["method"], split=part,
                    before_accuracy=before["accuracy"], after_accuracy=after["accuracy"],
                    before_within_one=before["within_one"], after_within_one=after["within_one"],
                    before_mae=before["mae"], after_mae=after["mae"],
                    before_balanced_accuracy=before["balanced_accuracy"], after_balanced_accuracy=after["balanced_accuracy"],
                ))
            print(f"{family}: Validation-selected {best['method']} ({metrics['val']['accuracy']:.1%}, ±1 {metrics['val']['within_one']:.1%}, MAE {metrics['val']['mae']:.3f})", flush=True)
    chosen_family = max(outcome, key=lambda f: (
        outcome[f]["metrics"]["val"]["balanced_accuracy"],
        outcome[f]["metrics"]["val"]["macro_f1"],
        -outcome[f]["metrics"]["val"]["mae"],
    ))
    result = dict(
        status="complete", method_definitions={
            "uniform_32_baseline": "existing uniformly selected approved bursts and original feature pipeline",
            "all_burst_pool": "all approved bursts summarized by scene statistics and per-tone median/IQR",
            "timebin_median": "all bursts sorted by timestamp and split into 32 equal-count temporal bins; per-tone log-amplitude median per bin",
            "timebin_mean": "same 32 temporal bins, per-tone mean log-amplitude per bin",
        },
        selection="Per-family preprocessing and overall family selected by Validation balanced accuracy, then macro-F1, then lower MAE; Test and Blind held out",
        selected_family=chosen_family, selected_method=outcome[chosen_family]["selected_method"],
        models=outcome, comparisons=comparison,
    )
    (HERE / "count_preprocessing_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(comparison).to_csv(HERE / "count_preprocessing_comparison.csv", index=False, encoding="utf-8-sig")
    write_report(result, original_results)
    print(json.dumps({"selected_family": chosen_family, "selected_method": outcome[chosen_family]["selected_method"], "validation": outcome[chosen_family]["metrics"]["val"], "test": outcome[chosen_family]["metrics"]["test"], "blind": outcome[chosen_family]["metrics"]["blind"]}, ensure_ascii=False, indent=2), flush=True)


def write_report(result, baseline):
    rows = []
    for family, model in result["models"].items():
        old, new = baseline["models"][family]["blind"], model["metrics"]["blind"]
        rows.append(f"| {family} | {model['selected_method']} | {old['accuracy']:.1%} | {new['accuracy']:.1%} | {old['within_one']:.1%} | {new['within_one']:.1%} | {old['mae']:.3f} | {new['mae']:.3f} |")
    family = result["selected_family"]
    new = result["models"][family]["metrics"]
    old = baseline["models"][family]
    text = f"""# 인원 수 추정: 버스트 전처리 비교

전처리 후보는 기존 균등 32개, 모든 버스트 장면 요약, 모든 버스트 시간구간 중앙값, 시간구간 평균입니다. 분류기와 그 설정은 기존 Validation에서 선택된 family별 설정으로 고정했습니다. 전처리/분류기 선택은 Validation에서 했으며 Test와 Blind는 마지막 비교로만 사용했습니다.

## Blind 성능

| 모델 | Validation에서 선택한 전처리 | 전 정확도 | 후 정확도 | 전 ±1명 | 후 ±1명 | 전 MAE | 후 MAE |
|---|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

Validation 기준으로 고른 조합은 **{family} / {result['models'][family]['selected_method']}**입니다. 이 조합의 Validation 정확도는 {old['val']['accuracy']:.1%} → {new['val']['accuracy']:.1%}, Test는 {old['test']['accuracy']:.1%} → {new['test']['accuracy']:.1%}, Blind는 {old['blind']['accuracy']:.1%} → {new['blind']['accuracy']:.1%}입니다. ±1명 비율과 MAE도 결과 JSON/CSV에 기록했습니다.
"""
    (HERE / "COUNT_PREPROCESSING_REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

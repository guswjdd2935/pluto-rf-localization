from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
PREPROCESSING = PROJECT / "preprocessing"
sys.path.insert(0, str(PEOPLE))
sys.path.insert(0, str(PREPROCESSING / "05_csi_comparison"))
sys.path.insert(0, str(PREPROCESSING / "04_cfo_comparison"))
from csi_experiment import dataset_snapshot, index_records, load_reference, project_channel
from csi_estimators import DEFAULT_CSI_METHOD, estimate_csi
from cfo_methods import Context, joint_profile


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_record(record, selected):
    with threadpool_limits(1):
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        raw = np.load(Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False)
        timing = pd.read_csv(Path(record["folder"]) / "timing.csv").set_index("iq_index")
        channels, indices, frequencies, seconds, failures = [], [], [], [], 0
        for row in selected:
            try:
                context = Context(
                    raw[int(row["iq_index"])], reference,
                    int(row["window_start"]), int(row["preamble_start"]), project_channel,
                )
                frequency = joint_profile(context)
                observed = context.received(frequency, np.arange(14)) / reference.known
                channel = estimate_csi(observed)
                pooled = np.concatenate([
                    np.array([part.mean() for part in np.array_split(band, 128)])
                    for band in (channel[:636], channel[636:])
                ])
                if pooled.shape != (256,) or not np.isfinite(pooled).all():
                    failures += 1
                    continue
                channels.append(pooled.astype(np.complex64))
                indices.append(int(row["iq_index"]))
                frequencies.append(float(frequency))
                seconds.append(float(timing.loc[int(row["iq_index"]), "keep_return_relative_ms"]) / 1000)
            except Exception:
                failures += 1
        raw._mmap.close()
        metadata = {k: record[k] for k in ("record_id", "record_key", "scene_id", "split", "block", "people_count")}
        metadata.update(available_bursts=len(selected), used_bursts=len(channels), failed_bursts=failures)
        return metadata, channels, indices, frequencies, seconds


def metrics(y, probability):
    pred = probability.argmax(axis=1)
    confusion = np.zeros((4, 4), dtype=int)
    np.add.at(confusion, (y.astype(int), pred.astype(int)), 1)
    recall = np.divide(confusion.diagonal(), confusion.sum(axis=1), out=np.zeros(4), where=confusion.sum(axis=1) > 0)
    precision = np.divide(confusion.diagonal(), confusion.sum(axis=0), out=np.zeros(4), where=confusion.sum(axis=0) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(4), where=precision + recall > 0)
    return dict(
        records=len(y), accuracy=float(np.mean(pred == y)),
        balanced_accuracy=float(recall.mean()), macro_f1=float(f1.mean()),
        mae=float(np.mean(np.abs(pred - y))), within_one=float(np.mean(np.abs(pred - y) <= 1)),
        recall=recall.tolist(), confusion=confusion.tolist(),
    )


def scene_features(csi, offsets):
    stats, spectra = [], []
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        channel = csi[lo:hi]
        if not len(channel):
            stats.append(np.zeros(72, dtype=np.float32))
            spectra.append(np.zeros(512, dtype=np.float32))
            continue
        amplitude = np.maximum(np.abs(channel), 1e-12)
        log = np.log(amplitude)
        spectral_mean = log.mean(axis=0).reshape(32, 8).mean(axis=1)
        spectral_std = log.std(axis=0).reshape(32, 8).mean(axis=1)
        base = np.r_[
            np.quantile(log, [0.1, 0.5, 0.9]), log.mean(), log.std(),
            amplitude.std() / max(float(amplitude.mean()), 1e-12),
            np.mean(np.abs(np.diff(channel[:, :128], axis=1))) / max(float(amplitude.mean()), 1e-12),
            np.mean(np.abs(np.angle(channel[:, 1:128] * np.conj(channel[:, :127])))),
        ]
        stats.append(np.r_[base, spectral_mean, spectral_std])
        q25, median, q75 = np.quantile(log, [0.25, 0.5, 0.75], axis=0)
        spectra.append(np.r_[median, q75 - q25])
    return np.asarray(stats, dtype=np.float32), np.asarray(spectra, dtype=np.float32)


def main(workers=12):
    if DEFAULT_CSI_METHOD != "pdp_lmmse":
        raise RuntimeError("The established CSI estimator must remain PDP-LMMSE")
    started = time.perf_counter()
    base = PREPROCESSING / "03_ofdm_assisted" / "full_results.csv"
    summary = json.loads(base.with_name("full_summary.json").read_text(encoding="utf-8"))
    base_hash = sha256(base)
    if base_hash != summary["adoption"]["results_sha256"]:
        raise RuntimeError("Frozen approved detection results do not match their hash")
    extension = PEOPLE / "detection_extension.csv"
    extension_hash = sha256(extension)
    ext_summary = json.loads((PEOPLE / "detection_extension_summary.json").read_text(encoding="utf-8"))
    if extension_hash != ext_summary["extension_sha256"]:
        raise RuntimeError("Detection extension does not match its recorded hash")
    before = dataset_snapshot(PROJECT)
    records = index_records(PROJECT)
    accepted = pd.concat([
        pd.read_csv(base, low_memory=False), pd.read_csv(extension, low_memory=False)
    ], ignore_index=True)
    accepted = accepted[(accepted.kind == "signal") & accepted.preamble_supported.fillna(False).astype(bool)]
    keys = {r["record_key"] for r in records}
    accepted = accepted[accepted.record_key.isin(keys)]
    groups = {str(k): g.sort_values("iq_index").to_dict(orient="records") for k, g in accepted.groupby("record_key")}
    if sum(map(len, groups.values())) != 84550:
        raise RuntimeError("Unexpected approved-burst count; expected 84,550")

    by_record = [None] * len(records)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(extract_record, record, groups.get(record["record_key"], [])) for record in records]
        for done, future in enumerate(as_completed(futures), 1):
            item = future.result()
            by_record[item[0]["record_id"]] = item
            if done % 16 == 0 or done == len(records):
                used = sum(len(x[1]) for x in by_record if x is not None)
                print(f"all CSI {done}/{len(records)} records; {used:,}/84,550 bursts; {time.perf_counter()-started:.0f}s", flush=True)

    metadata, offsets, channels, indices, frequencies, seconds = [], [0], [], [], [], []
    for item in by_record:
        row, values, iq, cfo, sec = item
        metadata.append(row)
        channels.extend(values)
        indices.extend(iq)
        frequencies.extend(cfo)
        seconds.extend(sec)
        offsets.append(len(channels))
    metadata = pd.DataFrame(metadata)
    channels = np.asarray(channels, dtype=np.complex64)
    offsets = np.asarray(offsets, dtype=np.int64)
    if before != dataset_snapshot(PROJECT) or base_hash != sha256(base) or extension_hash != sha256(extension):
        raise RuntimeError("Dataset or frozen detection results changed during processing")
    cache_path = HERE / "all_burst_csi.npz"
    np.savez_compressed(
        cache_path, csi=channels, offsets=offsets, iq_index=np.asarray(indices, dtype=np.int32),
        cfo_hz=np.asarray(frequencies, dtype=np.float32), seconds=np.asarray(seconds, dtype=np.float32),
        metadata=np.array(metadata.to_json(orient="records")),
        detection_sha256=np.array(base_hash), extension_sha256=np.array(extension_hash),
    )

    stats, spectrum = scene_features(channels, offsets)
    valid = metadata.used_bursts.to_numpy() > 0
    metadata = metadata.loc[valid].reset_index(drop=True)
    stats, spectrum = stats[valid], spectrum[valid]
    split = metadata.split.to_numpy()
    y = metadata.people_count.to_numpy(dtype=int)
    features = {"power": stats[:, :8], "statistics": stats, "spectrum": np.concatenate([stats, spectrum], axis=1)}
    bundle = joblib.load(PEOPLE / "machine_learning" / "models.joblib")
    old_results = json.loads((PEOPLE / "machine_learning" / "results.json").read_text(encoding="utf-8"))
    new_results = {}
    rows = []
    for family, saved in bundle["models"].items():
        name = saved["features"]
        estimator = clone(saved["estimator"])
        estimator.fit(features[name][split == "train"], y[split == "train"])
        probability = estimator.predict_proba(features[name])
        new_results[family] = {"feature_set": name, "parameters": saved["parameters"], "metrics": {}}
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            metric = metrics(y[mask], probability[mask])
            new_results[family]["metrics"][part] = metric
            previous = old_results["models"][family][part]
            rows.append(dict(
                model=family, feature_set=name, split=part, bursts_per_scene="all approved",
                before_accuracy=previous["accuracy"], after_accuracy=metric["accuracy"],
                accuracy_delta=metric["accuracy"] - previous["accuracy"],
                before_within_one=previous["within_one"], after_within_one=metric["within_one"],
                within_one_delta=metric["within_one"] - previous["within_one"],
                before_mae=previous["mae"], after_mae=metric["mae"], mae_delta=metric["mae"] - previous["mae"],
            ))
        print(f"evaluated {family} ({name})", flush=True)
    comparison = pd.DataFrame(rows)
    comparison.to_csv(HERE / "all_burst_comparison.csv", index=False, encoding="utf-8-sig")
    report = dict(
        status="complete", baseline="32 uniformly selected approved bursts/scene; existing results.json",
        new_input="all approved bursts independently CFO-corrected and PDP-LMMSE estimated; scene-level robust statistics",
        scenes_total=len(records), scenes_evaluated=len(metadata), accepted_bursts=int(len(channels)),
        csi_estimates=int(len(channels)), csi_failures=int(sum(x[0]["failed_bursts"] for x in by_record)),
        mean_used_bursts_per_scene=float(metadata.used_bursts.mean()),
        selected_baseline_model=bundle["selected_family"], baseline_approved_sha256=base_hash,
        extension_sha256=extension_hash, results=new_results,
    )
    (HERE / "all_burst_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_comparison(comparison, report, cache_path.stat().st_size)
    print(f"Saved {cache_path.stat().st_size/1e6:.1f} MB packed CSI; elapsed {time.perf_counter()-started:.1f}s", flush=True)


def write_comparison(frame, report, cache_mb):
    rows = []
    for family in report["results"]:
        old = json.loads((PEOPLE / "machine_learning" / "results.json").read_text(encoding="utf-8"))["models"][family]["blind"]
        new = report["results"][family]["metrics"]["blind"]
        rows.append(f"| {family} | {old['accuracy']:.1%} | {new['accuracy']:.1%} | {new['accuracy']-old['accuracy']:+.1%} | {old['within_one']:.1%} | {new['within_one']:.1%} | {new['within_one']-old['within_one']:+.1%} | {old['mae']:.3f} | {new['mae']:.3f} |")
    selected = report["selected_baseline_model"]
    selected_row = frame[(frame.model == selected) & (frame.split == "blind")].iloc[0]
    selected_val = frame[(frame.model == selected) & (frame.split == "val")].iloc[0]
    test_rows = []
    for family in report["results"]:
        old = json.loads((PEOPLE / "machine_learning" / "results.json").read_text(encoding="utf-8"))["models"][family]["test"]
        new = report["results"][family]["metrics"]["test"]
        test_rows.append(f"| {family} | {old['accuracy']:.1%} | {new['accuracy']:.1%} | {new['accuracy']-old['accuracy']:+.1%} | {old['within_one']:.1%} | {new['within_one']:.1%} | {new['within_one']-old['within_one']:+.1%} | {old['mae']:.3f} | {new['mae']:.3f} |")
    text = f"""# 전체 승인 버스트 CSI 전후 비교

기존 `{selected}`를 포함한 4개 고전 ML 분류기의 설정과 특징 집합을 고정해 비교했습니다. 새로운 모델의 학습에는 Train만 사용했고, 기존 장면 단위 Train/Validation/Test/Blind split을 유지했습니다. 모델/특징 선택은 다시 하지 않았습니다.

## 입력량

- 기존: 장면당 최대 32개 버스트; 총 14,784개 CSI.
- 신규: 승인된 버스트를 모두 개별 처리; {report['csi_estimates']:,}개 CSI / {report['scenes_evaluated']}개 평가 장면, 장면당 평균 {report['mean_used_bursts_per_scene']:.1f}개.
- CSI 추정 실패: {report['csi_failures']:,}개. 새 압축 CSI 캐시: {cache_mb/1e6:.1f} MB.
- 기준은 현재 승인 목록으로 고정했습니다. 낮은 신뢰도의 미승인 버스트는 추가하지 않았습니다.

## Blind 성능

| 모델 | 전 정확도 | 후 정확도 | 차이 | 전 ±1 | 후 ±1 | 차이 | 전 MAE | 후 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Test 성능

| 모델 | 전 정확도 | 후 정확도 | 차이 | 전 ±1 | 후 ±1 | 차이 | 전 MAE | 후 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(test_rows)}

선택된 기존 모델 **{selected}**의 Blind 정확도 변화는 {selected_row.before_accuracy:.1%} → {selected_row.after_accuracy:.1%} ({selected_row.accuracy_delta:+.1%}p), ±1명 이내는 {selected_row.before_within_one:.1%} → {selected_row.after_within_one:.1%} ({selected_row.within_one_delta:+.1%}p), MAE는 {selected_row.before_mae:.3f} → {selected_row.after_mae:.3f} ({selected_row.mae_delta:+.3f})입니다.

다만 같은 **{selected}**의 Validation 정확도는 {selected_val.before_accuracy:.1%} → {selected_val.after_accuracy:.1%} ({selected_val.accuracy_delta:+.1%}p)로 하락했습니다. Blind만 오른 결과라 개선이 일관적이라고 볼 수 없습니다. 새 방식의 모델 선택을 다시 하려면 Validation 결과만으로 선택한 뒤 Blind 결과는 최종 확인으로 남겨야 합니다.

정확도만으로 결론 내리지 않도록 ±1명 이내 비율과 MAE를 같이 봅니다. 모든 버스트를 쓴 입력은 더 많은 시간 관측을 포함하지만 scene-level median/quantile 요약으로 시간 순서 세부는 줄어듭니다. 이번 비교는 재학습한 기존 ML 계열에 대한 결과이며 딥러닝 입력 형태까지 검증한 것은 아닙니다.

## 생성 파일

- `all_burst_csi.npz`: 장면 offsets와 모든 추정 CSI, burst 시각/CFO
- `all_burst_results.json`: 분할별 모델 지표 및 입력량
- `all_burst_comparison.csv`: 전후 지표 표

기존 CSI 캐시와 모델 결과 파일은 수정하지 않았습니다.
"""
    (HERE / "ALL_BURST_REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BASE = PROJECT / "preprocessing" / "03_ofdm_assisted" / "full_results.csv"
EXTENSION = PROJECT / "people_count" / "detection_extension.csv"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    base = pd.read_csv(BASE, low_memory=False)
    extension = pd.read_csv(EXTENSION, low_memory=False)
    signal = pd.concat(
        [base[base.kind == "signal"], extension[extension.kind == "signal"]],
        ignore_index=True,
    )
    current = json.loads(
        (PROJECT / "people_count" / "detection_extension_summary.json").read_text(
            encoding="utf-8"
        )
    )["thresholds"]
    control = base[base.kind.isin(["noise", "wrong_reference"])].copy()
    configs = [
        ("current", current["cp"], current["training"], current["coherence"]),
        ("cp_0.05", 0.05, current["training"], current["coherence"]),
        ("coh_0.10", current["cp"], current["training"], 0.10),
        ("cp_0.05_coh_0.10", 0.05, current["training"], 0.10),
        ("cp_0.05_train_0.05_coh_0.10", 0.05, 0.05, 0.10),
        ("cp_0.02_train_0.05_coh_0.05", 0.02, 0.05, 0.05),
        ("all_zero", 0.0, 0.0, 0.0),
    ]
    rows = []
    for name, cp, training, coherence in configs:
        def accepts(frame):
            return (
                (frame.cp_score >= cp)
                & (frame.training_score >= training)
                & (frame.selection_coherence >= coherence)
                & (frame.check_coherence >= coherence)
            )

        passed = accepts(signal)
        row = dict(
            method=name,
            cp_min=cp,
            training_min=training,
            coherence_min=coherence,
            accepted=int(passed.sum()),
            total_signals=len(signal),
            acceptance_rate=float(passed.mean()),
        )
        for kind, group in control.groupby("kind"):
            false = accepts(group)
            row[f"{kind}_false_positives"] = int(false.sum())
            row[f"{kind}_controls"] = len(group)
        rows.append(row)
    sweep = pd.DataFrame(rows)
    sweep.to_csv(HERE / "gate_sweep.csv", index=False, encoding="utf-8-sig")

    approved = signal.preamble_supported.fillna(False).astype(bool)
    counts = signal.assign(accepted=approved).groupby("split").agg(
        bursts=("iq_index", "size"), accepted=("accepted", "sum")
    )
    counts["rate"] = counts.accepted / counts.bursts
    scene_counts = signal.assign(accepted=approved).groupby("record_key").agg(
        accepted=("accepted", "sum"), split=("split", "first"), people=("people_count", "first")
    )
    per_count = scene_counts.groupby("people").accepted.agg(["count", "mean", "median", "min", "max"])
    per_count.index.name = "people_count"
    rejected = signal.loc[~approved]
    threshold = current
    fail = pd.DataFrame(
        {
            "cp": rejected.cp_score < threshold["cp"],
            "training": rejected.training_score < threshold["training"],
            "selection": rejected.selection_coherence < threshold["coherence"],
            "check": rejected.check_coherence < threshold["coherence"],
        }
    )
    fail_patterns = fail.value_counts().rename("bursts").reset_index()
    fail_patterns.to_csv(HERE / "rejection_patterns.csv", index=False, encoding="utf-8-sig")

    report = dict(
        base_sha256=sha256(BASE),
        extension_sha256=sha256(EXTENSION),
        signal_bursts=len(signal),
        approved_bursts=int(approved.sum()),
        rejected_bursts=int((~approved).sum()),
        approved_rate=float(approved.mean()),
        cache_bursts_used=14784,
        cache_coverage=float(14784 / approved.sum()),
        cache_cap_per_scene=32,
        scene_count=int(scene_counts.shape[0]),
        bursts_by_split=counts.reset_index().to_dict(orient="records"),
        accepted_per_scene={
            "mean": float(scene_counts.accepted.mean()),
            "median": float(scene_counts.accepted.median()),
            "min": int(scene_counts.accepted.min()),
            "max": int(scene_counts.accepted.max()),
        },
        accepted_per_people_count=per_count.reset_index().to_dict(orient="records"),
        thresholds=threshold,
        threshold_sweep=rows,
        rejection_fail_counts={k: int(v) for k, v in fail.sum().items()},
        rejection_patterns=fail_patterns.head(12).to_dict(orient="records"),
        controls={k: int(v) for k, v in control.kind.value_counts().items()},
        data_change="read-only; no dataset, approved results, CSI cache, or model results are written",
    )
    (HERE / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_report(report)
    print(json.dumps({
        "signals": report["signal_bursts"],
        "accepted": report["approved_bursts"],
        "accepted_rate": report["approved_rate"],
        "currently_used": report["cache_bursts_used"],
        "accepted_bursts_per_scene_mean": report["accepted_per_scene"]["mean"],
        "sweep": [{k: r[k] for k in ("method", "accepted", "acceptance_rate", "noise_false_positives", "wrong_reference_false_positives")} for r in rows],
    }, ensure_ascii=False, indent=2))


def write_report(r):
    sweep = "\n".join(
        f"| {x['method']} | {x['accepted']:,} ({x['acceptance_rate']:.2%}) | "
        f"{x['noise_false_positives']}/{x['noise_controls']} | "
        f"{x['wrong_reference_false_positives']}/{x['wrong_reference_controls']} |"
        for x in r["threshold_sweep"]
    )
    split = "\n".join(
        f"| {x['split']} | {x['bursts']:,} | {x['accepted']:,} | {x['rate']:.2%} |"
        for x in r["bursts_by_split"]
    )
    per_count = "\n".join(
        f"| {x['people_count']} | {x['count']} | {x['mean']:.1f} | {x['min']}–{x['max']} |"
        for x in r["accepted_per_people_count"]
    )
    text = f"""# 버스트 활용률 및 추가 회수 실험

이 실험은 원본 IQ 데이터, 승인된 검출 결과, CSI 캐시, 기존 모델 결과를 읽기만 합니다. 모든 산출물은 이 폴더에만 저장합니다.

## 현재 상태

- 전체 장면 신호 캡처 **{r['signal_bursts']:,}개** 중 승인된 검출은 **{r['approved_bursts']:,}개 ({r['approved_rate']:.2%})**입니다.
- 장면마다 평균 **{r['accepted_per_scene']['mean']:.1f}개** 승인 버스트가 있습니다 (중앙값 {r['accepted_per_scene']['median']:.0f}, 범위 {r['accepted_per_scene']['min']}–{r['accepted_per_scene']['max']}).
- 분류기 입력 CSI 캐시는 **14,784개**, 장면마다 최대 32개만 사용합니다. 따라서 승인된 버스트의 **{r['cache_coverage']:.2%}**만 현재 입력에 들어갑니다. 탐지기를 완화하는 것보다 먼저 기존 승인 목록의 나머지 버스트를 쓰는 편이 더 큰 회수입니다.

## 데이터 분할별 통과율

| 분할 | 전체 버스트 | 승인 | 통과율 |
|---|---:|---:|---:|
{split}

## 승인된 버스트의 장면별 수

| 인원 수 | 장면 수 | 장면당 평균 버스트 | 최소–최대 |
|---:|---:|---:|---:|
{per_count}

## 기준 완화 민감도

| 기준 | 승인 버스트 | noise 오탐 | 잘못된 reference 오탐 |
|---|---:|---:|---:|
{sweep}

현재 기준은 CP 점수 {r['thresholds']['cp']:.4f}, training 점수 {r['thresholds']['training']:.2f}, 양쪽 coherence {r['thresholds']['coherence']:.2f}입니다. CP만 0.05로 낮추면 일부를 더 살리며, CP 0.05 + coherence 0.10 조합은 승인 수를 더 늘렸고 이번 control 표본에서는 오탐이 없었습니다. 더 낮추면 잘못된 reference에서 오탐이 나옵니다. Control 표본이 제한적이므로 0/512는 오탐률 0을 보장하지 않습니다.

## 다음 전처리 실험 제안

1. **기준은 고정하고 모든 승인 버스트 사용:** 현재 선택된 32개 대신 승인된 버스트 전부에 joint CFO + PDP-LMMSE를 적용합니다. raw 캡처 간 시간 간격이 약 32 ms이며 각 IQ 스냅샷은 30.72 MHz 기준 약 2.13 ms이므로, 서로 떨어진 raw IQ를 한 신호처럼 이어 붙이지 않습니다.
2. **장면 단위 요약/입력:** 기존 ML은 장면 전체 버스트의 median, quantile, 분산 통계를 사용하고, 2D CNN은 시간순 32구간마다 해당 구간 안 모든 버스트의 log-amplitude 중앙값을 만들어 고정 크기 이미지로 입력합니다. 대안은 burst encoder + masked-attention/MIL로 전 버스트를 한 장면 예측에 결합하는 것입니다.
3. **학습/검증 경계는 장면에서 고정:** 버스트를 train/test로 무작위 분리하지 않습니다. 같은 장면의 모든 버스트가 동일 split에 머물러야 합니다. 기존 Train/Validation/Test/Blind 장면 분할을 그대로 사용합니다.
4. **그 다음에만 저신뢰 버스트 회수:** CP 0.05 및 coherence 0.10 후보를 별도 salvage tier로 저장하고, 주변 캡처의 CFO·검출 연속성 및 더 강한 control 검증을 거친 뒤 CSI 품질을 평가합니다. 기존 high-confidence 승인 라벨과 합치지 않습니다.

따라서 가장 큰 개선 후보는 새롭고 느슨한 프리앰블 임계값이 아니라 **이미 통과한 버스트 중 32개 제한을 제거하는 것**입니다. 이 분석만으로 인원 수 정확도가 좋아진다고 단정할 수는 없습니다. 실제 all-burst CSI 실험은 이 폴더의 별도 캐시/결과로 진행하고, 기존 결과는 baseline으로 둡니다.

## 참고 근거

- Sandell, van de Beek, Börjesson, [Timing and Frequency Synchronization in OFDM Systems Using the Cyclic Prefix](https://www.diva-portal.org/smash/get/diva2%3A1003444/FULLTEXT01.pdf): CP 동기화에서 여러 likelihood 함수의 평균이 성능을 개선할 수 있음을 분석합니다. 여기서 적용할 것은 각 버스트의 점수/CSI를 결합하는 아이디어이며, 시간 간격이 있는 raw IQ 캡처를 이어 붙이는 방식은 아닙니다.
- Schmidl and Cox, [Robust Frequency and Timing Synchronization for OFDM](https://citeseerx.ist.psu.edu/document?doi=a7e8413633fd975873c12376de85d63b192a49d8&repid=rep1&type=pdf): OFDM의 반복 훈련 구조와 다중 부반송파 상관을 활용한 동기화 방법을 제시합니다. 이 역시 패킷 사이의 캡처를 연결해도 된다는 근거는 아닙니다.

## 재현

`python analyze.py` 실행 시 `results.json`, `gate_sweep.csv`, `rejection_patterns.csv`, 이 보고서를 갱신합니다. 입력 SHA-256도 결과에 기록합니다.
"""
    (HERE / "REPORT_KO.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()

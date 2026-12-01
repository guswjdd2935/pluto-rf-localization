from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "02_preamble_comparison"
sys.path.insert(0, str(PREVIOUS))
from experiment import (
    dataset_snapshot,
    digest,
    index_records,
    load_reference,
    read_json,
    write_json,
    wrong_reference,
)
from methods import rolling_sum


@lru_cache(maxsize=1)
def channel_basis():
    bins = np.r_[np.arange(-636, 0), np.arange(1, 637)]
    taps = np.arange(-32, 32)
    basis = np.exp(-2j * np.pi * bins[:, None] * taps[None, :] / 2048)
    inverse = cho_solve(
        cho_factor(basis.conj().T @ basis + 12.72 * np.eye(len(taps))), basis.conj().T
    )
    return basis, inverse


def cp_candidates(x, ref, count=3):
    size = len(x) - len(ref.frame) + 1
    cross = np.conj(x[: -ref.nfft]) * x[ref.nfft :]
    power = abs(x) ** 2
    combined = np.zeros(size, dtype=complex)
    first_energy = np.zeros(size)
    second_energy = np.zeros(size)
    cursor = ref.preamble
    energies = {length: rolling_sum(power, length) for length in (112, 128)}
    correlations = {length: rolling_sum(cross, length) for length in (112, 128)}
    for cp in ref.cp:
        length = cp - 32
        start = cursor + 32
        combined += correlations[length][start : start + size]
        energy = energies[length]
        first_energy += energy[start : start + size]
        second_energy += energy[start + ref.nfft : start + ref.nfft + size]
        cursor += cp + ref.nfft
    score = abs(combined) / np.maximum(np.sqrt(first_energy * second_energy), 1e-20)
    work = score.copy()
    candidates = []
    for _ in range(count):
        index = int(work.argmax())
        candidates.append((index, float(score[index])))
        work[max(0, index - 512) : index + 513] = -np.inf
    return candidates


def cp_frequency(x, ref, start):
    cursor = start + ref.preamble
    cross = 0j
    first_power = second_power = 0.0
    for cp in ref.cp:
        first = x[cursor + 32 : cursor + cp]
        second = x[cursor + ref.nfft + 32 : cursor + ref.nfft + cp]
        cross += np.vdot(first, second)
        first_power += np.vdot(first, first).real
        second_power += np.vdot(second, second).real
        cursor += cp + ref.nfft
    score = float(abs(cross) / max(np.sqrt(first_power * second_power), 1e-20))
    cfo = float(np.angle(cross) * ref.fs / (2 * np.pi * ref.nfft))
    return cfo, score


def model_and_coherence(y, ref):
    channel = y / ref.known
    training = channel[:6]
    phase = np.angle(np.sum(training * np.conj(training[0]), axis=1))
    mean = np.mean(training * np.exp(-1j * phase[:, None]), axis=0)
    basis, inverse = channel_basis()
    for _ in range(2):
        model = basis @ (inverse @ mean)
        phase = np.angle(np.sum(training * np.conj(model), axis=1))
        mean = np.mean(training * np.exp(-1j * phase[:, None]), axis=0)
    model = basis @ (inverse @ mean)

    def coherence(first, last):
        observed = channel[first:last]
        phase = np.angle(np.sum(observed[:, ::2] * np.conj(model[::2]), axis=1))
        observed = observed * np.exp(-1j * phase[:, None])
        prediction = np.broadcast_to(model[1::2], observed[:, 1::2].shape)
        return float(
            np.real(np.vdot(prediction, observed[:, 1::2]))
            / max(np.linalg.norm(prediction) * np.linalg.norm(observed[:, 1::2]), 1e-20)
        )

    return coherence(6, 10), coherence(10, 14)


def known_training_score(x, ref, start, cfo):
    lower = max(0, start + 512 - 64)
    upper = min(len(x) - len(ref.long), start + 512 + 64)
    indices = np.arange(lower, upper + len(ref.long))
    segment = x[indices] * np.exp(-2j * np.pi * cfo * indices / ref.fs)
    correlation = np.correlate(segment, ref.long, mode="valid")
    energy = np.maximum(rolling_sum(abs(segment) ** 2, len(ref.long)), 0)
    score = abs(correlation) / np.maximum(
        np.sqrt(energy * np.sum(abs(ref.long) ** 2)), 1e-20
    )
    best = int(score.argmax())
    return float(score[best]), lower + best - 512


def recover(iq, ref, legacy_start):
    x = np.asarray(iq, dtype=complex)
    x = x - x.mean()
    starts = [start for start, _ in cp_candidates(x, ref)]
    starts.append(int(legacy_start))
    best = None
    for seed in dict.fromkeys(starts):
        for offset in (-24, 0, 24):
            start = seed + offset
            if start + ref.preamble < 0 or start + len(ref.frame) > len(x):
                continue
            cfo, cp_score = cp_frequency(x, ref, start)
            cursor = start + ref.preamble
            blocks = []
            for cp in ref.cp:
                indices = np.arange(cursor + cp, cursor + cp + ref.nfft)
                blocks.append(x[indices] * np.exp(-2j * np.pi * cfo * indices / ref.fs))
                cursor += cp + ref.nfft
            transformed = np.fft.fft(np.stack(blocks), axis=1) / np.sqrt(ref.nfft)
            for alias in (-2, -1, 0, 1, 2):
                y = transformed[:, (ref.bins + alias) % ref.nfft]
                selection, check = model_and_coherence(y, ref)
                if best is None or selection > best["selection_coherence"]:
                    best = dict(
                        window_start=start,
                        cfo_hz=cfo + alias * ref.fs / ref.nfft,
                        cp_score=cp_score,
                        selection_coherence=selection,
                        check_coherence=check,
                    )
    training_score, frame_start = known_training_score(
        x, ref, best["window_start"], best["cfo_hz"]
    )
    best.update(training_score=training_score, preamble_start=frame_start)
    return best


@lru_cache(maxsize=1)
def projection_constants():
    basis, _ = channel_basis()
    inverse = cho_solve(
        cho_factor(basis.conj().T @ basis + 12.72 * np.eye(64)), np.eye(64)
    )
    bins = np.r_[np.arange(-636, 0), np.arange(1, 637)] % 2048
    taps = np.arange(-32, 32) % 2048
    return inverse, bins, taps


def project_channel(mean):
    inverse, bins, taps = projection_constants()
    frequency = np.zeros((len(mean), 2048), dtype=complex)
    frequency[:, bins] = mean
    rhs = (np.fft.ifft(frequency, axis=1) * 2048)[:, taps]
    coefficients = rhs @ inverse.T
    impulse = np.zeros_like(frequency)
    impulse[:, taps] = coefficients
    return np.fft.fft(impulse, axis=1)[:, bins]


def selection_batch(y, ref):
    channel = y[:, :10] / ref.known[None, :10]
    training = channel[:, :6]
    phase = np.angle(np.sum(training * np.conj(training[:, :1]), axis=2))
    mean = np.mean(training * np.exp(-1j * phase[:, :, None]), axis=1)
    for _ in range(2):
        model = project_channel(mean)
        phase = np.angle(np.sum(training * np.conj(model[:, None, :]), axis=2))
        mean = np.mean(training * np.exp(-1j * phase[:, :, None]), axis=1)
    model = project_channel(mean)
    observed = channel[:, 6:10]
    phase = np.angle(np.sum(observed[:, :, ::2] * np.conj(model[:, None, ::2]), axis=2))
    observed = observed * np.exp(-1j * phase[:, :, None])
    numerator = np.real(
        np.sum(observed[:, :, 1::2] * np.conj(model[:, None, 1::2]), axis=(1, 2))
    )
    denominator = np.sqrt(np.sum(abs(observed[:, :, 1::2]) ** 2, axis=(1, 2)))
    denominator *= np.linalg.norm(model[:, 1::2], axis=1) * 2
    return numerator / np.maximum(denominator, 1e-20), model


def recover_fast(iq, ref, legacy_start):
    x = np.asarray(iq, dtype=complex)
    x = x - x.mean()
    starts = [start for start, _ in cp_candidates(x, ref)]
    starts.append(int(legacy_start))
    best = best_y = best_model = None
    aliases = np.arange(-2, 3)
    for seed in dict.fromkeys(starts):
        for offset in (-24, 0, 24):
            start = seed + offset
            if start + ref.preamble < 0 or start + len(ref.frame) > len(x):
                continue
            cfo, cp_score = cp_frequency(x, ref, start)
            cursor = start + ref.preamble
            blocks = []
            for cp in ref.cp:
                indices = np.arange(cursor + cp, cursor + cp + ref.nfft)
                blocks.append(x[indices] * np.exp(-2j * np.pi * cfo * indices / ref.fs))
                cursor += cp + ref.nfft
            transformed = np.fft.fft(np.stack(blocks), axis=1) / np.sqrt(ref.nfft)
            y = np.stack(
                [transformed[:, (ref.bins + alias) % ref.nfft] for alias in aliases]
            )
            selection, models = selection_batch(y, ref)
            index = int(selection.argmax())
            if best is None or selection[index] > best["selection_coherence"]:
                best = dict(
                    window_start=start,
                    cfo_hz=float(cfo + aliases[index] * ref.fs / ref.nfft),
                    cp_score=cp_score,
                    selection_coherence=float(selection[index]),
                )
                best_y, best_model = y[index].copy(), models[index].copy()
    observed = best_y[10:14] / ref.known[10:14]
    phase = np.angle(np.sum(observed[:, ::2] * np.conj(best_model[::2]), axis=1))
    observed = observed * np.exp(-1j * phase[:, None])
    prediction = np.broadcast_to(best_model[1::2], observed[:, 1::2].shape)
    check = float(
        np.real(np.vdot(prediction, observed[:, 1::2]))
        / max(np.linalg.norm(prediction) * np.linalg.norm(observed[:, 1::2]), 1e-20)
    )
    training_score, frame_start = known_training_score(
        x, ref, best["window_start"], best["cfo_hz"]
    )
    best.update(
        check_coherence=check, training_score=training_score, preamble_start=frame_start
    )
    return best


def run_pilot(project, controls_per_partition=64):
    started = time.perf_counter()
    project = Path(project)
    records = index_records(project)
    old = pd.read_csv(PREVIOUS / "results.csv")
    old = old[(old.kind == "signal") & (old.method == "legacy")].set_index(
        ["record_id", "iq_index"]
    )
    selected = []
    for people in range(4):
        group = [
            r for r in records if r["split"] == "train" and r["people_count"] == people
        ]
        unique = {r["scene_id"]: r for r in reversed(group)}
        group = list(unique.values())
        selected.extend(group[i] for i in np.linspace(0, len(group) - 1, 4, dtype=int))
    rows = []
    with threadpool_limits(1):
        for record in selected:
            ref = load_reference(record["run"], record["fs"], tuple(record["cp"]))
            raw = np.load(
                Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
            )
            inside = np.flatnonzero(
                np.load(
                    Path(record["folder"]) / "within_window.npy", allow_pickle=False
                )
            )
            for index in inside[np.linspace(0, len(inside) - 1, 4, dtype=int)]:
                previous = old.loc[(record["record_id"], index)]
                result = recover(raw[index], ref, previous.frame_start)
                rows.append(
                    dict(
                        kind="signal",
                        partition="pilot",
                        record_id=record["record_id"],
                        scene_id=record["scene_id"],
                        people_count=record["people_count"],
                        iq_index=int(index),
                        old_preamble=bool(previous.preamble_detected),
                        old_csi=bool(previous.csi_valid),
                        **result,
                    )
                )
            raw._mmap.close()
            print(f"Train records {len(rows) // 4}/{len(selected)}", flush=True)
        rng = np.random.default_rng(20261122)
        record = selected[0]
        ref = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        wrong = wrong_reference(ref)
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        for partition in ("calibration", "validation"):
            for kind in ("noise", "wrong_reference"):
                for index in range(controls_per_partition):
                    original = raw[int(rng.integers(len(raw)))]
                    if kind == "noise":
                        signal = rng.normal(size=len(original)) + 1j * rng.normal(
                            size=len(original)
                        )
                        frequencies = np.fft.fftfreq(len(signal), 1 / ref.fs)
                        response = np.clip(
                            (11000000 - abs(frequencies)) / 2000000, 0, 1
                        )
                        signal = np.fft.ifft(np.fft.fft(signal) * response)
                        signal *= np.sqrt(
                            np.mean(abs(original) ** 2) / np.mean(abs(signal) ** 2)
                        )
                        used_reference = ref
                    else:
                        signal, used_reference = original, wrong
                    result = recover(
                        signal,
                        used_reference,
                        int(old.loc[(record["record_id"], 0)].frame_start),
                    )
                    rows.append(
                        dict(
                            kind=kind,
                            partition=partition,
                            record_id=record["record_id"],
                            scene_id=record["scene_id"],
                            people_count=record["people_count"],
                            iq_index=index,
                            old_preamble=None,
                            old_csi=None,
                            **result,
                        )
                    )
                print(f"{partition} {kind}: {controls_per_partition}", flush=True)
        raw._mmap.close()
    frame = pd.DataFrame(rows)
    calibration = frame[frame.partition == "calibration"]
    thresholds = dict(
        cp=max(
            0.05, float(calibration[calibration.kind == "noise"].cp_score.max()) + 1e-6
        ),
        training=max(0.10, float(calibration.training_score.max()) + 1e-6),
        coherence=max(0.15, float(calibration.selection_coherence.max()) + 1e-6),
    )
    frame["preamble_supported"] = (
        (frame.cp_score >= thresholds["cp"])
        & (frame.training_score >= thresholds["training"])
        & (frame.selection_coherence >= thresholds["coherence"])
        & (frame.check_coherence >= thresholds["coherence"])
    )
    signal = frame[frame.kind == "signal"]
    validation = frame[frame.partition == "validation"]
    summary = dict(
        scope="Train-only stratified pilot; 16 records, 4 bursts per record; not full-dataset results",
        method="CP pattern search + known OFDM ridge channel model + held-out coherence + known long training confirmation",
        channel_taps=list(range(-32, 32)),
        ridge=12.72,
        thresholds=thresholds,
        pilot_bursts=len(signal),
        old_strict_preamble=int(signal.old_preamble.sum()),
        old_common_csi=int(signal.old_csi.sum()),
        new_preamble_supported=int(signal.preamble_supported.sum()),
        gained=int(
            (signal.preamble_supported & ~signal.old_preamble.astype(bool)).sum()
        ),
        lost=int((~signal.preamble_supported & signal.old_preamble.astype(bool)).sum()),
        heldout_controls={
            kind: dict(
                tested=len(group), false_accepts=int(group.preamble_supported.sum())
            )
            for kind, group in validation.groupby("kind")
        },
        meaning="Signal-identity support; changed validation criteria, not ground-truth CSI NMSE or verified true-preamble recall",
        elapsed_seconds=round(time.perf_counter() - started, 3),
    )
    frame.to_csv(HERE / "results.csv", index=False, encoding="utf-8-sig")
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


FULL_COLUMNS = [
    "kind",
    "job_id",
    "record_id",
    "record_key",
    "scene_id",
    "split",
    "block",
    "people_count",
    "iq_index",
    "old_preamble",
    "old_csi",
    "old_original_csi",
    "old_long_score",
    "old_repeat_score",
    "window_start",
    "cfo_hz",
    "cp_score",
    "selection_coherence",
    "check_coherence",
    "training_score",
    "preamble_start",
    "preamble_supported",
]


def supported(result, thresholds):
    return bool(
        result["cp_score"] >= thresholds["cp"]
        and result["training_score"] >= thresholds["training"]
        and result["selection_coherence"] >= thresholds["coherence"]
        and result["check_coherence"] >= thresholds["coherence"]
    )


def full_job(record, previous, thresholds, kind="signal", offset=0, count=0):
    with threadpool_limits(1):
        ref = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        used_ref = wrong_reference(ref) if kind == "wrong_reference" else ref
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        inside = np.flatnonzero(
            np.load(Path(record["folder"]) / "within_window.npy", allow_pickle=False)
        )
        rows = []
        if kind == "signal":
            assert np.array_equal(inside, np.array([p["iq_index"] for p in previous]))
            inputs = [(p["iq_index"], p) for p in previous]
            job_id = f"signal:{record['record_id']}"
        else:
            inputs = [(i, previous[0]) for i in range(offset, offset + count)]
            job_id = f"{kind}:{offset}"
        rng = np.random.default_rng(
            20261123 + offset + (100000 if kind == "noise" else 0)
        )
        for index, old in inputs:
            if kind == "signal":
                iq = raw[index]
            else:
                source = raw[int(rng.choice(inside))]
                if kind == "noise":
                    iq = rng.normal(size=len(source)) + 1j * rng.normal(
                        size=len(source)
                    )
                    frequency = np.fft.fftfreq(len(iq), 1 / ref.fs)
                    response = np.clip((11000000 - abs(frequency)) / 2000000, 0, 1)
                    iq = np.fft.ifft(np.fft.fft(iq) * response)
                    iq *= np.sqrt(np.mean(abs(source) ** 2) / np.mean(abs(iq) ** 2))
                else:
                    iq = source
            result = recover_fast(iq, used_ref, int(old["frame_start"]))
            metadata = {
                k: record[k]
                for k in (
                    "record_id",
                    "record_key",
                    "scene_id",
                    "split",
                    "block",
                    "people_count",
                )
            }
            if kind != "signal":
                metadata["split"] = "control"
            rows.append(
                dict(
                    metadata,
                    kind=kind,
                    job_id=job_id,
                    iq_index=int(index),
                    old_preamble=(
                        bool(old["preamble_detected"]) if kind == "signal" else None
                    ),
                    old_csi=bool(old["csi_valid"]) if kind == "signal" else None,
                    old_original_csi=(
                        bool(old["legacy_qc"]) if kind == "signal" else None
                    ),
                    old_long_score=(
                        float(old["long_score"]) if kind == "signal" else None
                    ),
                    old_repeat_score=(
                        float(old["repeat_score"]) if kind == "signal" else None
                    ),
                    **result,
                    preamble_supported=supported(result, thresholds),
                )
            )
        raw._mmap.close()
        return rows


def full_summary(csv_path, records):
    frame = pd.read_csv(csv_path)
    for column in ("preamble_supported", "old_preamble", "old_csi", "old_original_csi"):
        frame[column] = frame[column].astype(str).str.lower().isin(["true", "1"])
    signal = frame[frame.kind == "signal"]

    def counts(group):
        new, old = group.preamble_supported, group.old_preamble
        return dict(
            bursts=len(group),
            old_preamble=int(old.sum()),
            new_supported=int(new.sum()),
            old_percent=float(100 * old.mean()),
            new_percent=float(100 * new.mean()),
            gained=int((new & ~old).sum()),
            lost=int((~new & old).sum()),
            old_original_csi=int(group.old_original_csi.sum()),
            old_common_csi=int(group.old_csi.sum()),
            new_record_coverage=int(group.loc[new, "record_id"].nunique()),
            old_record_coverage=int(group.loc[old, "record_id"].nunique()),
        )

    from scipy.stats import beta

    controls = {}
    for kind, group in frame[frame.kind != "signal"].groupby("kind"):
        accepted, total = int(group.preamble_supported.sum()), len(group)
        controls[kind] = dict(
            tested=total,
            false_accepts=accepted,
            upper_95=(
                float(beta.ppf(0.95, accepted + 1, total - accepted))
                if accepted < total
                else 1.0
            ),
        )
    if signal.duplicated(["record_id", "iq_index"]).any():
        raise RuntimeError("Duplicate full-dataset burst keys")
    if len(signal) != sum(r["bursts"] for r in records):
        raise RuntimeError("Full-dataset burst count mismatch")
    return dict(
        total=counts(signal),
        by_split={k: counts(g) for k, g in signal.groupby("split")},
        by_people_count={str(k): counts(g) for k, g in signal.groupby("people_count")},
        controls=controls,
        selected_records=len(records),
        unique_scene_ids=len({r["scene_id"] for r in records}),
        rows=len(frame),
    )


def run_full(project, workers=8, controls_per_kind=512, force=False):
    project = Path(project).resolve()
    records = index_records(project)
    before = dataset_snapshot(project)
    pilot = read_json(HERE / "summary.json")
    thresholds = pilot["thresholds"]
    sources = {
        str(p.relative_to(HERE.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [HERE / "recovery.py", *sorted(PREVIOUS.glob("*.py"))]
    }
    baseline_path = PREVIOUS / "results.csv"
    signature = digest(
        dict(
            sources=sources,
            dataset=before,
            thresholds=thresholds,
            baseline=[baseline_path.stat().st_size, baseline_path.stat().st_mtime_ns],
            controls_per_kind=controls_per_kind,
        )
    )
    summary_path, csv_path = HERE / "full_summary.json", HERE / "full_results.csv"
    saved = read_json(summary_path) if summary_path.exists() else {}
    compatible = (
        saved.get("signature") == signature and csv_path.is_file() and not force
    )
    if compatible and saved.get("status") == "complete":
        print("Loaded completed full-dataset results", flush=True)
        return saved
    if (
        compatible
        and saved.get("status") == "running"
        and saved.get("pid") != os.getpid()
    ):
        import psutil

        if psutil.pid_exists(saved.get("pid", -1)):
            raise RuntimeError(f"Full experiment already running in PID {saved['pid']}")
    old = pd.read_csv(baseline_path)
    old = old[(old.kind == "signal") & (old.method == "legacy")].sort_values(
        ["record_id", "iq_index"]
    )
    previous = {int(k): g.to_dict("records") for k, g in old.groupby("record_id")}
    jobs = []
    for record in records:
        if {p["record_key"] for p in previous[record["record_id"]]} != {
            record["record_key"]
        }:
            raise RuntimeError("Baseline record identity differs from current input")
        jobs.append(
            (f"signal:{record['record_id']}", record, "signal", 0, record["bursts"])
        )
    train = {
        people: [
            r for r in records if r["split"] == "train" and r["people_count"] == people
        ]
        for people in range(4)
    }
    for kind in ("noise", "wrong_reference"):
        for chunk, offset in enumerate(range(0, controls_per_kind, 32)):
            group = train[chunk % 4]
            record = group[(chunk // 4) % len(group)]
            jobs.append(
                (
                    f"{kind}:{offset}",
                    record,
                    kind,
                    offset,
                    min(32, controls_per_kind - offset),
                )
            )
    completed = set()
    if compatible:
        partial = pd.read_csv(csv_path)
        sizes = partial.groupby("job_id").size().to_dict()
        completed = {key for key, _, _, _, count in jobs if sizes.get(key) == count}
        partial = partial[partial.job_id.isin(completed)]
        partial.to_csv(csv_path, index=False, encoding="utf-8-sig")
    else:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
            csv.DictWriter(stream, fieldnames=FULL_COLUMNS).writeheader()
    started = time.perf_counter()
    state = dict(
        status="running",
        signature=signature,
        pid=os.getpid(),
        thresholds=thresholds,
        sources=sources,
        selected_records=len(records),
        bursts=sum(r["bursts"] for r in records),
        completed_records=sum(k.startswith("signal:") for k in completed),
        controls_per_kind=controls_per_kind,
        validation_definition=pilot["meaning"],
        method=pilot["method"],
        thresholds_frozen_from_train_pilot=True,
        resumed_jobs=len(completed),
        workers=workers,
    )
    write_json(summary_path, state)
    with csv_path.open(
        "a", encoding="utf-8", newline=""
    ) as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(stream, fieldnames=FULL_COLUMNS)
        futures = {
            pool.submit(
                full_job,
                record,
                previous[record["record_id"]],
                thresholds,
                kind,
                offset,
                count,
            ): key
            for key, record, kind, offset, count in jobs
            if key not in completed
        }
        for future in as_completed(futures):
            key = futures[future]
            rows = future.result()
            writer.writerows(rows)
            stream.flush()
            completed.add(key)
            if key.startswith("signal:"):
                state["completed_records"] += 1
                if state["completed_records"] % 10 == 0 or state[
                    "completed_records"
                ] == len(records):
                    state["elapsed_seconds"] = round(time.perf_counter() - started, 1)
                    write_json(summary_path, state)
                    print(
                        f"{state['completed_records']}/{len(records)} records; {state['elapsed_seconds']:.1f}s",
                        flush=True,
                    )
    if before != dataset_snapshot(project):
        raise RuntimeError("Original dataset metadata changed during the full run")
    state.update(full_summary(csv_path, records))
    state.update(
        status="complete",
        elapsed_seconds=round(time.perf_counter() - started, 1),
        dataset_metadata_unchanged=True,
        protected_files=len(before),
    )
    write_json(summary_path, state)
    print(json.dumps(state["total"], indent=2), flush=True)
    return state

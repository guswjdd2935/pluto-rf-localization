from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import hashlib
import importlib.metadata
import json
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ADOPTED = HERE.parent / "03_ofdm_assisted"
sys.path.insert(0, str(ADOPTED))
from recovery import (
    dataset_snapshot,
    digest,
    index_records,
    load_reference,
    project_channel,
    read_json,
    write_json,
)
from cfo_methods import CONFIG, Context, estimates, evaluate


def analyze(iq, reference, metadata, window, preamble, adopted=None, truth=None):
    context = Context(iq, reference, window, preamble, project_channel)
    values = estimates(context, adopted)
    rows = []
    for method, frequency in values.items():
        row = dict(
            metadata,
            method=method,
            estimate_hz=frequency,
            validation_cp_independent=method != "adopted_cfo",
            status="ok" if frequency is not None else "short_interval_not_available",
        )
        if frequency is not None:
            row.update(evaluate(context, frequency))
            if truth is not None:
                row.update(
                    truth_cfo_hz=truth,
                    error_hz=float(frequency - truth),
                    absolute_error_hz=float(abs(frequency - truth)),
                    normalized_error=float(abs(frequency - truth) / 15000),
                )
        rows.append(row)
    return rows


def real_job(record, selected):
    with threadpool_limits(1):
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        rows = []
        for item in selected:
            metadata = dict(
                kind="real_train",
                record_id=record["record_id"],
                record_key=record["record_key"],
                scene_id=record["scene_id"],
                split="train",
                block=record["block"],
                people_count=record["people_count"],
                iq_index=int(item["iq_index"]),
                window_start=int(item["window_start"]),
                preamble_start=int(item["preamble_start"]),
            )
            rows.extend(
                analyze(
                    raw[int(item["iq_index"])],
                    reference,
                    metadata,
                    item["window_start"],
                    item["preamble_start"],
                    adopted=item["cfo_hz"],
                )
            )
        raw._mmap.close()
        return rows


@lru_cache(maxsize=2)
def filtered_frame(run, fs, cp):
    reference = load_reference(run, fs, cp)
    frequency = abs(np.fft.fftfreq(len(reference.frame), 1 / fs))
    position = np.clip((frequency - 9000000) / 2000000, 0, 1)
    response = (0.5 * (1 + np.cos(np.pi * position))) ** 2
    return np.fft.ifft(np.fft.fft(reference.frame) * response)


def synthetic_signal(reference, frame, frequency, snr, seed):
    rng = np.random.default_rng(seed)
    start, count = 2048, 65536
    impulse = np.zeros(9, dtype=complex)
    impulse[0] = 1
    impulse[3] = 0.35 * np.exp(1j * rng.uniform(-np.pi, np.pi))
    impulse[8] = 0.20 * np.exp(1j * rng.uniform(-np.pi, np.pi))
    impulse /= np.linalg.norm(impulse)
    indices = np.arange(-len(impulse) + 1 - start, count - start) % len(frame)
    clean = (
        np.convolve(frame[indices], impulse)[
            len(impulse) - 1 : len(impulse) - 1 + count
        ]
        * 0.01
    )
    region = clean[start + reference.preamble : start + len(frame) - 64]
    noise_power = np.mean(abs(region) ** 2) / (10 ** (snr / 10))
    phase = rng.uniform(-np.pi, np.pi)
    received = clean * np.exp(
        2j * np.pi * frequency * np.arange(count) / reference.fs + 1j * phase
    )
    noise = np.sqrt(noise_power / 2) * (
        rng.normal(size=count) + 1j * rng.normal(size=count)
    )
    return received + noise, start


def synthetic_job(record, frequency, snr, group_index):
    with threadpool_limits(1):
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        frame = filtered_frame(record["run"], record["fs"], tuple(record["cp"]))
        rows = []
        for repeat in range(CONFIG["synthetic_repeats"]):
            number = group_index * CONFIG["synthetic_repeats"] + repeat
            seed = CONFIG["seed"] + number
            iq, start = synthetic_signal(reference, frame, frequency, snr, seed)
            metadata = dict(
                kind="synthetic",
                record_id=-1,
                record_key="synthetic",
                scene_id="synthetic",
                split="synthetic",
                block="synthetic",
                people_count=-1,
                iq_index=number,
                window_start=start,
                preamble_start=start,
                snr_db=snr,
                seed=seed,
            )
            rows.extend(analyze(iq, reference, metadata, start, start, truth=frequency))
        return rows


def summarize(frame):
    synthetic = frame[(frame.kind == "synthetic") & (frame.status == "ok")]
    synthetic_rows = []
    for method, group in synthetic.groupby("method", sort=False):
        error = group.error_hz.to_numpy()
        synthetic_rows.append(
            dict(
                method=method,
                bursts=len(group),
                rmse_hz=float(np.sqrt(np.mean(error**2))),
                median_absolute_hz=float(np.median(abs(error))),
                p95_absolute_hz=float(np.quantile(abs(error), 0.95)),
                within_150_hz_percent=float(np.mean(abs(error) <= 150) * 100),
                integer_alias_error_percent=float(np.mean(abs(error) >= 7500) * 100),
            )
        )
    by_snr = []
    for (snr, method), group in synthetic.groupby(["snr_db", "method"]):
        by_snr.append(
            dict(
                snr_db=float(snr),
                method=method,
                bursts=len(group),
                rmse_hz=float(np.sqrt(np.mean(group.error_hz**2))),
                median_absolute_hz=float(group.absolute_error_hz.median()),
            )
        )
    real = frame[(frame.kind == "real_train") & (frame.status == "ok")]
    baseline = (
        real[real.method == "none"]
        .set_index(["record_id", "iq_index"])
        .check_residual_db
    )
    real_rows = []
    for method, group in real.groupby("method", sort=False):
        paired = group.set_index(["record_id", "iq_index"])
        delta = paired.check_residual_db - baseline.reindex(paired.index)
        phase = group.residual_phase_hz.dropna()
        real_rows.append(
            dict(
                method=method,
                bursts=len(group),
                validation_cp_independent=method != "adopted_cfo",
                median_abs_cp_hz=float(group.residual_cp_hz.abs().median()),
                observable_phase_bursts=len(phase),
                median_abs_phase_hz=float(phase.abs().median()) if len(phase) else None,
                median_check_residual_db=float(group.check_residual_db.median()),
                median_cpe_check_residual_db=float(
                    group.check_residual_cpe_db.median()
                ),
                median_paired_change_db=float(delta.median()),
                improved_vs_none_percent=float((delta < -1e-6).mean() * 100),
            )
        )
    return dict(synthetic=synthetic_rows, synthetic_by_snr=by_snr, real_train=real_rows)


def run_experiment(project, workers=6, force=False):
    project = Path(project).resolve()
    source = ADOPTED / "full_results.csv"
    adopted = read_json(ADOPTED / "full_summary.json")
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    expected = adopted.get("adoption", {}).get("results_sha256")
    if expected is not None and checksum != expected:
        raise RuntimeError("Approved detection results checksum mismatch")
    before = dataset_snapshot(project)
    signature = digest(
        dict(
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in HERE.glob("*.py")
            },
            adopted_checksum=checksum,
            dataset=before,
            config=CONFIG,
        )
    )
    summary_path, csv_path = HERE / "summary.json", HERE / "results.csv"
    if not force and summary_path.exists() and csv_path.exists():
        previous = read_json(summary_path)
        if (
            previous.get("signature") == signature
            and previous.get("status") == "complete"
        ):
            print("Loaded completed CFO comparison", flush=True)
            return previous
    records = index_records(project)
    accepted = pd.read_csv(source, low_memory=False)
    accepted = accepted[(accepted.kind == "signal") & accepted.preamble_supported]
    if len(accepted) != 76763:
        raise RuntimeError("Approved burst count differs")
    train = accepted[accepted.split == "train"]
    jobs = []
    selected_records = []
    for (people, block), group in train.groupby(["people_count", "block"]):
        unique = (
            group[["record_id", "scene_id"]]
            .drop_duplicates()
            .sort_values(["scene_id", "record_id"])
            .drop_duplicates("scene_id")
        )
        chosen = unique.iloc[
            np.linspace(0, len(unique) - 1, min(4, len(unique)), dtype=int)
        ].record_id
        for record_id in chosen:
            bursts = group[group.record_id == record_id].sort_values("iq_index")
            bursts = bursts.iloc[
                np.linspace(0, len(bursts) - 1, min(8, len(bursts)), dtype=int)
            ]
            record = records[int(record_id)]
            selected_records.append(
                dict(
                    record_id=int(record_id),
                    scene_id=record["scene_id"],
                    block=block,
                    people_count=int(people),
                    iq_indices=[int(i) for i in bursts.iq_index],
                )
            )
            jobs.append(("real", record, bursts.to_dict("records")))
    synthetic_reference = records[int(selected_records[0]["record_id"])]
    pairs = [
        (frequency, snr)
        for snr in CONFIG["synthetic_snr_db"]
        for frequency in CONFIG["synthetic_cfo_hz"]
    ]
    started = time.perf_counter()
    state = dict(
        status="running",
        signature=signature,
        config=CONFIG,
        workers=workers,
        adopted_bursts_unchanged=76763,
        adopted_results_sha256=checksum,
        selected_train_records=selected_records,
        train_bursts=sum(len(r["iq_indices"]) for r in selected_records),
        synthetic_bursts=len(pairs) * CONFIG["synthetic_repeats"],
        validation="New estimates use only preamble or symbols 0..9; check symbols/CP 10..13 are reserved. No per-symbol CPE in primary prediction metric.",
        adopted_reference="Stored adopted_cfo used all-symbol CP; residual CP is not independent for this reference row.",
        scope="Development on an evenly sampled subset of adopted Train bursts plus synthetic known-CFO signals; not all 76763 bursts.",
        conditional_scope="Frame timing and inclusion are frozen outputs of the adopted detector; this accepted subset is not an untouched evaluation sample.",
        synthetic_model="Stored waveform with approximate zero-phase 20MHz filtering, static 3-path channel at delays 0/3/8, random phase, known CFO, AWGN. Not a hardware calibration.",
        versions={
            p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pandas")
        },
    )
    write_json(summary_path, state)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(real_job, record, selected) for _, record, selected in jobs
        ]
        futures += [
            pool.submit(synthetic_job, synthetic_reference, frequency, snr, index)
            for index, (frequency, snr) in enumerate(pairs)
        ]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            if index % 8 == 0 or index == len(futures):
                state.update(
                    completed_jobs=index,
                    total_jobs=len(futures),
                    elapsed_seconds=round(time.perf_counter() - started, 1),
                )
                write_json(summary_path, state)
                print(
                    f"{index}/{len(futures)} jobs; {state['elapsed_seconds']}s",
                    flush=True,
                )
    frame = pd.DataFrame(rows).sort_values(["kind", "record_id", "iq_index", "method"])
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    if (
        before != dataset_snapshot(project)
        or checksum != hashlib.sha256(source.read_bytes()).hexdigest()
    ):
        raise RuntimeError("Dataset or approved burst results changed")
    state.update(summarize(frame))
    state.update(
        status="complete",
        elapsed_seconds=round(time.perf_counter() - started, 1),
        original_dataset_unchanged=True,
        approved_detection_unchanged=True,
        rows=len(frame),
    )
    write_json(summary_path, state)
    print(json.dumps(state["synthetic"], indent=2), flush=True)
    return state

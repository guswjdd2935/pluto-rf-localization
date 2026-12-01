from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path
import csv
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import beta
from threadpoolctl import threadpool_limits

from methods import DETECTORS, METHOD_NAMES, PARAMETERS, Reference, Search
from validation import legacy_qc, validate


HERE = Path(__file__).resolve().parent
COLUMNS = [
    "kind",
    "record_id",
    "record_key",
    "scene_id",
    "split",
    "block",
    "people_count",
    "iq_index",
    "method",
    "candidate_found",
    "preamble_detected",
    "long_score",
    "initial_score",
    "repeat_score",
    "frame_start",
    "coarse_cfo_hz",
    "reference",
    "cp_score",
    "refined_cfo_hz",
    "selection_db",
    "check_db",
    "csi_valid",
    "legacy_qc",
    "saved_valid",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    temporary = Path(path).with_suffix(".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=True).encode()
    ).hexdigest()


def dataset_snapshot(project):
    root = Path(project) / "dataset"
    return {
        str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def index_records(project):
    root = Path(project) / "dataset"
    records = []
    for marker in sorted(root.rglob("selected.json")):
        selection = read_json(marker)
        if (
            not selection["attempt"].startswith("attempt_")
            or Path(selection["attempt"]).name != selection["attempt"]
        ):
            raise ValueError(str(marker))
        folder = marker.parent / selection["attempt"]
        scene, summary = read_json(folder / "scene.json"), read_json(
            folder / "summary.json"
        )
        if scene.get("mode", summary.get("mode")) not in {
            "REAL_PLUTO",
            "BLIND_REAL_PLUTO",
        }:
            continue
        campaign = root / folder.relative_to(root).parts[0]
        run = campaign / "_runs" / scene["run_id"]
        mask = np.load(folder / "within_window.npy", allow_pickle=False)
        record = dict(
            record_id=len(records),
            record_key=str(folder.relative_to(root)),
            folder=str(folder),
            run=str(run),
            scene_id=scene["scene_id"],
            split=scene["split"],
            block=scene["block"],
            people_count=int(scene["people_count"]),
            bursts=int(mask.sum()),
            fs=int(summary["config"]["sample_rate"]),
            cp=summary["waveform"]["cp_lengths"],
        )
        if not (run / "tx_reference.npz").is_file():
            raise FileNotFoundError(run / "tx_reference.npz")
        records.append(record)
    return records


@lru_cache(maxsize=2)
def load_reference(run, fs, cp):
    with np.load(Path(run) / "tx_reference.npz", allow_pickle=False) as data:
        reference = Reference(
            data["frame"],
            data["training"],
            data["known_qpsk"],
            data["signed_subcarriers"],
            fs,
            cp,
        )
    if len(reference.frame) != 32320 or reference.known.shape != (14, 1272):
        raise ValueError("Unexpected saved waveform")
    if not np.array_equal(reference.frame[512:1536], reference.long):
        raise ValueError("Saved training and frame disagree")
    return reference


def analyze_burst(iq, reference, metadata, saved_valid=None):
    if not np.isfinite(iq).all() or np.mean(abs(iq) ** 2) < 1e-12:
        raise ValueError("Nonfinite or zero-energy raw burst")
    search = Search(iq, reference)
    rows = []
    validation_cache = {}
    for name, detector in DETECTORS.items():
        candidate = detector(search)
        key = (
            candidate.start,
            round(candidate.cfo, 6),
            candidate.score >= PARAMETERS["min_sync"],
        )
        if key not in validation_cache:
            validation_cache[key] = validate(search.x, reference, candidate)
        result = validation_cache[key]
        rows.append(
            dict(
                metadata,
                method=name,
                candidate_found=candidate.score >= PARAMETERS["min_sync"],
                preamble_detected=candidate.strict,
                long_score=candidate.score,
                initial_score=candidate.initial_score,
                repeat_score=candidate.repeat,
                frame_start=candidate.start,
                coarse_cfo_hz=candidate.cfo,
                reference=candidate.reference,
                **result,
                legacy_qc=(
                    legacy_qc(search.x, reference, candidate)
                    if name == "legacy"
                    else None
                ),
                saved_valid=saved_valid if name == "legacy" else None,
            )
        )
    return rows


def signal_job(record):
    with threadpool_limits(limits=1):
        folder = Path(record["folder"])
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        raw = np.load(folder / "raw_iq.npy", mmap_mode="r", allow_pickle=False)
        mask = np.load(folder / "within_window.npy", allow_pickle=False)
        with (folder / "csi_quality.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            quality = list(csv.DictReader(stream))
        if len(raw) != len(mask) or len(quality) != len(raw):
            raise ValueError(record["record_key"])
        rows = []
        for index in np.flatnonzero(mask):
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
            metadata.update(kind="signal", iq_index=int(index))
            rows.extend(
                analyze_burst(
                    raw[index],
                    reference,
                    metadata,
                    quality[index]["valid"].lower() in {"true", "1"},
                )
            )
        raw._mmap.close()
        return rows


def wrong_reference(reference):
    rng = np.random.default_rng(104729)
    scale = float(np.mean(abs(reference.long)))
    constellation = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j]) / np.sqrt(2)
    short = rng.choice(constellation, 256) * scale
    long = rng.choice(constellation, 1024) * scale
    known = rng.choice(constellation, (14, 1272)) * scale
    frequency = np.zeros((14, 2048), dtype=complex)
    frequency[:, reference.bins % 2048] = known
    td = np.fft.ifft(frequency, axis=1) * np.sqrt(2048)
    frame = np.concatenate(
        [short, short, long]
        + [np.r_[symbol[-cp:], symbol] for symbol, cp in zip(td, reference.cp)]
        + [np.zeros(64)]
    )
    return Reference(frame, long, known, reference.bins, reference.fs, reference.cp)


def control_job(record, kind, offset, count):
    with threadpool_limits(limits=1):
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        used_reference = (
            wrong_reference(reference) if kind == "wrong_reference" else reference
        )
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        indices = np.flatnonzero(
            np.load(Path(record["folder"]) / "within_window.npy", allow_pickle=False)
        )
        rng = np.random.default_rng(
            20261121 + offset + (100000 if kind == "noise" else 0)
        )
        rows = []
        for number in range(offset, offset + count):
            source = raw[int(rng.choice(indices))]
            if kind == "noise":
                iq = rng.normal(size=len(source)) + 1j * rng.normal(size=len(source))
                frequency = np.fft.fftfreq(len(iq), 1 / reference.fs)
                shape = np.clip((11000000 - abs(frequency)) / 2000000, 0, 1)
                iq = np.fft.ifft(np.fft.fft(iq) * shape)
                iq *= np.sqrt(np.mean(abs(source) ** 2) / np.mean(abs(iq) ** 2))
            else:
                iq = source
            metadata = dict(
                kind=kind,
                record_id=offset,
                record_key=record["record_key"],
                scene_id=record["scene_id"],
                split="control",
                block=record["block"],
                people_count=record["people_count"],
                iq_index=number,
            )
            rows.extend(analyze_burst(iq, used_reference, metadata))
        raw._mmap.close()
        return rows


def summarize(csv_path, records):
    frame = pd.read_csv(csv_path)
    for column in (
        "candidate_found",
        "preamble_detected",
        "csi_valid",
        "legacy_qc",
        "saved_valid",
    ):
        frame[column] = frame[column].astype(str).str.lower().isin(["true", "1"])
    signal = frame[frame.kind == "signal"]
    summary = []
    for method, group in signal.groupby("method", sort=False):
        valid = group[group.csi_valid]
        summary.append(
            dict(
                method=method,
                bursts=len(group),
                candidate_found=int(group.candidate_found.sum()),
                preamble_detected=int(group.preamble_detected.sum()),
                preamble_percent=float(100 * group.preamble_detected.mean()),
                csi_valid=int(group.csi_valid.sum()),
                csi_percent=float(100 * group.csi_valid.mean()),
                csi_record_coverage=int(valid.record_id.nunique()),
                median_check_db=float(valid.check_db.median()) if len(valid) else None,
            )
        )
    split_rows = []
    for (split, method), group in signal.groupby(["split", "method"]):
        split_rows.append(
            dict(
                split=split,
                method=method,
                bursts=len(group),
                preamble_detected=int(group.preamble_detected.sum()),
                csi_valid=int(group.csi_valid.sum()),
            )
        )
    controls = []
    for (kind, method), group in frame[frame.kind != "signal"].groupby(
        ["kind", "method"]
    ):
        count, found, valid = (
            len(group),
            int(group.preamble_detected.sum()),
            int(group.csi_valid.sum()),
        )
        controls.append(
            dict(
                kind=kind,
                method=method,
                bursts=count,
                false_preamble=found,
                false_csi=valid,
                preamble_upper_95=(
                    float(beta.ppf(0.95, found + 1, count - found))
                    if found < count
                    else 1.0
                ),
                csi_upper_95=(
                    float(beta.ppf(0.95, valid + 1, count - valid))
                    if valid < count
                    else 1.0
                ),
            )
        )
    legacy = signal[signal.method == "legacy"]
    matches = signal.pivot(
        index=["record_id", "iq_index"], columns="method", values="csi_valid"
    )
    transitions = []
    for method in METHOD_NAMES:
        transitions.append(
            dict(
                method=method,
                gained_vs_common_legacy=int((matches[method] & ~matches.legacy).sum()),
                lost_vs_common_legacy=int((~matches[method] & matches.legacy).sum()),
            )
        )
    return dict(
        methods=summary,
        by_split=split_rows,
        controls=controls,
        transitions=transitions,
        selected_records=len(records),
        unique_scene_ids=len({r["scene_id"] for r in records}),
        original_decoder_qc=int(legacy.legacy_qc.sum()),
        original_saved_qc=int(legacy.saved_valid.sum()),
        original_flag_mismatches=int((legacy.legacy_qc != legacy.saved_valid).sum()),
        paired_common_csi_union=int(matches.any(axis=1).sum()),
        records=records,
    )


def run_experiment(project, workers=6, controls_per_kind=256, force=False):
    project = Path(project).resolve()
    records = index_records(project)
    before = dataset_snapshot(project)
    signature = digest(
        dict(
            source={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in HERE.glob("*.py")
            },
            dataset=before,
            parameters=PARAMETERS,
            controls_per_kind=controls_per_kind,
        )
    )
    summary_path, csv_path = HERE / "summary.json", HERE / "results.csv"
    if not force and summary_path.exists():
        saved = read_json(summary_path)
        if (
            saved.get("signature") == signature
            and saved.get("status") == "complete"
            and csv_path.is_file()
        ):
            print("Loaded completed results", flush=True)
            return saved
    started = time.perf_counter()
    state = dict(
        status="running",
        signature=signature,
        parameters=PARAMETERS,
        workers=workers,
        selected_records=len(records),
        bursts=sum(r["bursts"] for r in records),
        completed_records=0,
        controls_per_kind=controls_per_kind,
        input_definition="selected real captures; within_window only; separate campaigns retained",
        validation_definition="common CP refinement; CP>=0.5; selection and held-out residual<=-8dB; not ground-truth CSI accuracy",
        strict_preamble_definition="long normalized match>=0.30 and short repeat>=0.70; original pipeline ordering retained for legacy",
        all_splits_evaluated_with_fixed_parameters=True,
        controls_definition="synthetic band-limited Gaussian noise and wrong preamble plus wrong OFDM reference on Train IQ; not measured RF-off",
    )
    write_json(summary_path, state)
    train = {
        people: [
            r for r in records if r["split"] == "train" and r["people_count"] == people
        ]
        for people in range(4)
    }
    with csv_path.open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream, ProcessPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        futures = {
            pool.submit(signal_job, record): ("signal", record["record_id"])
            for record in records
        }
        for kind in ("noise", "wrong_reference"):
            for chunk, offset in enumerate(range(0, controls_per_kind, 32)):
                group = train[chunk % 4]
                record = group[(chunk // 4) % len(group)]
                futures[
                    pool.submit(
                        control_job,
                        record,
                        kind,
                        offset,
                        min(32, controls_per_kind - offset),
                    )
                ] = (kind, offset)
        for future in as_completed(futures):
            kind, number = futures[future]
            rows = future.result()
            writer.writerows(rows)
            stream.flush()
            if kind == "signal":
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
    after = dataset_snapshot(project)
    if before != after:
        raise RuntimeError("Original dataset metadata changed during the run")
    summary = summarize(csv_path, records)
    if summary["original_flag_mismatches"]:
        raise RuntimeError(
            f"Original decoder reproduction mismatch: {summary['original_flag_mismatches']}"
        )
    state.update(summary)
    state.update(
        status="complete",
        elapsed_seconds=round(time.perf_counter() - started, 1),
        dataset_metadata_unchanged=True,
        protected_files=len(before),
    )
    write_json(summary_path, state)
    print(json.dumps(state["methods"], indent=2), flush=True)
    return state

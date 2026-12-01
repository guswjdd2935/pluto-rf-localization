from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PREPROCESSING = PROJECT / "preprocessing"
sys.path.insert(0, str(PREPROCESSING / "05_csi_comparison"))
from csi_experiment import (
    dataset_snapshot,
    digest,
    index_records,
    load_reference,
    project_channel,
)
from csi_estimators import DEFAULT_CSI_METHOD, estimate_csi
from cfo_methods import Context, joint_profile


def extract_record(record, selected):
    with threadpool_limits(1):
        scene = json.loads(
            (Path(record["folder"]) / "scene.json").read_text(encoding="utf-8")
        )
        metadata = {
            key: record[key]
            for key in (
                "record_id",
                "record_key",
                "scene_id",
                "split",
                "block",
                "people_count",
            )
        }
        metadata["route_id"] = scene.get("label_confirmation", {}).get("route_id", "")
        metadata["available_bursts"] = len(selected)
        if not selected:
            metadata.update(used_bursts=0, status="no_approved_detection")
            return metadata, None, None, None, None
        chosen = np.unique(
            np.linspace(0, len(selected) - 1, min(32, len(selected)))
            .round()
            .astype(int)
        )
        selected = [selected[i] for i in chosen]
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        timing = pd.read_csv(Path(record["folder"]) / "timing.csv").set_index(
            "iq_index"
        )
        channels, indices, frequencies, seconds = [], [], [], []
        for row in selected:
            context = Context(
                raw[int(row["iq_index"])],
                reference,
                int(row["window_start"]),
                int(row["preamble_start"]),
                project_channel,
            )
            frequency = joint_profile(context)
            channel = estimate_csi(
                context.received(frequency, np.arange(14)) / reference.known
            )
            pooled = np.concatenate(
                [
                    np.array([chunk.mean() for chunk in np.array_split(band, 128)])
                    for band in (channel[:636], channel[636:])
                ]
            )
            if not np.isfinite(pooled).all():
                raise ValueError(f"Nonfinite CSI in {record['record_key']}")
            channels.append(pooled)
            indices.append(int(row["iq_index"]))
            frequencies.append(float(frequency))
            seconds.append(
                float(timing.loc[int(row["iq_index"]), "keep_return_relative_ms"])
                / 1000
            )
        raw._mmap.close()
        count = len(channels)
        metadata.update(used_bursts=count, status="ok")
        return metadata, np.array(channels, np.complex64), indices, frequencies, seconds


def prepare_data(workers=6, force=False):
    if DEFAULT_CSI_METHOD != "pdp_lmmse":
        raise ValueError(
            "This experiment is fixed to the confirmed PDP-LMMSE estimator"
        )
    detection_path = PREPROCESSING / "03_ofdm_assisted" / "full_results.csv"
    approved = json.loads(
        detection_path.with_name("full_summary.json").read_text(encoding="utf-8")
    )
    checksum = hashlib.sha256(detection_path.read_bytes()).hexdigest()
    if checksum != approved["adoption"]["results_sha256"]:
        raise ValueError("Approved detection table changed")
    extension_path = HERE / "detection_extension.csv"
    extension_checksum = (
        hashlib.sha256(extension_path.read_bytes()).hexdigest()
        if extension_path.is_file()
        else None
    )
    before = dataset_snapshot(PROJECT)
    sources = [
        Path(__file__),
        PREPROCESSING / "04_cfo_comparison" / "cfo_methods.py",
        PREPROCESSING / "05_csi_comparison" / "csi_estimators.py",
    ]
    signature = digest(
        dict(
            dataset=before,
            detection=checksum,
            detection_extension=extension_checksum,
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
            },
            bursts=32,
            tones=256,
        )
    )
    path = HERE / "data_cache.npz"
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["signature"]) == signature:
                print("Loaded CSI cache", flush=True)
                return path
    records = index_records(PROJECT)
    accepted = pd.read_csv(detection_path, low_memory=False)
    if extension_path.is_file():
        accepted = pd.concat(
            [accepted, pd.read_csv(extension_path, low_memory=False)],
            ignore_index=True,
        )
    current_keys = {record["record_key"] for record in records}
    result_keys = set(accepted.loc[accepted.kind == "signal", "record_key"].astype(str))
    missing_keys = current_keys - result_keys
    if missing_keys:
        raise RuntimeError(
            f"No preamble results for {len(missing_keys)} current scenes; "
            "run people_count/detection_update.py before rebuilding CSI"
        )
    accepted = accepted[(accepted.kind == "signal") & accepted.preamble_supported]
    record_ids = {record["record_key"]: record["record_id"] for record in records}
    accepted = accepted[accepted.record_key.isin(current_keys)].copy()
    accepted["record_id"] = accepted.record_key.map(record_ids)
    groups = {
        str(key): group.sort_values("iq_index").to_dict(orient="records")
        for key, group in accepted.groupby("record_key")
    }
    channels = np.zeros((len(records), 32, 256), dtype=np.complex64)
    indices = np.full((len(records), 32), -1, dtype=np.int32)
    frequencies = np.full((len(records), 32), np.nan, dtype=np.float32)
    seconds = np.full((len(records), 32), np.nan, dtype=np.float32)
    metadata = [None] * len(records)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [
            pool.submit(extract_record, r, groups.get(r["record_key"], []))
            for r in records
        ]
        for finished, future in enumerate(as_completed(jobs), 1):
            info, values, iq, cfo, times = future.result()
            i, count = info["record_id"], info["used_bursts"]
            metadata[i] = info
            if count:
                channels[i, :count] = values
                indices[i, :count] = iq
                frequencies[i, :count] = cfo
                seconds[i, :count] = times
            if finished % 16 == 0 or finished == len(records):
                elapsed = time.perf_counter() - started
                print(
                    f"CSI {finished}/{len(records)} records; {elapsed:.1f}s", flush=True
                )
    if (
        before != dataset_snapshot(PROJECT)
        or checksum != hashlib.sha256(detection_path.read_bytes()).hexdigest()
    ):
        raise RuntimeError("Original dataset or approved detection list changed")
    np.savez_compressed(
        path,
        csi=channels,
        iq_index=indices,
        cfo_hz=frequencies,
        seconds=seconds,
        metadata=np.array(json.dumps(metadata)),
        signature=np.array(signature),
        detection_sha256=np.array(checksum),
    )
    print(f"Saved one CSI cache: {path.stat().st_size / 1e6:.1f} MB", flush=True)
    return path


def load_data():
    with np.load(HERE / "data_cache.npz", allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    arrays["metadata"] = pd.DataFrame(json.loads(str(arrays["metadata"])))
    return arrays

"""Prepare independent two-second observations using the approved CSI pipeline."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
PRE = HERE.parent / "preprocessing"
sys.path[:0] = [str(PRE / name) for name in ("03_ofdm_assisted", "04_cfo_comparison", "05_csi_comparison")]
from recovery import index_records, load_reference, project_channel
from cfo_methods import Context
from csi_estimators import estimate_csi


def aligned_noise(observed, channel):
    aligned = observed * np.exp(-1j*np.angle((observed * channel.conj()).sum(axis=1)))[:, None]
    return np.mean(np.abs(aligned-aligned.mean(axis=0))**2, axis=0)


def combine_channels(channels, noise):
    channels, noise = np.stack(channels), np.stack(noise)
    weight = 1 / np.maximum(noise, np.median(noise, axis=1, keepdims=True)*.1 + 1e-12)
    weight /= weight.sum(axis=0)
    band = (channels * weight).sum(axis=0)
    spread = np.sqrt((weight * np.abs(channels - band)**2).sum(axis=0))
    return band.astype(np.complex64), spread.astype(np.float32)


def prepare(project, output, all_windows=True):
    source = project / "preprocessing" / "06_burst_utilization" / "all_burst_csi.npz"
    with np.load(source, allow_pickle=False) as z:
        meta = json.loads(z["metadata"].item())
        iq_idx, off, cfo, previous = (z[k] for k in ("iq_index", "offsets", "cfo_hz", "csi"))
        expected = [str(z[k].item()) for k in ("detection_sha256", "extension_sha256")]
    tables = [project / "preprocessing/03_ofdm_assisted/full_results.csv",
              project / "people_count/detection_extension.csv"]
    timings = []
    for path, digest in zip(tables, expected, strict=True):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Detection table differs from CSI cache: {path}")
        df = pd.read_csv(path, usecols=["record_key", "iq_index", "kind", "preamble_supported",
                                       "window_start", "preamble_start"])
        timings.append(df[(df.kind == "signal") & df.preamble_supported.astype(str).str.lower().eq("true")])
    table = pd.concat(timings).set_index(["record_key", "iq_index"], verify_integrity=True)
    records = index_records(project)
    if [r["record_key"] for r in records] != [r["record_key"] for r in meta]:
        raise ValueError("Selected recording manifest differs from the CSI cache")
    starts = np.r_[0, np.cumsum([len(g) for g in np.array_split(np.arange(636), 128)])[:-1]]
    edges = np.r_[starts, starts + 636]
    widths = np.diff(np.r_[edges, 1272])

    def extract(job):
        record, start_s = job
        i = record["record_id"]
        folder = Path(record["folder"])
        scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        times = pd.read_csv(folder / "timing.csv")
        end_s = start_s + 2
        if end_s > float(scene["duration_s"]):
            raise ValueError(f"Incomplete window {start_s}–{end_s}s for {folder}")
        ids = times.loc[times.completed_within_window & times.keep_return_relative_ms.between(
            start_s * 1000, end_s * 1000, inclusive="left"), "iq_index"].to_numpy()
        count = min(len(ids), 40)
        sampled = ids[np.linspace(0, len(ids)-1, count).round().astype(int)]
        sl = slice(off[i], off[i+1])
        approved = np.flatnonzero(np.isin(iq_idx[sl], sampled)) + off[i]
        take = approved[np.linspace(0, len(approved)-1, min(len(approved), 32)).round().astype(int)]
        key = record["record_key"]
        info = dict(record_key=key, split=scene["split"], scene=scene["scene_id"], count=scene["people_count"],
                    positions=scene["planned_positions_m"], valid=len(take),
                    start_s=start_s, end_s=end_s, sampled_bursts=count)
        band = np.zeros(1272, np.complex64)
        spread = np.zeros(1272, np.float32)
        small = np.zeros((32, 256), np.complex64)
        raw = np.load(folder / "raw_iq.npy", mmap_mode="r", allow_pickle=False)
        info["fingerprint"] = hashlib.sha256(raw[0].tobytes()).hexdigest()
        if len(take) < 2:
            return info, small, band, spread
        ref = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        if not np.array_equal(ref.bins, np.r_[np.arange(-636, 0), np.arange(1, 637)]):
            raise ValueError("Unexpected active tone map")
        channels, noise = [], []
        for j in take:
            k = int(iq_idx[j])
            row = table.loc[(key, k)]
            ctx = Context(raw[k], ref, row.window_start, row.preamble_start, project_channel)
            obs = ctx.received(float(cfo[j]), np.arange(14)) / ref.known
            ch = estimate_csi(obs)
            pooled = np.add.reduceat(ch, edges) / widths
            if np.linalg.norm(pooled - previous[j]) > 1e-4 * max(np.linalg.norm(previous[j]), 1e-12):
                raise ValueError(f"Native CSI did not reproduce cached CSI for {key}, burst {k}")
            channels.append(ch)
            noise.append(aligned_noise(obs, ch))
        band, spread = combine_channels(channels, noise)
        small[:len(take)] = previous[take]
        return info, small, band, spread

    output.parent.mkdir(exist_ok=True, parents=True)
    jobs = [(record, start) for record in records for start in ((0, 2, 4, 6) if all_windows else (3,))]
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=4) as pool:
        result = []
        for item in pool.map(extract, jobs):
            result.append(item)
            if len(result) % 80 == 0:
                print(f"Prepared {len(result)}/{len(jobs)}", flush=True)
    rows, small, band, spread = zip(*result)
    for field in ("fingerprint", "scene"):
        if pd.DataFrame(rows).groupby(field).split.nunique().max() != 1:
            raise ValueError(f"Cross-split overlap by {field}")
    np.savez_compressed(output, metadata=json.dumps(rows), small=np.stack(small), band=np.stack(band),
                        spread=np.stack(spread))
    print("Saved", output, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--single-window", action="store_true", help="Reproduce the previous 3–5 s experiment")
    args = cli.parse_args()
    prepare(args.project.resolve(), args.output, not args.single_window)

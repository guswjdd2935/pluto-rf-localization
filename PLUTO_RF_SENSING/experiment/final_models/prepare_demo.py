"""Reconstruct the published demo's two-second observations and verify their recording labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from prepare import (HERE, PRE, Context, aligned_noise, combine_channels, estimate_csi,
                     load_reference, project_channel)
from cfo_methods import joint_profile
from methods import Search, legacy
from recovery import recover_fast, supported


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def demo_jobs(project, demo, all_routes=False):
    presets = [] if all_routes else read(demo / "top10.json")
    for version, source in (("VER1", "dataset"), ("VER2", "demo_data")):
        base = demo / version
        routes = {r["id"]: r for r in read(base / "routes.json")}
        wanted = {}
        selected = {s["route"]: s for s in presets if s["version"] == version}
        for route_id in routes if all_routes else selected:
            route = routes[route_id]
            origin = route.get("source_first", 1)
            points = list(enumerate(route["steps"], origin))
            if not all_routes:
                spec = selected[route_id]
                points = [(i, step) for i, step in points if spec["first"] <= i <= spec["last"]]
                if len(points) != spec["last"] - spec["first"] + 1:
                    raise ValueError(f"Incomplete source interval for {version}/{route_id}")
            wanted[route_id] = points
        clips = {step["clip"] for points in wanted.values() for _, step in points}
        folder = project / source
        originals = {}
        for marker in folder.rglob("selected.json"):
            scene_id = marker.parent.name
            if scene_id in clips:
                if scene_id in originals:
                    raise ValueError(f"Ambiguous source for {scene_id}")
                originals[scene_id] = marker.parent / read(marker)["attempt"]
        for route, points in wanted.items():
            for point, step in points:
                clip = step["clip"]
                original = originals[clip]
                campaign = folder / original.relative_to(folder).parts[0]
                yield version, route, point, base / "clips" / (clip + ".npz"), original, campaign


def extract(job):
    version, route, point, clip, original, campaign = job
    scene, info = read(original / "scene.json"), read(original / "summary.json")
    if scene["scene_id"] != clip.stem or scene["split"] != "blind":
        raise ValueError(f"Unexpected source {original}")
    ts = pd.read_csv(original / "timing.csv").set_index("iq_index")
    original_iq = np.load(original / "raw_iq.npy", mmap_mode="r", allow_pickle=False)
    prefix = {x.tobytes(): i for i, x in enumerate(original_iq[:, :24])}
    with np.load(clip, allow_pickle=False) as archive:
        sampled = archive["sampled_indices"]
        if len(sampled) != 40 or not np.all(np.diff(sampled) > 0):
            raise ValueError(f"Invalid replay selection in {clip}")
        raw = archive["raw_iq"][sampled]
    ids = [prefix[x[:24].tobytes()] for x in raw]
    if not np.all(np.diff(ids) > 0) or not np.array_equal(original_iq[ids], raw):
        raise ValueError(f"IQ does not match the ordered original bursts for {clip}")
    start = 3 if version == "VER1" else 0
    clock = "request_relative_ms" if version == "VER1" else "keep_return_relative_ms"
    if not ts.loc[ids, clock].between(start*1000, (start+2)*1000, inclusive="left").all():
        raise ValueError(f"Replay times are outside the expected interval for {clip}")
    key = f"{version}/{route}/{point:02}/{clip.stem}"
    thresholds = read(PRE / "03_ofdm_assisted/full_summary.json")["thresholds"]
    with threadpool_limits(1):
        ref = load_reference(str(campaign / "_runs" / scene["run_id"]), info["config"]["sample_rate"],
                             tuple(info["waveform"]["cp_lengths"]))
        if not np.array_equal(ref.bins, np.r_[np.arange(-636, 0), np.arange(1, 637)]):
            raise ValueError(f"Unexpected active subcarriers for {clip}")
        accepted = []
        for i, burst in enumerate(raw):
            sync = recover_fast(burst, ref, legacy(Search(burst, ref)).start)
            if supported(sync, thresholds):
                accepted.append((i, sync))
        choose = np.linspace(0, len(accepted)-1, min(32, len(accepted))).round().astype(int)
        small = np.zeros((32, 256), dtype=np.complex64)
        band = np.zeros(1272, dtype=np.complex64)
        spread = np.zeros(1272, dtype=np.float32)
        if len(choose) >= 2:
            channels, noise = [], []
            for j, pick in enumerate(choose):
                i, sync = accepted[pick]
                ctx = Context(raw[i], ref, sync["window_start"], sync["preamble_start"], project_channel)
                obs = ctx.received(joint_profile(ctx), np.arange(14)) / ref.known
                ch = estimate_csi(obs)
                channels.append(ch)
                noise.append(aligned_noise(obs, ch))
                small[j] = [chunk.mean() for side in np.split(ch, 2) for chunk in np.array_split(side, 128)]
            band, spread = combine_channels(channels, noise)
    row = dict(record_key=key, split=f"{version}/{route}", scene=scene["scene_id"],
               count=scene["people_count"], positions=scene["planned_positions_m"], valid=len(choose),
               start_s=start, end_s=start+2, sampled_bursts=len(sampled))
    return row, small, band, spread


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--demo-data", type=Path, default=HERE.parents[1]/"demo/data")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--all-routes", action="store_true", help="Include every route in both version catalogs")
    args = parser.parse_args()
    jobs = list(demo_jobs(args.project, args.demo_data, args.all_routes))
    with ProcessPoolExecutor(args.workers) as pool:
        collected = []
        for item in pool.map(extract, jobs):
            collected.append(item)
            if len(collected) % 10 == 0:
                print(f"Verified and processed {len(collected)}/{len(jobs)} demo points", flush=True)
    rows, small, band, spread = zip(*collected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, metadata=json.dumps(rows), small=np.stack(small),
                        band=np.stack(band), spread=np.stack(spread))

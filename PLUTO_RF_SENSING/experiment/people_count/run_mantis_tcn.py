"""Live CSI inference for the Mantis_2026 count + TCN occupancy bundle."""
from __future__ import annotations

from pathlib import Path
import sys
import itertools
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import json

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PEOPLE = PROJECT / "people_count"
PRE = PROJECT / "preprocessing"
sys.path[:0] = [
    str(PEOPLE),
    str(PEOPLE / "deep_learning"),
    str(PRE / "02_preamble_comparison"),
    str(PRE / "03_ofdm_assisted"),
    str(PRE / "04_cfo_comparison"),
    str(PRE / "05_csi_comparison"),
    str(PRE / "06_burst_utilization"),
]

from deep_learning.models import build
from deep_learning.run_benchmark import forward as count_forward
from counting import statistics as count_statistics
from csi_estimators import estimate_csi
from cfo_methods import Context, joint_profile
from experiment import load_reference
from recovery import project_channel, recover
from run_all_burst import scene_features

MODEL_PATH = PRE / "06_burst_utilization" / "final_occupancy_model.pt"
REFERENCE_PATH = PROJECT / "sample" / "tx_reference.npz"
SAMPLE_RATE = 30_720_000
CENTER_FREQUENCY = 2_425_000_000
RF_BANDWIDTH = 20_000_000
TX_GAIN = 0.0
RX_GAIN = 25.0
RX_BUFFER_SIZE = 65_536
INPUT_BURSTS = 32
DETECTION_THRESHOLDS = json.loads(
    (PRE / "03_ofdm_assisted" / "full_summary.json").read_text(encoding="utf-8")
)["thresholds"]


def load_tx_waveform(reference_path: str | Path = REFERENCE_PATH) -> np.ndarray:
    with np.load(reference_path, allow_pickle=False) as archive:
        samples = archive["samples"].astype(np.complex64, copy=True)
    if samples.shape != (129_280,) or not np.isfinite(samples).all():
        raise ValueError("The packaged TX waveform is not the trained NR2048 reference")
    return samples


def load_models(checkpoint: str | Path = MODEL_PATH, reference_path: str | Path = REFERENCE_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    bundle = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if bundle.get("model_name") != "Mantis_2026_count__TCN_occupancy":
        raise ValueError("Unexpected model bundle; expected Mantis_2026 + TCN")
    if not Path(reference_path).is_file():
        raise FileNotFoundError(f"NR2048 TX reference missing: {reference_path}")
    cp = tuple([160] + [144] * 6 + [160] + [144] * 6)
    reference = load_reference(str(Path(reference_path).resolve().parent), SAMPLE_RATE, cp)

    count_models = []
    for item in bundle["count_model"]["seeds"]:
        model = build("Mantis_2026", outputs=4).to(device)
        model.load_state_dict(item["state"], strict=True)
        model.eval()
        count_models.append(model)

    zone_models = []
    for item in bundle["occupancy_model"]["states"]:
        model = build("TCN", outputs=9).to(device)
        model.load_state_dict(item["state"], strict=True)
        model.eval()
        zone_models.append(model)
    return {"bundle": bundle, "device": device, "count_models": count_models,
            "zone_models": zone_models, "reference": reference}


def _extract_csi(iq: np.ndarray, reference) -> tuple[np.ndarray, dict]:
    recovered = recover(iq, reference, 0)
    if recovered.get("preamble_start", -1) < 0:
        raise ValueError(f"preamble not found (sync={recovered.get('training_score', 0):.3f})")
    if not (
        recovered["cp_score"] >= DETECTION_THRESHOLDS["cp"]
        and recovered["training_score"] >= DETECTION_THRESHOLDS["training"]
        and recovered["selection_coherence"] >= DETECTION_THRESHOLDS["coherence"]
        and recovered["check_coherence"] >= DETECTION_THRESHOLDS["coherence"]
    ):
        raise ValueError("preamble quality below the frozen training-data criteria")
    context = Context(iq, reference, recovered["window_start"], recovered["preamble_start"], project_channel)
    cfo_hz = joint_profile(context)
    observed = context.received(cfo_hz, np.arange(14)) / reference.known
    channel = estimate_csi(observed)
    pooled = np.concatenate([
        np.asarray([chunk.mean() for chunk in np.array_split(band, 128)])
        for band in (channel[:636], channel[636:])
    ]).astype(np.complex64)
    if pooled.shape != (256,) or not np.isfinite(pooled).all():
        raise ValueError("CSI extraction returned nonfinite or unexpected values")
    return pooled, {
        "sync_score": float(recovered["training_score"]),
        "cp_score": float(recovered["cp_score"]),
        "coherence": float(recovered["selection_coherence"]),
        "cfo_hz": float(cfo_hz),
    }


def _predict_csi(count_csi: np.ndarray, all_csi: np.ndarray, models: dict) -> dict:
    if count_csi.shape != (INPUT_BURSTS, 256) or all_csi.ndim != 2 or all_csi.shape[1] != 256:
        raise ValueError(f"Expected count CSI [{INPUT_BURSTS},256] and all-burst CSI [N,256]")
    bundle, device = models["bundle"], models["device"]

    # Count-model inputs reproduce people_count/deep_learning/run_benchmark.py.
    count_transforms = bundle["count_model"]["transforms"]
    count_log = np.log(np.maximum(np.abs(count_csi), 1e-12))
    count_image_np = np.clip(
        (count_log - count_transforms["log_mean"]) / count_transforms["log_std"], -12, 12
    ).astype(np.float32)[None, None]
    count_stats_np = count_statistics({
        "metadata": pd.DataFrame([{"used_bursts": INPUT_BURSTS}]),
        "csi": count_csi[None],
    })
    count_stats_np = np.clip(
        (count_stats_np - np.asarray(count_transforms["stats_mean"], np.float32))
        / np.asarray(count_transforms["stats_std"], np.float32), -12, 12,
    ).astype(np.float32)

    # Match training: aggregate every ordered live burst into 32 equal-count time bins.
    zone_transforms = bundle["occupancy_model"]["transforms"]
    all_log = np.log(np.maximum(np.abs(all_csi), 1e-12))
    zone_bins = np.stack([part.mean(axis=0) for part in np.array_split(all_log, INPUT_BURSTS)])
    zone_image_np = np.clip(
        (zone_bins - zone_transforms["image_log_mean"]) / zone_transforms["image_log_std"], -12, 12
    ).astype(np.float32)[None, None]
    stats, _ = scene_features(all_csi, np.asarray([0, len(all_csi)], dtype=np.int64))
    zone_stats_np = np.clip(
        (stats - np.asarray(zone_transforms["stats_mean"], np.float32))
        / np.asarray(zone_transforms["stats_std"], np.float32), -12, 12,
    ).astype(np.float32)

    count_image = torch.as_tensor(count_image_np, device=device)
    count_stats = torch.as_tensor(count_stats_np, device=device)
    zone_image = torch.as_tensor(zone_image_np, device=device)
    zone_stats = torch.as_tensor(zone_stats_np, device=device)
    count_probabilities, zone_probabilities = [], []
    with torch.inference_mode():
        for model in models["count_models"]:
            logits = count_forward(model, "Mantis_2026", count_image, count_stats)
            count_probabilities.append(logits.softmax(dim=1).cpu().numpy()[0])
        for model in models["zone_models"]:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(zone_image, zone_stats).float()
            zone_probabilities.append(logits.sigmoid().cpu().numpy()[0])
    count_probability = np.mean(count_probabilities, axis=0)
    zone_probability = np.mean(zone_probabilities, axis=0)
    count = int(np.argmax(count_probability))
    mask = np.zeros(9, dtype=np.int8)
    if count:
        mask[np.argsort(zone_probability)[-count:]] = 1
    coords = bundle["inference"]["zone_coordinates_m"]
    predicted_positions = [coords[i] for i in np.flatnonzero(mask)] or [[-1.0, -1.0]]
    return {
        "count_model": "Mantis_2026 (3-seed ensemble)",
        "location_model": "TCN (3-seed ensemble, top-K zones)",
        "count_prediction": count,
        "count_probabilities_0_3": count_probability.tolist(),
        "zone_probabilities_3x3": zone_probability.reshape(3, 3).tolist(),
        "zone_coordinates_m": coords,
        "csi_spectrum_db": (zone_bins * (20.0 / np.log(10.0))).astype(np.float32).tolist(),
        "occupancy_binary_3x3": mask.reshape(3, 3).tolist(),
        "occupancy_active_zone_count": int(mask.sum()),
        "empty_position_sentinel": [-1.0, -1.0] if count == 0 else None,
        "predicted_zone_center_positions_m": predicted_positions,
    }


def predict_waypoint(files: list[Path], reference_path: str | Path = REFERENCE_PATH, *, models=None) -> dict:
    paths = sorted((Path(p).resolve() for p in files), key=lambda p: p.name)
    if len(paths) < INPUT_BURSTS:
        raise ValueError(f"Need at least {INPUT_BURSTS} IQ captures; found {len(paths)}")
    models = models or load_models(reference_path=reference_path)
    channels, diagnostics = [], []
    failures = []
    for path in paths:
        try:
            iq = np.load(path, allow_pickle=False).reshape(-1).astype(np.complex64)
            if len(iq) < RX_BUFFER_SIZE:
                raise ValueError(f"IQ is shorter than {RX_BUFFER_SIZE} samples")
            channel, diagnostic = _extract_csi(iq, models["reference"])
            channels.append(channel)
            diagnostics.append(diagnostic)
        except Exception as exc:
            failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
    if len(channels) < INPUT_BURSTS:
        detail = " | ".join(failures[:4])
        raise RuntimeError(f"Only {len(channels)}/{len(paths)} CSI bursts were valid; {INPUT_BURSTS} required. {detail}")
    # Match the collector's equal-time quantile selection when more than 32 valid bursts exist.
    chosen = np.unique(np.linspace(0, len(channels) - 1, INPUT_BURSTS).round().astype(int))
    count_csi = np.stack([channels[i] for i in chosen])
    prediction = _predict_csi(count_csi, np.stack(channels), models)
    prediction.update(
        input_files=len(paths), valid_csi_bursts=len(channels),
        rejected_iq_bursts=len(failures), csi_diagnostics=[diagnostics[i] for i in chosen],
    )
    return prediction


def _scene_burst_indices(iq_bursts, source_bursts: int,
                         window_start_seconds: float | None = None,
                         window_seconds: float | None = None,
                         max_bursts: int | None = None):
    """Select an optional time slice and evenly sample at most max_bursts rows."""
    if window_seconds is None and max_bursts is None:
        return np.arange(source_bursts, dtype=int), None, None
    source_seconds = None
    if isinstance(iq_bursts, (str, Path)):
        metadata_path = Path(iq_bursts).resolve().parent / "summary.json"
        if metadata_path.is_file():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
                source_seconds = float(
                    metadata.get("capture", {}).get("requested_seconds")
                    or metadata.get("config", {}).get("seconds")
                )
            except (OSError, ValueError, TypeError, AttributeError):
                source_seconds = None
    if not source_seconds or source_seconds <= 0:
        # Legacy captures in this dataset were collected over an 8 s window.
        source_seconds = 8.0
    start_seconds = max(0.0, float(window_start_seconds or 0.0))
    if start_seconds >= source_seconds:
        raise ValueError(f"Window starts at {start_seconds}s, beyond {source_seconds}s capture")
    end_seconds = source_seconds if window_seconds is None else min(
        source_seconds, start_seconds + float(window_seconds)
    )
    if end_seconds <= start_seconds:
        raise ValueError("window_seconds must be positive")
    start_index = min(source_bursts - 1, int(round(source_bursts * start_seconds / source_seconds)))
    end_index = min(source_bursts, int(round(source_bursts * end_seconds / source_seconds)))
    region = np.arange(start_index, max(start_index + 1, end_index), dtype=int)
    region = region[region < source_bursts]
    if max_bursts is not None:
        max_bursts = int(max_bursts)
        if max_bursts < 1:
            raise ValueError("max_bursts must be positive")
        if len(region) > max_bursts:
            region = np.unique(np.linspace(0, len(region) - 1, max_bursts).round().astype(int))
            region = np.arange(start_index, max(start_index + 1, end_index), dtype=int)[region]
    actual_seconds = (end_seconds - start_seconds)
    return region, actual_seconds, (start_seconds, end_seconds)


def predict_iq_bursts(iq_bursts, reference_path: str | Path = REFERENCE_PATH, *,
                      models=None, progress_callback=None,
                      window_start_seconds: float | None = None,
                      window_seconds: float | None = None,
                      max_bursts: int | None = None) -> dict:
    """Infer one scene from an optional time window and burst limit."""
    bursts = np.load(iq_bursts, mmap_mode="r", allow_pickle=False) if isinstance(iq_bursts, (str, Path)) else iq_bursts
    if bursts.ndim != 2 or bursts.shape[1] < RX_BUFFER_SIZE:
        raise ValueError(f"Expected a 2D IQ array [N,{RX_BUFFER_SIZE}+]; got {bursts.shape}")
    source_bursts = len(bursts)
    selected_indices, sampled_seconds, sampled_window = _scene_burst_indices(
        iq_bursts, source_bursts, window_start_seconds, window_seconds, max_bursts
    )
    sampled_bursts = len(selected_indices)
    models = models or load_models(reference_path=reference_path)
    channels, diagnostics, failures = [], [], []
    for position, index in enumerate(selected_indices):
        try:
            iq = np.asarray(bursts[index]).reshape(-1).astype(np.complex64, copy=False)
            channel, diagnostic = _extract_csi(iq, models["reference"])
            channels.append(channel)
            diagnostics.append(diagnostic)
        except Exception as exc:
            failures.append(f"burst {index}: {type(exc).__name__}: {exc}")
        if progress_callback is not None and ((position + 1) % 10 == 0 or position + 1 == sampled_bursts):
            progress_callback(position + 1, sampled_bursts, len(channels))
    if len(channels) < INPUT_BURSTS:
        detail = " | ".join(failures[:4])
        raise RuntimeError(
            f"Only {len(channels)}/{sampled_bursts} sampled CSI bursts were valid "
            f"(source scene has {source_bursts}); "
            f"{INPUT_BURSTS} required. {detail}"
        )
    chosen = np.unique(np.linspace(0, len(channels) - 1, INPUT_BURSTS).round().astype(int))
    prediction = _predict_csi(np.stack([channels[i] for i in chosen]), np.stack(channels), models)
    prediction.update(
        input_files=sampled_bursts, source_iq_bursts=source_bursts,
        sampled_iq_bursts=sampled_bursts, sampled_seconds=sampled_seconds,
        sampled_window_seconds=sampled_window,
        valid_csi_bursts=len(channels),
        rejected_iq_bursts=len(failures), csi_diagnostics=[diagnostics[i] for i in chosen],
    )
    return prediction


@lru_cache(maxsize=16)
def _distance_decoder(count: int, coordinates_key: tuple[tuple[float, float], ...]):
    """Precompute fixed-count set states and mean matched-distance costs."""
    centers = np.asarray(coordinates_key, dtype=np.float64)
    states = [()] if count == 0 else list(itertools.combinations(range(9), count))
    masks = np.zeros((len(states), 9), dtype=bool)
    for row, state in enumerate(states):
        if state:
            masks[row, list(state)] = True
    costs = np.zeros((len(states), len(states)), dtype=np.float64)
    if count:
        permutations = tuple(itertools.permutations(range(count)))
        for i, left in enumerate(states):
            a = centers[list(left)]
            for j, right in enumerate(states):
                b = centers[list(right)]
                costs[i, j] = min(
                    sum(float(np.sqrt(np.sum((a[t] - b[p[t]]) ** 2))) for t in range(count)) / count
                    for p in permutations
                )
    return masks, costs


def decode_zones(zone_prob: np.ndarray, count: int, zone_coordinates_m,
                 temperature: float = 0.5) -> np.ndarray:
    """Choose the fixed-count zone set minimizing expected matched Euclidean distance."""
    count = int(count)
    if count < 0 or count > 3:
        raise ValueError(f"Fixed people count must be in 0..3; got {count}")
    probability = np.clip(np.asarray(zone_prob, dtype=np.float64).reshape(-1), 1e-5, 1 - 1e-5)
    centers = np.asarray(zone_coordinates_m, dtype=np.float64)
    if probability.shape != (9,) or centers.shape != (9, 2):
        raise ValueError("Expected 9 zone probabilities and 9 two-dimensional zone coordinates")
    if count == 0:
        return np.zeros(9, dtype=np.int8)
    if temperature <= 0:
        raise ValueError("Decoder temperature must be positive")
    masks, costs = _distance_decoder(count, tuple(map(tuple, centers.tolist())))
    logits = np.log(probability / (1.0 - probability))
    scores = np.sum(masks * logits[None, :], axis=1)
    scores = (scores - scores.max()) / float(temperature)
    posterior = np.exp(scores)
    posterior /= posterior.sum()
    expected_distance = np.sum(costs * posterior[None, :], axis=1)
    return masks[int(np.argmin(expected_distance))].astype(np.int8)


def cap_zones(zone_prob: np.ndarray, count: int, threshold: float = 0.0) -> np.ndarray:
    """Compatibility helper; top-K selection for callers without zone coordinates."""
    probability = np.asarray(zone_prob).reshape(-1)
    mask = np.zeros(9, dtype=np.int8)
    if count > 0:
        mask[np.argsort(probability)[-int(count):]] = 1
    return mask

"""Train and run a presence classifier on batches of decoded OFDM CSI."""

import argparse
from collections import Counter
import json

import numpy as np

from collect_distance import BURSTS, LABELS, ROOT, SETTINGS_FILE, make_waveform, validate_settings
from rfcollector.live import show_live


MODEL_PATH = ROOT / "presence_model.npz"
MIN_VALID = 5
SUBBAND_SIZE = 24
MIN_MARGIN = 0.10


def settings_signature(settings):
    _, cfg = validate_settings(settings)
    waveform = make_waveform(cfg.waveform_settings())
    keys = ("center_frequency", "sample_rate", "rf_bandwidth", "tx_gain", "rx_gain")
    signature = {key: getattr(cfg, key) for key in keys}
    signature["waveform_sha256"] = waveform.metadata()["tx_sha256"]
    return signature


def capture_signature(metadata):
    return {
        "center_frequency": metadata["center_frequency_hz"],
        "sample_rate": metadata["sample_rate_hz"],
        "rf_bandwidth": metadata["rf_bandwidth_hz"],
        "tx_gain": metadata["tx_gain_db"],
        "rx_gain": metadata["rx_gain_db"],
        "waveform_sha256": metadata["waveform"]["tx_sha256"],
    }


def features(csi, valid):
    if csi.shape != (BURSTS, 1272) or valid.shape != (BURSTS,):
        raise ValueError("Expected 20 bursts with 1,272 CSI subcarriers per burst")
    usable = valid & np.isfinite(csi).all(axis=1)
    if usable.sum() < MIN_VALID:
        return None
    db = 20 * np.log10(np.maximum(np.abs(csi[usable]), 1e-12))
    median = np.median(db, axis=0)
    return median.reshape(-1, SUBBAND_SIZE).mean(axis=1)


def fit(groups):
    samples = np.concatenate(list(groups.values()))
    scale = np.maximum(samples.std(axis=0), 1.0)
    return scale


def predict(feature, groups, scale):
    """Compare the median distance to the three closest examples per class."""
    scores = {}
    for label, examples in groups.items():
        distances = np.sqrt(np.mean(((examples - feature) / scale) ** 2, axis=1))
        neighbors = min(3, len(examples))
        scores[label] = float(np.median(np.partition(distances, neighbors - 1)[:neighbors]))
    first, second = sorted(scores, key=scores.get)[:2]
    margin = (scores[second] - scores[first]) / max(scores[second], 1e-12)
    return first, margin


def classify(feature, groups, scale):
    label, margin = predict(feature, groups, scale)
    return label if margin >= MIN_MARGIN else "undecided"


def presence_examples(groups):
    return {"empty": groups["empty"],
            "present": np.concatenate([rows for label, rows in groups.items() if label != "empty"])}


def train(settings):
    signature = settings_signature(settings)
    groups = {}
    for label, _ in LABELS.values():
        rows = []
        skipped = Counter()
        for path in sorted((ROOT / "captures" / label).glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                metadata = json.loads(data["metadata_json"].item())
                if metadata["label"] != label or capture_signature(metadata) != signature:
                    skipped["settings or label mismatch"] += 1
                    continue
                row = features(data["csi"], data["valid"])
            if row is None:
                skipped["too few valid bursts"] += 1
            else:
                rows.append(row)
        print(f"{label}: {len(rows)} usable; {dict(skipped)}")
        if rows:
            groups[label] = np.stack(rows)
    if "empty" not in groups or len(groups) < 2 or any(len(rows) < 5 for rows in groups.values()):
        raise ValueError("Need empty and at least one occupied label with five usable files each")

    training, evaluation = {}, {}
    for label, rows in groups.items():
        split = len(rows) - max(1, len(rows) // 5)
        training[label], evaluation[label] = rows[:split], rows[split:]
    presence = presence_examples(training)
    scale = fit(presence)
    hits = total = undecided = 0
    for label, rows in evaluation.items():
        predicted = Counter(classify(row, presence, scale) for row in rows)
        hits += predicted["empty" if label == "empty" else "present"]
        total += len(rows)
        undecided += predicted["undecided"]
        print(f"Holdout {label}: {dict(predicted)}")
    print(f"Chronological file holdout: {hits}/{total} correct, {undecided} undecided")

    presence = presence_examples(groups)
    with MODEL_PATH.open("wb") as handle:
        np.savez_compressed(handle, scale=fit(presence), signature=json.dumps(signature),
                            **presence)
    print(f"Model saved to {MODEL_PATH.name}")


def infer(settings):
    with np.load(MODEL_PATH, allow_pickle=False) as model:
        if json.loads(model["signature"].item()) != settings_signature(settings):
            raise ValueError("Current RF settings differ from the trained model")
        groups = {label: model[label] for label in ("empty", "present")}
        scale = model["scale"]
    status = "Waiting for 20 RX bursts"
    display = "—"

    def on_batch(rows):
        nonlocal status, display
        csi = np.stack([decoded["csi_mean"] for _, decoded, _ in rows])
        valid = np.array([decoded["valid"] for _, decoded, _ in rows])
        feature = features(csi, valid)
        quality = f"CSI {valid.sum()}/{BURSTS} valid"
        if feature is None:
            display = "Undecided"
            status = f"Insufficient CSI  |  {quality}"
        else:
            label = classify(feature, groups, scale)
            display = {"undecided": "Undecided", "empty": "No person", "present": "Person detected"}[label]
            status = quality
        return False

    show_live(
        settings, on_batch=on_batch, capture_status=lambda: status,
        require_approval=False, prediction_text=lambda: display,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "live"))
    args = parser.parse_args()
    settings = json.loads(SETTINGS_FILE.read_text(encoding="utf-8-sig"))
    if args.mode == "train":
        train(settings)
    else:
        infer(settings)

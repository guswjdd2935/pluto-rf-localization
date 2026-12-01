"""Collect labeled Pluto OFDM captures for the distance demo."""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

ROOT = Path(__file__).resolve().parent
COLLECTION = ROOT.parent.parent / "PLUTO_RF_SENSING" / "experiment" / "collection"
sys.path.insert(0, str(COLLECTION))

from rfcollector.config import validate_settings
from rfcollector.live import BATCH_SIZE as BURSTS, show_live
from rfcollector.paths import SETTINGS_FILE
from rfcollector.waveform import make_waveform


LABELS = {"0": ("empty", None), "1": ("0.5m", 0.5), "2": ("1.0m", 1.0), "3": ("1.5m", 1.5)}
FILES_PER_LABEL = 30


def collect_label(label, distance, settings, cfg, waveform):
    saved = 0

    def save_batch(rows):
        nonlocal saved
        iq, results, receive_times = zip(*rows)
        print(f"[{saved + 1}/{FILES_PER_LABEL}]", end=" ", flush=True)
        save_capture(
            label, distance, cfg, waveform, np.stack(iq).astype(np.complex64),
            results, receive_times,
        )
        saved += 1
        return saved >= FILES_PER_LABEL

    show_live(
        settings,
        on_batch=save_batch,
        before_capture=f"{label}  |  RX preview  |  Click Start collection when ready.",
        capture_status=lambda: f"{label} · {saved}/{FILES_PER_LABEL} saved",
    )
    print(f"{label} 수집 종료 | {saved}/{FILES_PER_LABEL} 파일 저장")


def save_capture(label, distance, cfg, waveform, iq, results, receive_times):
    now = datetime.now(timezone.utc)
    folder = ROOT / "captures" / label
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y%m%dT%H%M%S}_{uuid4().hex[:8]}.npz"
    temporary = path.with_suffix(".npz.part")
    valid = np.array([row["valid"] for row in results], dtype=bool)
    csi = np.stack([row["csi_mean"] for row in results])
    csi[~valid] = np.nan + 1j * np.nan
    metadata = {
        "label": label,
        "distance_m": distance,
        "distance_origin": "TX/RX antenna midpoint",
        "recorded_at_utc": now.isoformat(),
        "center_frequency_hz": cfg.center_frequency,
        "sample_rate_hz": cfg.sample_rate,
        "rf_bandwidth_hz": cfg.rf_bandwidth,
        "tx_gain_db": cfg.tx_gain,
        "rx_gain_db": cfg.rx_gain,
        "waveform": waveform.metadata(),
    }
    try:
        with temporary.open("xb") as handle:
            np.savez_compressed(
                handle, iq=iq, csi=csi, valid=valid, signed_bins=waveform.signed_bins,
                frame_start=[row["frame_start"] for row in results],
                sync_score=[row["sync_score"] for row in results],
                cfo_hz=[row["cfo_hz"] for row in results],
                failure=[row["failure"] for row in results],
                host_receive_ns=receive_times,
                metadata_json=json.dumps(metadata),
            )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"저장 완료 {path.relative_to(ROOT)} | CSI 유효 {int(valid.sum())}/{BURSTS}")


def main():
    settings = json.loads(SETTINGS_FILE.read_text(encoding="utf-8-sig"))
    _, cfg = validate_settings(settings)
    waveform = make_waveform(cfg.waveform_settings())
    print("Pluto 거리 데이터 수집 | 안테나 중점에서 앞쪽 중앙선 기준")
    while True:
        choice = input("\n0 빈 공간 / 1 0.5 m / 2 1.0 m / 3 1.5 m / q 종료 > ").strip().lower()
        if choice == "q":
            return
        if choice not in LABELS:
            print("0~3 또는 q를 입력하세요.")
            continue
        label, distance = LABELS[choice]
        print(f"{label} 측정 준비 중.", flush=True)
        try:
            collect_label(label, distance, settings, cfg, waveform)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"수집 실패 [{cfg.uri}] {exc}")


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n수집을 종료합니다.")

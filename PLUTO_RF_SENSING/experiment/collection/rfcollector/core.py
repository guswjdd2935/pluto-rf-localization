"""Shared capture, monitoring, and storage primitives; Python 3.10+.

One thread owns the SDR. Bounded latest-only monitoring never discards stored IQ.
All timestamps are HOST API timestamps, not RF sample timestamps.
NR-inspired 2048/144-160/14 sounding waveform; v4 changes are NOT compatible with v3 IQ.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional
import csv
import hashlib
import json
import math
import os
import threading
import time

import numpy as np

from .spectrum import SpectrumComparison
from .waveform import decode

NS = 1_000_000_000
QC = {"min_repeat_score": 0.70, "min_sync_score": 0.30, "max_pilot_residual_db": -8.0}


@dataclass
class Config:
    uri: str = "ip:192.168.2.1"
    center_frequency: int = 2_450_000_000
    sample_rate: int = 30_720_000
    rf_bandwidth: int = 20_000_000
    samples: int = 65536
    rx_gain: float = 40.0
    tx_gain: float = -30.0
    tx_peak: float = 4096.0
    seconds: float = 8.0
    stabilize_s: float = 3.0
    monitor_hz: float = 10.0
    memory_mib: int = 1024
    timeout_ms: int = 3000
    baseline_pairs: int = 16
    full_scale_override: Optional[float] = None
    simulate: bool = False
    offline_csi: bool = True

    def validate(self):
        for k in (
            "seconds",
            "stabilize_s",
            "monitor_hz",
            "rx_gain",
            "tx_gain",
            "tx_peak",
        ):
            if not math.isfinite(float(getattr(self, k))):
                raise ValueError(f"{k} must be finite")
        if (self.sample_rate, self.rf_bandwidth, self.samples) != (
            30_720_000,
            20_000_000,
            65536,
        ):
            raise ValueError(
                "이번 단일 설정은 Fs=30.72M, RF BW=20M, burst=65536입니다."
            )
        if not 325_000_000 <= self.center_frequency <= 3_800_000_000:
            raise ValueError(
                "진단 중심 주파수 범위: 325MHz~3.8GHz; 송신 허용 여부는 별도 확인."
            )
        if not (-89.75 <= self.tx_gain <= 0 and -3 <= self.rx_gain <= 71):
            raise ValueError("Gain 범위 오류")
        if not 1 <= self.tx_peak <= 16384:
            raise ValueError("TX peak must be 1..16384 codes")
        if not 0.01 <= self.seconds <= 60 or not 0 <= self.stabilize_s <= 600:
            raise ValueError("기록은 0.01~60초, 안정화는 0~600초")
        if not 1 <= self.monitor_hz <= 30 or not 1 <= self.memory_mib <= 1024:
            raise ValueError("Monitor 1..30Hz / raw memory 1..1024MiB")
        if not 100 <= self.timeout_ms <= 10_000 or not 1 <= self.baseline_pairs <= 100:
            raise ValueError("Timeout or baseline count outside diagnostic range")
        if self.full_scale_override is not None and (
            not math.isfinite(self.full_scale_override) or self.full_scale_override <= 1
        ):
            raise ValueError(
                "Full scale override must be a verified positive code value"
            )

    @property
    def capacity(self):
        return self.memory_mib * 1024**2 // (self.samples * 8)

    def waveform_settings(self):
        return dict(
            fft_size=2048,
            cp_samples=144,
            reference_symbols=14,
            seed=42,
            tx_peak_code=self.tx_peak,
            sample_rate_hz=self.sample_rate,
        )


def clean_json(obj):
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean_json(obj.tolist())
    if isinstance(obj, np.generic):
        return clean_json(obj.item())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def atomic_json(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(clean_json(value), f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def atomic_npy(path: Path, value):
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        np.save(f, value, allow_pickle=False)
    os.replace(tmp, path)


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def stats(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if not len(a):
        return {
            "n": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    return dict(
        n=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        p99=float(np.percentile(a, 99)),
        max=float(a.max()),
    )


def as_iq(value, samples):
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError("RX0 only: received multiple channel arrays")
        value = value[0]
    a = np.asarray(value)
    if a.shape != (samples,) or not np.iscomplexobj(a):
        raise ValueError(f"Unexpected IQ shape/dtype: {a.shape}/{a.dtype}")
    return a


def quick_metrics(iq, full_scale=None):
    """No normalization of stored IQ. Digital rails != analog overload detector."""
    finite = np.isfinite(iq)
    r = {
        "finite": bool(finite.all()),
        "nonfinite_samples": int((~finite).sum()),
        "component_peak_code": None,
        "complex_rms_code": None,
        "mean_power_code2": None,
        "dc_magnitude_code": None,
        "component_peak_dbfs": None,
        "digital_rail_fraction": None,
        "digital_rail_samples": None,
        "full_scale_known": full_scale is not None,
    }
    if not r["finite"]:
        return r
    power = iq.real.astype(np.float64) ** 2 + iq.imag.astype(np.float64) ** 2
    peak = float(max(np.max(np.abs(iq.real)), np.max(np.abs(iq.imag))))
    r.update(
        component_peak_code=peak,
        complex_rms_code=float(np.sqrt(power.mean())),
        mean_power_code2=float(power.mean()),
        dc_magnitude_code=float(abs(iq.mean())),
    )
    if full_scale is not None:
        rail = (
            (iq.real >= full_scale - 1)
            | (iq.real <= -full_scale)
            | (iq.imag >= full_scale - 1)
            | (iq.imag <= -full_scale)
        )
        r.update(
            component_peak_dbfs=float(20 * np.log10(max(peak, 1e-12) / full_scale)),
            digital_rail_fraction=float(rail.mean()),
            digital_rail_samples=int(rail.sum()),
        )
    return r


class LatestSlot:
    """Single latest-item slot. Nonblocking producer; only monitor jobs may be skipped."""

    def __init__(self):
        self.lock = threading.Lock()
        self.item = None
        self.offered = self.replaced = self.busy_skipped = self.taken = 0

    def offer(self, item):
        self.offered += 1
        if not self.lock.acquire(blocking=False):
            self.busy_skipped += 1
            return False
        try:
            if self.item is not None:
                self.replaced += 1
            self.item = item
        finally:
            self.lock.release()
        return True

    def take(self):
        with self.lock:
            item, self.item = self.item, None
        if item is not None:
            self.taken += 1
        return item

    def counters(self):
        return {
            k: getattr(self, k)
            for k in ("offered", "replaced", "busy_skipped", "taken")
        }


class Monitor(threading.Thread):
    def __init__(self, cfg, wf, inbox, outbox, full_scale=None):
        super().__init__(name="OFDM-monitor", daemon=False)
        self.cfg, self.wf, self.inbox, self.outbox = cfg, wf, inbox, outbox
        self.full_scale = full_scale
        self.finish = threading.Event()
        self.rows = []
        self.counts = {}
        self.last_result = None
        self.spectra = SpectrumComparison(
            cfg.sample_rate,
            wf.samples,
            outer_hz=float(int(np.max(np.abs(wf.signed_bins))) * wf.fs / wf.nfft),
            spacing_hz=wf.fs / wf.nfft,
        )

    def run(self):
        while True:
            job = self.inbox.take()
            if job is None:
                if self.finish.is_set():
                    break
                self.finish.wait(
                    0.005
                )  # This is the monitor, never the RX timing loop.
                continue
            phase, idx, receive_ns, iq, quick = job
            t0 = time.perf_counter_ns()
            try:
                d = decode(iq, self.wf, QC)
                psd = self.spectra.update(phase, idx, receive_ns, iq)
                small = {
                    k: d[k]
                    for k in (
                        "valid",
                        "sync_score",
                        "repeat_score",
                        "cfo_hz",
                        "frame_start",
                        "pilot_residual_db",
                        "failure",
                    )
                }
                small.update(
                    phase=phase,
                    iq_index=idx,
                    host_receive_ns=receive_ns,
                    decode_ms=(time.perf_counter_ns() - t0) / 1e6,
                )
                self.rows.append(small)
                c = self.counts.setdefault(phase, {"checked": 0, "valid": 0})
                c["checked"] += 1
                c["valid"] += int(d["valid"])
                value = dict(
                    small,
                    quick=quick,
                    spectrum_comparison=psd,
                    frequency_mhz=psd["frequency_mhz"],
                    spectrum_db_code=psd["on_psd_db"],
                    csi_magnitude=np.abs(d["csi_mean"]).astype(float),
                    signed_subcarriers=self.wf.signed_bins.copy(),
                    checked=c["checked"],
                    checked_valid=c["valid"],
                    inspected_at_ns=time.perf_counter_ns(),
                )
            except Exception as exc:
                small = dict(
                    phase=phase,
                    iq_index=idx,
                    host_receive_ns=receive_ns,
                    valid=False,
                    failure=f"monitor_exception: {type(exc).__name__}: {exc}",
                )
                self.rows.append(small)
                value = dict(small, inspected_at_ns=time.perf_counter_ns(), quick=quick)
            self.last_result = value
            self.outbox.offer(value)


@dataclass
class Capture:
    iq: np.ndarray
    rows: list
    origin_ns: int
    end_ns: int
    deadline_ns: int
    status: str
    error: Optional[str]
    malformed_payload: Optional[np.ndarray] = None


def capture_window(
    radio,
    cfg,
    stop,
    inbox,
    progress,
    storage=None,
    now_ns: Callable[[], int] = time.perf_counter_ns,
):
    """No sleep, slot scheduling, rate target, GUI calls, disk writes, or CSI decode here."""
    if storage is None:
        storage = np.empty((cfg.capacity, cfg.samples), dtype="<c8")
        storage.fill(0)  # Pre-touch before the timed window, not while capturing.
    rows = []
    status, error, malformed = "WINDOW_FINISHED", None, None
    origin = now_ns()
    deadline = origin + int(round(cfg.seconds * NS))
    next_monitor, next_progress = origin, origin
    n, previous = 0, None
    try:
        while not stop.is_set() and now_ns() < deadline:
            if n >= len(storage):
                status = "MEMORY_LIMIT_STOPPED"
                break
            raw, t = radio.read_pair()
            try:
                x = as_iq(raw, cfg.samples)
            except Exception:
                try:
                    malformed = np.asarray(raw).copy()
                except Exception:
                    pass
                raise
            storage[n] = x  # Raw-scale complex64; no amplitude/phase normalization.
            copy_end = now_ns()
            r = dict(
                t,
                iq_index=n,
                copy_done_ns=copy_end,
                completed_within_window=copy_end <= deadline,
                driver_dtype=str(x.dtype),
            )
            # Commit raw before auxiliary QC, preserving it even if diagnostics fail.
            rows.append(r)
            n += 1
            q = quick_metrics(storage[n - 1], radio.full_scale)
            r.update(q)
            r["identical_to_previous"] = bool(
                previous is not None and np.array_equal(storage[n - 1], previous)
            )
            previous = storage[n - 1]
            r["qc_done_ns"] = now_ns()
            current = r["qc_done_ns"]
            if current >= next_monitor:
                view = storage[n - 1].view()
                view.flags.writeable = False
                inbox.offer(("CAPTURE", n - 1, t["keep_return_ns"], view, q))
                next_monitor = current + int(NS / cfg.monitor_hz)
            if current >= next_progress:
                progress.offer(
                    dict(
                        phase="CAPTURE",
                        n=n,
                        elapsed_s=(current - origin) / NS,
                        mean_hz=n / max((current - origin) / NS, 1e-9),
                        quick=q,
                        last_return_ns=t["keep_return_ns"],
                    )
                )
                next_progress = current + 100_000_000
        if stop.is_set() and status == "WINDOW_FINISHED":
            status = "USER_STOPPED"
    except Exception as exc:
        status, error = "RX_OR_QC_ERROR", f"{type(exc).__name__}: {exc}"
    end = now_ns()
    return Capture(storage[:n], rows, origin, end, deadline, status, error, malformed)


def capture_summary(cap: Capture, cfg: Config):
    rows = cap.rows
    gaps = np.diff([r["keep_return_ns"] for r in rows]) / 1e6
    within = sum(r["completed_within_window"] for r in rows)
    elapsed = (cap.end_ns - cap.origin_ns) / NS
    rail_rows = [r for r in rows if r.get("digital_rail_fraction") is not None]
    return dict(
        status=cap.status,
        error=cap.error,
        saved_bursts=len(rows),
        completed_within_window=within,
        completed_after_window=len(rows) - within,
        requested_seconds=cfg.seconds,
        elapsed_host_seconds=elapsed,
        host_rate_window_hz=(
            within / cfg.seconds if cap.status == "WINDOW_FINISHED" else None
        ),
        host_rate_observed_hz=len(rows) / max(elapsed, 1e-9),
        raw_duration_sum_s=len(rows) * cfg.samples / cfg.sample_rate,
        host_keep_return_gap_ms=stats(gaps),
        host_gaps_above_20ms=int(np.sum(gaps > 20)),
        host_gaps_above_50ms=int(np.sum(gaps > 50)),
        discard_rx_ms=stats(
            [(r["discard_return_ns"] - r["request_ns"]) / 1e6 for r in rows]
        ),
        keep_rx_ms=stats(
            [(r["keep_return_ns"] - r["keep_request_ns"]) / 1e6 for r in rows]
        ),
        pair_and_copy_ms=stats(
            [(r["copy_done_ns"] - r["request_ns"]) / 1e6 for r in rows]
        ),
        quick_qc_ms=stats(
            [
                (r["qc_done_ns"] - r["copy_done_ns"]) / 1e6
                for r in rows
                if "qc_done_ns" in r
            ]
        ),
        nonfinite_bursts=sum(not r.get("finite", True) for r in rows),
        digital_rail_bursts=(
            sum(r["digital_rail_fraction"] > 0 for r in rail_rows)
            if rail_rows
            else None
        ),
        identical_adjacent_bursts=sum(
            r.get("identical_to_previous", False) for r in rows
        ),
        identical_is_not_proof_of_stale_data=True,
        raw_bytes=int(cap.iq.nbytes),
        phase_origin_perf_counter_ns=cap.origin_ns,
        phase_deadline_perf_counter_ns=cap.deadline_ns,
        phase_end_perf_counter_ns=cap.end_ns,
        target_hz=None,
        target_burst_count=None,
        pacing="none",
        hardware_timestamp_available=False,
        rf_freshness_verified=False,
        rf_continuity_verified=False,
        iio_overrun_count_measured=False,
    )


def write_csv(path, rows, columns=None):
    if columns is None:
        columns = list(dict.fromkeys(k for r in rows for k in r)) or ["no_records"]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def save_capture(folder, cap, cfg):
    atomic_npy(folder / "raw_iq.npy", cap.iq)
    atomic_npy(
        folder / "within_window.npy",
        np.asarray([r["completed_within_window"] for r in cap.rows], dtype=bool),
    )
    if cap.malformed_payload is not None and cap.malformed_payload.dtype != object:
        atomic_npy(folder / "malformed_last_rx.npy", cap.malformed_payload)
    csv_rows = []
    for r in cap.rows:
        d = dict(r)
        for k in (
            "request_ns",
            "discard_return_ns",
            "keep_request_ns",
            "keep_return_ns",
            "copy_done_ns",
            "qc_done_ns",
        ):
            if k in r:
                d[k.replace("_ns", "_relative_ms")] = (r[k] - cap.origin_ns) / 1e6
        csv_rows.append(d)
    write_csv(folder / "timing.csv", csv_rows)
    return {
        "raw_iq.npy": sha256(folder / "raw_iq.npy"),
        "within_window.npy": sha256(folder / "within_window.npy"),
        "timing.csv": sha256(folder / "timing.csv"),
    }


def decode_all(folder, cap, cfg, wf, notify):
    n = len(cap.rows)
    mean = np.full((n, len(wf.signed_bins)), np.nan + 1j * np.nan, dtype=np.complex64)
    uncorrected = mean.copy()
    per_symbol = np.full(
        (n, wf.n_symbols, len(wf.signed_bins)), np.nan + 1j * np.nan, dtype=np.complex64
    )
    cpe = np.full((n, wf.n_symbols), np.nan, dtype=np.float32)
    valid = np.zeros(n, dtype=bool)
    details = []
    for i, x in enumerate(cap.iq):
        try:
            d = decode(x, wf, QC)
            mean[i], uncorrected[i], per_symbol[i], cpe[i], valid[i] = (
                d["csi_mean"],
                d["csi_mean_uncorrected_cpe"],
                d["csi_per_symbol"],
                d["symbol_cpe_rad"],
                d["valid"],
            )
            details.append(
                dict(
                    iq_index=i,
                    **{
                        k: d[k]
                        for k in (
                            "valid",
                            "sync_score",
                            "repeat_score",
                            "cfo_hz",
                            "frame_start",
                            "pilot_residual_db",
                            "failure",
                        )
                    },
                )
            )
        except Exception as exc:
            details.append(
                dict(iq_index=i, valid=False, failure=f"decoder_exception: {exc}")
            )
        if i % 100 == 0:
            notify("postprogress", f"전체 CSI 검사 {i}/{n} — TX 종료, Raw IQ 저장 완료")
    tmp = folder / "csi.npz.tmp"
    with tmp.open("wb") as f:
        np.savez(
            f,
            csi_mean=mean,
            csi_mean_uncorrected_cpe=uncorrected,
            csi_per_symbol=per_symbol,
            symbol_cpe_rad=cpe,
            valid=valid,
            signed_subcarriers=wf.signed_bins,
            host_return_relative_s=np.asarray(
                [(r["keep_return_ns"] - cap.origin_ns) / NS for r in cap.rows]
            ),
            within_window=np.asarray(
                [r["completed_within_window"] for r in cap.rows], dtype=bool
            ),
        )
    os.replace(tmp, folder / "csi.npz")
    write_csv(folder / "csi_quality.csv", details)
    inside = np.asarray([r["completed_within_window"] for r in cap.rows], dtype=bool)
    return dict(
        checked=n,
        valid=int(valid.sum()),
        fraction=float(valid.mean()) if n else None,
        within_window_checked=int(inside.sum()),
        within_window_valid=int(valid[inside].sum()),
        validity_definition="custom decoder thresholds, not human sensing accuracy or calibrated EVM",
        thresholds=QC,
        calibrated_absolute_phase=False,
        cross_burst_phase_aligned=False,
    )

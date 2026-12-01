"""Display-only two-sided Welch PSD and phase-local linear-power averaging.

No RF controls, no scipy dependency, and no mutation/normalization of input IQ.
Units are receiver raw-code^2/Hz, NOT dBm, dBFS, or calibrated transmitter power.
Separate IQ bursts are never concatenated before the FFT.
"""

from __future__ import annotations

from collections import deque
from typing import Optional
import threading

import numpy as np

NPERSEG = 512
NOVERLAP = 256
AVERAGE_BURSTS = 20
PSD_FLOOR = 1e-30  # Numerical log floor only, never a measured noise floor.


def power_db(power):
    """Take logs AFTER power averaging. Preserve missing values as NaN."""
    x = np.asarray(power, dtype=np.float64)
    valid = np.isfinite(x) & (x >= 0)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    out[valid] = 10.0 * np.log10(np.maximum(x[valid], PSD_FLOOR))
    return out


def welch_psd(iq, fs: float, nperseg: int = NPERSEG, noverlap: int = NOVERLAP):
    """Two-sided PSD, periodic Hann, 50% overlap by default, NO DC removal.

    Matches scipy.signal.welch(window=periodic_Hann, detrend=False,
    scaling='density', return_onesided=False, average='mean') + fftshift.
    Raises on invalid/short IQ rather than silently padding or replacing it.
    """
    x = np.asarray(iq)
    if x.ndim != 1 or not np.iscomplexobj(x):
        raise ValueError("Welch preview needs one-dimensional complex IQ")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("sample rate must be positive and finite")
    if (
        not isinstance(nperseg, (int, np.integer))
        or nperseg < 4
        or not isinstance(noverlap, (int, np.integer))
        or not 0 <= noverlap < nperseg
    ):
        raise ValueError("invalid Welch segment/overlap")
    if len(x) < nperseg or not np.isfinite(x).all():
        raise ValueError("short or nonfinite IQ: preview not available")
    step = nperseg - noverlap
    # Read-only sliding view; multiplication creates a new array.
    segments = np.lib.stride_tricks.sliding_window_view(x, nperseg)[::step]
    window = np.hanning(nperseg + 1)[:-1]  # periodic Hann, not symmetric Hann
    transformed = np.fft.fft(segments * window, axis=-1)
    density = np.mean(np.abs(transformed) ** 2, axis=0) / (fs * np.dot(window, window))
    frequency_hz = np.fft.fftshift(np.fft.fftfreq(nperseg, d=1.0 / fs))
    return frequency_hz, np.fft.fftshift(density)


def band_masks(frequency_hz, fs: float, outer_hz: float, spacing_hz: float):
    """Diagnostic bands; not regulatory masks or an occupied-bandwidth estimate."""
    f = np.abs(np.asarray(frequency_hz))
    inside = (f >= spacing_hz / 2) & (f <= outer_hz)
    edge = (f >= outer_hz + 2 * spacing_hz) & (f <= fs / 2 - spacing_hz / 2)
    return inside, edge


def _mean_power(values, mask) -> Optional[float]:
    a = np.asarray(values, dtype=float)
    ok = mask & np.isfinite(a) & (a >= 0)
    return float(a[ok].mean()) if ok.any() else None


def _ratio_db(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or a <= 0 or b <= 0:
        return None
    return float(10 * np.log10(a / b))


def comparison_metrics(f, on, off, fs, outer_hz, spacing_hz):
    inside, edge = band_masks(f, fs, outer_hz, spacing_hz)
    a, b = _mean_power(on, inside), _mean_power(off, inside)
    c, d = _mean_power(on, edge), _mean_power(off, edge)
    return dict(
        inband_on_off_db=_ratio_db(a, b),
        edge_on_off_db=_ratio_db(c, d),
        inband_edge_db=_ratio_db(a, c),
        calibrated_snr=False,
        diagnostic_only=True,
    )


class SpectrumComparison:
    """Monitor-owned rolling PSD, with thread-safe frozen TX-off baseline.

    set_baseline() is called before TX starts and before timed acquisition.
    update() only processes monitor-selected bursts, never drives the receiver.
    A phase change resets the ON history to avoid mixing preview and capture.
    """

    def __init__(
        self,
        fs,
        waveform,
        outer_hz=8_125_000.0,
        spacing_hz=312_500.0,
        history=AVERAGE_BURSTS,
    ):
        if not isinstance(history, int) or history < 1:
            raise ValueError("history must be a positive integer")
        self.fs = float(fs)
        self.outer_hz, self.spacing_hz = float(outer_hz), float(spacing_hz)
        self.history = history
        self.frequency, self.reference = welch_psd(waveform, self.fs)
        self.off = np.full_like(self.reference, np.nan)
        self.off_count = self.off_rejected = self.off_requested = 0
        self.baseline_ready = False
        self.lock = threading.Lock()
        self.phase = None
        self.window = deque(maxlen=history)
        self.phase_skipped = 0
        self.last = None

    def set_baseline(self, bursts):
        good, rejected = [], 0
        for iq in bursts:
            try:
                _, p = welch_psd(iq, self.fs)
                good.append(p)
            except ValueError:
                rejected += 1
        off = np.mean(good, axis=0) if good else np.full_like(self.reference, np.nan)
        with self.lock:
            self.off = off
            self.off_count, self.off_rejected = len(good), rejected
            self.off_requested = len(good) + rejected
            self.baseline_ready = True
        return dict(
            requested=len(good) + rejected, included=len(good), rejected=rejected
        )

    def update(self, phase, index, receive_ns, iq):
        if phase != self.phase:
            self.window.clear()
            self.phase, self.phase_skipped = phase, 0
        with self.lock:
            off = self.off.copy()
            off_count, off_rejected = self.off_count, self.off_rejected
            off_requested, baseline_ready = self.off_requested, self.baseline_ready
        failure = ""
        try:
            _, current = welch_psd(iq, self.fs)
            if phase != "TX_OFF":
                self.window.append((current, int(receive_ns), int(index)))
        except ValueError as exc:
            current = np.full_like(self.reference, np.nan)
            self.phase_skipped += 1
            failure = str(exc)
        # No TX-OFF samples are ever included in the ON rolling average.
        on = (
            np.mean([x[0] for x in self.window], axis=0)
            if self.window
            else np.full_like(self.reference, np.nan)
        )
        inside, _ = band_masks(self.frequency, self.fs, self.outer_hz, self.spacing_hz)
        shift = _ratio_db(_mean_power(on, inside), _mean_power(self.reference, inside))
        ref_shifted = (
            power_db(self.reference) + shift
            if shift is not None
            else np.full_like(self.reference, np.nan)
        )
        snapshot = dict(
            phase=phase,
            frequency_mhz=self.frequency / 1e6,
            latest_psd_db=power_db(current),
            on_psd_db=power_db(on),
            off_psd_db=power_db(off),
            tx_shape_db=ref_shifted,
            on_psd_linear=on,
            off_psd_linear=off,
            tx_reference_psd_linear=self.reference.copy(),
            tx_shape_shift_db=shift,
            average_bursts=len(self.window),
            history_limit=self.history,
            off_bursts=off_count,
            off_rejected=off_rejected,
            off_requested=off_requested,
            baseline_ready=baseline_ready,
            spectrum_failure=failure,
            phase_psd_skipped=self.phase_skipped,
            current_psd_valid=not bool(failure),
            average_host_span_s=(
                (self.window[-1][1] - self.window[0][1]) / 1e9
                if len(self.window) > 1
                else 0.0
            ),
            first_iq_index=self.window[0][2] if self.window else None,
            last_iq_index=self.window[-1][2] if self.window else None,
            first_host_receive_ns=self.window[0][1] if self.window else None,
            last_host_receive_ns=self.window[-1][1] if self.window else None,
            sample_rate_hz=self.fs,
            outer_active_center_hz=self.outer_hz,
            subcarrier_spacing_hz=self.spacing_hz,
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            segments_per_current_burst=(
                1 + (len(iq) - NPERSEG) // (NPERSEG - NOVERLAP)
                if len(iq) >= NPERSEG
                else 0
            ),
            dc_removed=False,
            power_units="receiver_raw_code_squared_per_hz",
            tx_shape_is_measurement=False,
            calibrated_dbm=False,
            averaged_in_linear_power=True,
            concatenated_bursts=False,
            metrics=comparison_metrics(
                self.frequency, on, off, self.fs, self.outer_hz, self.spacing_hz
            ),
        )
        self.last = snapshot
        return snapshot

    def descriptor(self):
        return dict(
            estimator="two-sided Welch; periodic Hann; linear-power mean",
            nperseg=NPERSEG,
            noverlap=NOVERLAP,
            nfft=NPERSEG,
            bin_spacing_hz=self.fs / NPERSEG,
            dc_removed=False,
            rolling_bursts=self.history,
            reset_on_phase_change=True,
            baseline_requested=self.off_requested,
            baseline_valid=self.off_count,
            baseline_rejected=self.off_rejected,
            spectrum_scope="recent monitor-selected bursts, NOT all recorded IQ",
            units="receiver raw-code^2/Hz; not dBm or dBFS",
            reference="digital TX waveform; display-aligned by ON inband mean power",
            reference_is_rf_measurement=False,
            reference_affects_raw_iq=False,
            concatenated_bursts=False,
            guard_metric="outer center + 2*SCS to Fs/2 - SCS/2; diagnostic, not emission mask",
        )


def save_comparison(folder, snapshot, descriptor, mode):
    """Call only after the timed capture; CSV/NPZ/JSON retain physical power units."""
    import csv
    import json
    import os
    from pathlib import Path

    p = Path(folder)
    if snapshot is None:
        return {"saved": False, "reason": "no spectrum snapshot available"}
    array_keys = (
        "frequency_mhz",
        "latest_psd_db",
        "on_psd_db",
        "off_psd_db",
        "tx_shape_db",
        "on_psd_linear",
        "off_psd_linear",
        "tx_reference_psd_linear",
    )
    arrays = {k: snapshot[k] for k in array_keys}
    tmp = p / "spectrum_comparison.npz.tmp"
    with tmp.open("wb") as stream:
        np.savez(stream, **arrays)
    os.replace(tmp, p / "spectrum_comparison.npz")
    tmp = p / "spectrum_comparison.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        columns = (
            "frequency_mhz",
            "off_psd_db",
            "on_psd_db",
            "latest_psd_db",
            "tx_shape_db",
        )
        writer.writerow(columns)
        for values in zip(*(arrays[k] for k in columns)):
            writer.writerow([float(v) if np.isfinite(v) else "" for v in values])
    os.replace(tmp, p / "spectrum_comparison.csv")
    meta = {k: v for k, v in snapshot.items() if k not in array_keys}
    meta.update(
        mode=mode,
        estimator=descriptor,
        note="Latest monitored rolling snapshot only; no RF freshness or continuity claim.",
    )
    tmp = p / "spectrum_comparison.json.tmp"
    tmp.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, p / "spectrum_comparison.json")
    return dict(
        saved=True,
        phase=snapshot["phase"],
        mode=mode,
        average_bursts=snapshot["average_bursts"],
        off_bursts=snapshot["off_bursts"],
        inband_on_off_db=snapshot["metrics"]["inband_on_off_db"],
        file_prefix="spectrum_comparison",
        scope="latest monitor-selected rolling average",
    )

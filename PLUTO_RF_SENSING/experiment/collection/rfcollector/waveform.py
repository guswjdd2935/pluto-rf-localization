"""3GPP NR-inspired 20 MHz, 15-kHz-SCS OFDM sensing waveform.

NOT a 3GPP-conformant 5G NR radio transmission: only numerology and resource
count are borrowed. An original known preamble and fully known QPSK sounding
symbols replace NR channels, mapping, and DM-RS. All received IQ stays raw.

ETSI TS 138 104 B.5.2-1: NFFT 2048, normal CP 144, EVM window 58.
3GPP TS 38.211: symbols 0 and 7 CP 160; all others CP 144.
3GPP TS 38.104 5.3.2: 20 MHz/15 kHz 106 RB = 1272 tones.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np

NFFT = 2048
SCS_HZ = 15000
SAMPLE_RATE = 30_720_000
CP_LENGTHS = np.array([160 if i in (0, 7) else 144 for i in range(14)], dtype=np.int32)
EVM_WINDOW_SAMPLES = 58  # EVM measurement parameter, never used as a CP length
SHORT_LEN = 256
LONG_LEN = 1024
PREAMBLE_LEN = 2 * SHORT_LEN + LONG_LEN
GUARD_LEN = 64
TONE_COUNT = 1272


@dataclass
class Waveform:
    samples: np.ndarray
    frame: np.ndarray
    preamble_useful: np.ndarray  # stored 1024-sample known matched-filter sequence
    reference_frequency: np.ndarray
    training_frequency: np.ndarray  # known long preamble reference for metadata only
    signed_bins: np.ndarray
    fft_bins: np.ndarray
    fs: int
    nfft: int
    cp: int
    n_symbols: int
    guard: int
    scale: float
    cp_lengths: np.ndarray
    preamble_samples: int
    short_samples: np.ndarray
    long_samples: np.ndarray

    def metadata(self):
        return dict(
            kind="NR_inspired_20MHz_15kHz_custom_sounding_NOT_5G_NR",
            fs=self.fs,
            nfft=self.nfft,
            cp=self.cp,
            cp_lengths=self.cp_lengths.tolist(),
            evm_window_samples=EVM_WINDOW_SAMPLES,
            evm_window_applied_to_capture=False,
            nr_resource_blocks=106,
            n_symbols=self.n_symbols,
            active_subcarriers=len(self.signed_bins),
            signed_bins=self.signed_bins.tolist(),
            preamble_samples=self.preamble_samples,
            preamble_structure="256-sample short repeated twice + 1024-sample known matched training",
            frame_samples=len(self.frame),
            cyclic_tx_samples=len(self.samples),
            guard_samples=self.guard,
            scale=self.scale,
            tx_sha256=hashlib.sha256(self.samples.tobytes()).hexdigest(),
            subcarrier_spacing_hz=self.fs / self.nfft,
            outer_active_center_hz=float(
                int(np.max(np.abs(self.signed_bins))) * self.fs / self.nfft
            ),
            useful_symbol_us=1e6 * self.nfft / self.fs,
            cp_us=1e6 * self.cp / self.fs,
            long_cp_us=1e6 * 160 / self.fs,
            tx_peak_code=float(np.max(np.abs(self.samples))),
            papr_db=float(
                10
                * np.log10(
                    np.max(abs(self.samples) ** 2) / np.mean(abs(self.samples) ** 2)
                )
            ),
        )


def make_waveform(rf: dict) -> Waveform:
    n, cp, m = rf["fft_size"], rf["cp_samples"], rf["reference_symbols"]
    fs = int(rf["sample_rate_hz"])
    if (n, cp, m, fs) != (NFFT, 144, 14, SAMPLE_RATE):
        raise ValueError(
            "NR-like fixed setting: Fs=30.72MS/s NFFT=2048 CP=144/160 symbols=14"
        )
    bins = np.r_[np.arange(-636, 0), np.arange(1, 637)].astype(np.int32)
    fb = bins % n
    rng = np.random.default_rng(int(rf["seed"]))
    qpsk = np.array([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], np.complex128) / np.sqrt(2)
    short = qpsk[rng.integers(0, 4, SHORT_LEN)]
    long = qpsk[rng.integers(0, 4, LONG_LEN)]
    refs = np.zeros((m, n), np.complex128)
    refs[:, fb] = qpsk[rng.integers(0, 4, (m, TONE_COUNT))]
    td = np.fft.ifft(refs, axis=1) * np.sqrt(n)
    seq = [np.r_[td[i, -int(cp_i) :], td[i]] for i, cp_i in enumerate(CP_LENGTHS)]
    frame_unscaled = np.concatenate(
        [short, short, long] + seq + [np.zeros(GUARD_LEN, dtype=np.complex128)]
    )
    assert len(frame_unscaled) == (PREAMBLE_LEN + 30720 + GUARD_LEN) == 32320
    scale = float(rf["tx_peak_code"]) / float(np.max(np.abs(frame_unscaled)))
    frame = (frame_unscaled * scale).astype(np.complex64)
    wf = Waveform(
        samples=np.tile(frame, 4),
        frame=frame,
        preamble_useful=(long * scale).astype(np.complex64),
        reference_frequency=(refs[:, fb] * scale).astype(np.complex64),
        training_frequency=(long * scale).astype(np.complex64),
        signed_bins=bins,
        fft_bins=fb,
        fs=fs,
        nfft=n,
        cp=cp,
        n_symbols=m,
        guard=GUARD_LEN,
        scale=scale,
        cp_lengths=CP_LENGTHS.copy(),
        preamble_samples=PREAMBLE_LEN,
        short_samples=(short * scale).astype(np.complex64),
        long_samples=(long * scale).astype(np.complex64),
    )
    return wf


def _rolling_energy(a, length):
    z = np.r_[0, np.cumsum(np.abs(a) ** 2)]
    return np.maximum(z[length:] - z[:-length], 0.0)


def _matched(x, template):
    """Complex normalized matched filter in O(N log N), unlike np.correlate O(NL)."""
    n = len(x)
    l = len(template)
    if n < l:
        return np.empty(0, dtype=np.float64)
    nfft = 1 << int((n + l - 2).bit_length())
    y = np.fft.ifft(np.fft.fft(x, nfft) * np.fft.fft(np.conj(template[::-1]), nfft))
    c = y[l - 1 : l - 1 + n - l + 1]
    en = _rolling_energy(x, l)
    den = np.sqrt(en * float(np.sum(np.abs(template) ** 2)))
    return np.abs(c) / np.maximum(den, 1e-20)


def decode(iq: np.ndarray, wf: Waveform, qc: dict) -> dict:
    n, m = wf.nfft, wf.n_symbols
    nc = len(wf.signed_bins)
    failure = dict(
        valid=False,
        sync_score=0.0,
        repeat_score=0.0,
        cfo_hz=float("nan"),
        frame_start=-1,
        pilot_residual_db=float("nan"),
        failure="unknown",
        csi_mean=np.full(nc, np.nan + 1j * np.nan, dtype=np.complex64),
        csi_mean_uncorrected_cpe=np.full(nc, np.nan + 1j * np.nan, dtype=np.complex64),
        csi_per_symbol=np.full((m, nc), np.nan + 1j * np.nan, dtype=np.complex64),
        symbol_cpe_rad=np.full(m, np.nan, dtype=np.float32),
    )
    x = np.asarray(iq, dtype=np.complex128)
    # >= 2*frame guarantees at least one entire repeated frame even at arbitrary RX offset.
    if x.ndim != 1 or len(x) < 2 * len(wf.frame) or not np.all(np.isfinite(x)):
        failure["failure"] = "invalid_shape_or_nonfinite"
        return failure
    x = x - x.mean()  # decoder-only DC removal; does not change the raw IQ
    if np.mean(np.abs(x) ** 2) < 1e-12:
        failure["failure"] = "zero_energy"
        return failure
    score = _matched(x, wf.long_samples.astype(np.complex128))
    lo = 2 * SHORT_LEN
    hi = len(x) - len(wf.frame) + 2 * SHORT_LEN
    if hi < lo:
        failure["failure"] = "no_full_frame"
        return failure
    k = lo + int(np.argmax(score[lo : hi + 1]))
    start = k - 2 * SHORT_LEN
    failure["frame_start"] = start
    failure["sync_score"] = float(score[k])
    if score[k] < qc["min_sync_score"]:
        failure["failure"] = "matched_training_failed"
        return failure
    p = wf.short_samples.size
    first = x[start : start + p]
    second = x[start + p : start + 2 * p]
    den = np.sqrt(np.sum(np.abs(first) ** 2) * np.sum(np.abs(second) ** 2)) + 1e-20
    v = np.vdot(first, second)
    repeat = float(abs(v) / den)
    failure["repeat_score"] = repeat
    if repeat < qc["min_repeat_score"]:
        failure["failure"] = "training_repeat_not_detected"
        return failure
    cfo = float(np.angle(v) * wf.fs / (2 * np.pi * p))
    failure["cfo_hz"] = cfo
    offsets = np.arange(len(x), dtype=np.float64)
    z = x * np.exp(-2j * np.pi * cfo * offsets / wf.fs)
    # Optional local refinement after CFO removal; not another global peak search.
    lower = max(lo, k - 24)
    upper = min(hi, k + 24)
    s2 = []
    t = wf.long_samples.astype(np.complex128)
    power_t = np.sum(abs(t) ** 2)
    for pos in range(lower, upper + 1):
        part = z[pos : pos + len(t)]
        s2.append(
            abs(np.vdot(t, part)) / (np.sqrt(np.sum(abs(part) ** 2) * power_t) + 1e-20)
        )
    best = lower + int(np.argmax(s2))
    sync = float(max(s2))
    start = best - 2 * p
    failure["frame_start"] = int(start)
    failure["sync_score"] = sync
    if sync < qc["min_sync_score"]:
        failure["failure"] = "matched_training_failed"
        return failure
    cursor = start + wf.preamble_samples
    blocks = []
    for cp_i in wf.cp_lengths:
        cp_i = int(cp_i)
        end = cursor + cp_i + n
        if end > len(z):
            failure["failure"] = "no_full_frame"
            return failure
        blocks.append(z[cursor + cp_i : end])
        cursor = end
    y = np.fft.fft(np.stack(blocks), axis=1)[:, wf.fft_bins] / np.sqrt(n)
    h = y / wf.reference_frequency
    # Phase correction only within one burst; no cross-burst phase calibration.
    ref = h[0]
    cpe = np.angle(np.sum(h * np.conj(ref)[None, :], axis=1))
    aligned = h * np.exp(-1j * cpe[:, None])
    hm = aligned.mean(axis=0)
    pred = hm[None, :] * wf.reference_frequency * np.exp(1j * cpe[:, None])
    residual = float(
        10
        * np.log10(
            (np.mean(abs(y - pred) ** 2) + 1e-20) / (np.mean(abs(y) ** 2) + 1e-20)
        )
    )
    ok = bool(np.isfinite(residual) and residual <= qc["max_pilot_residual_db"])
    return dict(
        valid=ok,
        sync_score=sync,
        repeat_score=repeat,
        cfo_hz=cfo,
        frame_start=int(start),
        pilot_residual_db=residual,
        failure="" if ok else "known_pilot_consistency_failed",
        csi_mean=hm.astype(np.complex64),
        csi_mean_uncorrected_cpe=h.mean(axis=0).astype(np.complex64),
        csi_per_symbol=h.astype(np.complex64),
        symbol_cpe_rad=cpe.astype(np.float32),
    )


def adc_metrics(iq, full_scale):
    x = np.asarray(iq)
    mx = float(max(np.max(np.abs(x.real)), np.max(np.abs(x.imag))))
    rms = float(np.sqrt(np.mean(abs(x) ** 2)))
    clipped = (
        (x.real >= full_scale - 1)
        | (x.real <= -full_scale)
        | (x.imag >= full_scale - 1)
        | (x.imag <= -full_scale)
    )
    return dict(
        component_peak_code=mx,
        complex_rms_code=rms,
        component_peak_dbfs=float(20 * np.log10(max(mx, 1e-12) / full_scale)),
        complex_rms_dbfs=float(20 * np.log10(max(rms, 1e-12) / full_scale)),
        clip_fraction=float(clipped.mean()),
    )

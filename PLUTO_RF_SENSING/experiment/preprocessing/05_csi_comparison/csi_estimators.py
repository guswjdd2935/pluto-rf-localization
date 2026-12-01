from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh


DEFAULT_CSI_METHOD = "pdp_lmmse"


CONFIG = {
    "cfo_method": "joint_profile",
    "fit_symbols": list(range(6)),
    "selection_symbols": list(range(6, 10)),
    "check_symbols": list(range(10, 14)),
    "smoothing_width": 9,
    "ridge_lambda": 12.72,
    "huber_cutoff": 1.5,
    "huber_iterations": 3,
    "lmmse_taps": list(range(-128, 128)),
    "lmmse_delay_scale_samples": 24,
    "synthetic_profiles": {
        "short": {"delays": [0, 3.3, 8.7], "amplitudes": [1, 0.35, 0.20]},
        "medium": {"delays": [0, 9.5, 28.25], "amplitudes": [1, 0.60, 0.40]},
        "long": {"delays": [0, 47.5, 90.25], "amplitudes": [1, 0.75, 0.60]},
    },
    "synthetic_snr_db": [-6, 0, 10, 20],
    "synthetic_cfo_hz": [-15000, 0, 15000],
    "synthetic_repeats": 8,
    "seed": 20261125,
}
METHODS = (
    "single_ls",
    "mean_ls",
    "cpe_mean",
    "huber_cpe",
    "frequency_smooth",
    "ridge64",
    "ridge128",
    "pdp_lmmse",
)
DESCRIPTIONS = {
    "single_ls": "First OFDM symbol LS; one global phase calibrated using fit symbols",
    "mean_ls": "Complex LS average over fit symbols",
    "cpe_mean": "Within-fit common-phase alignment followed by complex average",
    "huber_cpe": "Within-fit phase alignment followed by complex Huber mean",
    "frequency_smooth": "Nine-tone complex moving average, negative/positive tone bands handled separately",
    "ridge64": "Masked Fourier ridge model with taps -32..31 and fixed lambda 12.72",
    "ridge128": "Masked Fourier ridge model with taps -64..63 and fixed lambda 12.72",
    "pdp_lmmse": "Assumed two-sided exponential delay covariance on -128..127; fit-only noise proxy",
}


def tone_bins():
    return np.r_[np.arange(-636, 0), np.arange(1, 637)]


@lru_cache(maxsize=2)
def ridge_constants(length):
    bins = tone_bins()
    taps = np.arange(-length // 2, length // 2)
    basis = np.exp(-2j * np.pi * bins[:, None] * taps[None, :] / 2048)
    inverse = cho_solve(
        cho_factor(basis.conj().T @ basis + CONFIG["ridge_lambda"] * np.eye(length)),
        np.eye(length),
    )
    return taps % 2048, inverse


def adjoint(channel, taps):
    grid = np.zeros(2048, dtype=complex)
    grid[tone_bins() % 2048] = channel
    return (np.fft.ifft(grid) * 2048)[taps]


def reconstruct(coefficients, taps):
    impulse = np.zeros(2048, dtype=complex)
    impulse[taps] = coefficients
    return np.fft.fft(impulse)[tone_bins() % 2048]


def ridge(channel, length):
    taps, inverse = ridge_constants(length)
    return reconstruct(inverse @ adjoint(channel, taps), taps)


@lru_cache(maxsize=1)
def lmmse_constants():
    bins = tone_bins()
    delays = np.asarray(CONFIG["lmmse_taps"])
    weight = np.exp(-abs(delays) / CONFIG["lmmse_delay_scale_samples"])
    weight /= weight.sum()
    root = np.sqrt(weight)
    basis = np.exp(-2j * np.pi * bins[:, None] * delays[None, :] / 2048) * root
    values, vectors = eigh(basis.conj().T @ basis)
    return delays % 2048, root, np.maximum(values, 0), vectors


def noise_proxy(training):
    count = len(training)
    mean = training.mean(axis=0)
    return float(
        np.mean(np.sum(abs(training - mean) ** 2, axis=0) / max(count * (count - 1), 1))
    )


def lmmse(channel, noise):
    taps, root, values, vectors = lmmse_constants()
    power = max(float(np.mean(abs(channel) ** 2)) - noise, 1e-30)
    regularization = max(noise / power, 1e-8)
    rhs = root * adjoint(channel, taps)
    coefficients = root * (
        vectors @ ((vectors.conj().T @ rhs) / (values + regularization))
    )
    return reconstruct(coefficients, taps)


def phase_aligned(training):
    reference = training[0]
    for _ in range(2):
        phase = np.angle(np.sum(training * np.conj(reference), axis=1))
        aligned = training * np.exp(-1j * phase[:, None])
        reference = aligned.mean(axis=0)
    return aligned


def huber(training):
    center = training.mean(axis=0)
    scale = np.maximum(np.median(abs(training - center), axis=0), 1e-20)
    for _ in range(CONFIG["huber_iterations"]):
        weights = np.minimum(
            1,
            CONFIG["huber_cutoff"] * scale / np.maximum(abs(training - center), 1e-20),
        )
        center = np.sum(weights * training, axis=0) / weights.sum(axis=0)
    return center


def smooth(channel):
    width = CONFIG["smoothing_width"]
    parts = []
    for band in (channel[:636], channel[636:]):
        parts.append(
            np.convolve(
                np.pad(band, width // 2, mode="reflect"),
                np.ones(width) / width,
                mode="valid",
            )
        )
    return np.concatenate(parts)


def estimate_all(training):
    mean = training.mean(axis=0)
    aligned = phase_aligned(training)
    estimates = {
        "single_ls": training[0].copy(),
        "mean_ls": mean,
        "cpe_mean": aligned.mean(axis=0),
        "huber_cpe": huber(aligned),
        "frequency_smooth": smooth(mean),
        "ridge64": ridge(mean, 64),
        "ridge128": ridge(mean, 128),
        "pdp_lmmse": lmmse(mean, noise_proxy(training)),
    }
    for method, channel in estimates.items():
        phase = np.angle(np.sum(training * np.conj(channel)))
        estimates[method] = channel * np.exp(1j * phase)
    return estimates


def estimate_csi(training):
    training = np.asarray(training, dtype=np.complex128)
    if training.ndim != 2 or training.shape[1] != 1272 or len(training) < 2:
        raise ValueError("Expected at least two OFDM symbols with 1272 active tones")
    if not np.isfinite(training).all():
        raise ValueError("CSI observations must be finite")
    channel = lmmse(training.mean(axis=0), noise_proxy(training))
    phase = np.angle(np.sum(training * np.conj(channel)))
    return channel * np.exp(1j * phase)


def truth_metrics(channel, truth):
    power = max(float(np.mean(abs(truth) ** 2)), 1e-30)
    phase = np.angle(np.vdot(truth, channel))
    return dict(
        nmse_raw=float(np.mean(abs(channel - truth) ** 2) / power),
        nmse_phase_aligned=float(
            np.mean(abs(channel * np.exp(-1j * phase) - truth) ** 2) / power
        ),
    )


def metrics(channel, received, known, truth=None):
    y = received[10:14]
    prediction = channel[None, :] * known[10:14]
    observed = y / known[10:14]
    phase = np.angle(np.sum(observed[:, ::2] * np.conj(channel[::2]), axis=1))
    denominator = max(float(np.mean(abs(y[:, 1::2]) ** 2)), 1e-30)
    error = float(np.mean(abs(y[:, 1::2] - prediction[:, 1::2]) ** 2))
    corrected_error = float(
        np.mean(
            abs(y[:, 1::2] - prediction[:, 1::2] * np.exp(1j * phase[:, None])) ** 2
        )
    )
    result = dict(
        check_residual_db=float(10 * np.log10(max(error, 1e-30) / denominator)),
        check_residual_cpe_db=float(
            10 * np.log10(max(corrected_error, 1e-30) / denominator)
        ),
    )
    if truth is not None:
        result.update(truth_metrics(channel, truth))
    return result


def features(channel):
    amplitude = abs(channel)
    difference = np.r_[np.diff(channel[:636]), np.diff(channel[636:])]
    phase_difference = np.r_[
        np.angle(channel[1:636] * np.conj(channel[:635])),
        np.angle(channel[637:] * np.conj(channel[636:-1])),
    ]
    mean = max(float(amplitude.mean()), 1e-30)
    return dict(
        amplitude_mean=float(amplitude.mean()),
        amplitude_cv=float(amplitude.std() / mean),
        complex_roughness=float(np.mean(abs(difference)) / mean),
        phase_step_rad=float(np.mean(abs(phase_difference))),
    )

import numpy as np
from scipy.optimize import minimize_scalar


CONFIG = {
    "fit_symbols": list(range(6)),
    "selection_symbols": list(range(6, 10)),
    "check_symbols": list(range(10, 14)),
    "cp_skip": 32,
    "integer_aliases": [-2, -1, 0, 1, 2],
    "fine_grid_hz": list(range(-3000, 3001, 500)),
    "fine_tolerance_hz": 1.0,
    "joint_search_includes_exact_zero": True,
    "phase_coherence_min": 0.15,
    "synthetic_cfo_hz": [
        -30000,
        -15000,
        -5000,
        -500,
        -100,
        0,
        100,
        500,
        5000,
        15000,
        30000,
    ],
    "synthetic_snr_db": [-6, 0, 10, 20],
    "synthetic_repeats": 8,
    "seed": 20261124,
}
METHODS = (
    "none",
    "short_repeat",
    "cp_fit",
    "short_cp",
    "pilot_phase",
    "ofdm_profile",
    "joint_profile",
)


def cp_cross(x, ref, window_start, symbols):
    cursor = int(window_start) + ref.preamble
    cross = 0j
    for index, cp in enumerate(ref.cp):
        if index in symbols:
            first = x[cursor + CONFIG["cp_skip"] : cursor + cp]
            second = x[cursor + ref.nfft + CONFIG["cp_skip"] : cursor + ref.nfft + cp]
            cross += np.vdot(first, second)
        cursor += cp + ref.nfft
    return cross


class Context:
    def __init__(self, iq, ref, window_start, preamble_start, projection):
        self.x = np.asarray(iq, dtype=complex)
        self.x = self.x - self.x.mean()
        self.ref = ref
        self.window = int(window_start)
        self.preamble_start = int(preamble_start)
        self.projection = projection
        indices = []
        cursor = self.window + ref.preamble
        for cp in ref.cp:
            indices.append(np.arange(cursor + cp, cursor + cp + ref.nfft))
            cursor += cp + ref.nfft
        self.indices = np.stack(indices)
        if self.indices.min() < 0 or self.indices.max() >= len(self.x):
            raise ValueError("OFDM samples outside raw burst")
        self.times = self.indices.mean(axis=1) / ref.fs
        self.fit_cross = cp_cross(self.x, ref, self.window, CONFIG["fit_symbols"])
        self.check_cross = cp_cross(self.x, ref, self.window, CONFIG["check_symbols"])
        self.cost_cache = {}

    def received(self, frequency, symbols):
        indices = self.indices[symbols]
        blocks = self.x[indices] * np.exp(
            -2j * np.pi * frequency * indices / self.ref.fs
        )
        return np.fft.fft(blocks, axis=1)[:, self.ref.bins % self.ref.nfft] / np.sqrt(
            self.ref.nfft
        )

    def fitted(self, received):
        channel = (received[:6] / self.ref.known[:6]).mean(axis=0)
        return self.projection(channel[None, :])[0]

    def cost(self, frequency):
        frequency = float(frequency)
        if frequency not in self.cost_cache:
            y = self.received(frequency, np.arange(10))
            fitted = self.fitted(y)
            prediction = fitted[None, :] * self.ref.known[6:10]
            error = np.mean(abs(y[6:10] - prediction) ** 2)
            self.cost_cache[frequency] = float(
                error / max(np.mean(abs(y[6:10]) ** 2), 1e-30)
            )
        return self.cost_cache[frequency]


def short_repeat(context):
    start = context.preamble_start
    if start < 0 or start + 512 > len(context.x):
        return None
    first = context.x[start : start + 256]
    second = context.x[start + 256 : start + 512]
    return float(np.angle(np.vdot(first, second)) * context.ref.fs / (2 * np.pi * 256))


def cp_fit(context):
    return float(
        np.angle(context.fit_cross) * context.ref.fs / (2 * np.pi * context.ref.nfft)
    )


def short_cp(context):
    short = short_repeat(context)
    if short is None:
        return None
    fraction = cp_fit(context)
    spacing = context.ref.fs / context.ref.nfft
    return float(fraction + np.round((short - fraction) / spacing) * spacing)


def pilot_phase(context):
    coarse = short_cp(context)
    if coarse is None:
        return None
    y = context.received(coarse, np.arange(6))
    fitted = context.fitted(y)
    observed = y / context.ref.known[:6]
    phase = np.unwrap(np.angle(np.sum(observed[:, ::2] * np.conj(fitted[::2]), axis=1)))
    time = context.times[:6] - context.times[:6].mean()
    slope = np.dot(time, phase - phase.mean()) / np.dot(time, time)
    return float(coarse + slope / (2 * np.pi))


def ofdm_profile(context):
    fraction = cp_fit(context)
    spacing = context.ref.fs / context.ref.nfft
    aliases = [fraction + alias * spacing for alias in CONFIG["integer_aliases"]]
    center = min(aliases, key=context.cost)
    candidates = [center + offset for offset in CONFIG["fine_grid_hz"]]
    best = min(candidates, key=context.cost)
    optimized = minimize_scalar(
        context.cost,
        bounds=(best - 500, best + 500),
        method="bounded",
        options={"xatol": CONFIG["fine_tolerance_hz"], "maxiter": 24},
    )
    return float(min((best, optimized.x), key=context.cost))


def joint_profile(context):
    fraction = cp_fit(context)
    spacing = context.ref.fs / context.ref.nfft
    candidates = [
        fraction + alias * spacing + offset
        for alias in CONFIG["integer_aliases"]
        for offset in CONFIG["fine_grid_hz"]
    ]
    candidates.append(0.0)
    best = min(candidates, key=context.cost)
    optimized = minimize_scalar(
        context.cost,
        bounds=(best - 500, best + 500),
        method="bounded",
        options={"xatol": CONFIG["fine_tolerance_hz"], "maxiter": 24},
    )
    return float(min((best, optimized.x), key=context.cost))


def estimates(context, adopted=None):
    result = {
        "none": 0.0,
        "short_repeat": short_repeat(context),
        "cp_fit": cp_fit(context),
        "short_cp": short_cp(context),
        "pilot_phase": pilot_phase(context),
        "ofdm_profile": ofdm_profile(context),
        "joint_profile": joint_profile(context),
    }
    if adopted is not None:
        result["adopted_cfo"] = float(adopted)
    return result


def evaluate(context, frequency):
    y = context.received(frequency, np.arange(14))
    fitted = context.fitted(y)
    observed = y[10:14] / context.ref.known[10:14]
    prediction = fitted[None, :] * context.ref.known[10:14]
    denominator = max(np.mean(abs(y[10:14, 1::2]) ** 2), 1e-30)
    error = np.mean(abs(y[10:14, 1::2] - prediction[:, 1::2]) ** 2)
    phase = np.angle(np.sum(observed[:, ::2] * np.conj(fitted[::2]), axis=1))
    corrected_prediction = prediction * np.exp(1j * phase[:, None])
    corrected_error = np.mean(abs(y[10:14, 1::2] - corrected_prediction[:, 1::2]) ** 2)
    coherence = np.mean(
        abs(np.sum(observed[:, ::2] * np.conj(fitted[::2]), axis=1))
        / np.maximum(
            np.linalg.norm(observed[:, ::2], axis=1) * np.linalg.norm(fitted[::2]),
            1e-30,
        )
    )
    time = context.times[10:14] - context.times[10:14].mean()
    unwrapped = np.unwrap(phase)
    slope = np.dot(time, unwrapped - unwrapped.mean()) / np.dot(time, time)
    cross = context.check_cross * np.exp(
        -2j * np.pi * frequency * context.ref.nfft / context.ref.fs
    )
    return dict(
        check_residual_db=float(10 * np.log10(max(error, 1e-30) / denominator)),
        check_residual_cpe_db=float(
            10 * np.log10(max(corrected_error, 1e-30) / denominator)
        ),
        residual_cp_hz=float(
            np.angle(cross) * context.ref.fs / (2 * np.pi * context.ref.nfft)
        ),
        residual_phase_hz=(
            float(slope / (2 * np.pi))
            if coherence >= CONFIG["phase_coherence_min"]
            else None
        ),
        phase_coherence=float(coherence),
    )

from dataclasses import dataclass

import numpy as np
from scipy.fft import fft, ifft, next_fast_len
from scipy.signal import correlate


PARAMETERS = {
    "min_sync": 0.30,
    "min_repeat": 0.70,
    "min_cp": 0.50,
    "max_residual_db": -8.0,
    "top_k": 4,
    "peak_spacing": 512,
    "local_radius": 24,
    "repeat_radius": 64,
    "cp_skip": 32,
    "cfo_grid_hz": list(range(-30000, 30001, 7500)),
    "filter_bandwidth_hz": [18000000, 20000000, 22000000],
    "filter_transition_hz": 2000000,
    "filter_definition": "zero-phase raised-cosine amplitude response squared; approximate TX+RX, not measured hardware",
    "fit_symbols": [0, 1, 2, 3, 4, 5],
    "selection_symbols": [6, 7, 8, 9],
    "check_symbols": [10, 11, 12, 13],
}
METHOD_NAMES = (
    "legacy",
    "multi_candidate",
    "repeat_first",
    "frequency_grid",
    "filtered_reference",
)


@dataclass
class Candidate:
    start: int
    score: float
    repeat: float
    cfo: float
    strict: bool
    initial_score: float
    reference: str = "raw"


class Reference:
    def __init__(self, frame, training, known, signed_bins, fs, cp_lengths):
        self.frame = np.asarray(frame, dtype=np.complex128)
        self.long = np.asarray(training, dtype=np.complex128)
        self.known = np.asarray(known, dtype=np.complex128)
        self.bins = np.asarray(signed_bins, dtype=int)
        self.fs = float(fs)
        self.cp = np.asarray(cp_lengths, dtype=int)
        self.nfft = 2048
        self.short = 256
        self.preamble = 1536
        self.templates = {"raw": self.long}
        frequencies = np.abs(np.fft.fftfreq(len(self.frame), 1 / self.fs))
        transition = PARAMETERS["filter_transition_hz"]
        for width in PARAMETERS["filter_bandwidth_hz"]:
            position = np.clip(
                (frequencies - (width / 2 - transition / 2)) / transition, 0, 1
            )
            response = (0.5 * (1 + np.cos(np.pi * position))) ** 2
            filtered = ifft(fft(self.frame) * response)
            self.templates[f"bw_{width}"] = filtered[512:1536]
        sample = np.arange(len(self.long))
        for frequency in PARAMETERS["cfo_grid_hz"]:
            if frequency:
                self.templates[f"cfo_{frequency}"] = self.long * np.exp(
                    2j * np.pi * frequency * sample / self.fs
                )
        self.bank_cache = {}

    def bank(self, samples):
        if samples not in self.bank_cache:
            size = next_fast_len(samples + len(self.long) - 1)
            names = list(self.templates)
            transforms = fft(
                np.stack([np.conj(self.templates[k][::-1]) for k in names]),
                size,
                axis=1,
            )
            energy = np.array([np.sum(abs(self.templates[k]) ** 2) for k in names])
            self.bank_cache[samples] = (size, names, transforms, energy)
        return self.bank_cache[samples]


def rolling_sum(values, length):
    total = np.r_[0, np.cumsum(values)]
    return total[length:] - total[:-length]


class Search:
    def __init__(self, iq, reference):
        self.ref = reference
        self.x = np.asarray(iq, dtype=np.complex128)
        self.x = self.x - self.x.mean()
        self.lo = 512
        self.hi = len(self.x) - len(reference.frame) + 512
        length = len(reference.long)
        segment = self.x[self.lo : self.hi + length]
        size, names, transforms, energy = reference.bank(len(segment))
        transformed = fft(segment, size)
        convolution = ifft(transforms * transformed[None, :], axis=1)
        local_energy = np.maximum(
            rolling_sum(abs(self.x) ** 2, length)[self.lo : self.hi + 1], 0
        )
        denominator = np.sqrt(energy[:, None] * local_energy[None, :])
        values = abs(convolution[:, length - 1 : len(segment)]) / np.maximum(
            denominator, 1e-20
        )
        scores = np.pad(values, ((0, 0), (self.lo, 0)))
        self.scores = dict(zip(names, scores))
        p = reference.short
        self.repeat_complex = rolling_sum(np.conj(self.x[:-p]) * self.x[p:], p)
        repeat_energy = rolling_sum(abs(self.x) ** 2, p)
        self.repeat_scores = abs(self.repeat_complex) / np.maximum(
            np.sqrt(np.maximum(repeat_energy[:-p] * repeat_energy[p:], 0)), 1e-20
        )

    def repeat(self, start):
        return float(self.repeat_scores[start])

    def short_cfo(self, start):
        return float(
            np.angle(self.repeat_complex[start])
            * self.ref.fs
            / (2 * np.pi * self.ref.short)
        )

    def peaks(self, score, count=None, lo=None, hi=None):
        count = PARAMETERS["top_k"] if count is None else count
        lo = self.lo if lo is None else lo
        hi = self.hi if hi is None else hi
        work = score[lo : hi + 1].copy()
        peaks = []
        for _ in range(count):
            index = int(np.argmax(work))
            if not np.isfinite(work[index]):
                break
            peaks.append(index + lo)
            radius = PARAMETERS["peak_spacing"]
            work[max(0, index - radius) : index + radius + 1] = -np.inf
        return peaks

    def refine(self, long_start, cfo, template="raw", radius=None):
        radius = PARAMETERS["local_radius"] if radius is None else radius
        lower = max(self.lo, long_start - radius)
        upper = min(self.hi, long_start + radius)
        times = np.arange(lower, upper + len(self.ref.long))
        segment = self.x[lower : upper + len(self.ref.long)] * np.exp(
            -2j * np.pi * cfo * times / self.ref.fs
        )
        target = self.ref.templates[template]
        correlation = correlate(segment, target, mode="valid", method="direct")
        energy = np.maximum(rolling_sum(abs(segment) ** 2, len(target)), 0)
        values = abs(correlation) / np.maximum(
            np.sqrt(energy * np.sum(abs(target) ** 2)), 1e-20
        )
        best = int(np.argmax(values))
        return lower + best, float(values[best])

    def candidate(self, long_start, cfo=None, template="raw", radius=None):
        start = long_start - 512
        repeat = self.repeat(start)
        cfo = self.short_cfo(start) if cfo is None else float(cfo)
        best, score = self.refine(long_start, cfo, template, radius)
        repeat = self.repeat(best - 512)
        return Candidate(
            best - 512,
            score,
            repeat,
            cfo,
            score >= PARAMETERS["min_sync"] and repeat >= PARAMETERS["min_repeat"],
            float(self.scores[template][long_start]),
            template,
        )


def legacy(search):
    index = search.peaks(search.scores["raw"], count=1)[0]
    start = index - 512
    initial = float(search.scores["raw"][index])
    repeat = search.repeat(start)
    cfo = search.short_cfo(start)
    if initial < PARAMETERS["min_sync"] or repeat < PARAMETERS["min_repeat"]:
        return Candidate(start, initial, repeat, cfo, False, initial)
    best, score = search.refine(index, cfo)
    return Candidate(
        best - 512, score, repeat, cfo, score >= PARAMETERS["min_sync"], initial
    )


def choose(candidates):
    return max(candidates, key=lambda c: (c.strict, c.score * c.repeat))


def multi_candidate(search):
    return choose([search.candidate(k) for k in search.peaks(search.scores["raw"])])


def repeat_first(search):
    starts = search.peaks(search.repeat_scores, lo=0, hi=search.hi - 512)
    return choose(
        [search.candidate(k + 512, radius=PARAMETERS["repeat_radius"]) for k in starts]
    )


def frequency_grid(search):
    frequencies = PARAMETERS["cfo_grid_hz"]
    scores = np.stack(
        [search.scores["raw" if f == 0 else f"cfo_{f}"] for f in frequencies]
    )
    best_frequency = scores.argmax(axis=0)
    best_score = scores.max(axis=0)
    candidates = [
        search.candidate(k, frequencies[int(best_frequency[k])])
        for k in search.peaks(best_score)
    ]
    return choose(candidates)


def filtered_reference(search):
    names = ["raw"] + [f"bw_{b}" for b in PARAMETERS["filter_bandwidth_hz"]]
    candidates = [
        search.candidate(k, template=name)
        for name in names
        for k in search.peaks(search.scores[name])
    ]
    return choose(candidates)


DETECTORS = dict(
    zip(
        METHOD_NAMES,
        (legacy, multi_candidate, repeat_first, frequency_grid, filtered_reference),
    )
)

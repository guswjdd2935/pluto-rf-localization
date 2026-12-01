import numpy as np

from methods import PARAMETERS


def received_symbols(x, ref, start, cfo):
    cursor = start + ref.preamble
    blocks = []
    for cp in ref.cp:
        indices = np.arange(cursor + cp, cursor + cp + ref.nfft)
        blocks.append(x[indices] * np.exp(-2j * np.pi * cfo * indices / ref.fs))
        cursor += cp + ref.nfft
    return np.fft.fft(np.stack(blocks), axis=1)[:, ref.bins % ref.nfft] / np.sqrt(
        ref.nfft
    )


def aligned_mean(channel):
    phase = np.angle(np.sum(channel * np.conj(channel[0]), axis=1))
    return np.mean(channel * np.exp(-1j * phase[:, None]), axis=0), phase


def residual(y, ref, fitted, symbols):
    observed = y[symbols] / ref.known[symbols]
    phase = np.angle(np.sum(observed[:, ::2] * np.conj(fitted[::2]), axis=1))
    predicted = fitted[None, :] * ref.known[symbols] * np.exp(1j * phase[:, None])
    error = y[symbols, 1::2] - predicted[:, 1::2]
    return float(
        10
        * np.log10(
            (np.mean(abs(error) ** 2) + 1e-20)
            / (np.mean(abs(y[symbols, 1::2]) ** 2) + 1e-20)
        )
    )


def legacy_qc(x, ref, candidate):
    if not candidate.strict:
        return False
    y = received_symbols(x, ref, candidate.start, candidate.cfo)
    mean, phase = aligned_mean(y / ref.known)
    prediction = mean[None, :] * ref.known * np.exp(1j * phase[:, None])
    error = float(
        10
        * np.log10(
            (np.mean(abs(y - prediction) ** 2) + 1e-20) / (np.mean(abs(y) ** 2) + 1e-20)
        )
    )
    return error <= PARAMETERS["max_residual_db"]


def validate(x, ref, candidate):
    cursor = candidate.start + ref.preamble
    cross = 0j
    first_energy = second_energy = 0.0
    skip = PARAMETERS["cp_skip"]
    for cp in ref.cp:
        first = x[cursor + skip : cursor + cp]
        second = x[cursor + ref.nfft + skip : cursor + ref.nfft + cp]
        cross += np.vdot(first, second)
        first_energy += float(np.vdot(first, first).real)
        second_energy += float(np.vdot(second, second).real)
        cursor += cp + ref.nfft
    cp_score = float(abs(cross) / max(np.sqrt(first_energy * second_energy), 1e-20))
    wrapped = float(np.angle(cross) * ref.fs / (2 * np.pi * ref.nfft))
    spacing = ref.fs / ref.nfft
    cfo = float(wrapped + np.round((candidate.cfo - wrapped) / spacing) * spacing)
    if candidate.score < PARAMETERS["min_sync"] or cp_score < PARAMETERS["min_cp"]:
        return dict(
            cp_score=cp_score,
            refined_cfo_hz=cfo,
            selection_db=None,
            check_db=None,
            csi_valid=False,
        )
    y = received_symbols(x, ref, candidate.start, cfo)
    fitted, _ = aligned_mean((y / ref.known)[PARAMETERS["fit_symbols"]])
    selection = residual(y, ref, fitted, PARAMETERS["selection_symbols"])
    check = residual(y, ref, fitted, PARAMETERS["check_symbols"])
    return dict(
        cp_score=cp_score,
        refined_cfo_hz=cfo,
        selection_db=selection,
        check_db=check,
        csi_valid=bool(
            selection <= PARAMETERS["max_residual_db"]
            and check <= PARAMETERS["max_residual_db"]
        ),
    )

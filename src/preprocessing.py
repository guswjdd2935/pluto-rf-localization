"""One RX IQ file: verify TX reference, synchronize, estimate OFDM channel, save plots.
Run on the SSH server; does not need a graphical desktop.
"""
from pathlib import Path
import argparse
import json
import numpy as np
from scipy.signal import correlate, correlation_lags, fftconvolve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_DIR = Path('/workspace/pluto_sdr/data/TX-30,RX71/x00_y01/20261016_151217_006820')


def as_iq(path):
    a = np.load(path, allow_pickle=False)
    print(f'{path.name}: shape={a.shape}, dtype={a.dtype}, complex={np.iscomplexobj(a)}')
    if not np.issubdtype(a.dtype, np.number):
        raise ValueError(f'{path}: numerical IQ ndarray expected')
    if a.ndim != 1:
        raise ValueError(f'{path}: expected 1D complex IQ; found {a.shape}. Check acquisition format first.')
    if not np.iscomplexobj(a):
        raise ValueError(f'{path}: expected complex time-domain IQ; do not assume FFT/PSD array is IQ.')
    if not np.isfinite(a).all():
        raise ValueError(f'{path}: NaN or Inf values present')
    a = a.astype(np.complex128, copy=False)
    rms = np.sqrt(np.mean(np.abs(a)**2))
    print(f'  samples={a.size}, RMS={rms:.6g}, peak={np.max(np.abs(a)):.6g}, mean={np.mean(a):.4g}')
    if rms < 1e-10:
        raise ValueError(f'{path}: near-zero signal')
    return a


def norm_corr_valid(rx, template):
    # Matched-filter correlation: at offset k, sum rx[k:k+M] * conj(template).
    M = len(template)
    corr = fftconvolve(rx, np.conj(template[::-1]), mode='valid')
    # Normalize for received energy in every window (amplitude-independent score).
    energy = np.convolve(np.abs(rx)**2, np.ones(M), mode='valid') if M < 1024 else None
    if energy is None:
        sq = np.abs(rx)**2
        cumulative = np.r_[0., np.cumsum(sq)]
        energy = cumulative[M:] - cumulative[:-M]
    score = np.abs(corr) / (np.sqrt(np.maximum(energy, 0) * np.vdot(template, template).real) + 1e-15)
    return score


def run(args):
    root = Path(args.folder)
    txpath = root / args.tx
    rxpath = root / args.rx
    out = Path(args.output) if args.output else Path('/workspace/pluto_sdr/result')
    out.mkdir(parents=True, exist_ok=True)
    if not txpath.is_file() or not rxpath.is_file():
        raise FileNotFoundError(f'Missing file: TX={txpath.exists()} ({txpath}), RX={rxpath.exists()} ({rxpath})')

    tx = as_iq(txpath)
    rx = as_iq(rxpath)
    nfft, cp = args.nfft, args.cp
    length = nfft + cp
    if len(tx) % length:
        raise ValueError(f'TX length={len(tx)} is not a multiple of NFFT+CP={length}. '
                         'The file may have a different CP, padding, or not contain time-domain OFDM. '
                         'Verify TX generator settings rather than forcing an estimate.')
    if len(tx) < length:
        raise ValueError('Reference must contain at least one whole OFDM symbol.')
    symbols = len(tx) // length
    if len(rx) < length:
        raise ValueError(f'RX has {len(rx)} samples: less than one whole OFDM symbol ({length}).')

    # DC removal: RX only; TX file is the exact generated reference.
    rx_dc = rx - np.mean(rx)
    # Match a full TX frame if it fits, otherwise use first symbol as timing template.
    template = tx if len(rx_dc) >= len(tx) else tx[:length]
    matched_whole = len(template) == len(tx)
    score = norm_corr_valid(rx_dc, template)
    offset = int(np.argmax(score))
    peak_score = float(score[offset])
    # For short RX, estimate only symbols that fit, starting from first TX symbol.
    nuse = min(symbols, (len(rx_dc)-offset)//length)
    if nuse < 1:
        raise ValueError('No complete symbol after estimated start.')
    print(f'OFDM assumption: NFFT={nfft}, CP={cp}, TX symbols={symbols}; RX symbols usable={nuse}')
    print(f'Frame synchronization: RX start index={offset}, correlation score={peak_score:.4f}, full frame template={matched_whole}')
    if peak_score < args.min_corr:
        print('WARNING: weak correlation: channel estimate may be unreliable. '
              'Check TX reference, RX capture, TX ON, sampling rate, frequency offset, and clipping.')
    aligned = rx_dc[offset:offset+nuse*length].reshape(nuse, length)
    x_symbol = tx[:nuse*length].reshape(nuse, length)
    yfft = np.fft.fft(aligned[:, cp:], axis=1)
    xfft = np.fft.fft(x_symbol[:, cp:], axis=1)
    # Skip near-zero TX subcarriers, where direct division would amplify noise.
    pwr = np.abs(xfft)**2
    threshold = float(np.max(pwr)) * (10**(args.active_db/10))
    active = pwr > threshold
    H = np.full(xfft.shape, np.nan+1j*np.nan, dtype=np.complex128)
    H[active] = yfft[active] / xfft[active]
    # Raw ratio is affected by gain, frequency/phase/timing offsets, and hardware response.
    active_count = np.sum(active, axis=1)
    if np.any(active_count == 0):
        raise ValueError('No active TX subcarriers were found. Verify reference waveform.')
    mag = np.abs(H)
    avg_mag = np.nanmean(mag, axis=0)
    valid = np.any(active, axis=0)
    db = 20 * np.log10(np.maximum(avg_mag, 1e-12))
    db[~valid] = np.nan
    shifted_db = np.fft.fftshift(db)

    np.savez_compressed(out/'channel_single.npz', H=H, active_mask=active,
                        H_magnitude=mag, channel_logmag_db=db,
                        rx_sync_offset=np.int64(offset), correlation_score=np.float64(peak_score),
                        nfft=np.int64(nfft), cp=np.int64(cp))
    with open(out/'summary.json', 'w', encoding='utf-8') as f:
        json.dump({'tx_file':str(txpath),'rx_file':str(rxpath),'tx_shape':list(tx.shape),
                   'rx_shape':list(rx.shape),'nfft':nfft,'cp':cp,'symbols_used':nuse,
                   'offset':offset,'correlation_score':peak_score,
                   'full_frame_matched':matched_whole,'active_subcarrier_count':active_count.tolist(),
                   'warning':'Ratios are not hardware-calibrated; do not assume phase is corrected.'}, f, indent=2)

    fig, ax = plt.subplots(figsize=(10,3))
    ax.plot(score, linewidth=.8)
    ax.axvline(offset, color='r', linestyle='--', label=f'start={offset}')
    ax.set(xlabel='RX sample index (candidate frame start)',ylabel='normalized correlation',title='TX-RX frame synchronization')
    ax.legend();fig.tight_layout();fig.savefig(out/'01_correlation.png',dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,3))
    ax.plot(np.abs(rx_dc), linewidth=.6, label='RX amplitude')
    ax.axvspan(offset, offset+nuse*length, color='orange', alpha=.2, label='selected OFDM region')
    ax.set(xlabel='RX sample index',ylabel='|RX IQ|',title='RX signal and aligned region')
    ax.legend();fig.tight_layout();fig.savefig(out/'02_rx_aligned.png',dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,3))
    ax.plot(np.arange(nfft)-nfft//2, shifted_db,linewidth=.9)
    ax.set(xlabel='FFT bin (relative to DC)',ylabel='20log10(mean |H|) [dB]',
           title='Estimated channel amplitude (uncalibrated)')
    fig.tight_layout();fig.savefig(out/'03_channel_magnitude.png',dpi=160);plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,4))
    image = np.fft.fftshift(20*np.log10(np.maximum(mag,1e-12)), axes=1)
    image[~np.fft.fftshift(active,axes=1)] = np.nan
    im=ax.imshow(image,aspect='auto',origin='lower',interpolation='nearest')
    ax.set(xlabel='FFT bin',ylabel='OFDM symbol index',title='Channel magnitude per OFDM symbol')
    fig.colorbar(im,ax=ax,label='20log10(|H|) [dB]')
    fig.tight_layout();fig.savefig(out/'04_channel_per_symbol.png',dpi=160);plt.close(fig)
    print(f'Outputs saved: {out}')
    print('IMPORTANT: reference is plausibly valid only if it is the EXACT generated/transmitted complex time-domain IQ waveform at the same sample rate and OFDM settings.')
    print('If correlation is weak or peak ambiguously repeats, inspect plots BEFORE using H for training.')

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--folder',default=str(DEFAULT_DIR))
    p.add_argument('--tx',default='tx_ofdm_reference.npy')
    p.add_argument('--rx',default='iq_00000.npy')
    p.add_argument('--nfft',type=int,default=4096)
    p.add_argument('--cp',type=int,default=6)
    p.add_argument('--active-db',type=float,default=-40., help='subcarrier energy threshold relative to strongest TX bin, in dB')
    p.add_argument('--min-corr',type=float,default=0.15)
    p.add_argument('--output',default=None)
    run(p.parse_args())

"""Jupyter/VS Code Remote-SSH IQ inspection with cumulative removal CSV.

In a VS Code Jupyter notebook run:
    %run /workspace/pluto_sdr/src/Inspection.py

Or import and call:
    from Inspection import launch
    launch()

Requires numpy, matplotlib, ipywidgets, IPython. No scipy or GUI backend.
"""
import csv
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Render inline as PNG; no X11 / desktop window required.
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display, Image

# Change this folder only. Search timestamp subfolders for this class.
DATA_DIR = Path('/workspace/pluto_sdr/data/TX-30,RX71/empty')
REMOVAL_CSV = DATA_DIR / 'removal_candidates.csv'
PROGRESS_JSON = DATA_DIR / '.inspection_progress.json'

FFT_SAMPLES = 4096
SPEC_SAMPLES = 65536
SPEC_NPERSEG = 4096
SPEC_OVERLAP = 2048
FREQ_VIEW_KHZ = 500
DEFAULT_FS = 2_500_000


def get_settings(folder):
    path = folder / 'metadata.json'
    if not path.is_file():
        return DEFAULT_FS, None
    try:
        meta = json.loads(path.read_text(encoding='utf-8'))
        fs = float(meta.get('sample_rate_sps', meta.get('fs_hz', meta.get('sample_rate', DEFAULT_FS))))
        bw = meta.get('ofdm_target_bw_hz', meta.get('occupied_bw_approx_hz', meta.get('occupied_bw_hz')))
        return fs, float(bw) if bw is not None else None
    except (OSError, ValueError, TypeError) as exc:
        print(f'[WARNING] Cannot parse {path}: {exc}. Using fallback sample rate.')
        return DEFAULT_FS, None


def load_iq(path, count):
    arr = np.load(path, mmap_mode='r', allow_pickle=False)
    if not np.issubdtype(arr.dtype, np.complexfloating):
        raise ValueError(f'{path.name}: expected complex IQ, got {arr.dtype}')
    return np.array(arr.reshape(-1)[:count], dtype=np.complex128, copy=True)


def fft_plot(iq, fs):
    if iq.size < FFT_SAMPLES:
        raise ValueError(f'Too few IQ samples: {iq.size}')
    x = iq[:FFT_SAMPLES].copy()
    x -= x.mean()
    win = np.hanning(x.size)
    X = np.fft.fftshift(np.fft.fft(x * win))
    db = 20 * np.log10(np.maximum(np.abs(X) / win.sum(), 1e-12))
    freq = np.fft.fftshift(np.fft.fftfreq(x.size, d=1 / fs)) / 1e3
    return freq, db - db.max()


def spectrogram_plot(iq, fs):
    x = iq[:SPEC_SAMPLES].copy()
    x -= x.mean()
    n = SPEC_NPERSEG
    if x.size < n:
        raise ValueError(f'Too few IQ samples: {x.size}')
    hop = n - SPEC_OVERLAP
    frames = np.lib.stride_tricks.sliding_window_view(x, n)[::hop]
    win = np.hanning(n)
    Z = np.fft.fftshift(np.fft.fft(frames * win, axis=1), axes=1)
    db = 20 * np.log10(np.maximum(np.abs(Z.T) / win.sum(), 1e-12))
    db -= db.max()
    freq = np.fft.fftshift(np.fft.fftfreq(n, d=1 / fs)) / 1e3
    times = (np.arange(len(frames)) * hop + n / 2) / fs * 1000
    return freq, times, db


def load_selected(path):
    if not path.is_file():
        return set()
    with path.open('r', encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        return {row['path'] for row in reader if row.get('path')}


def atomic_write_text(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def save_selected(path, selected):
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer)
    writer.writerow(['path'])
    for item in sorted(selected):
        writer.writerow([item])
    atomic_write_text(path, buffer.getvalue())


@lru_cache(maxsize=6)
def load_reference(path_str):
    return load_iq(Path(path_str), max(FFT_SAMPLES, SPEC_SAMPLES))


class IQReviewer:
    def __init__(self, data_dir=DATA_DIR, csv_path=None, progress_path=None):
        self.root = Path(data_dir).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f'Class folder not found: {self.root}')
        self.files = sorted(self.root.rglob('iq_*.npy'))
        if not self.files:
            raise FileNotFoundError(f'No iq_*.npy found in {self.root}')
        self.csv_path = Path(csv_path).resolve() if csv_path else self.root / 'removal_candidates.csv'
        self.progress_path = Path(progress_path).resolve() if progress_path else self.root / '.inspection_progress.json'
        self.selected = load_selected(self.csv_path)
        self.index = 0
        if self.progress_path.is_file():
            try:
                state = json.loads(self.progress_path.read_text(encoding='utf-8'))
                self.index = max(0, min(len(self.files)-1, int(state.get('index', 0))))
            except (OSError, ValueError, TypeError):
                pass

        self.heading = widgets.HTML()
        self.summary = widgets.HTML()
        self.graph = widgets.Output()
        self.notice = widgets.HTML()
        self.prev_btn = widgets.Button(description='◀ 이전', layout=widgets.Layout(width='110px'))
        self.toggle_btn = widgets.Button(description='제거 대상 지정', button_style='danger', layout=widgets.Layout(width='155px'))
        self.next_btn = widgets.Button(description='다음 ▶', button_style='success', layout=widgets.Layout(width='110px'))
        self.jump = widgets.BoundedIntText(value=self.index + 1, min=1, max=len(self.files),
                                           description='파일 번호:', layout=widgets.Layout(width='185px'))
        self.jump_btn = widgets.Button(description='이동', layout=widgets.Layout(width='65px'))
        self.prev_btn.on_click(lambda _: self.move(-1))
        self.next_btn.on_click(lambda _: self.move(1))
        self.toggle_btn.on_click(lambda _: self.toggle())
        self.jump_btn.on_click(lambda _: self.go_to(self.jump.value - 1))
        self.panel = widgets.VBox([
            self.heading,
            widgets.HBox([self.prev_btn, self.toggle_btn, self.next_btn, self.jump, self.jump_btn]),
            self.summary, self.notice, self.graph,
        ])

    def save_progress(self):
        atomic_write_text(self.progress_path, json.dumps({'index': self.index}, ensure_ascii=False))

    def toggle(self):
        key = str(self.files[self.index].resolve())
        if key in self.selected:
            self.selected.remove(key)
        else:
            self.selected.add(key)
        save_selected(self.csv_path, self.selected)
        self.render()

    def go_to(self, index):
        self.index = max(0, min(len(self.files) - 1, index))
        self.save_progress()
        self.render()

    def move(self, offset):
        self.go_to(self.index + offset)

    def make_figure(self, rx_path):
        fs, bw = get_settings(rx_path.parent)
        tx_path = rx_path.parent / 'tx_ofdm_reference.npy'
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), constrained_layout=True)
        sources = [('TX Reference', tx_path), ('RX: ' + rx_path.name, rx_path)]
        for row, (label, path) in enumerate(sources):
            ax_fft, ax_spec = axes[row]
            ax_fft.set_title(label + ' | FFT')
            ax_spec.set_title(label + ' | Spectrogram')
            if not path.is_file():
                for ax in (ax_fft, ax_spec):
                    ax.text(.5, .5, 'Missing file: ' + str(path.name), transform=ax.transAxes,
                            ha='center', va='center', color='red')
                continue
            try:
                iq = load_reference(str(path)) if row == 0 else load_iq(path, max(FFT_SAMPLES, SPEC_SAMPLES))
                f, db = fft_plot(iq, fs)
                ax_fft.plot(f, db, lw=.85, color='tab:orange' if row == 0 else 'tab:blue')
                ax_fft.set(xlim=(-FREQ_VIEW_KHZ, FREQ_VIEW_KHZ), ylim=(-100, 5),
                           xlabel='Baseband frequency (kHz)', ylabel='Relative dB')
                ax_fft.grid(alpha=.25)
                if bw:
                    for edge in (-bw / 2000, bw / 2000):
                        ax_fft.axvline(edge, ls=':', color='gray', alpha=.75)
                sf, st, sd = spectrogram_plot(iq, fs)
                ax_spec.pcolormesh(st, sf, sd, cmap='viridis', vmin=-65, vmax=0,
                                   shading='auto', rasterized=True)
                ax_spec.set(xlim=(float(st[0]), float(st[-1])),
                            ylim=(-FREQ_VIEW_KHZ, FREQ_VIEW_KHZ),
                            xlabel='Time within file (ms)', ylabel='Frequency (kHz)')
            except Exception as exc:
                for ax in (ax_fft, ax_spec):
                    ax.text(.5, .5, f'Cannot plot: {exc}', transform=ax.transAxes,
                            ha='center', va='center', wrap=True, color='red')
        return fig

    def render(self):
        rx_path = self.files[self.index]
        marked = str(rx_path.resolve()) in self.selected
        rel = rx_path.relative_to(self.root)
        self.heading.value = f'<h3 style="margin:6px 0">IQ 검수 {self.index + 1:,} / {len(self.files):,}</h3>'
        self.summary.value = (f'<b>파일:</b> {rel} &nbsp; | &nbsp; '
                              f'<b>제거 대상:</b> {len(self.selected):,}개 &nbsp; | &nbsp; '
                              f'<b>현재:</b> {"🔴 제거 대상" if marked else "⚪ 미지정"}')
        self.notice.value = '<small>정상 파일은 [다음]만 누르세요. [제거 대상 지정]은 CSV에 즉시 누적됩니다. 원본 파일은 삭제하지 않습니다.</small>'
        self.toggle_btn.description = '제거 지정 취소' if marked else '제거 대상 지정'
        self.toggle_btn.button_style = 'warning' if marked else 'danger'
        self.jump.value = self.index + 1
        self.prev_btn.disabled = self.index == 0
        self.next_btn.disabled = self.index == len(self.files) - 1
        with self.graph:
            self.graph.clear_output(wait=True)
            try:
                fig = self.make_figure(rx_path)
                png = io.BytesIO()
                fig.savefig(png, format='png', dpi=110)
                plt.close(fig)
                display(Image(data=png.getvalue()))
            except Exception as exc:
                print(f'Visualization error: {type(exc).__name__}: {exc}')

    def show(self):
        display(self.panel)
        self.render()
        print(f'Class folder: {self.root}')
        print(f'Found {len(self.files)} IQ files; removal list: {self.csv_path}')
        return self


def launch():
    return IQReviewer().show()


if __name__ == '__main__':
    # This file must run inside a Jupyter kernel; plain Python does not show widgets.
    try:
        from IPython import get_ipython
        shell = get_ipython()
        if shell is None or 'IPKernelApp' not in shell.config:
            raise RuntimeError('Open Inspection.ipynb in VS Code and run its cell (not Python Debugger).')
    except (AttributeError, KeyError) as exc:
        raise RuntimeError('Use the accompanying Inspection.ipynb in VS Code Jupyter.') from exc
    launch()

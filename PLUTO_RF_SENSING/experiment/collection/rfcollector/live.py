"""Display OFDM received by Pluto without starting a collection session."""

from itertools import count
from time import monotonic

import numpy as np

from .config import validate_settings
from .core import QC, as_iq
from .radio import ControlledPluto
from .spectrum import SpectrumComparison, power_db
from .waveform import decode, make_waveform

BATCH_SIZE = 20


def show_live(settings, *, on_batch=None, before_capture=None, capture_status=None,
              require_approval=True, prediction_text=None):
    import matplotlib

    matplotlib.use("TkAgg")
    from matplotlib import pyplot as plt
    from matplotlib.widgets import Button

    _, cfg = validate_settings(settings)
    waveform = make_waveform(cfg.waveform_settings())
    spacing_hz = waveform.fs / waveform.nfft
    outer_hz = int(max(abs(waveform.signed_bins))) * spacing_hz
    fig = plt.figure(figsize=(11, 7))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.1))
    ax = fig.add_subplot(grid[0, :])
    align_ax = fig.add_subplot(grid[1, 0])
    csi_ax = fig.add_subplot(grid[1, 1])
    fig.canvas.manager.set_window_title("Pluto+ | Live OFDM")
    fig.subplots_adjust(top=0.87, bottom=0.18, hspace=0.55, wspace=0.35)
    status = fig.text(0.12, 0.94, f"Connecting to {cfg.uri}…")
    if prediction_text is not None:
        prediction = fig.text(
            0.5, 0.87, "—", ha="center", va="center",
            fontsize=52, fontweight="bold", color="#174a7e",
        )
    (baseline,) = ax.plot([], [], color="0.45", label="RX baseline · zero baseband TX")
    (received,) = ax.plot([], [], color="tab:blue", label="Live RX OFDM · rolling mean")
    center_mhz = cfg.center_frequency / 1e6
    capture_half_mhz = waveform.fs / 2e6
    band_half_mhz = cfg.rf_bandwidth / 2e6
    capture_left, capture_right = center_mhz - capture_half_mhz, center_mhz + capture_half_mhz
    band_left, band_right = center_mhz - band_half_mhz, center_mhz + band_half_mhz
    ax.axvspan(capture_left, band_left, color="0.5", alpha=0.15, label="Outside 20 MHz band")
    ax.axvspan(band_right, capture_right, color="0.5", alpha=0.15)
    for edge in (band_left, band_right):
        ax.axvline(edge, color="0.4", linestyle="--", linewidth=1)
    ax.set_xlim(capture_left, capture_right)
    ax.set(xlabel="Frequency (MHz)", ylabel="RX PSD (dB re 1 code²/Hz)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    preamble_us = waveform.preamble_samples * 1e6 / waveform.fs
    preamble_offsets = np.arange(-128, waveform.preamble_samples + 128)
    time_us = preamble_offsets * 1e6 / waveform.fs
    rms_window = np.ones(32) / 32
    align_ax.set(
        xlabel="Time relative to detected start (µs)", ylabel="RX RMS (ADC codes)",
        xlim=(time_us[0], time_us[-1]), title="Preamble alignment",
    )
    align_ax.axvspan(0, preamble_us, color="tab:blue", alpha=0.09)
    align_ax.axvline(0, color="0.4", linestyle="--")
    traces = [align_ax.plot([], [], lw=0.8, alpha=0.35)[0] for _ in range(BATCH_SIZE)]
    empty_csi = np.full((BATCH_SIZE, len(waveform.signed_bins)), np.nan)
    cmap = matplotlib.colormaps["viridis"].with_extremes(bad="0.88")
    image = csi_ax.imshow(
        empty_csi, cmap=cmap, aspect="auto", interpolation="nearest", origin="lower",
        extent=(1, len(waveform.signed_bins) + 1, 0.5, BATCH_SIZE + 0.5),
        vmin=-40, vmax=0,
    )
    csi_ax.set(xlabel="Active subcarrier index", ylabel="Burst in batch",
               title="CSI magnitude · waiting for 20 bursts", yticks=[1, 5, 10, 15, 20])
    colorbar = fig.colorbar(image, ax=csi_ax, label="20 log₁₀ |H| (dB)")
    restart_left = 0.52 if on_batch is not None else 0.38
    restart = Button(fig.add_axes([restart_left, 0.045, 0.24, 0.075]), "Restart TX / RX")
    if on_batch is not None:
        for panel in (align_ax, csi_ax, colorbar.ax):
            panel.set_visible(False)
        ax.set_position([0.12, 0.20, 0.78, 0.66])
        if prediction_text is not None:
            ax.set_position([0.12, 0.20, 0.78, 0.56])
        if require_approval:
            start_collection = Button(fig.add_axes([0.24, 0.045, 0.24, 0.075]), "Start collection")
            start_collection.set_active(False)
    restart_requested = True

    def refresh_rx(radio, spectrum, index):
        raw, timing = radio.read_pair()
        iq = as_iq(raw, cfg.samples)
        snapshot = spectrum.update("OFDM", index, timing["keep_return_ns"], iq)
        received.set_data(center_mhz + snapshot["frequency_mhz"], snapshot["on_psd_db"])
        ax.relim()
        ax.autoscale_view(scalex=False)
        return iq, timing

    def request_restart(_event):
        nonlocal restart_requested
        restart_requested = True

    def is_open():
        return plt.fignum_exists(fig.number)

    restart.on_clicked(request_restart)
    plt.show(block=False)
    try:
        plt.pause(0.05)
        while is_open():
            if not restart_requested:
                plt.pause(0.1)
                continue
            restart_requested = False
            restart.set_active(False)
            baseline.set_data([], [])
            received.set_data([], [])
            for trace in traces:
                trace.set_data([], [])
            image.set_data(empty_csi)
            csi_ax.set_title("CSI magnitude · waiting for 20 bursts")
            batch_csi = empty_csi.copy()
            capture_rows = []
            aligned_count = valid_count = 0
            status.set_text(f"Connecting to {cfg.uri}…")
            if prediction_text is not None:
                prediction.set_text("—")
            fig.canvas.draw()
            radio = ControlledPluto(cfg)
            spectrum = SpectrumComparison(waveform.fs, waveform.samples, outer_hz, spacing_hz)
            try:
                radio.connect()
                radio.zero_baseline(waveform)
                status.set_text("Measuring the RX baseline…")
                bursts = []
                for index in range(8 + cfg.baseline_pairs):
                    plt.pause(0.001)
                    if not is_open():
                        return 0
                    raw, _ = radio.read_pair()
                    if index >= 8:
                        bursts.append(as_iq(raw, cfg.samples).copy())
                spectrum.set_baseline(bursts)
                baseline.set_data(center_mhz + spectrum.frequency / 1e6, power_db(spectrum.off))
                radio.start_tx(waveform)
                restart.set_active(True)
                if on_batch is not None and require_approval:
                    approved = False

                    def approve(_event):
                        nonlocal approved
                        approved = True

                    listener = start_collection.on_clicked(approve)
                    start_collection.set_active(True)
                    try:
                        for preview_index in count(1):
                            if approved or restart_requested or not is_open():
                                break
                            refresh_rx(radio, spectrum, preview_index)
                            status.set_text(before_capture)
                            fig.canvas.draw_idle()
                            plt.pause(1 / cfg.monitor_hz)
                    finally:
                        start_collection.disconnect(listener)
                        start_collection.set_active(False)
                    if not is_open():
                        return 0
                    if restart_requested:
                        continue
                    radio.reset_rx()
                for index in count(1):
                    if restart_requested or not is_open():
                        break
                    started = monotonic()
                    iq, timing = refresh_rx(radio, spectrum, index)
                    decoded = decode(iq, waveform, QC)
                    if on_batch is not None:
                        capture_rows.append((iq.copy(), decoded, timing["keep_return_ns"]))
                        status.set_text(f"RX  |  {len(capture_rows)}/20 received  |  {capture_status()}")
                        fig.canvas.draw_idle()
                        plt.pause(max(0.001, 1 / cfg.monitor_hz - (monotonic() - started)))
                        if len(capture_rows) == BATCH_SIZE and is_open():
                            finished = on_batch(capture_rows)
                            capture_rows.clear()
                            if prediction_text is not None:
                                prediction.set_text(prediction_text())
                                status.set_text(capture_status())
                                fig.canvas.draw_idle()
                            if finished:
                                return 0
                        continue
                    batch, row = divmod(index - 1, BATCH_SIZE)
                    if row == 0:
                        for trace in traces:
                            trace.set_data([], [])
                        batch_csi.fill(np.nan)
                        aligned_count = valid_count = 0
                    frame_start = decoded["frame_start"]
                    if np.isfinite(decoded["cfo_hz"]) and decoded["sync_score"] >= QC["min_sync_score"]:
                        offsets = frame_start + preamble_offsets
                        power = np.full(len(offsets), np.nan)
                        present = (offsets >= 0) & (offsets < len(iq))
                        power[present] = np.abs(iq[offsets[present]]) ** 2
                        rms = np.sqrt(np.convolve(power, rms_window, mode="same"))
                        traces[row].set_data(time_us, rms)
                        align_ax.relim()
                        align_ax.autoscale_view(scalex=False)
                        aligned_count += 1
                    if decoded["valid"]:
                        batch_csi[row] = 20 * np.log10(np.maximum(np.abs(decoded["csi_mean"]), 1e-12))
                        valid_count += 1
                    if row == BATCH_SIZE - 1:
                        image.set_data(batch_csi)
                        if valid_count:
                            low, high = np.nanpercentile(batch_csi, [5, 95])
                            image.set_clim(low, max(high, low + 1))
                        csi_ax.set_title(f"CSI magnitude · batch {batch + 1} · {valid_count}/20 valid")
                    status.set_text(
                        f"TX ON  |  Batch {batch + 1} · {row + 1}/20 received"
                        f"  |  {aligned_count} aligned · {valid_count} CSI valid"
                    )
                    fig.canvas.draw_idle()
                    plt.pause(max(0.001, 1 / cfg.monitor_hz - (monotonic() - started)))
            except (OSError, RuntimeError, ValueError) as exc:
                received.set_data([], [])
                if prediction_text is not None:
                    prediction.set_text("—")
                status.set_text(f"Connection or RX failed. Click Restart TX / RX.\n{exc}")
                fig.canvas.draw_idle()
            finally:
                for action in radio.close():
                    if not action["returned_ok"]:
                        print(f"Pluto cleanup: {action['action']}: {action.get('error', '')}")
                restart.set_active(True)
    finally:
        plt.close(fig)
    return 0

from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from csi_estimators import METHODS, features
from csi_experiment import received_case


COLORS = {method: plt.get_cmap("tab10")(index) for index, method in enumerate(METHODS)}
CLASS_COLORS = {people: plt.get_cmap("tab10")(people) for people in range(4)}


def load_bundle(folder):
    folder = Path(folder)
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with np.load(folder / "csi_results.npz", allow_pickle=False) as archive:
        bundle = {key: archive[key] for key in archive.files}
    bundle.update(
        summary=summary, results=pd.read_csv(folder / "results.csv", low_memory=False)
    )
    return bundle


def plot_channel(bundle, case_id, stage="final"):
    case = bundle["summary"]["cases"][case_id]
    bins = bundle["signed_subcarriers"]
    channels = bundle[stage][case_id]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), constrained_layout=True)
    delay = np.fft.fftshift(np.fft.fftfreq(2048, d=30720000 / 2048)) * 1e6
    for method, channel in zip(METHODS, channels):
        color = COLORS[method]
        axes[0].plot(bins, abs(channel), color=color, linewidth=0.9, label=method)
        for band in (slice(0, 636), slice(636, 1272)):
            axes[1].plot(
                bins[band], np.angle(channel[band]), color=color, linewidth=0.6
            )
        grid = np.zeros(2048, dtype=complex)
        grid[bins % 2048] = channel
        power = np.fft.fftshift(abs(np.fft.ifft(grid)) ** 2)
        relative = (
            10 * np.log10(np.maximum(power / power.max(), 1e-12))
            if power.max() > 0
            else np.full_like(power, -120)
        )
        axes[2].plot(delay, relative, color=color, linewidth=0.8)
    truth = bundle["truth"][case_id]
    if np.isfinite(truth).all():
        phase = np.angle(np.vdot(truth, channels[METHODS.index("mean_ls")]))
        truth = truth * np.exp(1j * phase)
        axes[0].plot(
            bins, abs(truth), "k--", linewidth=2, label="truth (global phase aligned)"
        )
        for band in (slice(0, 636), slice(636, 1272)):
            axes[1].plot(bins[band], np.angle(truth[band]), "k--", linewidth=1.5)
    axes[0].set(
        ylabel="|H| (RX code / TX reference)",
        title=f"Case {case_id}: {case['scene_id']} / {case['profile']} / {stage}",
    )
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set(
        xlabel="Signed subcarrier",
        ylabel="Relative phase (rad, wrapped)",
        ylim=(-np.pi, np.pi),
    )
    axes[2].set(
        xlabel="Delay relative to fixed FFT window (us)",
        ylabel="Relative power (dB)",
        xlim=(-5, 5),
        ylim=(-65, 2),
        title="Band-limited active-bin IFFT; display only, not calibrated physical path delays",
    )
    for ax in axes:
        ax.grid(alpha=0.25)
    plt.show()


def plot_features(bundle, case_id, stage="final"):
    frame = pd.DataFrame(
        [
            dict(method=method, **features(channel))
            for method, channel in zip(METHODS, bundle[stage][case_id])
        ]
    ).set_index("method")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), constrained_layout=True)
    labels = {
        "amplitude_mean": "Mean |H|",
        "amplitude_cv": "Amplitude coefficient of variation",
        "complex_roughness": "Relative complex spectral roughness",
        "phase_step_rad": "Mean absolute adjacent phase step (rad)",
    }
    for ax, (column, title) in zip(axes.flat, labels.items()):
        ax.bar(frame.index, frame[column], color=[COLORS[m] for m in frame.index])
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(
        f"Case {case_id}: descriptive CSI features, not an accuracy ranking ({stage})"
    )
    plt.show()
    return frame


def case_observation(project, bundle, case_id):
    case = bundle["summary"]["cases"][case_id]
    selected = bundle["results"]
    frequency = float(
        selected[
            (selected.case_id == case_id) & (selected.cfo_mode == "joint_profile")
        ].cfo_hz.iloc[0]
    )
    return received_case(project, case, frequency)


def plot_observation(project, bundle, case_id):
    received, known = case_observation(project, bundle, case_id)
    channel = received / known
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), constrained_layout=True)
    image = axes[0].imshow(
        abs(channel),
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=0,
        vmax=np.quantile(abs(channel), 0.99),
    )
    fig.colorbar(image, ax=axes[0], label="|Y / X|")
    image = axes[1].imshow(
        np.angle(channel),
        origin="lower",
        aspect="auto",
        cmap="twilight",
        vmin=-np.pi,
        vmax=np.pi,
    )
    fig.colorbar(image, ax=axes[1], label="Phase (rad)")
    for ax in axes:
        ax.axhline(5.5, color="white", linestyle="--", linewidth=0.8)
        ax.axhline(9.5, color="white", linestyle="--", linewidth=0.8)
        ax.set(xlabel="Active-tone index (1272 tones)", ylabel="OFDM symbol")
    axes[0].set_title(
        f"Case {case_id}: symbol-wise LS after fixed joint CFO, before CSI denoising"
    )
    plt.show()


def plot_residuals(project, bundle, case_id):
    received, known = case_observation(project, bundle, case_id)
    scale = max(float(np.sqrt(np.mean(abs(received) ** 2))), 1e-30)
    errors = np.stack(
        [
            abs(received - channel[None, :] * known) / scale
            for channel in bundle["fit"][case_id]
        ]
    )
    maximum = float(np.quantile(errors, 0.99))
    fig, axes = plt.subplots(4, 2, figsize=(15, 12), constrained_layout=True)
    for ax, method, error in zip(axes.flat, METHODS, errors):
        image = ax.imshow(
            error, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=maximum
        )
        ax.axhline(5.5, color="cyan", linestyle="--", linewidth=0.8)
        ax.axhline(9.5, color="cyan", linestyle="--", linewidth=0.8)
        ax.set(title=method, xlabel="Active-tone index", ylabel="OFDM symbol")
    fig.colorbar(
        image, ax=list(axes.flat), label="Prediction error magnitude / received RMS"
    )
    fig.suptitle(
        f"Case {case_id}: fit 0..5 / CFO selection 6..9 / held-out check 10..13; same color scale"
    )
    plt.show()


def plot_synthetic(summary, mode="joint_profile", stage="fit"):
    frame = pd.DataFrame(summary["synthetic"])
    frame = frame[frame.cfo_mode == mode]
    fig, axes = plt.subplots(
        1, 3, figsize=(17, 5), sharey=True, constrained_layout=True
    )
    for ax, profile in zip(axes, ("short", "medium", "long")):
        for method in METHODS:
            group = frame[
                (frame.profile == profile) & (frame.method == method)
            ].sort_values("snr_db")
            ax.plot(
                group.snr_db,
                group[stage + "_nmse_db"],
                "o-",
                color=COLORS[method],
                linewidth=1,
                label=method,
            )
        ax.set(title=profile, xlabel="Payload SNR (dB)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Mean linear NMSE converted to dB (lower is better)")
    axes[-1].legend(fontsize=8)
    fig.suptitle(
        f"Known channel: {mode} / {stage}; one global phase aligned, amplitude preserved"
    )
    plt.show()


def plot_real(summary):
    frame = pd.DataFrame(summary["real_train"]).set_index("method").loc[list(METHODS)]
    center = frame.record_median_delta_db
    error = np.vstack(
        [
            np.maximum(center - frame.record_bootstrap_low_db, 0),
            np.maximum(frame.record_bootstrap_high_db - center, 0),
        ]
    )
    fig, ax = plt.subplots(figsize=(13, 5), constrained_layout=True)
    ax.bar(
        frame.index,
        center,
        yerr=error,
        color=[COLORS[m] for m in frame.index],
        capsize=4,
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set(
        ylabel="Record-median paired error change vs mean LS (dB)",
        title="Reserved real symbols; CPE disabled; record-bootstrap 95% interval",
    )
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    plt.show()


def class_cases(bundle):
    cases = pd.DataFrame(bundle["summary"]["cases"])
    return cases[cases.kind == "real_train"].sort_values(
        ["people_count", "block", "record_id", "iq_index"]
    )


def show_class_figure(figure, filename, output_dir=None):
    folder = (
        Path(output_dir)
        if output_dir is not None
        else Path(__file__).resolve().parent / "figures"
    )
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    figure.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    print(f"Saved image: {path.resolve()}")
    plt.show()


def plot_class_spectra(bundle, stage="final", normalized=False, output_dir=None):
    cases = class_cases(bundle)
    bins = bundle["signed_subcarriers"]
    fig, axes = plt.subplots(
        4, 2, figsize=(16, 13), sharex=True, sharey=True, constrained_layout=True
    )
    for index, (ax, method) in enumerate(zip(axes.flat, METHODS)):
        for people, group in cases.groupby("people_count"):
            records = []
            for _, record in group.groupby("record_id"):
                amplitude = abs(bundle[stage][record.case_id.to_numpy(), index])
                if normalized:
                    amplitude = amplitude / np.maximum(
                        amplitude.mean(axis=1, keepdims=True), 1e-30
                    )
                records.append(np.median(amplitude, axis=0))
            q25, center, q75 = np.quantile(records, [0.25, 0.5, 0.75], axis=0)
            for band in (slice(0, 636), slice(636, 1272)):
                ax.plot(
                    bins[band],
                    center[band],
                    color=CLASS_COLORS[people],
                    linewidth=1.1,
                    label=f"{people} people" if band.start == 0 else None,
                )
                ax.fill_between(
                    bins[band],
                    q25[band],
                    q75[band],
                    color=CLASS_COLORS[people],
                    alpha=0.10,
                )
        ax.set(title=method, xlabel="Signed subcarrier")
        ax.set_ylabel(
            "|H| / burst mean |H|" if normalized else "|H| (RX / TX reference)"
        )
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.2)
    axes.flat[0].legend(ncol=4, fontsize=8)
    fig.suptitle(
        f"People classes / {stage} / {'normalized spectral shape' if normalized else 'absolute amplitude'}\n"
        "Each record: median of 8 bursts; lines: class median; shading: record IQR; shared axes"
    )
    name = "02_class_spectral_shape" if normalized else "01_class_amplitude"
    show_class_figure(fig, f"{name}_{stage}.png", output_dir)


def plot_class_heatmaps(
    bundle,
    method="pdp_lmmse",
    stage="final",
    quantity="amplitude",
    normalized=False,
    output_dir=None,
):
    if quantity not in ("amplitude", "phase_step"):
        raise ValueError("quantity must be amplitude or phase_step")
    cases = class_cases(bundle)
    method_index = METHODS.index(method)
    arrays = {}
    for people, group in cases.groupby("people_count"):
        channel = bundle[stage][group.case_id.to_numpy(), method_index]
        if quantity == "amplitude":
            value = abs(channel)
            if normalized:
                value = value / np.maximum(value.mean(axis=1, keepdims=True), 1e-30)
        else:
            value = np.concatenate(
                [
                    np.angle(channel[:, 1:636] * np.conj(channel[:, :635])),
                    np.angle(channel[:, 637:] * np.conj(channel[:, 636:-1])),
                ],
                axis=1,
            )
        arrays[people] = value
    vmin = -np.pi if quantity == "phase_step" else 0
    vmax = (
        np.pi
        if quantity == "phase_step"
        else float(np.quantile(np.concatenate(list(arrays.values())), 0.99))
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(16, 8), sharex=True, constrained_layout=True
    )
    for ax, (people, group) in zip(axes.flat, cases.groupby("people_count")):
        image = ax.imshow(
            arrays[people],
            aspect="auto",
            origin="lower",
            cmap="twilight" if quantity == "phase_step" else "viridis",
            vmin=vmin,
            vmax=vmax,
        )
        sizes = group.groupby("record_id", sort=False).size().to_numpy()
        for end in np.cumsum(sizes)[:-1]:
            ax.axhline(end - 0.5, color="white", linewidth=0.7, alpha=0.7)
        ax.set(
            title=f"{people} people: {len(group)} bursts / {len(sizes)} records",
            xlabel=(
                "Adjacent active-tone pair index"
                if quantity == "phase_step"
                else "Active-tone index"
            ),
            ylabel="Burst, sorted by block / record / IQ index",
        )
    label = (
        "Adjacent phase difference (rad); common phase cancels"
        if quantity == "phase_step"
        else ("|H| / burst mean |H|" if normalized else "|H| (RX / TX reference)")
    )
    fig.colorbar(image, ax=list(axes.flat), label=label)
    fig.suptitle(
        f"{method} / {stage}: {quantity}; common color scale"
        + (
            "\nAmplitude colors saturate at pooled 99th percentile; data unchanged"
            if quantity == "amplitude"
            else "\nDC gap excluded; frequency-dependent timing phase remains uncalibrated"
        )
    )
    prefix = (
        "04_class_phase_step_heatmap"
        if quantity == "phase_step"
        else "03_class_amplitude_heatmap"
    )
    suffix = "_normalized" if quantity == "amplitude" and normalized else ""
    show_class_figure(fig, f"{prefix}_{method}{suffix}_{stage}.png", output_dir)


def class_feature_table(bundle, stage="final"):
    rows = []
    for case in class_cases(bundle).itertuples():
        for method, channel in zip(METHODS, bundle[stage][case.case_id]):
            rows.append(
                dict(
                    case_id=case.case_id,
                    record_id=case.record_id,
                    block=case.block,
                    people_count=case.people_count,
                    method=method,
                    **features(channel),
                )
            )
    return pd.DataFrame(rows)


def plot_class_features(bundle, stage="final", output_dir=None):
    from matplotlib.patches import Patch

    table = class_feature_table(bundle, stage)
    columns = ["amplitude_mean", "amplitude_cv", "complex_roughness", "phase_step_rad"]
    records = (
        table.groupby(["record_id", "people_count", "method"])[columns]
        .median()
        .reset_index()
    )
    titles = [
        "Mean |H|",
        "Amplitude coefficient of variation",
        "Relative complex spectral roughness",
        "Mean absolute adjacent phase step (rad)",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(18, 10), constrained_layout=True)
    rng = np.random.default_rng(20261122)
    for ax, column, title in zip(axes.flat, columns, titles):
        for index, method in enumerate(METHODS):
            for people in range(4):
                values = records[
                    (records.method == method) & (records.people_count == people)
                ][column].to_numpy()
                position = index * 5 + people
                ax.boxplot(
                    [values],
                    positions=[position],
                    widths=0.68,
                    patch_artist=True,
                    showfliers=False,
                    manage_ticks=False,
                    boxprops=dict(facecolor=CLASS_COLORS[people], alpha=0.35),
                    medianprops=dict(color=CLASS_COLORS[people], linewidth=1.5),
                )
                ax.scatter(
                    position + rng.uniform(-0.15, 0.15, len(values)),
                    values,
                    color=CLASS_COLORS[people],
                    s=10,
                    alpha=0.7,
                )
        ax.set_xticks(
            np.arange(len(METHODS)) * 5 + 1.5, METHODS, rotation=30, fontsize=8
        )
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
    axes.flat[0].legend(
        handles=[
            Patch(facecolor=CLASS_COLORS[p], label=f"{p} people") for p in range(4)
        ],
        ncol=4,
        fontsize=8,
    )
    fig.suptitle(
        f"Class-wise CSI features / {stage}: each point is one record's burst median\n"
        "8 records per class; box = record IQR; whiskers = 1.5 IQR; descriptive, not classification accuracy"
    )
    show_class_figure(fig, f"05_class_features_{stage}.png", output_dir)
    return records


def plot_class_quality(bundle, output_dir=None):
    selected = bundle["results"]
    selected = selected[
        (selected.kind == "real_train") & (selected.cfo_mode == "joint_profile")
    ].copy()
    baseline = (
        selected[selected.method == "mean_ls"].set_index("case_id").check_residual_db
    )
    selected["delta_db"] = selected.check_residual_db - selected.case_id.map(baseline)
    records = (
        selected.groupby(["people_count", "record_id", "method"])
        .delta_db.median()
        .reset_index()
    )
    fig, axes = plt.subplots(
        2, 2, figsize=(16, 8), sharey=True, constrained_layout=True
    )
    for ax, people in zip(axes.flat, range(4)):
        for index, method in enumerate(METHODS):
            values = records[
                (records.people_count == people) & (records.method == method)
            ].delta_db.to_numpy()
            q25, median, q75 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.errorbar(
                index,
                median,
                yerr=[[median - q25], [q75 - median]],
                fmt="o",
                color=CLASS_COLORS[people],
                capsize=4,
            )
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(METHODS)), METHODS, rotation=30, fontsize=8)
        ax.set(
            title=f"{people} people",
            ylabel="Paired prediction-error change vs mean LS (dB)",
        )
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Class-wise held-out prediction / fit estimates only / lower is better\n"
        "8 record medians per class; points = median; bars = record IQR (not confidence intervals)"
    )
    show_class_figure(fig, "06_class_prediction_error_fit.png", output_dir)
    return records

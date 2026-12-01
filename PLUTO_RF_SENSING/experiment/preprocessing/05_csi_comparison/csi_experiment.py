from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import firwin
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
CFO_DIR = HERE.parent / "04_cfo_comparison"
sys.path.insert(0, str(CFO_DIR))
from cfo_experiment import (
    dataset_snapshot,
    digest,
    index_records,
    load_reference,
    project_channel,
    read_json,
    write_json,
)
from cfo_methods import Context, joint_profile
from csi_estimators import (
    CONFIG,
    DEFAULT_CSI_METHOD,
    DESCRIPTIONS,
    METHODS,
    estimate_all,
    features,
    metrics,
    noise_proxy,
    truth_metrics,
)


def synthetic_signal(reference, profile, frequency, snr, seed):
    rng = np.random.default_rng(seed)
    specification = CONFIG["synthetic_profiles"][profile]
    delays, amplitudes = specification["delays"], specification["amplitudes"]
    impulse = np.zeros(int(np.floor(max(delays))) + 9, dtype=complex)
    for index, (delay, amplitude) in enumerate(zip(delays, amplitudes)):
        center = delay + 4
        locations = int(np.floor(center)) + np.arange(-4, 5)
        weights = np.sinc(locations - center) * np.hanning(9)
        weights /= weights.sum()
        phase = 0 if index == 0 else rng.uniform(-np.pi, np.pi)
        impulse[locations] += amplitude * np.exp(1j * phase) * weights
    impulse /= np.linalg.norm(impulse)
    impulse = np.convolve(impulse, firwin(17, 10000000, fs=reference.fs))
    if len(impulse) > min(reference.cp):
        raise ValueError("Synthetic impulse exceeds the minimum CP")
    start, count = 2048, 65536
    indices = np.arange(-len(impulse) + 1 - start, count - start) % len(reference.frame)
    clean = (
        np.convolve(reference.frame[indices], impulse)[
            len(impulse) - 1 : len(impulse) - 1 + count
        ]
        * 0.01
    )
    phase = rng.uniform(-np.pi, np.pi)
    received = clean * np.exp(
        2j * np.pi * frequency * np.arange(count) / reference.fs + 1j * phase
    )
    if snr is not None:
        region = clean[start + reference.preamble : start + len(reference.frame) - 64]
        power = np.mean(abs(region) ** 2) / (10 ** (snr / 10))
        received += np.sqrt(power / 2) * (
            rng.normal(size=count) + 1j * rng.normal(size=count)
        )
    truth = (
        0.01
        * np.fft.fft(impulse, reference.nfft)[reference.bins % reference.nfft]
        * np.exp(1j * phase)
    )
    return received, start, truth


def analyze(context, frequency, metadata, truth=None, mode="joint_profile"):
    received = context.received(frequency, np.arange(14))
    observed = received / context.ref.known
    fitted = estimate_all(observed[:6])
    final = estimate_all(observed)
    rows = []
    for method in METHODS:
        row = dict(
            metadata,
            method=method,
            cfo_mode=mode,
            cfo_hz=float(frequency),
            fit_noise_proxy=noise_proxy(observed[:6]),
            **metrics(fitted[method], received, context.ref.known, truth),
        )
        row.update(
            {"final_" + key: value for key, value in features(final[method]).items()}
        )
        if truth is not None:
            row.update(
                {
                    "final_" + key: value
                    for key, value in truth_metrics(final[method], truth).items()
                }
            )
        rows.append(row)
    return (
        rows,
        np.stack([fitted[m] for m in METHODS]).astype(np.complex64),
        np.stack([final[m] for m in METHODS]).astype(np.complex64),
    )


def real_job(record, cases):
    with threadpool_limits(1):
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        output = []
        for case in cases:
            context = Context(
                raw[case["iq_index"]],
                reference,
                case["window_start"],
                case["preamble_start"],
                project_channel,
            )
            rows, fitted, final = analyze(context, case["cfo_hz"], case)
            output.append((case["case_id"], rows, fitted, final, None))
        raw._mmap.close()
        return output


def synthetic_job(record, cases):
    with threadpool_limits(1):
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        output = []
        for case in cases:
            iq, start, truth = synthetic_signal(
                reference,
                case["profile"],
                case["truth_cfo_hz"],
                case["snr_db"],
                case["seed"],
            )
            context = Context(iq, reference, start, start, project_channel)
            frequency = joint_profile(context)
            rows, fitted, final = analyze(context, frequency, case, truth)
            diagnostic, _, _ = analyze(
                context, case["truth_cfo_hz"], case, truth, mode="oracle_diagnostic"
            )
            output.append(
                (
                    case["case_id"],
                    rows + diagnostic,
                    fitted,
                    final,
                    truth.astype(np.complex64),
                )
            )
        return output


def summarize(frame):
    synthetic = frame[frame.kind == "synthetic"]
    summary = []
    grouped = synthetic.groupby(["cfo_mode", "profile", "snr_db", "method"])
    for (mode, profile, snr, method), group in grouped:
        summary.append(
            dict(
                cfo_mode=mode,
                profile=profile,
                snr_db=float(snr),
                method=method,
                bursts=len(group),
                fit_nmse_db=float(
                    10 * np.log10(max(group.nmse_phase_aligned.mean(), 1e-30))
                ),
                final_nmse_db=float(
                    10 * np.log10(max(group.final_nmse_phase_aligned.mean(), 1e-30))
                ),
                fit_nmse_median_db=float(
                    10 * np.log10(max(group.nmse_phase_aligned.median(), 1e-30))
                ),
                raw_fit_nmse_db=float(10 * np.log10(max(group.nmse_raw.mean(), 1e-30))),
            )
        )
    real = frame[(frame.kind == "real_train") & (frame.cfo_mode == "joint_profile")]
    baseline = real[real.method == "mean_ls"].set_index("case_id")
    real_summary = []
    rng = np.random.default_rng(CONFIG["seed"])
    for method, group in real.groupby("method"):
        paired = group.set_index("case_id")
        delta = paired.check_residual_db - baseline.check_residual_db.reindex(
            paired.index
        )
        delta_cpe = (
            paired.check_residual_cpe_db
            - baseline.check_residual_cpe_db.reindex(paired.index)
        )
        record_delta = delta.groupby(paired.record_id).median().to_numpy()
        draws = np.median(
            rng.choice(record_delta, size=(2000, len(record_delta)), replace=True),
            axis=1,
        )
        real_summary.append(
            dict(
                method=method,
                bursts=len(group),
                records=len(record_delta),
                median_check_residual_db=float(group.check_residual_db.median()),
                paired_median_delta_db=float(delta.median()),
                paired_median_cpe_delta_db=float(delta_cpe.median()),
                record_median_delta_db=float(np.median(record_delta)),
                record_bootstrap_low_db=float(np.quantile(draws, 0.025)),
                record_bootstrap_high_db=float(np.quantile(draws, 0.975)),
                median_amplitude_cv=float(group.final_amplitude_cv.median()),
                median_complex_roughness=float(group.final_complex_roughness.median()),
                median_phase_step_rad=float(group.final_phase_step_rad.median()),
            )
        )
    return dict(synthetic=summary, real_train=real_summary)


def run_experiment(project, workers=6, force=False):
    project = Path(project).resolve()
    adopted_dir = HERE.parent / "03_ofdm_assisted"
    adopted = read_json(adopted_dir / "full_summary.json")
    accepted_path = adopted_dir / "full_results.csv"
    accepted_checksum = hashlib.sha256(accepted_path.read_bytes()).hexdigest()
    if accepted_checksum != adopted["adoption"]["results_sha256"]:
        raise RuntimeError("Approved detection results changed")
    cfo_path = CFO_DIR / "results.csv"
    cfo_checksum = hashlib.sha256(cfo_path.read_bytes()).hexdigest()
    before = dataset_snapshot(project)
    signature = digest(
        dict(
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in HERE.glob("*.py")
            },
            adopted=accepted_checksum,
            cfo=cfo_checksum,
            dataset=before,
            config=CONFIG,
        )
    )
    summary_path, csv_path, archive_path = (
        HERE / "summary.json",
        HERE / "results.csv",
        HERE / "csi_results.npz",
    )
    saved = read_json(summary_path) if summary_path.exists() else {}
    if (
        not force
        and summary_path.exists()
        and csv_path.exists()
        and archive_path.exists()
    ):
        if saved.get("signature") == signature and saved.get("status") == "complete":
            print("Loaded completed CSI comparison", flush=True)
            return saved
    records = index_records(project)
    accepted = pd.read_csv(accepted_path, low_memory=False)
    accepted = accepted[
        (accepted.kind == "signal") & accepted.preamble_supported
    ].set_index(["record_id", "iq_index"])
    cfo = pd.read_csv(cfo_path, low_memory=False)
    selected = cfo[
        (cfo.kind == "real_train") & (cfo.method == "joint_profile")
    ].sort_values(["record_id", "iq_index"])
    cases, jobs = [], []
    for record_id, group in selected.groupby("record_id"):
        group_cases = []
        record = records[int(record_id)]
        for row in group.itertuples():
            chosen = accepted.loc[(record_id, row.iq_index)]
            if (
                int(chosen.window_start) != int(row.window_start)
                or row.split != "train"
            ):
                raise RuntimeError(
                    "Fixed detection timing or development split differs"
                )
            case = dict(
                case_id=len(cases),
                kind="real_train",
                record_id=int(record_id),
                record_key=record["record_key"],
                scene_id=record["scene_id"],
                split="train",
                block=record["block"],
                people_count=record["people_count"],
                iq_index=int(row.iq_index),
                window_start=int(row.window_start),
                preamble_start=int(row.preamble_start),
                cfo_hz=float(row.estimate_hz),
                profile="real",
                snr_db=None,
                seed=None,
            )
            cases.append(case)
            group_cases.append(case)
        jobs.append(("real", record, group_cases))
    train_count = len(cases)
    reference_record = records[cases[0]["record_id"]]
    for profile in CONFIG["synthetic_profiles"]:
        for snr in CONFIG["synthetic_snr_db"]:
            group_cases = []
            for frequency in CONFIG["synthetic_cfo_hz"]:
                for repeat in range(CONFIG["synthetic_repeats"]):
                    case = dict(
                        case_id=len(cases),
                        kind="synthetic",
                        record_id=-1,
                        record_key="synthetic",
                        reference_record_id=reference_record["record_id"],
                        scene_id="synthetic",
                        split="synthetic",
                        block="synthetic",
                        people_count=-1,
                        iq_index=len(cases) - train_count,
                        window_start=2048,
                        preamble_start=2048,
                        profile=profile,
                        snr_db=snr,
                        seed=CONFIG["seed"] + len(cases) - train_count,
                        truth_cfo_hz=frequency,
                    )
                    cases.append(case)
                    group_cases.append(case)
            jobs.append(("synthetic", reference_record, group_cases))
    state = dict(
        status="running",
        signature=signature,
        cfo_method="joint_profile",
        config=CONFIG,
        approved_detection_bursts=76763,
        approved_detection_sha256=accepted_checksum,
        train_bursts=train_count,
        synthetic_bursts=len(cases) - train_count,
        cases=cases,
        methods=list(METHODS),
        method_descriptions=DESCRIPTIONS,
        validation="CSI fit uses symbols 0..5; only one global phase fitted on fit data; symbols 10..13 used for prediction checks. CFO uses symbols 0..9.",
        export_definition="fit arrays use six symbols; final arrays refit using all fourteen after validation; single_ls intentionally uses the first symbol. Final refit never changes held-out scores.",
        truth_definition="Exact discrete simulated FIR frequency response including random initial phase. Phase-aligned NMSE removes one global phase only, never amplitude or frequency-dependent phase.",
        conditional_scope="Real Train subset and timing inherited from the adopted detector; synthetic oracle CFO rows are diagnostics only. Not a full-76763-burst CSI export.",
        feature_caution="Smoothness and low variation are descriptive features, not proof of accuracy. CSI phase and delays are uncalibrated.",
        delay_plot_definition="Active-bin IFFT with missing guard/DC set to zero for display only; band-limited impulse response, not calibrated physical paths.",
        references={
            "lmmse": "https://doi.org/10.1109/26.701321",
            "covariance_requirement": "https://nvlabs.github.io/sionna/bench/benchmarks/mimo_ofdm_chest/estimators/linear/sionna.phy.ofdm.LMMSEChannelEstimator.html",
        },
    )
    if (
        saved.get("adoption", {}).get("method") == DEFAULT_CSI_METHOD
        and saved.get("config") == CONFIG
    ):
        state["adoption"] = saved["adoption"]
    write_json(summary_path, state)
    fitted = np.empty((len(cases), len(METHODS), 1272), dtype=np.complex64)
    final = np.empty_like(fitted)
    truth = np.full((len(cases), 1272), np.nan + 1j * np.nan, dtype=np.complex64)
    rows = []
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(real_job if kind == "real" else synthetic_job, record, group)
            for kind, record, group in jobs
        ]
        for completed, future in enumerate(as_completed(futures), 1):
            for (
                case_id,
                case_rows,
                fit_array,
                final_array,
                truth_array,
            ) in future.result():
                rows.extend(case_rows)
                fitted[case_id] = fit_array
                final[case_id] = final_array
                if truth_array is not None:
                    truth[case_id] = truth_array
            if completed % 8 == 0 or completed == len(futures):
                print(
                    f"{completed}/{len(futures)} jobs; {time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    frame = pd.DataFrame(rows).sort_values(["kind", "case_id", "cfo_mode", "method"])
    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    np.savez_compressed(
        archive_path,
        fit=fitted,
        final=final,
        truth=truth,
        signed_subcarriers=np.r_[np.arange(-636, 0), np.arange(1, 637)],
        methods=np.asarray(METHODS),
    )
    if (
        before != dataset_snapshot(project)
        or accepted_checksum != hashlib.sha256(accepted_path.read_bytes()).hexdigest()
    ):
        raise RuntimeError("Original data or approved detections changed")
    state.update(summarize(frame))
    state.update(
        status="complete",
        elapsed_seconds=round(time.perf_counter() - started, 2),
        rows=len(frame),
        original_dataset_unchanged=True,
        approved_detection_unchanged=True,
        archive_shape=list(fitted.shape),
    )
    write_json(summary_path, state)
    return state


def received_case(project, case, frequency):
    records = index_records(project)
    if case["kind"] == "real_train":
        record = records[case["record_id"]]
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        raw = np.load(
            Path(record["folder"]) / "raw_iq.npy", mmap_mode="r", allow_pickle=False
        )
        context = Context(
            raw[case["iq_index"]],
            reference,
            case["window_start"],
            case["preamble_start"],
            project_channel,
        )
        raw._mmap.close()
    else:
        record = records[case["reference_record_id"]]
        reference = load_reference(record["run"], record["fs"], tuple(record["cp"]))
        iq, start, _ = synthetic_signal(
            reference,
            case["profile"],
            case["truth_cfo_hz"],
            case["snr_db"],
            case["seed"],
        )
        context = Context(iq, reference, start, start, project_channel)
    return context.received(frequency, np.arange(14)), reference.known

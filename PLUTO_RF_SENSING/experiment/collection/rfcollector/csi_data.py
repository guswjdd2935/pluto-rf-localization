"""Read-only saved CSI index, memory-mapped NPZ reader and detection audit."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import csv
import json
import struct
import zipfile

import numpy as np


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {} if default is None else default


def read_quality(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def stage(row):
    valid = str(row.get("valid", "")).lower() in {"true", "1"}
    if row.get("sync_evidence") == "first10_known_symbols":
        known = str(row.get("preamble_matched", "")).lower() in {"true", "1"}
        try:
            repeat = float(row.get("repeat_score", "nan")) >= 0.7
        except (ValueError, TypeError):
            repeat = False
        return known, known and repeat, valid
    failure = row.get("failure", "") or ""
    preamble = valid or failure == "known_pilot_consistency_failed"
    long = preamble or failure == "training_repeat_not_detected"
    return long, preamble, valid


def mapped_array(path, key):
    """np.savez uses ZIP_STORED: map its NPY payload, including large per-symbol CSI."""
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(key + ".npy")
        stored = info.compress_type == zipfile.ZIP_STORED and not info.flag_bits & 1
    if not stored:
        with np.load(path, allow_pickle=False) as f:
            return f[key]
    with path.open("rb") as f:
        f.seek(info.header_offset)
        header = f.read(30)
        if header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid NPZ local header")
        namesize, extrasize = struct.unpack("<HH", header[26:30])
        f.seek(namesize + extrasize, 1)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        else:
            with np.load(path, allow_pickle=False) as data:
                return data[key]
        offset = f.tell()
    if dtype.hasobject:
        raise ValueError("Object arrays are not supported")
    if not np.prod(shape):
        result = np.empty(shape, dtype=dtype)
        result.flags.writeable = False
        return result
    return np.memmap(
        path,
        dtype=dtype,
        mode="r",
        offset=offset,
        shape=shape,
        order="F" if fortran else "C",
    )


@dataclass
class Record:
    folder: Path
    mode: str
    block: str
    scene_id: str
    people: object
    zones: list
    selected: bool
    kind: str = "capture"

    @property
    def quality_path(self):
        return self.folder / (
            "quality.csv" if self.kind == "preflight" else "csi_quality.csv"
        )

    @property
    def label(self):
        return self.scene_id + " / " + self.folder.name


def index_dataset(root):
    root = Path(root)
    result = []
    errors = []
    for p in sorted(root.rglob("csi.npz")):
        folder = p.parent
        if not (folder / "csi_quality.csv").exists():
            continue
        scene = read_json(folder / "scene.json")
        summary = read_json(folder / "summary.json")
        selection = read_json(folder.parent / "selected.json")
        if not scene:
            errors.append(str(folder) + ": scene.json missing")
            continue
        result.append(
            Record(
                folder,
                summary.get("mode", scene.get("mode", "UNKNOWN")),
                scene.get("block", "?"),
                scene.get("scene_id", "?"),
                scene.get("people_count"),
                scene.get("zones", []),
                selection.get("attempt") == folder.name,
            )
        )
    for p in sorted(root.rglob("preflight.json")):
        folder = p.parent
        if (
            not (folder / "raw_iq.npy").exists()
            or not (folder / "quality.csv").exists()
        ):
            continue
        campaign = next(
            (
                parent / "campaign.json"
                for parent in folder.parents
                if (parent / "campaign.json").exists()
            ),
            None,
        )
        mode = (
            read_json(campaign).get("contract", {}).get("mode", "UNKNOWN")
            if campaign
            else "UNKNOWN"
        )
        started = read_json(folder.parent / "started.json")
        result.append(
            Record(
                folder,
                mode,
                started.get("block", "?"),
                folder.parent.name,
                None,
                [],
                False,
                "preflight",
            )
        )
    return (
        sorted(
            result, key=lambda r: (r.kind, r.mode, r.block, r.scene_id, str(r.folder))
        ),
        errors,
    )


class Reader:
    def __init__(self, record):
        self.record = record
        self.rows = read_quality(record.quality_path)
        self.mean = None
        self.symbols = None
        self.waveform = None
        self.raw = None
        self.symbols_unavailable = False
        self.summary = read_json(record.folder / "summary.json")
        if record.kind == "capture":
            path = record.folder / "csi.npz"
            self.mean = mapped_array(path, "csi_mean")
            self.bins = mapped_array(path, "signed_subcarriers")
            self.within = mapped_array(path, "within_window")
            self.times = mapped_array(path, "host_return_relative_s")
            if len(self.mean) != len(self.rows):
                raise ValueError("CSI와 quality.csv의 버스트 개수가 다릅니다.")
        else:
            self.raw = np.load(record.folder / "raw_iq.npy", mmap_mode="r")
            self.within = np.ones(len(self.raw), bool)
            self.times = None
            self.bins = np.r_[np.arange(-636, 0), np.arange(1, 637)]
            if len(self.raw) != len(self.rows):
                raise ValueError("사전점검 IQ/quality 행 개수 불일치")
        if len(self.within) != len(self.rows):
            raise ValueError("시간창 마스크/버스트 개수 불일치")

    def indices(self, filter_name="전체"):
        result = []
        for i, row in enumerate(self.rows):
            _, preamble, valid = stage(row)
            if (
                filter_name == "평균 CSI만"
                and row.get("validation_tier") != "averaged_channel_only"
            ):
                continue
            if filter_name == "원신호 기준 통과만" and str(
                row.get("strict_valid", row.get("valid", ""))
            ).lower() not in {"true", "1"}:
                continue
            if filter_name == "CSI 통과" and not valid:
                continue
            if filter_name == "CSI 실패" and valid:
                continue
            if filter_name == "프리앰블 통과" and not preamble:
                continue
            if filter_name == "프리앰블 실패" and preamble:
                continue
            result.append(i)
        return result

    def burst(self, index, symbols=False):
        if self.record.kind == "capture":
            if symbols and self.symbols is None and not self.symbols_unavailable:
                try:
                    self.symbols = mapped_array(
                        self.record.folder / "csi.npz", "csi_per_symbol"
                    )
                except KeyError:
                    self.symbols_unavailable = True
            return np.asarray(self.mean[index]), (
                np.asarray(self.symbols[index])
                if symbols and self.symbols is not None
                else None
            )
        # Preflight stores raw IQ and quality, not CSI: reconstruct only the inspected burst.
        if self.waveform is None:
            from .waveform import make_waveform

            settings = read_json(self.record.folder.parent / "settings.json").get(
                "rf", {}
            )
            self.waveform = make_waveform(
                dict(
                    fft_size=2048,
                    cp_samples=144,
                    reference_symbols=14,
                    seed=42,
                    tx_peak_code=settings.get("tx_peak", 4096.0),
                    sample_rate_hz=settings.get("sample_rate", 30720000),
                )
            )
            reference = self.record.folder.parent / "tx_reference.npz"
            if not reference.exists():
                raise ValueError(
                    "사전점검 재계산에 필요한 tx_reference.npz가 없습니다."
                )
            with np.load(reference, allow_pickle=False) as saved:
                if not np.array_equal(saved["frame"], self.waveform.frame):
                    raise ValueError(
                        "저장된 송신 기준과 현재 파형이 달라 재계산하지 않습니다."
                    )
        from .waveform import decode

        qc = read_json(self.record.folder / "preflight.json").get(
            "thresholds",
            dict(min_repeat_score=0.7, min_sync_score=0.3, max_pilot_residual_db=-8.0),
        )
        d = decode(self.raw[index], self.waveform, qc)
        return d["csi_mean"], d["csi_per_symbol"] if symbols else None

    def close(self):
        for value in (
            self.mean,
            self.bins,
            self.within,
            self.times,
            self.symbols,
            self.raw,
        ):
            mmap = getattr(value, "_mmap", None)
            if mmap is not None:
                mmap.close()


def draw(figure, reader, index, ymax=0.1, symbols=False):
    """Pure Matplotlib renderer, usable by Tk GUI and headless regression tests."""
    h, per_symbol = reader.burst(index, symbols)
    figure.clear()
    ax1, ax2, ax3, ax4 = figure.subplots(2, 2).flat
    bins = np.asarray(reader.bins)
    finite = np.isfinite(h)
    index_label = (
        "Recovery subset index (0-based)"
        if reader.summary.get("reprocessed")
        else "Raw burst index (0-based)"
    )
    ax1.plot(bins, abs(h), lw=0.8)
    ax1.set(title="CSI magnitude", xlabel="Signed subcarrier", ylabel="|H|")
    if ymax is not None:
        ax1.set_ylim(0, ymax)
    if not finite.any():
        ax1.text(
            0.5,
            0.5,
            "No finite CSI: inspect failure reason",
            transform=ax1.transAxes,
            ha="center",
        )
    ax2.plot(bins, np.angle(h), lw=0.7)
    ax2.set(
        title="CSI phase (not calibrated across bursts)",
        xlabel="Signed subcarrier",
        ylabel="Phase (rad)",
        ylim=(-np.pi, np.pi),
    )
    if reader.mean is not None:
        rs = max(1, len(reader.rows) // 350)
        cs = max(1, len(bins) // 350)
        image = np.abs(reader.mean[::rs, ::cs])
        if np.isfinite(image).any():
            ax3.imshow(
                image,
                aspect="auto",
                origin="upper",
                extent=(bins[0], bins[-1], len(reader.rows) - 0.5, -0.5),
                vmin=0,
                vmax=ymax,
                cmap="viridis",
            )
        ax3.axhline(index, color="red", lw=1)
        ax3.set(
            title="CSI magnitude over saved bursts",
            xlabel="Signed subcarrier",
            ylabel=index_label,
        )
    else:
        ax3.text(
            0.5,
            0.5,
            "Preflight CSI is recomputed for this burst only",
            transform=ax3.transAxes,
            ha="center",
            wrap=True,
        )
        ax3.set_title("Preflight raw-IQ inspection")
    if symbols:
        if per_symbol is not None and np.isfinite(per_symbol).any():
            ax4.imshow(
                abs(per_symbol),
                aspect="auto",
                origin="lower",
                extent=(bins[0], bins[-1], -0.5, len(per_symbol) - 0.5),
                vmin=0,
                vmax=ymax,
                cmap="viridis",
            )
        else:
            ax4.text(
                0.5, 0.5, "No per-symbol CSI", transform=ax4.transAxes, ha="center"
            )
        ax4.set(
            title="Current burst: per-symbol |H|",
            xlabel="Signed subcarrier",
            ylabel="OFDM symbol",
        )
    else:
        scores = [("sync_score", "Long sync score"), ("repeat_score", "Repeat score")]
        if any(row.get("cp_score") for row in reader.rows):
            scores.append(("cp_score", "CP score"))
        for key, label in scores:
            values = [float(row.get(key, "nan") or "nan") for row in reader.rows]
            ax4.plot(values, label=label, lw=0.8)
        ax4.axvline(index, color="red", lw=1)
        ax4.set(
            title="Saved synchronization diagnostics",
            xlabel=index_label,
            ylim=(0, 1.05),
        )
        ax4.legend(fontsize=7)
    for ax in (ax1, ax2):
        ax.grid(alpha=0.2)
    figure.tight_layout()
    return dict(component_peak=float(np.max(abs(h[finite]))) if finite.any() else None)


def detection_audit(records):
    groups = {}
    files = []
    errors = []
    for record in records:
        if record.mode not in {"REAL_PLUTO", "BLIND_REAL_PLUTO"}:
            continue
        try:
            rows = read_quality(record.quality_path)
            mask_path = record.folder / "within_window.npy"
            mask = (
                np.load(mask_path, mmap_mode="r")
                if mask_path.exists()
                else np.ones(len(rows), bool)
            )
            if len(mask) != len(rows):
                raise ValueError("quality/mask length mismatch")
            counter = Counter()
            failures = Counter()
            for i, row in enumerate(rows):
                if not mask[i]:
                    continue
                a, b, c = stage(row)
                counter.update(
                    checked=1, long_match=int(a), preamble=int(b), csi=int(c)
                )
                failures[row.get("failure") or "PASS"] += 1
            category = (
                "preflight"
                if record.kind == "preflight"
                else "selected" if record.selected else "unselected_attempt"
            )
            for label in (
                ("all_people", str(record.people))
                if record.people is not None
                else ("unknown_people",)
            ):
                key = f"{record.mode}/{category}/{label}"
                groups.setdefault(key, Counter()).update(counter)
            files.append(
                dict(
                    folder=str(record.folder),
                    mode=record.mode,
                    category=category,
                    people=record.people,
                    **dict(counter),
                    failure_counts=dict(failures),
                )
            )
        except Exception as exc:
            errors.append(str(record.folder) + ": " + str(exc))
    result = {}
    for key, counts in groups.items():
        n = counts["checked"]
        result[key] = dict(
            counts,
            long_match_percent=100 * counts["long_match"] / n if n else None,
            preamble_percent=100 * counts["preamble"] / n if n else None,
            csi_percent=100 * counts["csi"] / n if n else None,
        )
    return dict(
        meaning="Saved detector-stage pass rates, not independently verified frame-detection accuracy",
        denominator="Capture: only within_window bursts; preflight reported separately",
        groups=result,
        files=files,
        errors=errors,
    )

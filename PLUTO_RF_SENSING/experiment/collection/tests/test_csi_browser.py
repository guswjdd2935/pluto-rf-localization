import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfcollector.csi_data import (
    Record,
    Reader,
    mapped_array,
    index_dataset,
    stage,
    detection_audit,
    draw,
)


class CSIBrowserTests(unittest.TestCase):
    def fixture(self, root):
        folder = root / "REAL_PLUTO/train/S01/S01_001/attempt_0001"
        folder.mkdir(parents=True)
        scene = dict(
            scene_id="S01_001",
            block="S01",
            people_count=1,
            zones=[1],
            mode="REAL_PLUTO",
        )
        (folder / "scene.json").write_text(json.dumps(scene), encoding="utf-8")
        (folder / "summary.json").write_text('{"mode":"REAL_PLUTO"}', encoding="utf-8")
        (folder.parent / "selected.json").write_text(
            '{"attempt":"attempt_0001"}', encoding="utf-8"
        )
        bins = np.r_[np.arange(-636, 0), np.arange(1, 637)]
        mean = np.ones((4, 1272), np.complex64) * (0.01 + 0.02j)
        mean[2:] = np.nan + 1j * np.nan
        symbols = np.ones((4, 14, 1272), np.complex64) * (0.01 + 0.02j)
        symbols[2:] = np.nan + 1j * np.nan
        np.savez(
            folder / "csi.npz",
            csi_mean=mean,
            csi_per_symbol=symbols,
            signed_subcarriers=bins,
            within_window=np.array([1, 1, 1, 0], bool),
            host_return_relative_s=np.arange(4, dtype=float),
        )
        np.save(folder / "within_window.npy", np.array([1, 1, 1, 0], bool))
        failures = [
            "",
            "known_pilot_consistency_failed",
            "training_repeat_not_detected",
            "matched_training_failed",
        ]
        with (folder / "csi_quality.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "iq_index",
                    "valid",
                    "failure",
                    "sync_score",
                    "repeat_score",
                ],
            )
            writer.writeheader()
            for i, failure in enumerate(failures):
                writer.writerow(
                    dict(
                        iq_index=i,
                        valid=i == 0,
                        failure=failure,
                        sync_score=0.8,
                        repeat_score=0.9,
                    )
                )
        return folder, mean, symbols

    def test_npz_arrays_map_read_only_without_full_symbol_load(self):
        with tempfile.TemporaryDirectory() as t:
            folder, mean, symbols = self.fixture(Path(t))
            data = mapped_array(folder / "csi.npz", "csi_per_symbol")
            self.assertIsInstance(data, np.memmap)
            np.testing.assert_allclose(data[0], symbols[0])
            self.assertFalse(data.flags.writeable)
            data._mmap.close()
            np.savez_compressed(folder / "compressed.npz", x=mean)
            np.testing.assert_allclose(
                mapped_array(folder / "compressed.npz", "x"), mean, equal_nan=True
            )
            np.savez(folder / "empty.npz", x=np.empty((0, 1272), np.complex64))
            self.assertEqual(mapped_array(folder / "empty.npz", "x").shape, (0, 1272))

    def test_index_filters_and_stage_audit(self):
        with tempfile.TemporaryDirectory() as t:
            self.fixture(Path(t))
            records, errors = index_dataset(t)
            self.assertEqual(errors, [])
            self.assertEqual(len(records), 1)
            self.assertTrue(records[0].selected)
            reader = Reader(records[0])
            self.assertEqual(reader.indices("CSI 통과"), [0])
            self.assertEqual(reader.indices("프리앰블 통과"), [0, 1])
            self.assertEqual(reader.indices("프리앰블 실패"), [2, 3])
            reader.close()
            result = detection_audit(records)["groups"][
                "REAL_PLUTO/selected/all_people"
            ]
            self.assertEqual(
                (
                    result["checked"],
                    result["long_match"],
                    result["preamble"],
                    result["csi"],
                ),
                (3, 3, 2, 1),
            )

    def test_valid_and_failed_bursts_render_with_fixed_y(self):
        with tempfile.TemporaryDirectory() as t:
            self.fixture(Path(t))
            records, _ = index_dataset(t)
            reader = Reader(records[0])
            fig = Figure(figsize=(10, 6))
            canvas = FigureCanvasAgg(fig)
            for index, symbols in [(0, False), (1, True), (2, False), (3, True)]:
                draw(fig, reader, index, 0.1, symbols)
                canvas.draw()
                self.assertEqual(fig.axes[0].get_ylim(), (0.0, 0.1))
            reader.close()

    def test_preflight_reconstruction_is_read_only(self):
        from rfcollector.waveform import make_waveform
        from rfcollector.core import Config

        with tempfile.TemporaryDirectory() as t:
            run = Path(t)
            folder = run / "preflight_001"
            folder.mkdir()
            wf = make_waveform(Config().waveform_settings())
            raw = np.tile(wf.frame, 4)[:65536][None, :]
            np.save(folder / "raw_iq.npy", raw)
            np.savez(run / "tx_reference.npz", frame=wf.frame)
            with (folder / "quality.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["valid", "failure"])
                writer.writeheader()
                writer.writerow({"valid": True, "failure": ""})
            reader = Reader(
                Record(
                    folder, "REAL_PLUTO", "S01", "probe", None, [], False, "preflight"
                )
            )
            h, symbols = reader.burst(0, True)
            self.assertEqual(symbols.shape, (14, 1272))
            self.assertTrue(np.isfinite(h).all())
            self.assertFalse((folder / "csi.npz").exists())
            reader.close()

    def test_mean_only_recovery_supports_symbol_view(self):
        with tempfile.TemporaryDirectory() as t:
            folder, mean, _ = self.fixture(Path(t))
            np.savez(
                folder / "csi.npz",
                csi_mean=mean,
                signed_subcarriers=np.r_[np.arange(-636, 0), np.arange(1, 637)],
                within_window=np.ones(4, bool),
                host_return_relative_s=np.arange(4),
            )
            records, _ = index_dataset(t)
            reader = Reader(records[0])
            try:
                h, symbols = reader.burst(0, True)
                np.testing.assert_allclose(h, mean[0])
                self.assertIsNone(symbols)
                fig = Figure(figsize=(10, 6))
                canvas = FigureCanvasAgg(fig)
                draw(fig, reader, 0, 0.1, True)
                canvas.draw()
                self.assertTrue(reader.symbols_unavailable)
                self.assertEqual(fig.axes[0].get_ylim(), (0.0, 0.1))
            finally:
                reader.close()

    def test_averaged_and_strict_validation_filters_are_separate(self):
        with tempfile.TemporaryDirectory() as t:
            self.fixture(Path(t))
            records, _ = index_dataset(t)
            reader = Reader(records[0])
            try:
                reader.rows[1].update(
                    valid="True",
                    strict_valid="False",
                    validation_tier="averaged_channel_only",
                )
                reader.rows[0].update(
                    strict_valid="True", validation_tier="original_qc"
                )
                self.assertEqual(reader.indices("평균 CSI만"), [1])
                self.assertEqual(reader.indices("원신호 기준 통과만"), [0])
                self.assertEqual(reader.indices("CSI 통과"), [0, 1])
            finally:
                reader.close()

    def test_payload_synchronization_does_not_claim_a_preamble_match(self):
        row = dict(
            valid="True",
            sync_evidence="first10_known_symbols",
            preamble_matched="False",
            repeat_score="0.9",
        )
        self.assertEqual(stage(row), (False, False, True))
        row.update(preamble_matched="True", repeat_score="0.5")
        self.assertEqual(stage(row), (True, False, True))


if __name__ == "__main__":
    unittest.main()

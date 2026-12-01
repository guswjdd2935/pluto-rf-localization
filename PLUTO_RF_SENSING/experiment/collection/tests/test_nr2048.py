import unittest, sys, tempfile, csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfcollector.core import Config, atomic_json, atomic_npy, write_csv
from rfcollector.waveform import make_waveform, decode
from rfcollector.scenarios import load_schedule
from rfcollector.config import simulation_settings, validate_settings
from rfcollector.storage import CampaignStore
from rfcollector.config import layout_exclusions, contract


class NR2048Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = Config()
        cls.w = make_waveform(cls.c.waveform_settings())

    def test_profile_and_frame(self):
        m = self.w.metadata()
        self.assertEqual(
            (
                m["nfft"],
                m["cp"],
                m["active_subcarriers"],
                m["frame_samples"],
                m["preamble_samples"],
                m["outer_active_center_hz"],
            ),
            (2048, 144, 1272, 32320, 1536, 9540000.0),
        )
        self.assertEqual(self.c.samples, 65536)
        self.assertEqual(self.c.sample_rate, 30720000)
        self.assertEqual(list(self.w.cp_lengths), [160] + [144] * 6 + [160] + [144] * 6)

    def test_preamble_and_known_qpsk(self):
        a = np.tile(self.w.frame, 4)[:65536]
        d = decode(
            a,
            self.w,
            dict(min_repeat_score=0.7, min_sync_score=0.3, max_pilot_residual_db=-8.0),
        )
        self.assertTrue(d["valid"], d["failure"])
        self.assertEqual(d["csi_per_symbol"].shape, (14, 1272))

    def test_cfo(self):
        x = np.tile(self.w.frame, 4)[:65536]
        z = x * np.exp(2j * np.pi * 2000 * np.arange(len(x)) / self.w.fs)
        d = decode(
            z,
            self.w,
            dict(min_repeat_score=0.7, min_sync_score=0.3, max_pilot_residual_db=-8.0),
        )
        self.assertTrue(d["valid"], d["failure"])
        self.assertLess(abs(d["cfo_hz"] - 2000), 50)

    def test_schedule_432(self):
        scenes, _ = load_schedule(ROOT / "tests" / "fixtures" / "scenarios_432.csv")
        self.assertEqual(len(scenes), 432)
        self.assertEqual({s.block for s in scenes}, {"S01", "S02", "S03", "S04"})

    def test_one_per_zone_from_s02(self):
        from collections import Counter

        original, _ = load_schedule(ROOT / "tests" / "fixtures" / "scenarios_432.csv")
        revised, _ = load_schedule(
            ROOT / "scenarios" / "scenarios_from_S02_one_per_zone.csv"
        )
        self.assertEqual(
            [s.core() for s in original if s.block == "S01"],
            [s.core() for s in revised if s.block == "S01"],
        )
        originals = {s.scene_id: s.core() for s in original}
        for scene in revised:
            self.assertEqual(scene.core(), originals[scene.scene_id])
            if scene.block != "S01":
                self.assertLessEqual(max(scene.zone_counts), 1)
        for block in ("S02", "S03", "S04"):
            self.assertEqual(
                Counter(s.people_count for s in revised if s.block == block),
                {0: 12, 1: 27, 2: 18, 3: 15},
            )
        template = simulation_settings(
            json.loads(
                (ROOT / "config" / "field_settings.json").read_text(encoding="utf-8")
            )
        )
        self.assertEqual(
            set(
                validate_settings(template, True, "S01")[0]["site"][
                    "zone_capacity"
                ].values()
            ),
            {3},
        )
        self.assertEqual(
            set(
                validate_settings(template, True, "S02")[0]["site"][
                    "zone_capacity"
                ].values()
            ),
            {1},
        )

    def test_live_monitor_renders_nr_csi(self):
        from types import SimpleNamespace
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from rfcollector.core import LatestSlot, Monitor, quick_metrics
        from rfcollector.gui import App

        inbox, outbox = LatestSlot(), LatestSlot()
        monitor = Monitor(self.c, self.w, inbox, outbox, 2048.0)
        iq = np.tile(self.w.frame, 4)[: self.c.samples]
        inbox.offer(("PREFLIGHT", 0, 0, iq, quick_metrics(iq, 2048.0)))
        monitor.finish.set()
        monitor.start()
        monitor.join(timeout=10)
        self.assertFalse(monitor.is_alive())
        message = outbox.take()
        self.assertNotIn("monitor_exception", message["failure"])
        fig, fig2 = Figure(), Figure()
        ax, ax2 = fig.add_subplot(), fig2.add_subplot()
        app = SimpleNamespace(
            ax=ax,
            ax2=ax2,
            canvas=FigureCanvasAgg(fig),
            canvas2=FigureCanvasAgg(fig2),
            showref=SimpleNamespace(get=lambda: True),
            qtext=SimpleNamespace(set=lambda text: None),
        )
        (app.loff,) = ax.plot([], [])
        (app.lon,) = ax.plot([], [])
        (app.lref,) = ax.plot([], [])
        (app.lcsi,) = ax2.plot([], [])
        App.draw_monitor(app, message)
        np.testing.assert_array_equal(app.lcsi.get_xdata(), self.w.signed_bins)
        self.assertEqual(len(app.lcsi.get_ydata()), 1272)
        # A second update must still draw after the first Matplotlib render.
        App.draw_monitor(app, message)

    def test_invalid_profile_blocked(self):
        c = Config(sample_rate=20000000)
        with self.assertRaises(ValueError):
            c.validate()

    def test_lo_readback_tolerance(self):
        from unittest.mock import Mock
        from rfcollector.radio import ControlledPluto

        c = Config(center_frequency=2425000000)
        radio = ControlledPluto(c)
        actual = dict(
            sample_rate=c.sample_rate,
            rx_lo=2424999998,
            tx_lo=2424999998,
            rx_rf_bandwidth=c.rf_bandwidth,
            tx_rf_bandwidth=c.rf_bandwidth,
            rx_buffer_size=c.samples,
            rx_enabled_channels=[0],
            tx_enabled_channels=[0],
            gain_control_mode_chan0="manual",
            loopback=0,
            rx_output_type="raw",
            rx_annotated=False,
            rx_hardwaregain_chan0=c.rx_gain,
            tx_hardwaregain_chan0=c.tx_gain,
        )
        radio.snapshot = Mock(return_value=actual)
        self.assertEqual(radio.verify_settings()["rx_lo"], 2424999998)
        for key, value in [
            ("rx_lo", 2424999989),
            ("tx_lo", 2425000011),
            ("rx_lo", float("nan")),
            ("tx_lo", None),
            ("sample_rate", 20000000),
        ]:
            with self.subTest(key=key, value=value):
                wrong = dict(actual)
                wrong[key] = value
                radio.snapshot.return_value = wrong
                with self.assertRaises(RuntimeError):
                    radio.verify_settings()

    def test_scene_integrity_2048(self):
        template = json.loads((ROOT / "config" / "field_settings.json").read_text())
        settings, cfg = validate_settings(simulation_settings(template), True)
        scenes, _ = load_schedule(ROOT / "tests" / "fixtures" / "scenarios_432.csv")
        exc = layout_exclusions(scenes, settings["site"])
        binding = contract(settings, cfg, scenes, exc, {"unit_test": "fixture"})
        with tempfile.TemporaryDirectory() as t:
            store = CampaignStore(t, binding, scenes, exc)
            a = store.begin(scenes[0], "test", {"labels": True})
            n = 2
            atomic_json(a / "scene.json", scenes[0].core())
            atomic_npy(a / "raw_iq.npy", np.zeros((n, 65536), np.complex64))
            atomic_npy(a / "within_window.npy", np.ones(n, bool))
            write_csv(
                a / "timing.csv",
                [{"iq_index": i, "request_ns": i + 1} for i in range(n)],
            )
            np.savez(
                a / "csi.npz",
                csi_mean=np.zeros((n, 1272), np.complex64),
                valid=np.ones(n, bool),
                within_window=np.ones(n, bool),
            )
            write_csv(
                a / "csi_quality.csv",
                [{"iq_index": i, "valid": True} for i in range(n)],
            )
            info = {
                "config": {"samples": 65536},
                "waveform": self.w.metadata(),
                "capture": {"status": "WINDOW_FINISHED", "saved_bursts": n},
                "quality": {"status": "PASS"},
            }
            atomic_json(a / "summary.json", info)
            store.commit_attempt(a, info)
            store.accept(scenes[0], a, approval_quality={"csi_valid_percent": 100.0})
            self.assertEqual(
                store.selection(scenes[0])["approval_quality"]["csi_valid_percent"],
                100.0,
            )
            self.assertIsNotNone(store.selection(scenes[0], verify=True))
            store.close()

    def test_changed_campaign_uses_new_folder(self):
        from unittest.mock import patch
        from rfcollector.engine import Collector

        template = json.loads(
            (ROOT / "config" / "field_settings.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as t:
            output = Path(t) / "SIMULATED"
            output.mkdir()
            manifest = output / "campaign.json"
            original = '{"contract_sha256":"old-settings"}'
            manifest.write_text(original, encoding="utf-8")
            engine = Collector(
                simulation_settings(template),
                ROOT / "tests" / "fixtures" / "scenarios_432.csv",
                output,
                simulate=True,
                exclusions_approved=True,
            )
            # Stop at store construction so the regression never connects to RF or allocates IQ.
            with patch(
                "rfcollector.engine.CampaignStore",
                side_effect=RuntimeError("test stop"),
            ) as store:
                engine.run()
            chosen = store.call_args.args[0]
            self.assertNotEqual(chosen, output)
            self.assertEqual(chosen.parent, output.parent)
            self.assertTrue(chosen.name.startswith("SIMULATED_"))
            self.assertEqual(manifest.read_text(encoding="utf-8"), original)
            self.assertIsNone(engine.radio)

    def test_no_capture_before_operator_approval(self):
        from unittest.mock import patch, Mock
        from dataclasses import replace
        from rfcollector.engine import Collector

        template = json.loads(
            (ROOT / "config" / "field_settings.json").read_text(encoding="utf-8")
        )
        settings = simulation_settings(template)
        settings["workflow"]["auto_approved_rows"] = True
        settings["rf"]["memory_mib"] = 1
        with tempfile.TemporaryDirectory() as t:
            radio = Mock()
            radio.close.return_value = []
            radio.info = {}
            engine = Collector(
                settings,
                ROOT / "tests" / "fixtures" / "scenarios_432.csv",
                Path(t) / "SIMULATED",
                simulate=True,
                exclusions_approved=True,
                only_scene="S01_001",
                radio_factory=lambda cfg: radio,
            )
            engine.scenes = [replace(engine.scenes[0], approval="APPROVED")]
            # Even a stale auto flag and an APPROVED spreadsheet row cannot bypass the wait.
            engine.auto_effective = True

            def wait_for_approval(allowed, phase):
                self.assertEqual(phase, "SCENE_READY")
                engine.stop.set()
                return "stop", {}

            with patch.object(
                engine, "_baseline_and_probe", return_value=True
            ), patch.object(engine, "_new_monitor"), patch.object(
                engine, "_wait", side_effect=wait_for_approval
            ) as wait, patch.object(
                engine, "_attempt"
            ) as capture:
                engine.run()
            wait.assert_called_once()
            capture.assert_not_called()
            self.assertEqual(engine.info["status"], "STOPPED")

    def test_people_filter_preserves_resume_and_exclusions(self):
        from rfcollector.engine import pending_scenes

        scenes, _ = load_schedule(ROOT / "scenarios" / "scenarios_minimal_120.csv")
        for n in range(4):
            chosen = pending_scenes(scenes, "S01", {}, set(), people_count=n)
            self.assertEqual(len(chosen), 3 if n == 0 else 9)
            self.assertTrue(
                all(s.people_count == n and s.block == "S01" for s in chosen)
            )
            remaining = pending_scenes(
                scenes,
                "S01",
                {chosen[0].scene_id: ["test"]},
                {chosen[1].scene_id},
                people_count=n,
            )
            self.assertEqual(len(remaining), len(chosen) - 2)
            self.assertEqual(
                pending_scenes(
                    scenes, "S01", {}, set(), chosen[0].scene_id, (n + 1) % 4
                ),
                [],
            )

    def test_approval_quality_snapshot(self):
        from types import SimpleNamespace
        from rfcollector.gui import App

        app = SimpleNamespace(
            phase="SCENE_READY",
            last_monitor=dict(
                phase="SCENE_READY",
                checked=20,
                checked_valid=18,
                sync_score=0.73,
                repeat_score=0.88,
            ),
            last_probe={"checked": 32, "valid": 24},
            review={
                "offline_csi": {"within_window_checked": 100, "within_window_valid": 95}
            },
            logmsg=lambda text: None,
        )
        self.assertEqual(
            App.approval_quality(app, "capture")["csi_valid_percent"], 90.0
        )
        self.assertEqual(App.approval_quality(app, "capture")["sync_score"], 0.73)
        self.assertEqual(App.approval_quality(app, "signal")["csi_valid_percent"], 75.0)
        result = App.approval_quality(app, "accept")
        self.assertEqual(result["csi_valid_percent"], 95.0)
        self.assertIsNone(result["sync_score"])
        app.phase = "PREFLIGHT"
        self.assertIsNone(App.approval_quality(app, "capture")["csi_valid_percent"])

    def test_zero_csi_preflight_does_not_block_approval(self):
        from unittest.mock import Mock, patch
        from types import SimpleNamespace
        from rfcollector.engine import Collector
        from rfcollector.gui import App

        ui = SimpleNamespace(
            phase="PREFLIGHT",
            last_probe={"valid": 0, "checked": 32, "fraction": 0.0},
            approval_quality=lambda stage: {"csi_valid_percent": 0.0},
            send=Mock(),
        )
        App.approve_signal(ui)
        self.assertEqual(ui.send.call_args.args[0], "approve_signal")
        template = json.loads(
            (ROOT / "config" / "field_settings.json").read_text(encoding="utf-8")
        )
        with tempfile.TemporaryDirectory() as t:
            engine = Collector(
                simulation_settings(template),
                ROOT / "scenarios" / "scenarios_minimal_120.csv",
                Path(t) / "SIMULATED",
                simulate=True,
                exclusions_approved=True,
            )
            engine.run_folder = Path(t)
            engine.radio = Mock()
            engine.radio.read_pair.return_value = (
                np.zeros(65536, np.complex64),
                {"keep_return_ns": 0},
            )
            engine.radio.full_scale = 2048.0
            engine.radio.info = {}
            failed = dict(
                valid=False,
                repeat_score=0.0,
                sync_score=0.0,
                cfo_hz=0.0,
                pilot_residual_db=0.0,
                failure="matched_training_failed",
            )
            with patch("rfcollector.engine.decode", return_value=failed), patch(
                "rfcollector.engine.atomic_npy"
            ), patch("rfcollector.engine.write_csv"), patch.object(
                engine, "_new_monitor"
            ), patch.object(
                engine, "_wait", return_value=("approve_signal", {})
            ):
                self.assertTrue(engine._baseline_and_probe())
            self.assertEqual(engine.info["preflight"]["valid"], 0)
            self.assertTrue((Path(t) / "preflight_001/operator_decision.json").exists())

    def test_operator_approval_reaches_capture_for_selected_people(self):
        from unittest.mock import Mock, patch
        from rfcollector.engine import Collector

        template = json.loads(
            (ROOT / "config" / "field_settings.json").read_text(encoding="utf-8")
        )
        settings = simulation_settings(template)
        settings["rf"]["memory_mib"] = 1
        with tempfile.TemporaryDirectory() as t:
            radio = Mock()
            radio.close.return_value = []
            radio.info = {}
            engine = Collector(
                settings,
                ROOT / "scenarios" / "scenarios_minimal_120.csv",
                Path(t) / "SIMULATED",
                simulate=True,
                exclusions_approved=True,
                people_count=2,
                radio_factory=lambda cfg: radio,
            )

            def approve(allowed, phase):
                self.assertEqual(phase, "SCENE_READY")
                self.assertEqual(engine.scene.people_count, 2)
                return "ready", {"layout_and_labels_confirmed": True}

            def capture(scene, confirmation, storage):
                self.assertEqual(scene.people_count, 2)
                self.assertTrue(confirmation["layout_and_labels_confirmed"])
                engine.stop.set()
                return None

            with patch.object(
                engine, "_baseline_and_probe", return_value=True
            ), patch.object(engine, "_new_monitor"), patch.object(
                engine, "_wait", side_effect=approve
            ), patch.object(
                engine, "_attempt", side_effect=capture
            ) as attempt:
                engine.run()
            attempt.assert_called_once()
            self.assertEqual(engine.info["status"], "STOPPED")


if __name__ == "__main__":
    unittest.main()

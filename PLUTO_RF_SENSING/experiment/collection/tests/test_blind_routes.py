import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rfcollector.scenarios import load_schedule
from rfcollector.config import simulation_settings, validate_settings, layout_exclusions
from rfcollector.engine import Collector
from rfcollector.paths import DEMO_ROUTES


class BlindRouteTests(unittest.TestCase):
    def test_demo_routes_collect_all_points_after_one_approval(self):
        for block, route in DEMO_ROUTES.items():
            with self.subTest(block=block), tempfile.TemporaryDirectory() as tmp:
                engine = Collector(self.settings(), route.schedule, tmp, block=block, simulate=True)
                self.assertEqual((engine.cfg.stabilize_s, engine.cfg.seconds), (2, 2))
                scenes = engine.route_scenes
                self.assertEqual([s.order for s in scenes], list(range(1, route.points + 1)))
                self.assertGreater(len({s.people_count for s in scenes}), 1)
                self.assertTrue(all(s.block == block and (s.stabilize_s, s.duration_s) == (2, 2) for s in scenes))
                engine.run_folder = Path(tmp)
                engine.store = Mock()
                result = (Path(tmp), {"capture": {"status": "WINDOW_FINISHED"}})
                with patch.object(engine, "_new_monitor"), patch.object(engine, "_wait",
                        return_value=("ready", {"layout_and_labels_confirmed": True})) as wait, patch.object(
                        engine, "_attempt", return_value=result) as capture:
                    engine._run_blind_route(scenes, None)
                wait.assert_called_once_with({"ready"}, "ROUTE_READY")
                self.assertEqual(engine.info["status"], "BLIND_ROUTE_FINISHED")
                self.assertEqual(engine.info["blind_route"]["people_counts"], [s.people_count for s in scenes])
                self.assertEqual(engine.store.accept.call_count, route.points)
                for (scene, confirmation, _), _kwargs in capture.call_args_list:
                    self.assertEqual(confirmation["route_step"], scene.order)
                    self.assertEqual(confirmation["route_steps"], route.points)
                    self.assertEqual(confirmation["source_scene_id"], engine.schedule_report["source_scenes"][scene.scene_id])

    def test_four_routes_per_count(self):
        scenes, _ = load_schedule(ROOT / "scenarios" / "blind_routes_160.csv")
        self.assertEqual(len(scenes), 160)
        for n in range(4):
            paths = []
            for number in range(1, 5):
                route = [
                    s
                    for s in scenes
                    if s.block == f"B{n:02d}"
                    and (number - 1) * 10 < s.order <= number * 10
                ]
                self.assertEqual(len(route), 10)
                self.assertTrue(
                    all(
                        s.people_count == n
                        and s.split == "blind"
                        and max(s.zone_counts) <= 1
                        for s in route
                    )
                )
                paths.append(tuple(s.zones for s in route))
                for person in "ABC"[:n]:
                    self.assertEqual(
                        {
                            p.zone
                            for s in route
                            for p in s.positions
                            if p.participant == person
                        },
                        set(range(1, 10)),
                    )
                for first, second in zip(route, route[1:] + route[:1]):
                    a = np.array([[p.x_norm, p.y_norm] for p in first.positions])
                    b = np.array([[p.x_norm, p.y_norm] for p in second.positions])
                    if n:
                        self.assertTrue(
                            np.allclose(abs(a - b).sum(axis=1), 1 / 3, atol=0.0001)
                        )
                    for t in np.linspace(0, 1, 21):
                        xy = (a * (1 - t) + b * t) * 2.5
                        for i in range(n):
                            for j in range(i):
                                self.assertGreaterEqual(
                                    np.linalg.norm(xy[i] - xy[j]), 0.45
                                )
            if n:
                self.assertEqual(len(set(paths)), 4)

    def settings(self):
        d = simulation_settings(
            json.loads(
                (ROOT / "config" / "field_settings.json").read_text(encoding="utf-8")
            )
        )
        d["rf"]["memory_mib"] = 1
        return d

    def test_routes_and_short_transitions(self):
        scenes, _ = load_schedule(ROOT / "tests" / "fixtures" / "blind_routes_40.csv")
        self.assertEqual(len(scenes), 40)
        site = validate_settings(self.settings(), True, "B03")[0]["site"]
        self.assertEqual(layout_exclusions(scenes, site), {})
        for n in range(4):
            route = [s for s in scenes if s.block == f"B{n:02d}"]
            self.assertEqual(len(route), 10)
            self.assertTrue(
                all(
                    s.split == "blind"
                    and s.people_count == n
                    and max(s.zone_counts) <= 1
                    for s in route
                )
            )
            for person in "ABC"[:n]:
                self.assertEqual(
                    {
                        p.zone
                        for s in route
                        for p in s.positions
                        if p.participant == person
                    },
                    set(range(1, 10)),
                )
            for first, second in zip(route, route[1:] + route[:1]):
                a = np.array([[p.x_norm, p.y_norm] for p in first.positions])
                b = np.array([[p.x_norm, p.y_norm] for p in second.positions])
                if n:
                    self.assertTrue(
                        np.allclose(abs(b - a).sum(axis=1), 1 / 3, atol=0.0001)
                    )
                for t in np.linspace(0, 1, 51):
                    xy = (a * (1 - t) + b * t) * 2.5
                    for i in range(n):
                        for j in range(i):
                            self.assertGreaterEqual(np.linalg.norm(xy[i] - xy[j]), 0.45)

    def engine(self, output):
        radio = Mock()
        radio.close.return_value = []
        radio.info = {}
        return Collector(
            self.settings(),
            ROOT / "tests" / "fixtures" / "blind_routes_40.csv",
            output,
            block="B01",
            simulate=True,
            exclusions_approved=True,
            blind_route=True,
            people_count=1,
            radio_factory=lambda cfg: radio,
        )

    def run_mocked(self, engine, approve=True, stop_at=None, error_at=None):
        stores = []

        def store_factory(root, binding, scenes, exclusions):
            store = Mock()
            store.contract = binding
            store.selection.return_value = {"already_selected": True}
            store.export_progress.return_value = []
            store.progress_export_warning = None
            stores.append(store)
            return store

        def attempt(scene, confirmation, storage):
            self.assertEqual(
                confirmation["method"], "operator_approved_10_step_blind_route"
            )
            self.assertEqual(confirmation["route_step"], (scene.order - 1) % 10 + 1)
            if scene.order == error_at:
                raise RuntimeError("test capture error")
            if scene.order == stop_at:
                engine.stop.set()
            return engine.run_folder / f"fake_{scene.order}", {
                "capture": {"status": "WINDOW_FINISHED"},
                "quality": {},
            }

        with patch(
            "rfcollector.engine.CampaignStore", side_effect=store_factory
        ), patch.object(engine, "_baseline_and_probe", return_value=True), patch.object(
            engine, "_new_monitor"
        ), patch.object(
            engine,
            "_wait",
            return_value=(
                ("ready", {"layout_and_labels_confirmed": True})
                if approve
                else ("stop", {})
            ),
        ) as wait, patch.object(
            engine, "_attempt", side_effect=attempt
        ) as capture:
            engine.run()
        return stores[0], wait, capture

    def test_one_approval_ten_steps_even_on_rerun(self):
        with tempfile.TemporaryDirectory() as t:
            engine = self.engine(Path(t) / "BLIND_SIMULATED")
            store, wait, capture = self.run_mocked(engine)
            self.assertEqual(engine.info["status"], "BLIND_ROUTE_FINISHED")
            self.assertEqual(capture.call_count, 10)
            self.assertEqual(store.accept.call_count, 10)
            wait.assert_called_once_with({"ready"}, "ROUTE_READY")
            self.assertEqual(store.contract["mode"], "BLIND_SIMULATED")
            route = json.loads(
                (engine.run_folder / "route_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(len(route["completed_steps"]), 10)
            self.assertTrue(
                all(c.kwargs["automatic"] for c in store.accept.call_args_list)
            )
            events = []
            while not engine.events.empty():
                events.append(engine.events.get())
            self.assertFalse(any(k == "state" and v == "REVIEW" for k, v in events))

    def test_no_route_capture_without_approval(self):
        with tempfile.TemporaryDirectory() as t:
            engine = self.engine(Path(t) / "BLIND_SIMULATED")
            store, wait, capture = self.run_mocked(engine, approve=False)
            capture.assert_not_called()
            store.accept.assert_not_called()

    def test_selected_route_only_runs_ten_steps(self):
        with tempfile.TemporaryDirectory() as t:
            radio = Mock()
            radio.close.return_value = []
            radio.info = {}
            engine = Collector(
                self.settings(),
                ROOT / "scenarios" / "blind_routes_160.csv",
                Path(t) / "BLIND_SIMULATED",
                block="B02",
                simulate=True,
                exclusions_approved=True,
                blind_route=True,
                people_count=2,
                route_index=3,
                radio_factory=lambda cfg: radio,
            )
            store, wait, capture = self.run_mocked(engine)
            self.assertEqual(engine.info["status"], "BLIND_ROUTE_FINISHED")
            self.assertEqual(
                [c.args[0].order for c in capture.call_args_list], list(range(21, 31))
            )
            self.assertEqual(engine.info["blind_route"]["route_index"], 3)
            self.assertEqual(store.accept.call_count, 10)

    def test_stop_aborts_remaining_route(self):
        with tempfile.TemporaryDirectory() as t:
            engine = self.engine(Path(t) / "BLIND_SIMULATED")
            store, wait, capture = self.run_mocked(engine, stop_at=4)
            self.assertEqual(engine.info["status"], "BLIND_ROUTE_INTERRUPTED")
            self.assertEqual(capture.call_count, 4)
            self.assertEqual(store.accept.call_count, 3)

    def test_error_is_recorded_in_route_manifest(self):
        with tempfile.TemporaryDirectory() as t:
            engine = self.engine(Path(t) / "BLIND_SIMULATED")
            store, wait, capture = self.run_mocked(engine, error_at=3)
            self.assertEqual(engine.info["status"], "ERROR")
            route = json.loads(
                (engine.run_folder / "route_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(route["status"], "BLIND_ROUTE_ERROR")
            self.assertEqual(len(route["completed_steps"]), 2)

    def test_blind_route_requires_blind_mode_and_full_route(self):
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises(ValueError):
                Collector(
                    self.settings(),
                    ROOT / "tests" / "fixtures" / "blind_routes_40.csv",
                    t,
                    simulate=True,
                    exclusions_approved=True,
                )
            with self.assertRaises(ValueError):
                Collector(
                    self.settings(),
                    ROOT / "tests" / "fixtures" / "blind_routes_40.csv",
                    t,
                    block="B01",
                    simulate=True,
                    exclusions_approved=True,
                    blind_route=True,
                    only_scene="B01_001",
                )

    def test_simulated_route_writes_ten_isolated_blind_attempts(self):
        from rfcollector.core import Capture
        from rfcollector.waveform import make_waveform

        settings = self.settings()
        cfg = validate_settings(settings, True, "B01")[1]
        wf = make_waveform(cfg.waveform_settings())
        iq = np.tile(wf.frame, 4)[:65536][None, :].copy()
        row = dict(
            iq_index=0,
            request_ns=0,
            discard_return_ns=1,
            keep_request_ns=2,
            keep_return_ns=3,
            copy_done_ns=4,
            qc_done_ns=5,
            completed_within_window=True,
            finite=True,
            digital_rail_fraction=0.0,
        )
        cap = Capture(
            iq, [row], 0, 8_000_000_000, 8_000_000_000, "WINDOW_FINISHED", None
        )
        with tempfile.TemporaryDirectory() as t:
            engine = Collector(
                settings,
                ROOT / "tests" / "fixtures" / "blind_routes_40.csv",
                Path(t) / "BLIND_SIMULATED",
                block="B01",
                simulate=True,
                exclusions_approved=True,
                blind_route=True,
                people_count=1,
            )
            with patch.object(
                engine, "_baseline_and_probe", return_value=True
            ), patch.object(
                engine,
                "_wait",
                return_value=("ready", {"layout_and_labels_confirmed": True}),
            ) as wait, patch.object(
                engine, "_countdown", return_value=True
            ), patch(
                "rfcollector.engine.capture_window", return_value=cap
            ):
                engine.run()
            self.assertEqual(
                engine.info["status"], "BLIND_ROUTE_FINISHED", engine.info.get("error")
            )
            wait.assert_called_once_with({"ready"}, "ROUTE_READY")
            selections = list(engine.output.rglob("selected.json"))
            self.assertEqual(len(selections), 10)
            for selection in selections:
                selected = json.loads(selection.read_text(encoding="utf-8"))
                folder = selection.parent / selected["attempt"]
                summary = json.loads(
                    (folder / "summary.json").read_text(encoding="utf-8")
                )
                scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["mode"], "BLIND_SIMULATED")
                self.assertEqual(scene["split"], "blind")
                self.assertEqual(np.load(folder / "raw_iq.npy").shape, (1, 65536))


if __name__ == "__main__":
    unittest.main()

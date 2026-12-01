import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_demo import infer_window, load_model, load_native_inputs, load_windows


class StreamReplayTests(unittest.TestCase):
    def test_ten_recorded_streams_use_planned_counts_and_measured_csi(self):
        data = ROOT / "data"
        specs = json.loads((data / "top10.json").read_text(encoding="utf-8"))
        self.assertEqual(len({(s["version"], s["route"]) for s in specs}), 10)
        manual = specs[6:9]
        self.assertEqual([(s["version"], s["route"], s["first"], s["last"]) for s in manual],
                         [("VER2", "DEMO_2", 9, 19), ("VER2", "DEMO_5", 12, 20), ("VER2", "DEMO_3", 12, 20)])
        with (ROOT.parent / "experiment/final_models/demo_top10_points.csv").open(encoding="utf-8") as file:
            expected = {(r["version"], r["clip"]): r for r in csv.DictReader(file)}
        decoder = load_model()
        total = 0
        for version in ("VER1", "VER2"):
            routes = json.loads((data/version/"routes.json").read_text(encoding="utf-8"))
            selected = {s["route"]:s for s in specs if s["version"]==version}
            self.assertEqual({r["id"] for r in routes}, set(selected))
            clips = set()
            for route in routes:
                spec = selected[route["id"]]
                n = spec["last"] - spec["first"] + 1
                self.assertEqual(len(route["steps"]), n)
                self.assertEqual(route["source_first"], spec["first"])
                empty = sum(step["count"] == 0 for step in route["steps"])
                if spec in manual:
                    self.assertTrue(spec["manual_range"])
                    self.assertEqual(empty, 3 if spec == specs[6] else 4)
                else:
                    self.assertEqual(n, 10)
                    self.assertLessEqual(empty, 3)
                native = load_native_inputs(version, route) if spec["model"] == "U-Net2D" else [None]*n
                observations = []
                for step, (csi, heat, arrival), image in zip(route["steps"], load_windows(version, route), native, strict=True):
                    self.assertEqual(set(step), {"clip", "count"})
                    self.assertNotIn(step["clip"], clips)
                    clips.add(step["clip"])
                    self.assertEqual(heat.shape, (40, 256))
                    self.assertEqual(len(arrival), 40)
                    if spec in specs[6:8]:
                        total += 1
                        continue  # The saved evaluation covers the previous playback interval.
                    result = infer_window(spec["model"], decoder, csi, image)
                    count = step["count"]
                    observations.append((result["auto"], result["probabilities"], count, spec["method"]))
                    frame = decoder.decode_route(observations, gate=spec["gate"]=="on",
                                                 coordinates=result.get("coordinates"))[-1]
                    ref = expected[version, step["clip"]]
                    self.assertEqual(int(ref["source_point"]), spec["first"] + len(observations) - 1)
                    self.assertEqual(count, int(ref["fixed_count"]))
                    if decoder.device.type == "cuda":
                        self.assertEqual(sorted(frame["zones"]), [int(z) for z in ref["pred_zones"].split()])
                    self.assertEqual(frame["count"], len(frame["xy"]))
                    self.assertEqual(frame["count"], count)
                    self.assertTrue(np.all(np.isfinite(frame["xy"])))
                    total += 1
            self.assertEqual(clips, {f.stem for f in (data/version/"clips").glob("*.npz")})
        self.assertEqual(total, 99)

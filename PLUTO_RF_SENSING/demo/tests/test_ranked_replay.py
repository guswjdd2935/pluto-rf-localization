import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_demo import infer_window, load_model, load_windows


class StreamReplayTests(unittest.TestCase):
    def test_five_recorded_streams_run_without_ground_truth(self):
        data = ROOT / "data"
        specs = json.loads((data / "top5.json").read_text(encoding="utf-8"))
        self.assertEqual(len({s["route"] for s in specs}), 5)
        decoder = load_model()
        total = 0
        for version in ("VER1", "VER2"):
            routes = json.loads((data/version/"routes.json").read_text(encoding="utf-8"))
            selected = {s["route"]:s for s in specs if s["version"]==version}
            self.assertEqual({r["id"] for r in routes}, set(selected))
            clips = set()
            for route in routes:
                spec = selected[route["id"]]
                observations = []
                for step, (csi, heat, arrival) in zip(route["steps"], load_windows(version, route), strict=True):
                    self.assertEqual(set(step), {"clip"})
                    self.assertNotIn(step["clip"], clips)
                    clips.add(step["clip"])
                    self.assertEqual(heat.shape, (40, 256))
                    self.assertEqual(len(arrival), 40)
                    result = infer_window(spec["model"], decoder, csi)
                    count = result["auto"]
                    observations.append((count, result["probabilities"], count, spec["method"]))
                    frame = decoder.decode_route(observations, gate=spec["gate"]=="on")[-1]
                    self.assertEqual(frame["count"], len(frame["xy"]))
                    self.assertEqual(frame["count"], count)
                    self.assertTrue(np.all(np.isfinite(frame["xy"])))
                    total += 1
            self.assertEqual(clips, {f.stem for f in (data/version/"clips").glob("*.npz")})
        self.assertEqual(total, 80)

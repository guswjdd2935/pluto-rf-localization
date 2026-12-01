import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"evaluation"))
from compare_location_modes import score
from select_demo_top5 import select
from run_demo import infer_window, load_model, load_windows


class RankedReplayTests(unittest.TestCase):
    def test_release_contains_only_clips_used_by_presets(self):
        data = ROOT / "data"
        presets = json.loads((data / "top5.json").read_text(encoding="utf-8"))
        for version in ("VER1", "VER2"):
            with self.subTest(version=version):
                folder = data / version
                routes = json.loads((folder / "routes.json").read_text(encoding="utf-8"))
                expected_ids = {p["route"] for p in presets if p["version"] == version}
                self.assertEqual(len(routes), len(expected_ids))
                self.assertEqual({r["id"] for r in routes}, expected_ids)
                clips = {s["clip"] + ".npz" for r in routes for s in r["steps"]}
                self.assertEqual(clips, {p.name for p in (folder / "clips").iterdir()})

    def test_packaged_presets_reproduce_ranked_live_scores(self):
        presets = json.loads((ROOT/"data/top5.json").read_text(encoding="utf-8"))
        reference = select()
        self.assertEqual(len(presets), 5)
        self.assertEqual({p["count_mode"] for p in presets}, {"fixed"})
        self.assertEqual(len({p["route"] for p in presets}), 5)
        sources = set()
        decoder = load_model()
        for preset, expected in zip(presets, reference, strict=True):
            with self.subTest(route=preset["route"]):
                self.assertEqual(preset, {k: expected[k] for k in preset})
                version = preset["version"]
                routes = json.loads((ROOT/"data"/version/"routes.json").read_text(encoding="utf-8"))
                route = next(r for r in routes if r["id"] == preset["route"])
                clips = {(version, step["source"]) for step in route["steps"]}
                self.assertTrue(sources.isdisjoint(clips))
                sources.update(clips)
                observations, scores = [], Counter()
                for step, (csi, *_) in zip(route["steps"], load_windows(version, route)):
                    result = infer_window(preset["model"], decoder, csi)
                    auto = result["auto"]
                    count = step["count"] if preset["count_mode"] == "fixed" else auto
                    observations.append((auto, result["probabilities"], count, preset["method"]))
                    frame = decoder.decode_route(observations, gate=preset["gate"] == "on")[-1]
                    scores.update(score(step, frame))
                n = scores["points"]
                self.assertAlmostEqual(scores["ospa"]/n, float(expected["distance_with_failure_penalty_m"]), places=5)
                self.assertAlmostEqual(100*scores["near"]/n, float(expected["zone_near_pct"]), places=5)
                self.assertAlmostEqual(100*scores["count_exact"]/n, float(expected["count_exact_pct"]), places=5)

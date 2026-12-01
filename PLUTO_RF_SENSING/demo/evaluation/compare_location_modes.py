"""Evaluate all replay options from measured CSI and the original Tiny CNN weights."""
import csv
from collections import Counter, defaultdict
from itertools import permutations, product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from inference import TinyCNN
from run_demo import ROOT, load_windows


CUTOFF = np.hypot(2.5, 2.5)
FILTERS = ("off", "neighbors", "one_step", "kalman")


def score(step, frame):
    truth = step["positions"]
    n, m = len(truth), frame["count"]
    assert m == len(frame["zones"]) == len(set(frame["zones"])) == len(frame["xy"])
    assert n == step["count"]
    true_z = [p["zone"] for p in truth]
    pred_z = frame["zones"]
    a = np.array([(p["x_m"], p["y_m"]) for p in truth]).reshape(-1, 2)
    b = np.asarray(frame["xy"]).reshape(-1, 2)
    if n > m:
        a, b = b, a
    matched = len(a)
    distances = np.linalg.norm(a[:, None] - b[None, :], axis=2)
    sums = [distances[np.arange(matched), list(order)].sum() for order in permutations(range(len(b)), matched)]
    total = min(sums)
    # Room diagonal bounds all distances, so assignment costs are already capped.
    assert not distances.size or distances.max() <= CUTOFF
    set_error = (total + CUTOFF * abs(n-m)) / max(n, m, 1)
    def near(z, other):
        return abs((z-1)//3 - (other-1)//3) + abs((z-1)%3 - (other-1)%3) <= 1
    near_scene = n == m and any(all(near(z, p) for z, p in zip(true_z, order))
                                for order in permutations(pred_z))
    return Counter(points=1, occupied=(n > 0), count_exact=(n == m), count_pm1=(abs(n-m) <= 1),
                   zone_exact=(set(true_z) == set(pred_z)), near=near_scene, matched=matched,
                   distance=total, ospa=set_error, matchable_scenes=(matched > 0),
                   scene_distance=total/max(1, matched), people=n, missed=max(0,n-m), extra=max(0,m-n))


def row(key, s):
    version, route, gate, count_mode, method, stage = key
    n = s["points"]
    return dict(version=version, route=route, gate=gate, count_mode=count_mode, method=method, stage=stage,
                points=n, occupied_points=s["occupied"], true_people=s["people"],
                matched_people=s["matched"], missing_people=s["missed"], extra_people=s["extra"],
                count_exact_pct=round(100*s["count_exact"]/n, 6), count_pm1_pct=round(100*s["count_pm1"]/n, 6),
                zone_exact_pct=round(100*s["zone_exact"]/n, 6), zone_near_pct=round(100*s["near"]/n, 6),
                matched_person_m=round(s["distance"]/s["matched"], 6) if s["matched"] else "",
                matched_scene_m=round(s["scene_distance"]/s["matchable_scenes"], 6) if s["matchable_scenes"] else "",
                ospa_m=round(s["ospa"]/n, 6))


def main():
    model = TinyCNN()
    scores = defaultdict(Counter)
    checks = 0
    with (HERE/"tiny_replay_vs_collected.csv").open(encoding="utf-8-sig", newline="") as f:
        reference = {(r["mode"], r["demo"], int(r["point"])): r for r in csv.DictReader(f)}
    for version in ("VER1", "VER2"):
        routes = json.loads((ROOT/"data"/version/"routes.json").read_text(encoding="utf-8"))
        for route in routes:
            route_id = route["id"]
            steps = route["steps"]
            raw = [model.predict(csi) for csi, _, _, _ in load_windows(version, route)]
            for gate, count_mode, method in product(("off", "on", "off_same_backtrack"),
                                                    ("auto", "fixed"), FILTERS):
                sequence = []
                live = []
                for step, r in zip(steps, raw):
                    count = r["auto"] if count_mode == "auto" else step["count"]
                    sequence.append((r["auto"], r["probabilities"], count, method))
                    final = model.decode_route(sequence, gate=gate == "on", backtrack=gate != "off")
                    live.append(final[-1])
                for stage, frames in (("live", live), ("final", final)):
                    for i, (step, frame) in enumerate(zip(steps, frames), 1):
                        s = score(step, frame)
                        if gate == "off" and method == "off" and stage == "live":
                            ref = reference[("replay" if version == "VER1" else "collected", route_id, i)]
                            assert set(frame["zones"]) == set(map(int, ref[count_mode+"_zones"].split()))
                            assert raw[i-1]["auto"] == int(ref["pred_count"])
                            assert np.isclose(s["distance"], float(ref[count_mode+"_distance_sum_m"]), atol=1e-5)
                            checks += 1
                        for group in (route_id, "ALL"):
                            scores[(version, group, gate, count_mode, method, stage)].update(s)
            print(f"{version} {route_id}: {len(steps)}", flush=True)
    rows = [row(key, scores[key]) for key in sorted(scores)]
    output = HERE/"location_comparison.csv"
    with output.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{model.device}: {checks} baseline checks, {len(rows)} rows -> {output.name}")


if __name__ == "__main__":
    main()

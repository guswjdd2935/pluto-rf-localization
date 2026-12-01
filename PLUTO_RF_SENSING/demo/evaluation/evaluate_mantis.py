"""Evaluate the packaged Mantis+TCN on the actual two-second demo windows."""
import csv
import json
import sys
from collections import Counter, defaultdict
from itertools import product

import numpy as np

from compare_location_modes import CUTOFF, FILTERS, HERE, ROOT, TinyCNN, load_windows, score

sys.path.insert(0, str(ROOT.parent / "experiment/people_count"))
import run_mantis_tcn as mantis


def predictions(csi, tiny, bundle):
    raw = tiny.predict(csi)
    outputs = {"Tiny CNN": (raw["auto"], raw["probabilities"]), "Mantis+TCN": None}
    if len(csi) >= mantis.INPUT_BURSTS:
        ix = np.linspace(0, len(csi) - 1, mantis.INPUT_BURSTS).round().astype(int)
        raw = mantis._predict_csi(csi[ix], csi, bundle)
        outputs["Mantis+TCN"] = raw["count_prediction"], np.ravel(raw["zone_probabilities_3x3"])
    return outputs


def replay(decoder, steps, outputs, gate, mode, method):
    observations, indices, final = [], [], []
    live = [None] * len(steps)
    revised = live.copy()
    for i, (step, result) in enumerate(zip(steps, outputs)):
        if result is None:
            continue
        count, prob = result
        observations.append((count, prob, count if mode == "auto" else step["count"], method))
        indices.append(i)
        final = decoder.decode_route(observations, gate=gate == "on")
        live[i] = final[-1]
    for i, frame in zip(indices, final):
        revised[i] = frame
    return (("live", live), ("final", revised))


def summarize(key, sums):
    v, route, model, subset, gate, mode, method, stage = key
    n, ok = sums["attempts"], sums["points"]
    pct = lambda k: round(100 * sums[k] / n, 6)
    return dict(version=v, route=route, model=model, subset=subset, gate=gate, count_mode=mode,
                method=method, stage=stage, points=n, predicted=ok, no_output=n-ok,
                true_people=sums["true_people"], matched_people=sums["matched"],
                count_exact_pct=pct("count_exact"), count_pm1_pct=pct("count_pm1"),
                zone_exact_pct=pct("zone_exact"), zone_near_pct=pct("near"),
                matched_person_m=round(sums["distance"]/sums["matched"], 6) if sums["matched"] else "",
                ospa_returned_m=round(sums["ospa"]/ok, 6) if ok else "",
                distance_with_failure_penalty_m=round((sums["ospa"] + (n-ok)*CUTOFF)/n, 6))


def check_tiny(rows):
    """Replaying Tiny CNN on the full schedule must reproduce the previous experiment."""
    fields = ("version", "route", "gate", "count_mode", "method", "stage")
    with (HERE/"location_comparison.csv").open(encoding="utf-8-sig") as f:
        reference = {tuple(r[k] for k in fields): r for r in csv.DictReader(f)
                     if r["gate"] in ("off", "on")}
    checked = 0
    for r in rows:
        if r["model"] != "Tiny CNN" or r["subset"] != "all":
            continue
        old = reference[tuple(r[k] for k in fields)]
        for col in ("count_exact_pct", "count_pm1_pct", "zone_exact_pct", "zone_near_pct",
                    "matched_person_m", "ospa_returned_m"):
            a, b = r[col], old["ospa_m" if col == "ospa_returned_m" else col]
            assert (a == "" and b == "") or np.isclose(float(a), float(b), atol=1e-5), (r, col, b)
        checked += 1
    assert checked == len(reference)
    return checked


def main():
    tiny, bundle = TinyCNN(), mantis.load_models()
    assert np.array_equal(tiny.coordinates, bundle["bundle"]["inference"]["zone_coordinates_m"])
    print("Inference device:", bundle["device"], flush=True)
    totals = defaultdict(Counter)
    for version in ("VER1", "VER2"):
        cache = {}
        by_count = defaultdict(Counter)
        routes = json.loads((ROOT/"data"/version/"routes.json").read_text(encoding="utf-8"))
        for route in routes:
            steps = route["steps"]
            outputs = []
            for step, (csi, _, _, _) in zip(steps, load_windows(version, route)):
                if step["clip"] not in cache:
                    cache[step["clip"]] = predictions(csi, tiny, bundle)
                output = cache[step["clip"]]
                outputs.append(output)
                actual = step["count"]
                result = output["Mantis+TCN"]
                by_count[actual].update(points=1, predicted=result is not None,
                                        correct=result is not None and result[0] == actual)
            shared = [r["Mantis+TCN"] is not None for r in outputs]
            for model, gate, mode, method in product(("Mantis+TCN", "Tiny CNN"), ("on", "off"),
                                                      ("auto", "fixed"), FILTERS):
                stages = replay(tiny, steps, [r[model] for r in outputs], gate, mode, method)
                for stage, frames in stages:
                    for step, frame, both in zip(steps, frames, shared):
                        s = score(step, frame) if frame is not None else Counter()
                        s.update(attempts=1, true_people=step["count"])
                        for subset in (("all", "shared") if both else ("all",)):
                            for group in (route["id"], "ALL"):
                                totals[version, group, model, subset, gate, mode, method, stage].update(s)
            print(f"{version} {route['id']}  Mantis {sum(shared)}/{len(steps)}", flush=True)
        print(f"{version} AUTO by true count: {dict(sorted(by_count.items()))}", flush=True)
    rows = [summarize(k, v) for k, v in sorted(totals.items())]
    print("Tiny CNN baseline rows checked:", check_tiny(rows), flush=True)
    path = HERE / "mantis_comparison.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(path, flush=True)


if __name__ == "__main__":
    main()

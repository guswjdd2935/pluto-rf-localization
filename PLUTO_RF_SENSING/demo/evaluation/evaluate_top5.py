"""Replay the shipped TOP 5 clips and write metrics at the time of first display."""
import csv
import json
from collections import Counter
from pathlib import Path

from compare_location_modes import score
from run_demo import ROOT, infer_window, load_model, load_windows


def metrics(totals):
    points = totals["points"]
    matched = totals["matched"]
    return {
        "points": points,
        "true_people": totals["people"],
        "matched_people": matched,
        "count_exact_points": totals["count_exact"],
        "count_pm1_points": totals["count_pm1"],
        "zone_exact_points": totals["zone_exact"],
        "zone_near_points": totals["near"],
        "ospa_m": round(totals["ospa"] / points, 6),
        "matched_person_m": round(totals["distance"] / matched, 6) if matched else "",
    }


def evaluate():
    presets = json.loads((ROOT / "data/top5.json").read_text(encoding="utf-8"))
    decoder = load_model()
    totals = {"fixed": Counter(), "auto": Counter()}
    for spec in presets:
        version = spec["version"]
        routes = json.loads((ROOT / "data" / version / "routes.json").read_text(encoding="utf-8"))
        route = next(r for r in routes if r["id"] == spec["route"])
        windows = load_windows(version, route)
        outputs = [infer_window(spec["model"], decoder, csi) for csi, *rest in windows]
        for mode, combined in totals.items():
            observations, scores = [], Counter()
            for step, result in zip(route["steps"], outputs, strict=True):
                auto = result["auto"]
                count = step["count"] if mode == "fixed" else auto
                observations.append((auto, result["probabilities"], count, spec["method"]))
                frame = decoder.decode_route(observations, gate=spec["gate"] == "on")[-1]
                scores.update(score(step, frame))
            combined.update(scores)
            yield dict(version=version, route=spec["route"], model=spec["model"],
                       count_mode=mode, gate=spec["gate"], method=spec["method"], **metrics(scores))
    for mode, combined in totals.items():
        yield dict(version="", route="ALL", model="", count_mode=mode, gate="", method="",
                   **metrics(combined))


if __name__ == "__main__":
    rows = list(evaluate())
    output = Path(__file__).with_name("top5_results.csv")
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(output)

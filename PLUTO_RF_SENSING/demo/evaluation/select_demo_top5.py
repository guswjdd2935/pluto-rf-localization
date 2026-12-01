"""Select five fixed-count routes with distinct scenario IDs and source recordings."""
import csv
import json
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("off", "neighbors", "one_step", "kalman")


def rank(row):
    return (float(row["distance_with_failure_penalty_m"]), -float(row["zone_near_pct"]),
            -float(row["zone_exact_pct"]), METHODS.index(row["method"]), row["gate"] != "off",
            row["model"], row["version"], row["route"])


def select():
    sources = {}
    for version in ("VER1", "VER2"):
        for r in json.loads((ROOT/"data"/version/"routes.json").read_text(encoding="utf-8")):
            sources[version, r["id"]] = {(version, s["source"]) for s in r["steps"]}
    best = {}
    for file in ("mantis_comparison.csv", "foundation_comparison.csv"):
        with (ROOT/"evaluation"/file).open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if (r["subset"] != "all" or r["stage"] != "live" or r["route"] == "ALL"
                        or r["count_mode"] != "fixed"):
                    continue
                key = r["version"], r["route"]
                if key not in sources:
                    continue
                if key not in best or rank(r) < rank(best[key]):
                    best[key] = r
    choices = []
    for five in combinations(sorted(best.values(), key=rank), 5):
        if len({r["route"] for r in five}) != 5:
            continue
        clips = [sources[r["version"], r["route"]] for r in five]
        if not any(a & b for a, b in combinations(clips, 2)):
            choices.append(five)
    if not choices:
        raise ValueError("No five distinct routes with disjoint source clips")
    return min(choices, key=lambda rs: (sum(round(rank(r)[0]*1e6) for r in rs), tuple(rank(r) for r in rs)))


if __name__ == "__main__":
    keys = ("route", "version", "model", "count_mode", "gate", "method")
    presets = [{k:r[k] for k in keys} for r in select()]
    (ROOT/"data"/"top5.json").write_text(json.dumps(presets, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")

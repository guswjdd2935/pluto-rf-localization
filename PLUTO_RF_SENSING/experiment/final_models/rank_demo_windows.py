"""Minimize fixed-count error across ten disjoint early, middle and late windows."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp


def select(catalog, results):
    scores = pd.concat([pd.read_csv(results / name) for name in ("tiny.csv", "unet.csv")])
    modes = ["off", "top_k", "neighbors", "one_step", "kalman"]
    scores["mode_order"] = scores.method.map(modes.index)
    scores = scores.sort_values(
        ["error_m", "near", "exact", "gate", "mode_order", "version", "route", "first", "model"],
        ascending=[True, False, False, True, True, True, True, True, True], kind="stable")
    windows = scores.drop_duplicates(["version", "route", "first"]).reset_index(drop=True)
    routes = {(v, route["id"]): route["steps"] for v in ("VER1", "VER2")
              for route in json.loads((catalog / v / "routes.json").read_text(encoding="utf-8"))}
    groups, clips, allowed = [], [], []
    for row in windows.itertuples():
        group = row.version, row.route
        steps = routes[group][row.first - 1:row.last]
        if len(steps) != 10:
            raise ValueError(f"Expected ten consecutive points in {group}")
        empty = sum(step["count"] == 0 for step in steps)
        if empty != row.empty:
            raise ValueError(f"Empty count differs from original recording: {group}, point {row.first}")
        if empty > 3:
            continue
        allowed.append(row.Index)
        groups.append(group)
        clips.append([(row.version, step["clip"]) for step in steps])
    windows = windows.loc[allowed]
    capacity = [[group == key for group in groups] for key in sorted(set(groups))]
    capacity.extend([[segment.count(key) for segment in clips] for key in sorted(set().union(*clips))])
    starts = windows["first"].to_numpy()
    phase = np.array([starts <= 3, (starts >= 4) & (starts <= 7), starts >= 8])
    by_start = [starts == k for k in sorted(set(starts))]
    result = milp(windows.error_m.to_numpy(), integrality=np.ones(len(windows)), bounds=Bounds(0, 1),
                  constraints=[LinearConstraint(phase, [5, 3, 2], [5, 3, 2]),
                               LinearConstraint(by_start, 0, 3),
                               LinearConstraint((starts >= 6) & (starts <= 7), 1, np.inf),
                               LinearConstraint(windows.error_m.eq(windows.error_m.min()), 1, 1),
                               LinearConstraint(capacity, 0, 1)], options={"mip_rel_gap": 0})
    if not result.success:
        raise RuntimeError(result.message)
    return windows.loc[result.x > .5].drop(columns="mode_order").sort_values("error_m")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    select(args.catalog, args.results).to_csv(args.output, index=False, float_format="%.10f")

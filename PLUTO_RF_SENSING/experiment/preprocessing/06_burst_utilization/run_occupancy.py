from itertools import product
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
PEOPLE = PROJECT / "people_count"
sys.path.insert(0, str(PEOPLE))
from csi_input import load_data
from machine_learning.classify import feature_sets
from position_estimation.run_all import labels, zone_coordinates
from run_all_burst import scene_features
from run_count_variants import binned_features


GRID = np.round(np.arange(0.10, 0.901, 0.05), 2)
SENTINEL = np.array([-1.0, -1.0], dtype=float)


def decode(probability, method, config):
    if method.startswith("emptygate_"):
        pred = probability >= config[None, :9]
        max_score = probability.max(axis=1)
        pred[max_score < config[9]] = False
        forced = ~pred.any(axis=1) & (max_score >= config[9])
        for row in np.flatnonzero(forced):
            pred[row, int(np.argmax(probability[row]))] = True
        return pred
    return probability >= config[None, :]


def align_probabilities(path, arrays, record_keys):
    z = np.load(path, allow_pickle=True)
    archive_keys = z["record_key"].astype(str)
    index = {key: i for i, key in enumerate(archive_keys)}
    rows = np.asarray([index[str(key)] for key in record_keys], dtype=int)
    for name in z.files:
        if name in {"record_key", "split"}:
            continue
        arrays[name] = z[name][rows].astype(np.float32)


def score(probability, thresholds, target, people_count, points, coordinates, split_mask):
    pred = decode(probability[split_mask], thresholds[0], np.asarray(thresholds[1], dtype=float))
    truth = target[split_mask].astype(bool)
    counts = people_count[split_mask].astype(int)
    exact = np.all(pred == truth, axis=1)
    zone_tp = np.logical_and(pred, truth).sum(axis=0)
    zone_fp = np.logical_and(pred, ~truth).sum(axis=0)
    zone_fn = np.logical_and(~pred, truth).sum(axis=0)
    precision = np.divide(zone_tp, zone_tp + zone_fp, out=np.zeros(9, dtype=float), where=(zone_tp + zone_fp) > 0)
    recall = np.divide(zone_tp, zone_tp + zone_fn, out=np.zeros(9, dtype=float), where=(zone_tp + zone_fn) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(9, dtype=float), where=(precision + recall) > 0)
    pred_count = pred.sum(axis=1)
    true_empty = counts == 0
    pred_empty = pred_count == 0
    scene_d, point_d, matched_nonempty = [], [], []
    missed = extras = matches = 0
    for local, global_index in enumerate(np.flatnonzero(split_mask)):
        actual_count, predicted_count = int(counts[local]), int(pred_count[local])
        actual = points[global_index, :actual_count].astype(float) if actual_count else SENTINEL[None, :].copy()
        zones = np.flatnonzero(pred[local])
        predicted = coordinates[zones].astype(float) if predicted_count else SENTINEL[None, :].copy()
        size = max(len(actual), len(predicted))
        if len(actual) < size:
            actual = np.vstack([actual, np.repeat(SENTINEL[None, :], size - len(actual), axis=0)])
        if len(predicted) < size:
            predicted = np.vstack([predicted, np.repeat(SENTINEL[None, :], size - len(predicted), axis=0)])
        cost = np.linalg.norm(actual[:, None, :] - predicted[None, :, :], axis=2)
        # At most three occupants plus a sentinel, so exhaustive matching is exact and tiny.
        from itertools import permutations
        order = min(permutations(range(size)), key=lambda p: sum(cost[i, p[i]] for i in range(size)))
        distances = np.asarray([cost[i, order[i]] for i in range(size)], dtype=float)
        scene_d.append(float(distances.mean()))
        point_d.extend(distances.tolist())
        if actual_count and predicted_count:
            matched_nonempty.extend(distances[:min(actual_count, predicted_count)].tolist())
        matches += min(actual_count, predicted_count)
        missed += max(0, actual_count - predicted_count)
        extras += max(0, predicted_count - actual_count)
    count_error = np.abs(pred_count - counts)
    empty_hit = int(np.logical_and(true_empty, pred_empty).sum())
    predicted_empty_count = int(pred_empty.sum())
    return dict(
        scenes=int(len(counts)), people=int(counts.sum()),
        exact_occupancy=float(exact.mean()), zone_macro_f1=float(f1.mean()), zone_micro_f1=float(2 * zone_tp.sum() / max(2 * zone_tp.sum() + zone_fp.sum() + zone_fn.sum(), 1)),
        count_accuracy=float(np.mean(pred_count == counts)), count_within_one=float(np.mean(count_error <= 1)), count_mae=float(count_error.mean()),
        empty_scenes=int(true_empty.sum()), empty_correct=empty_hit,
        empty_recall=float(empty_hit / true_empty.sum()) if true_empty.any() else None,
        empty_precision=float(empty_hit / predicted_empty_count) if predicted_empty_count else 0.0,
        false_empty=int(np.logical_and(~true_empty, pred_empty).sum()), predicted_empty=predicted_empty_count,
        sentinel_empty_matches=empty_hit,
        sentinel_set_accuracy=float(exact.mean()),
        sentinel_mean_scene_distance_m=float(np.mean(scene_d)),
        sentinel_mean_point_distance_m=float(np.mean(point_d)),
        occupied_scene_matched_distance_m=float(np.mean(matched_nonempty)) if matched_nonempty else None,
        matched_people=int(matches), missing_positions=int(missed), extra_positions=int(extras),
        person_coverage=float(matches / counts.sum()) if counts.sum() else None,
    )


def occupancy_selection_key(pred, target, people):
    truth = target.astype(bool)
    exact = np.all(pred == truth, axis=1)
    f1 = []
    for zone in range(9):
        a, b = pred[:, zone], truth[:, zone]
        tp = np.logical_and(a, b).sum()
        fp = np.logical_and(a, ~b).sum()
        fn = np.logical_and(~a, b).sum()
        f1.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(exact.mean()), float(np.mean(f1)), -float(np.mean(np.abs(pred.sum(axis=1) - people)))


def threshold_methods(probability, target, people, points, coordinates, val_mask):
    methods = {}
    for threshold in GRID:
        methods[f"global_{threshold:.2f}"] = np.repeat(threshold, 9)
    per_zone = []
    for zone in range(9):
        best = None
        for threshold in GRID:
            pred = probability[val_mask, zone] >= threshold
            truth = target[val_mask, zone].astype(bool)
            tp = np.logical_and(pred, truth).sum()
            fp = np.logical_and(pred, ~truth).sum()
            fn = np.logical_and(~pred, truth).sum()
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            key = (f1, -float(threshold))
            if best is None or key > best[0]:
                best = key, threshold
        per_zone.append(best[1])
    methods["per_zone_f1"] = np.asarray(per_zone)
    for zone_threshold, empty_gate in product(GRID, GRID):
        thresholds = np.repeat(zone_threshold, 9)
        methods[f"emptygate_zone_{zone_threshold:.2f}_max_{empty_gate:.2f}"] = np.r_[thresholds, empty_gate]
    scored = []
    for name, config in methods.items():
        pred = decode(probability[val_mask], name, config)
        key = occupancy_selection_key(pred, target[val_mask], people[val_mask])
        scored.append((key, name, config))
    return max(scored, key=lambda x: x[0])


def apply_method(probability, method, config):
    return decode(probability, method, config)


def main():
    data = load_data()
    all_metadata = data["metadata"].copy().reset_index(drop=True)
    valid = all_metadata.status.eq("ok").to_numpy()
    metadata = all_metadata.loc[valid].reset_index(drop=True)
    target, points, zone_points = labels(metadata)
    people = metadata.people_count.to_numpy(dtype=int)
    split = metadata.split.to_numpy()
    coordinates = zone_coordinates(zone_points, split == "train")
    arrays = {}
    for name in ("classical_location_probabilities.npz", "deep_location_probabilities.npz", "foundation_location_probabilities.npz"):
        align_probabilities(HERE / name, arrays, metadata.record_key.astype(str).to_numpy())

    outcomes, blind_rows, prediction_masks = {}, [], {}
    val_mask = split == "val"
    for name, probability in arrays.items():
        best_key, best_method, best_config = threshold_methods(probability, target, people, points, coordinates, val_mask)
        metrics_by_split = {}
        predictions_by_split = {}
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            pred = apply_method(probability[mask], best_method, best_config)
            full_pred = np.zeros((len(metadata), 9), dtype=bool)
            full_pred[mask] = pred
            metrics_by_split[part] = score(probability, (best_method, best_config), target, people, points, coordinates, mask)
            # Keep count metrics tied to the decoded occupancy mask.
            counts = people[mask]
            exact = np.all(pred == target[mask].astype(bool), axis=1)
            metrics_by_split[part]["exact_occupancy"] = float(exact.mean())
            metrics_by_split[part]["count_accuracy"] = float(np.mean(pred.sum(axis=1) == counts))
            metrics_by_split[part]["count_within_one"] = float(np.mean(np.abs(pred.sum(axis=1) - counts) <= 1))
            metrics_by_split[part]["count_mae"] = float(np.mean(np.abs(pred.sum(axis=1) - counts)))
            predictions_by_split[part] = pred
        outcomes[name] = dict(
            selected_threshold_method=best_method,
            selected_thresholds=best_config.tolist(),
            validation_selection_key=list(best_key), metrics=metrics_by_split,
        )
        prediction_masks[name] = predictions_by_split

    # Also test count-first occupancy: predict K with the count head, then take the K highest zone scores.
    # This gives zero people an explicit empty-set output without an occupancy confidence threshold.
    base_feature_sets = {k: v[valid] for k, v in feature_sets(data).items()}
    cache = np.load(HERE / "all_burst_csi.npz", allow_pickle=False)
    cache_meta = json.loads(str(cache["metadata"]))
    cache_rows = {str(row["record_key"]): i for i, row in enumerate(cache_meta)}
    burst_rows = np.asarray([cache_rows[str(key)] for key in metadata.record_key.astype(str)])
    all_stats, all_spectrum = scene_features(cache["csi"], cache["offsets"])
    pool_features = {
        "power": all_stats[burst_rows, :8],
        "statistics": all_stats[burst_rows],
        "spectrum": np.c_[all_stats[burst_rows], all_spectrum[burst_rows]],
    }
    methods_for_count = {
        "uniform_32_baseline": base_feature_sets,
        "all_burst_pool": pool_features,
        "timebin_median": binned_features(cache, metadata, "timebin_median"),
        "timebin_mean": binned_features(cache, metadata, "timebin_mean"),
    }
    count_selection = json.loads((HERE / "count_preprocessing_results.json").read_text(encoding="utf-8"))
    count_bundle = joblib.load(PEOPLE / "machine_learning" / "models.joblib")
    count_predictions = {}
    for family, saved in count_bundle["models"].items():
        method = count_selection["models"][family]["selected_method"]
        values = methods_for_count[method][saved["features"]]
        model = clone(saved["estimator"]).fit(values[split == "train"], people[split == "train"])
        count_predictions[family] = model.predict_proba(values).argmax(axis=1)
    for count_family, predicted_count in count_predictions.items():
        for zone_model, probability in arrays.items():
            pred = np.zeros((len(metadata), 9), dtype=bool)
            for row, count in enumerate(predicted_count):
                if count:
                    pred[row, np.argsort(-probability[row])[:int(count)]] = True
            key = occupancy_selection_key(pred[val_mask], target[val_mask], people[val_mask])
            model_name = f"count_topk__{count_family}__{zone_model}"
            metrics_by_split = {
                part: score(pred.astype(float), ("global_0.50", np.repeat(0.5, 9)), target, people, points, coordinates, split == part)
                for part in ("train", "val", "test", "blind")
            }
            prediction_masks[model_name] = {part: pred[split == part] for part in ("train", "val", "test", "blind")}
            outcomes[model_name] = dict(
                selected_threshold_method=f"count_topk:{count_family}", selected_thresholds=[],
                validation_selection_key=list(key), metrics=metrics_by_split,
                count_model=count_family, zone_model=zone_model,
            )

    # Validation distance includes exact empty scenes at 0 m using the (-1, -1) sentinel.
    # Break distance ties by exact occupancy, zone macro-F1, then count MAE.
    selected = min(
        outcomes,
        key=lambda name: (
            outcomes[name]["metrics"]["val"]["sentinel_mean_scene_distance_m"],
            -outcomes[name]["metrics"]["val"]["exact_occupancy"],
            -outcomes[name]["metrics"]["val"]["zone_macro_f1"],
            outcomes[name]["metrics"]["val"]["count_mae"],
        ),
    )
    selected_method = outcomes[selected]["selected_threshold_method"]
    selected_config = np.asarray(outcomes[selected]["selected_thresholds"], dtype=float)
    blind = split == "blind"
    blind_pred = prediction_masks[selected]["blind"]
    zone_centers = coordinates
    blind_indices = np.flatnonzero(blind)
    for local, index in enumerate(blind_indices):
        true_count = int(people[index]); pred_zones = np.flatnonzero(blind_pred[local])
        scene = json.loads((PROJECT / "dataset" / metadata.iloc[index].record_key / "scene.json").read_text(encoding="utf-8"))
        true_pos = [(float(p["x_m"]), float(p["y_m"])) for p in scene["planned_positions_m"]] or [(-1.0, -1.0)]
        pred_pos = [(float(zone_centers[z, 0]), float(zone_centers[z, 1])) for z in pred_zones] or [(-1.0, -1.0)]
        blind_rows.append(dict(
            model=selected, scene_id=metadata.iloc[index].scene_id, true_people=true_count,
            predicted_people=int(len(pred_zones)), empty_correct=bool(true_count == 0 and len(pred_zones) == 0),
            true_zones=",".join(str(int(x + 1)) for x in np.flatnonzero(target[index])) or "EMPTY",
            predicted_zones=",".join(str(int(x + 1)) for x in pred_zones) or "EMPTY",
            true_positions_m=";".join(f"({x:.3f},{y:.3f})" for x,y in true_pos),
            predicted_positions_m=";".join(f"({x:.3f},{y:.3f})" for x,y in pred_pos),
        ))

    val_ranked = sorted(outcomes, key=lambda name: tuple(outcomes[name]["validation_selection_key"]), reverse=True)
    report = dict(
        status="complete", methods_tested=int(len(outcomes)), candidates=list(outcomes),
        objective="Validation mean scene distance after padding mismatched position sets with (-1,-1); exact empty-empty is 0 m. Ties by exact 9-zone occupancy, zone macro-F1, then count MAE.",
        empty_label="An empty scene is the explicit sentinel coordinate (-1,-1). Empty-empty is an exact hit and contributes zero sentinel distance; false empty and missed/extra positions are counted separately.",
        location_distance="For unequal true/predicted point-set sizes, smaller sets are padded with (-1,-1) before minimum one-to-one Euclidean matching. Empty-empty therefore scores 0m; occupied coordinates use Train-only zone centers and operator-planned coordinates.",
        selected_model=selected, selected_threshold_method=selected_method, selected_thresholds=selected_config.tolist(),
        ranked_by_validation=val_ranked,
        models=outcomes,
    )
    (HERE / "occupancy_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame([
        dict(model=name, threshold_method=result["selected_threshold_method"], **{
            f"{part}_{metric_name}": metric_value
            for part, values in result["metrics"].items()
            for metric_name, metric_value in values.items()
            if isinstance(metric_value, (float, int)) and metric_name in ("exact_occupancy", "zone_macro_f1", "zone_micro_f1", "count_accuracy", "count_within_one", "count_mae", "empty_recall", "empty_precision", "false_empty", "sentinel_mean_scene_distance_m", "occupied_scene_matched_distance_m", "missing_positions", "extra_positions")
        }) for name, result in outcomes.items()
    ]).to_csv(HERE / "occupancy_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(blind_rows).to_csv(HERE / "occupancy_blind_predictions.csv", index=False, encoding="utf-8-sig")
    write_report(report)
    print(json.dumps({"selected": selected, "method": selected_method, "validation": outcomes[selected]["metrics"]["val"], "test": outcomes[selected]["metrics"]["test"], "blind": outcomes[selected]["metrics"]["blind"]}, ensure_ascii=False, indent=2))


def write_report(report):
    # The reviewed Korean report is maintained as a separate artifact.
    # Do not overwrite it with console-encoding-dependent text.
    report_path = HERE / "OCCUPANCY_REPORT_KO.md"
    if not report_path.exists():
        report_path.write_text(
            "# Occupancy evaluation\n\nSee occupancy_results.json and occupancy_model_comparison.csv.\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

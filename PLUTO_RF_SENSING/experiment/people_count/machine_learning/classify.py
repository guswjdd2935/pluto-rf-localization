from pathlib import Path
import hashlib
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from torch.utils.tensorboard import SummaryWriter


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from counting import draw_confusion, route_metrics, scores, statistics
from csi_input import PROJECT, dataset_snapshot, digest, load_data
import matplotlib.pyplot as plt


SEED = 42


def feature_sets(data):
    summary = statistics(data)
    spectrum = []
    for index, row in data["metadata"].iterrows():
        count = int(row.used_bursts)
        if not count:
            spectrum.append(np.zeros(512, dtype=np.float32))
            continue
        channel = data["csi"][index, :count]
        log = np.log(np.maximum(abs(channel), 1e-12))
        q25, median, q75 = np.quantile(log, [0.25, 0.5, 0.75], axis=0)
        spectrum.append(np.r_[median, q75 - q25])
    return dict(
        power=summary[:, :8],
        statistics=summary,
        spectrum=np.concatenate(
            [summary, np.asarray(spectrum, dtype=np.float32)], axis=1
        ),
    )


def candidates():
    for c in (0.1, 1, 10, 100):
        for gamma in ("scale", 0.01, 0.1):
            yield "SVM", dict(C=c, gamma=gamma), make_pipeline(
                StandardScaler(),
                SVC(
                    C=c,
                    gamma=gamma,
                    class_weight="balanced",
                    probability=True,
                    random_state=SEED,
                ),
            )
    for depth in (None, 5, 10):
        for leaf in (1, 3):
            yield "RandomForest", dict(
                max_depth=depth, min_samples_leaf=leaf
            ), RandomForestClassifier(
                n_estimators=300,
                max_depth=depth,
                min_samples_leaf=leaf,
                class_weight="balanced_subsample",
                random_state=SEED,
                n_jobs=6,
            )
    for depth in (None, 8):
        for leaf in (1, 3):
            yield "ExtraTrees", dict(
                max_depth=depth, min_samples_leaf=leaf
            ), ExtraTreesClassifier(
                n_estimators=400,
                max_depth=depth,
                min_samples_leaf=leaf,
                class_weight="balanced",
                random_state=SEED,
                n_jobs=6,
            )
    for c in (0.01, 0.1, 1, 10):
        yield "LogisticRegression", dict(C=c), make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=c, class_weight="balanced", max_iter=3000, random_state=SEED
            ),
        )


def predict_saved(family=None, split=None):
    bundle = joblib.load(HERE / "models.joblib")
    saved = bundle["models"][family or bundle["selected_family"]]
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    values = feature_sets(data)[saved["features"]][valid]
    probability = saved["estimator"].predict_proba(values)
    metadata["predicted"] = probability.argmax(axis=1)
    for people in range(4):
        metadata[f"p_{people}"] = probability[:, people]
    return (
        metadata
        if split is None
        else metadata[metadata.split == split].reset_index(drop=True)
    )


def run(force=False):
    started = time.perf_counter()
    before = dataset_snapshot(PROJECT)
    protected_files = [
        ROOT / name
        for name in (
            "data_cache.npz",
            "results.json",
            "predictions.csv",
            "count_heads.pt",
        )
    ]
    protected = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_files
    }
    signature = digest(
        dict(
            cache=protected["data_cache.npz"],
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (Path(__file__), ROOT / "counting.py", ROOT / "csi_input.py")
            },
            seed=SEED,
        )
    )
    report_path = HERE / "results.json"
    if report_path.exists() and not force:
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        if saved.get("status") == "complete" and saved.get("signature") == signature:
            print("Loaded completed classical-ML comparison", flush=True)
            return saved
    data = load_data()
    valid = data["metadata"].status.eq("ok").to_numpy()
    metadata = data["metadata"].loc[valid].reset_index(drop=True)
    if metadata.groupby("scene_id").split.nunique().max() != 1:
        raise ValueError("Scene identity crosses data splits")
    features = {name: values[valid] for name, values in feature_sets(data).items()}
    truth = metadata.people_count.to_numpy(dtype=int)
    split = metadata.split.to_numpy()
    train, val = split == "train", split == "val"
    if not all(np.isfinite(values).all() for values in features.values()):
        raise ValueError("Nonfinite ML features")
    logdir = ROOT / "tensorboard" / "machine_learning"
    logdir.mkdir(parents=True, exist_ok=True)
    for old in logdir.glob("events.out.tfevents.*"):
        old.unlink()
    writer = SummaryWriter(str(logdir), flush_secs=10)
    writer.add_text(
        "protocol",
        "Classical ML on scene-level LMMSE CSI summaries only. No RF foundation embeddings. Class-weighted Train fitting; feature/hyperparameter selection using Validation only; original scene-disjoint partitions. Previously inspected Test/Blind: exploratory follow-up.",
    )
    best, search_count, search_rows = {}, 0, []
    with threadpool_limits(4):
        for feature_name, values in features.items():
            for family, parameters, estimator in candidates():
                estimator.fit(values[train], truth[train])
                if list(estimator.classes_) != [0, 1, 2, 3]:
                    raise ValueError("Missing training classes")
                probability = estimator.predict_proba(values[val])
                metric = scores(truth[val], probability)
                loss = float(
                    -np.log(
                        np.maximum(probability[np.arange(val.sum()), truth[val]], 1e-12)
                    ).mean()
                )
                key = (metric["balanced_accuracy"], metric["macro_f1"], -loss)
                item = dict(
                    family=family,
                    features=feature_name,
                    parameters=parameters,
                    estimator=estimator,
                    validation=metric,
                    validation_loss=loss,
                    key=key,
                )
                if family not in best or key > best[family]["key"]:
                    best[family] = item
                for name in ("balanced_accuracy", "macro_f1"):
                    writer.add_scalar(
                        f"search/{family}/validation_{name}", metric[name], search_count
                    )
                search_rows.append(
                    dict(
                        family=family,
                        features=feature_name,
                        parameters=parameters,
                        validation_balanced_accuracy=metric["balanced_accuracy"],
                        validation_macro_f1=metric["macro_f1"],
                    )
                )
                search_count += 1
            print(
                f"Compared features {feature_name} ({values.shape[1]} columns); {search_count} candidates",
                flush=True,
            )
    selected_family = max(best, key=lambda family: best[family]["key"])
    baseline = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))[
        "models"
    ]["wavesfm"]
    report = dict(
        status="complete",
        signature=signature,
        client_date="2026-11-23",
        selected_family=selected_family,
        protocol="Four classical classifiers; scene-level features from confirmed joint-CFO + PDP-LMMSE CSI only; class weighting; validation-only family/feature/hyperparameter selection; no Test/Blind refitting",
        representation=dict(
            power="Eight shared amplitude/variation summaries",
            statistics="72 shared CSI amplitude/variation/spectral summaries",
            spectrum="72 summaries plus 256 per-tone log-amplitude medians and 256 IQRs",
        ),
        counts=metadata.groupby(["split", "people_count"])
        .size()
        .rename("records")
        .reset_index()
        .to_dict(orient="records"),
        selected_records=len(metadata),
        selected_bursts=int(metadata.used_bursts.sum()),
        excluded=data["metadata"].loc[~valid].to_dict(orient="records"),
        candidate_count=search_count,
        models={},
        frozen_wavesfm_baseline=baseline,
        warnings=[
            "Same 32-burst-per-scene subset as the foundation-model comparison; not every approved burst",
            "Blind has no zero-person examples",
            "Same previously inspected Test/Blind; exploratory comparison",
            "SVM probabilities use calibration confined to Train; reported predictions are probability argmax",
        ],
    )
    predictions = []
    for family, item in best.items():
        probability = item["estimator"].predict_proba(features[item["features"]])
        result = {
            name: item[name] for name in ("features", "parameters", "validation_loss")
        }
        for part in ("train", "val", "test", "blind"):
            mask = split == part
            metric = scores(truth[mask], probability[mask])
            result[part] = metric
            for name in (
                "accuracy",
                "balanced_accuracy",
                "macro_f1",
                "mae",
                "within_one",
            ):
                writer.add_scalar(f"final/{family}/{part}/{name}", metric[name], 0)
            for people in range(4):
                if metric["support"][people]:
                    writer.add_scalar(
                        f"final/{family}/{part}/recall_{people}_people",
                        metric["recall"][people],
                        0,
                    )
            if part in ("test", "blind"):
                writer.add_figure(
                    f"final/{family}/{part}/confusion",
                    draw_confusion(np.array(metric["confusion"]), f"{family}: {part}"),
                    global_step=0,
                    close=True,
                )
        mask = split == "blind"
        result["blind_routes"] = route_metrics(
            metadata.loc[mask].reset_index(drop=True), probability[mask]
        )
        report["models"][family] = result
        for index, row in metadata.iterrows():
            predictions.append(
                dict(
                    model=family,
                    record_id=int(row.record_id),
                    scene_id=row.scene_id,
                    split=row.split,
                    actual=int(truth[index]),
                    predicted=int(probability[index].argmax()),
                    **{f"p_{i}": float(probability[index, i]) for i in range(4)},
                )
            )
        print(
            f"{family}: val_bacc={result['val']['balanced_accuracy']:.3f}; Test={result['test']['accuracy']:.3f}; Blind={result['blind']['accuracy']:.3f}; features={item['features']}",
            flush=True,
        )
    joblib.dump(
        dict(
            selected_family=selected_family,
            models={
                family: {
                    key: item[key] for key in ("features", "parameters", "estimator")
                }
                for family, item in best.items()
            },
            classes=[0, 1, 2, 3],
        ),
        HERE / "models.joblib",
        compress=3,
    )
    pd.DataFrame(predictions).to_csv(
        HERE / "predictions.csv", index=False, encoding="utf-8-sig"
    )
    writer.add_text(
        "selection",
        json.dumps(
            dict(
                family=selected_family,
                features=best[selected_family]["features"],
                parameters=best[selected_family]["parameters"],
            )
        ),
    )
    writer.flush()
    writer.close()
    fig, axes = plt.subplots(4, 2, figsize=(11, 16), constrained_layout=True)
    for row, (family, result) in enumerate(report["models"].items()):
        for col, part in enumerate(("test", "blind")):
            ax = axes[row, col]
            matrix = np.array(result[part]["confusion"])
            ax.imshow(matrix, cmap="Blues", vmin=0)
            for i in range(4):
                for j in range(4):
                    ax.text(
                        j,
                        i,
                        str(matrix[i, j]),
                        ha="center",
                        va="center",
                        color=(
                            "white" if matrix[i, j] > matrix.max() * 0.55 else "black"
                        ),
                    )
            ax.set(
                title=f"{family}{' [validation choice]' if family==selected_family else ''} / {part}\nacc={result[part]['accuracy']:.1%}, bacc={result[part]['balanced_accuracy']:.1%}",
                xticks=range(4),
                yticks=range(4),
                xlabel="Predicted people",
                ylabel="True people",
            )
    fig.suptitle(
        "Classical ML on LMMSE CSI / same scene partitions / class-weighted Train\nFocus on class-wise recall; Blind has no zero-person examples"
    )
    fig.savefig(HERE / "evaluation.png", dpi=160)
    plt.close(fig)
    if before != dataset_snapshot(PROJECT) or protected != {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_files
    }:
        raise RuntimeError("Original data or foundation baseline changed")
    report.update(
        original_dataset_unchanged=True,
        foundation_baseline_unchanged=True,
        elapsed_seconds=round(time.perf_counter() - started, 2),
        validation_search=search_rows,
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    run()

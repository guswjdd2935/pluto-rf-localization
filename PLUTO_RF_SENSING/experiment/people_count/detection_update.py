from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import hashlib
import json
import sys

import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
PREPROCESSING = PROJECT / "preprocessing"
PREAMBLE = PREPROCESSING / "02_preamble_comparison"
RECOVERY = PREPROCESSING / "03_ofdm_assisted"
sys.path[:0] = [str(PREAMBLE), str(RECOVERY)]
from experiment import dataset_snapshot, index_records, signal_job
from recovery import FULL_COLUMNS, full_job, read_json


def run(workers=6):
    records = index_records(PROJECT)
    before = dataset_snapshot(PROJECT)
    base_path = RECOVERY / "full_results.csv"
    approved = read_json(RECOVERY / "full_summary.json")
    base = pd.read_csv(base_path, low_memory=False)
    known = set(base.loc[base.kind == "signal", "record_key"].astype(str))
    output = HERE / "detection_extension.csv"
    extension_keys = (
        set(pd.read_csv(output, usecols=["record_key"]).record_key.astype(str))
        if output.is_file()
        else set()
    )
    pending = [
        record
        for record in records
        if record["record_key"] not in known | extension_keys
    ]
    if not pending and output.is_file():
        print("No scenes are missing preamble results", flush=True)
        return json.loads((HERE / "detection_extension_summary.json").read_text(encoding="utf-8"))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(signal_job, record): record for record in pending}
        for finished, future in enumerate(as_completed(futures), 1):
            record = futures[future]
            methods = future.result()
            legacy = sorted(
                (row for row in methods if row["method"] == "legacy"),
                key=lambda row: row["iq_index"],
            )
            if not legacy:
                raise RuntimeError(f"No legacy detector outputs for {record['record_key']}")
            rows.extend(
                pool.submit(
                    full_job,
                    record,
                    legacy,
                    approved["thresholds"],
                ).result()
            )
            print(f"New scenes {finished}/{len(pending)}; {record['record_key']}", flush=True)
    if before != dataset_snapshot(PROJECT):
        raise RuntimeError("Original dataset changed during detection update")
    extension = pd.DataFrame(rows, columns=FULL_COLUMNS)
    if len(extension):
        if output.exists():
            prior = pd.read_csv(output, low_memory=False)
            extension = pd.concat([prior, extension], ignore_index=True).drop_duplicates(["record_key", "iq_index"])
        temporary = output.with_suffix(".tmp.csv")
        extension.to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(output)
    combined = pd.concat([base, extension], ignore_index=True)
    combined = combined[(combined.kind == "signal") & combined.preamble_supported.astype(str).str.lower().isin(["true", "1"])]
    summary = dict(
        status="complete",
        method="Frozen OFDM-assisted CP + known-channel coherence rule",
        thresholds=approved["thresholds"],
        newly_processed_scenes=len(pending),
        extension_rows=len(rows),
        new_supported_bursts=int(extension.preamble_supported.astype(str).str.lower().isin(["true", "1"]).sum()) if len(extension) else 0,
        total_supported_bursts=int(len(combined)),
        current_dataset_scenes=len(records),
        detection_base_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
        extension_sha256=hashlib.sha256(output.read_bytes()).hexdigest() if output.exists() else None,
        original_dataset_unchanged=True,
    )
    (HERE / "detection_extension_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


if __name__ == "__main__":
    run()

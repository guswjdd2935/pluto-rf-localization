"""Atomic attempt/selection ledger; no overwrite, OS process lock, integrity checks."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import os

from .core import atomic_json, sha256, write_csv
from .scenarios import digest


def utcnow():
    return datetime.now(timezone.utc).isoformat()


class CampaignStore:
    def __init__(self, root, contract, scenes, exclusions):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.scenes = scenes
        self.exclusions = exclusions
        self.lock_fp = None
        self.contract = contract
        try:
            self._lock()
            manifest = self.root / "campaign.json"
            wanted = digest(contract)
            if manifest.exists():
                saved = json.loads(manifest.read_text("utf-8"))
                if saved.get("contract_sha256") != wanted:
                    raise ValueError(
                        "이 출력 폴더의 RF/좌표/참여자/시나리오/코드와 현재 설정이 다릅니다. "
                        "기존 값을 복원하거나 새 출력 폴더를 쓰세요. 임의로 합치지 않습니다."
                    )
            else:
                # Do not adopt a directory with data but missing manifest.
                if any(p.name != ".campaign.lock" for p in self.root.iterdir()):
                    raise ValueError(
                        "campaign.json 없는 비어 있지 않은 출력 폴더입니다. 새 빈 폴더를 선택하세요."
                    )
                atomic_json(
                    manifest,
                    dict(
                        contract=contract, contract_sha256=wanted, created_utc=utcnow()
                    ),
                )
            self.manifest = json.loads(manifest.read_text("utf-8"))
            # Selected raw data are verified on resume, not inferred from folder existence.
            for s in scenes:
                self.selection(s, verify=True)
            self.export_progress()
        except Exception:
            self.close()
            raise

    def _lock(self):
        p = self.root / ".campaign.lock"
        f = p.open("a+b")
        f.seek(0, 2)
        if f.tell() == 0:
            f.write(b"0")
            f.flush()
        f.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (OSError, IOError):
            f.close()
            raise RuntimeError(
                "다른 수집 프로세스가 이 출력 폴더를 사용 중입니다."
            ) from None
        self.lock_fp = f

    def close(self):
        f = self.lock_fp
        if f is not None:
            try:
                f.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            finally:
                f.close()
                self.lock_fp = None

    def scene_dir(self, s):
        return self.root / s.split / s.block / s.scene_id

    def begin(self, s, run_id, label_confirm):
        d = self.scene_dir(s)
        d.mkdir(parents=True, exist_ok=True)
        nums = [
            int(p.name.split("_")[1])
            for p in d.glob("attempt_[0-9][0-9][0-9][0-9]")
            if p.is_dir()
        ]
        number = max(nums, default=0) + 1
        a = d / f"attempt_{number:04d}"
        a.mkdir(exist_ok=False)
        atomic_json(
            a / "started.json",
            dict(
                scene_id=s.scene_id,
                attempt=number,
                run_id=run_id,
                started_utc=utcnow(),
                state="IN_PROGRESS",
                label_confirmation=label_confirm,
            ),
        )
        return a

    def commit_attempt(self, a, summary):
        # This only certifies write/integrity state, not CSI quality or labels.
        files = [
            "raw_iq.npy",
            "within_window.npy",
            "timing.csv",
            "scene.json",
            "summary.json",
            "csi.npz",
            "csi_quality.csv",
        ]
        missing = [n for n in files if not (a / n).is_file()]
        if missing:
            raise RuntimeError(f"시도 저장 파일 누락: {missing}")
        import csv
        import numpy as np

        n = summary["capture"]["saved_bursts"]
        iq = np.load(a / "raw_iq.npy", mmap_mode="r", allow_pickle=False)
        inside = np.load(a / "within_window.npy", allow_pickle=False)
        if (
            iq.shape != (n, summary["config"]["samples"])
            or not np.iscomplexobj(iq)
            or inside.shape != (n,)
            or inside.dtype != np.bool_
        ):
            raise RuntimeError("Raw IQ/시간 마스크 shape 불일치")
        with (a / "timing.csv").open(encoding="utf-8-sig", newline="") as f:
            timing = list(csv.DictReader(f))
        if len(timing) != n or [int(r["iq_index"]) for r in timing] != list(range(n)):
            raise RuntimeError("timing.csv 행/인덱스와 IQ 불일치")
        with np.load(a / "csi.npz", allow_pickle=False) as c:
            if (
                c["csi_mean"].shape != (n, summary["waveform"]["active_subcarriers"])
                or c["valid"].shape != (n,)
                or not np.array_equal(c["within_window"], inside)
            ):
                raise RuntimeError("CSI/시간 마스크와 IQ 행 불일치")
        with (a / "csi_quality.csv").open(encoding="utf-8-sig", newline="") as f:
            qc = list(csv.DictReader(f))
        if len(qc) != n or [int(r["iq_index"]) for r in qc] != list(range(n)):
            raise RuntimeError("csi_quality.csv 행/인덱스와 IQ 불일치")
        del iq
        record = dict(
            written_utc=utcnow(),
            raw_complete=summary["capture"]["status"] == "WINDOW_FINISHED",
            quality_status=summary["quality"]["status"],
            files={n: sha256(a / n) for n in files},
        )
        atomic_json(a / "commit.json", record)
        self.export_progress()
        return record

    def accept(self, s, a, reason="", automatic=False, approval_quality=None):
        if a.parent != self.scene_dir(s):
            raise ValueError("다른 장면의 시도를 채택할 수 없습니다.")
        rec = json.loads((a / "commit.json").read_text("utf-8"))
        if not rec["raw_complete"]:
            raise ValueError(
                f"{s.duration_s:g}초 미완료 시도는 완료로 채택할 수 없습니다. 재수집하세요."
            )
        summary = json.loads((a / "summary.json").read_text("utf-8"))
        if summary["capture"]["saved_bursts"] <= 0:
            raise ValueError("빈 IQ는 채택할 수 없습니다.")
        for n, h in rec["files"].items():
            if sha256(a / n) != h:
                raise RuntimeError("저장 후 파일 변경 감지: " + n)
        d = self.scene_dir(s)
        previous = d / "selected.json"
        if previous.exists():
            history = d / (
                "selected_history_"
                + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                + ".json"
            )
            history.write_bytes(previous.read_bytes())
        atomic_json(
            previous,
            dict(
                attempt=a.name,
                selected_utc=utcnow(),
                reason=reason,
                automatic=automatic,
                quality_status=rec["quality_status"],
                commit_sha256=sha256(a / "commit.json"),
                approval_quality=approval_quality,
            ),
        )
        self.export_progress()

    def selection(self, s, verify=False):
        p = self.scene_dir(s) / "selected.json"
        if not p.exists():
            return None
        value = json.loads(p.read_text("utf-8"))
        name = value["attempt"]
        import re

        if not re.fullmatch(r"attempt_\d{4}", name):
            raise ValueError("잘못된 selected attempt 경로")
        a = p.parent / name
        if verify:
            if (
                not (a / "commit.json").is_file()
                or sha256(a / "commit.json") != value["commit_sha256"]
            ):
                raise RuntimeError("선택된 데이터의 commit 무결성 오류: " + s.scene_id)
            c = json.loads((a / "commit.json").read_text("utf-8"))
            if not c["raw_complete"]:
                raise RuntimeError("미완료 시도 selected: " + s.scene_id)
            for n, h in c["files"].items():
                if not (a / n).is_file() or sha256(a / n) != h:
                    raise RuntimeError(
                        f"{s.scene_id}: 누락/변경된 파일 {n}; 완료로 건너뛰지 않습니다."
                    )
        return value

    def export_progress(self):
        rows = []
        for s in self.scenes:
            d = self.scene_dir(s)
            selection = self.selection(s)
            attempts = (
                list(d.glob("attempt_[0-9][0-9][0-9][0-9]")) if d.exists() else []
            )
            status = (
                "EXCLUDED"
                if s.scene_id in self.exclusions
                else ("ACCEPTED" if selection else "NOT_STARTED")
            )
            if attempts and not selection and status != "EXCLUDED":
                status = (
                    "NEEDS_REVIEW"
                    if any((p / "commit.json").exists() for p in attempts)
                    else "INTERRUPTED_OR_INCOMPLETE"
                )
            rows.append(
                {
                    "scene_id": s.scene_id,
                    "block": s.block,
                    "split": s.split,
                    "people_count": s.people_count,
                    "zones": "+".join("Z" + str(x) for x in s.zones) or "empty",
                    "status": status,
                    "attempt_count": len(attempts),
                    "selected_attempt": selection["attempt"] if selection else "",
                    "quality_status": selection["quality_status"] if selection else "",
                    "reason": (
                        "; ".join(self.exclusions.get(s.scene_id, []))
                        if status == "EXCLUDED"
                        else (selection.get("reason", "") if selection else "")
                    ),
                }
            )
        try:
            write_csv(self.root / "progress.csv", rows)
            self.progress_export_warning = None
        except PermissionError:
            # Excel can lock a CSV on Windows. Do not sacrifice raw IQ/commit data.
            fallback = self.root / "progress_latest_unlocked.csv"
            write_csv(fallback, rows)
            self.progress_export_warning = (
                "progress.csv 잠김: " + str(fallback) + "에 최신 진행표 저장"
            )
        return rows

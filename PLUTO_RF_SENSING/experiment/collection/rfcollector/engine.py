"""Scenario-driven fixed-RF collection, one SDR owner, explicit human decisions."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import csv
import json
import queue
import shutil
import threading
import time
import traceback

import numpy as np

from .config import validate_settings, layout_exclusions, contract, VERSION
from .core import (
    LatestSlot,
    Monitor,
    QC,
    as_iq,
    quick_metrics,
    atomic_json,
    atomic_npy,
    sha256,
    capture_window,
    capture_summary,
    save_capture,
    decode_all,
    write_csv,
    NS,
)
from .paths import COLLECTION_DIR, PACKAGE_DIR, DEMO_BLOCKS, DEMO_ROUTES
from .radio import ControlledPluto, ControlledSim
from .scenarios import load_schedule, digest
from .spectrum import save_comparison
from .storage import CampaignStore, utcnow
from .waveform import make_waveform, decode


def quality_review(capture, offline, rows, policy):
    reasons = []
    if capture["status"] != "WINDOW_FINISHED":
        reasons.append("수집창 미완료: " + capture["status"])
    n = offline.get("within_window_checked", 0)
    rate = (offline.get("within_window_valid", 0) / n) if n else 0.0
    if capture["saved_bursts"] == 0:
        reasons.append("보관 IQ 없음")
    if n == 0 or rate < policy["warn_valid_fraction_below"]:
        reasons.append(
            f'CSI 진단 기준 통과율 {rate:.1%} (경고 기준 {policy["warn_valid_fraction_below"]:.0%}; 센싱 정확도 아님)'
        )
    if capture.get("nonfinite_bursts", 0):
        reasons.append("NaN/Inf가 있는 버스트")
    rail = capture.get("digital_rail_bursts")
    if rail is None:
        reasons.append("ADC 코드 스케일 미확인: digital rail 검증 불가")
    elif rail > 0:
        reasons.append(f"digital rail 관측 {rail}개")
    if capture.get("identical_adjacent_bursts", 0):
        reasons.append("인접 IQ 동일 관측 (버퍼 정체의 단독 증거는 아님)")
    gap = capture.get("host_keep_return_gap_ms", {}).get("max")
    if gap is not None and gap > policy["warn_host_gap_above_ms"]:
        reasons.append(f"최대 호스트 반환 공백 {gap:.1f}ms")
    failures = Counter(r.get("failure", "") or "PASS" for r in rows)
    return {
        "status": "PASS" if not reasons else "REVIEW_REQUIRED",
        "reasons": reasons,
        "within_window_csi_fraction": rate,
        "failure_counts": dict(failures),
        "meaning": "software QC only; not verified person count/localization accuracy",
        "failed_iq_preserved": True,
    }


def pending_scenes(
    scenes, block, exclusions, selected_ids, only_scene=None, people_count=None
):
    return [
        s
        for s in scenes
        if s.block == block
        and s.scene_id not in exclusions
        and (people_count is None or s.people_count == people_count)
        and (s.scene_id == only_scene if only_scene else s.scene_id not in selected_ids)
    ]


class Collector:
    def __init__(
        self,
        settings,
        schedule_path,
        output,
        block="S01",
        simulate=False,
        tx_authorized=False,
        exclusions_approved=False,
        only_scene=None,
        radio_factory=None,
        people_count=None,
        blind_route=False,
        route_index=1,
    ):
        self.demo_route = block in DEMO_BLOCKS
        self.blind_route = bool(blind_route or self.demo_route)
        if type(route_index) is not int or route_index not in range(1, 5):
            raise ValueError("경로 번호는 1~4 중 선택하세요.")
        self.route_index = DEMO_BLOCKS.index(block) + 1 if self.demo_route else route_index
        self.settings, self.cfg = validate_settings(settings, simulate, block)
        if not simulate and not tx_authorized:
            raise ValueError("실제 RF 송신과 물리 Tx/Rx 포트 확인이 필요합니다.")
        self.scenes, self.schedule_report = load_schedule(schedule_path)
        self.schedule_path = Path(schedule_path)
        wb_site = self.schedule_report.get("site_from_workbook", {})
        for k in ("width_m", "depth_m"):
            if (
                wb_site.get(k) is not None
                and abs(float(wb_site[k]) - self.settings["site"][k]) > 1e-6
            ):
                raise ValueError(
                    f"엑셀과 현장 설정의 {k} 값이 다릅니다. 한 값으로 통일하세요."
                )
        for z, n in wb_site.get("zone_capacity", {}).items():
            if self.settings["site"]["zone_capacity"].get(z) != n:
                raise ValueError(f"엑셀과 현장 설정의 {z} 수용 인원이 다릅니다.")
        self.exclusions = layout_exclusions(self.scenes, self.settings["site"])
        if self.exclusions and not exclusions_approved:
            raise ValueError(
                f"{len(self.exclusions)}개 배치를 안전/공간 제약으로 전 블록에서 제외합니다. 제외표 확인이 필요합니다."
            )
        allowed = (
            {"B00", "B01", "B02", "B03"}
            if self.blind_route
            else {"S01", "S02", "S03", "S04"}
        )
        if not self.demo_route and block not in allowed:
            raise ValueError("수집 모드와 블록이 다릅니다.")
        if self.demo_route:
            self.route_scenes = [s for s in self.scenes if s.block == block]
            if (not self.schedule_report.get("source_scenes") or len(self.route_scenes) != DEMO_ROUTES[block].points
                    or people_count is not None or only_scene is not None
                    or any(s.scene_id in self.exclusions for s in self.route_scenes)):
                raise ValueError(f"{block} 경로는 인원 필터 없이 {DEMO_ROUTES[block].points}포인트 전체를 수집합니다.")
        elif self.blind_route:
            route = [
                s
                for s in self.scenes
                if s.block == block
                and (route_index - 1) * 10 < s.order <= route_index * 10
            ]
            if (
                only_scene is not None
                or len(route) != 10
                or any(s.split != "blind" for s in route)
            ):
                raise ValueError(
                    "블라인드 경로는 단일 장면 지정 없이 10지점 전체를 수집해야 합니다."
                )
            if any(
                s.people_count != int(block[1:]) or s.scene_id in self.exclusions
                for s in route
            ):
                raise ValueError("블라인드 경로의 인원수/배치를 확인하세요.")
            if people_count is not None and people_count != int(block[1:]):
                raise ValueError("블라인드 경로 블록과 인원수가 다릅니다.")
            self.route_scenes = route
        elif any(s.split == "blind" for s in self.scenes):
            raise ValueError("블라인드 표는 블라인드 수집 모드에서 사용하세요.")
        if only_scene is not None and only_scene not in {
            s.scene_id for s in self.scenes if s.block == block
        }:
            raise ValueError("선택한 장면이 현재 블록에 없습니다.")
        self.block, self.only_scene = block, only_scene
        if people_count is not None and (
            type(people_count) is not int or people_count not in range(4)
        ):
            raise ValueError("수집 인원수는 0, 1, 2, 3명 중 선택하세요.")
        if (
            only_scene is not None
            and people_count is not None
            and not any(
                s.scene_id == only_scene and s.people_count == people_count
                for s in self.scenes
            )
        ):
            raise ValueError(
                "단일 재수집 장면과 선택 인원수가 다릅니다. 장면 ID를 비우거나 인원수를 변경하세요."
            )
        self.people_count = people_count
        self.output = Path(output)
        self.stop = threading.Event()
        self.stop_after_scene = threading.Event()
        self.done = threading.Event()
        self.events = queue.Queue()
        self.commands = queue.Queue()
        self.monitor_out = LatestSlot()
        self.progress = LatestSlot()
        self.inbox = LatestSlot()
        self.radio_factory = radio_factory or (
            ControlledSim if simulate else ControlledPluto
        )
        self.thread = None
        self.radio = None
        self.mon = None
        self.store = None
        self.phase = "READY"
        self.scene = None
        self.preview_index = 0
        self.last_command = time.monotonic()
        self.run_folder = None
        self.info = {}
        self.auto_effective = self.settings["workflow"]["auto_approved_rows"]
        self.wf = make_waveform(self.cfg.waveform_settings())
        self.baseline = []
        self.radio_closed = False

    def emit(self, kind, value):
        self.events.put((kind, value))

    def state(self, value):
        self.phase = value
        self.emit("state", value)

    def start(self):
        self.thread = threading.Thread(
            target=self.run, name="RF-scenario-owner", daemon=False
        )
        self.thread.start()

    def command(self, name, **payload):
        self.commands.put((name, payload))

    def _new_monitor(self):
        self._end_monitor()
        self.inbox = LatestSlot()
        self.mon = Monitor(
            self.cfg, self.wf, self.inbox, self.monitor_out, self.radio.full_scale
        )
        self.mon.spectra.set_baseline(self.baseline)
        self.mon.start()
        self.next_monitor_ns = 0
        self.preview_index = 0
        self.phase_start = time.monotonic()

    def _end_monitor(self):
        if self.mon is not None and self.mon.is_alive():
            self.mon.finish.set()
            self.mon.join()

    def _read_preview(self, phase):
        a, t = self.radio.read_pair()
        self.preview_index += 1
        now = time.perf_counter_ns()
        if now >= getattr(self, "next_monitor_ns", 0):
            x = as_iq(a, self.cfg.samples).astype("<c8", copy=True)
            q = quick_metrics(x, self.radio.full_scale)
            self.inbox.offer((phase, self.preview_index, t["keep_return_ns"], x, q))
            elapsed = time.monotonic() - getattr(self, "phase_start", time.monotonic())
            self.progress.offer(
                dict(
                    phase=phase,
                    n=self.preview_index,
                    elapsed_s=elapsed,
                    mean_hz=self.preview_index / max(elapsed, 1e-9),
                    quick=q,
                )
            )
            self.next_monitor_ns = now + int(NS / self.cfg.monitor_hz)

    def _clear_commands(self):
        while True:
            try:
                self.commands.get_nowait()
            except queue.Empty:
                break

    def _wait(self, allowed, phase, preview=True):
        self.state(phase)
        self.last_command = time.monotonic()
        self.phase_start = time.monotonic()
        self.preview_index = 0
        while not self.stop.is_set():
            try:
                name, payload = self.commands.get_nowait()
                if name in allowed:
                    return name, payload
                self.emit(
                    "log", f"현재 {phase} 상태에서는 {name} 명령을 적용하지 않습니다."
                )
            except queue.Empty:
                pass
            if (
                time.monotonic() - self.last_command
                > self.settings["workflow"]["idle_timeout_s"]
            ):
                self.emit(
                    "log",
                    "무입력 시간 제한: 송신 중단 및 종료합니다. 진행상태는 보존합니다.",
                )
                self.stop.set()
                break
            if preview:
                self._read_preview(phase)
            else:
                self.stop.wait(0.05)
        return "stop", {}

    def _countdown(self, seconds, phase):
        self.emit("log", f"{phase}: {seconds:g}초 후 다음 단계로 진행합니다.")
        self.state(phase)
        deadline = time.monotonic() + seconds
        self.phase_start = time.monotonic()
        self.preview_index = 0
        last = -1
        while not self.stop.is_set() and time.monotonic() < deadline:
            rem = max(0, deadline - time.monotonic())
            k = int(np.ceil(rem))
            if k != last:
                self.emit("countdown", {"phase": phase, "remaining_s": k})
                last = k
            self._read_preview(phase)
        self.emit("countdown", {"phase": phase, "remaining_s": 0})
        return not self.stop.is_set()

    def _shutdown_radio(self):
        if self.radio is None or self.radio_closed:
            return
        self.info["cleanup"] = self.radio.close()
        self.info["device"] = self.radio.info
        self.radio_closed = True
        if any(not x.get("returned_ok") for x in self.info["cleanup"]):
            self.info["cleanup_warning"] = True
            self.emit("error", "송신 종료 확인 중 오류. 실제 장비/전원을 확인하세요.")

    def _post_notice(self, kind, text):
        if self.stop.is_set():
            self._shutdown_radio()
        suffix = "TX 종료 요청됨" if self.radio_closed else "RX 기록 종료 / TX 유지"
        self.emit(kind, text.replace("TX 종료", suffix))

    def _baseline_and_probe(self):
        self.state("BASELINE")
        self.radio.zero_baseline(self.wf)
        self.baseline = []
        times = []
        # Transitional data are not the labeled dataset.
        for _ in range(8):
            if self.stop.is_set():
                return False
            self.radio.read_pair()
        for i in range(self.cfg.baseline_pairs):
            if self.stop.is_set():
                return False
            a, t = self.radio.read_pair()
            self.baseline.append(as_iq(a, self.cfg.samples).astype("<c8", copy=True))
            times.append(dict(index=i, **t))
        atomic_npy(self.run_folder / "zero_baseband_rx.npy", np.stack(self.baseline))
        write_csv(self.run_folder / "zero_baseband_timing.csv", times)
        self.info["device"] = self.radio.info
        atomic_json(self.run_folder / "device.json", self.radio.info)
        self.radio.start_tx(self.wf)
        for _ in range(8):
            if self.stop.is_set():
                return False
            self.radio.read_pair()
        self._new_monitor()
        i = 0
        while not self.stop.is_set():
            i += 1
            probe = []
            detail = []
            timing = []
            self.state("PROBING")
            for j in range(32):
                if self.stop.is_set():
                    return False
                x, t = self.radio.read_pair()
                x = as_iq(x, self.cfg.samples).astype("<c8", copy=True)
                probe.append(x)
                timing.append(dict(index=j, **t))
                d = decode(x, self.wf, QC)
                detail.append(
                    {
                        k: d[k]
                        for k in (
                            "valid",
                            "repeat_score",
                            "sync_score",
                            "cfo_hz",
                            "pilot_residual_db",
                            "failure",
                        )
                    }
                )
                self.inbox.offer(
                    (
                        "PREFLIGHT",
                        j,
                        t["keep_return_ns"],
                        x,
                        quick_metrics(x, self.radio.full_scale),
                    )
                )
            folder = self.run_folder / f"preflight_{i:03d}"
            folder.mkdir()
            atomic_npy(folder / "raw_iq.npy", np.stack(probe))
            write_csv(folder / "timing.csv", timing)
            write_csv(folder / "quality.csv", detail)
            good = sum(x["valid"] for x in detail)
            report = {
                "checked": len(detail),
                "valid": good,
                "fraction": good / len(detail),
                "failure_counts": dict(Counter(x["failure"] or "PASS" for x in detail)),
                "raw_folder": str(folder),
                "thresholds": QC,
                "approval_policy": "operator_only; CSI metrics are diagnostic, not an approval gate",
                "sensing_performance_verified": False,
            }
            atomic_json(folder / "preflight.json", report)
            self.emit("preflight", report)
            while not self.stop.is_set():
                name, payload = self._wait({"approve_signal", "recheck"}, "PREFLIGHT")
                if name == "stop":
                    return False
                if name == "recheck":
                    break
                self.emit(
                    "log",
                    f'사용자 신호 승인: CSI {report["fraction"]:.1%} (기록용; 진행 제한 없음)',
                )
                atomic_json(
                    folder / "operator_decision.json",
                    dict(approved_utc=utcnow(), **payload),
                )
                self.info["preflight"] = report
                return True
        return False

    def _attempt(self, scene, confirmation, storage):
        self.radio.verify_settings()
        self.radio.reset_rx()
        self._new_monitor()
        a = self.store.begin(scene, self.run_folder.name, confirmation)
        meta = scene.core()
        meta.update(
            run_id=self.run_folder.name,
            mode=self.store.contract["mode"],
            planned_positions_m=[
                dict(
                    participant=p.participant,
                    participant_code=self.settings["site"]["participant_codes"][
                        p.participant
                    ],
                    zone=p.zone,
                    x_m=p.x_norm * self.settings["site"]["width_m"],
                    y_m=p.y_norm * self.settings["site"]["depth_m"],
                    heading_deg=p.heading_deg,
                )
                for p in scene.positions
            ],
            label_source="plan + operator protocol; not camera/position-sensor verified",
            measured_actual_positions_m=None,
            label_confirmation=confirmation,
            ground_truth_sensor_verified=False,
            site=self.settings["site"],
        )
        atomic_json(a / "scene.json", meta)
        self.emit("attempt", str(a))
        if not self._countdown(
            self.settings["workflow"]["leave_or_move_s"], "MOVE_OR_EXIT"
        ):
            atomic_json(
                a / "interrupted.json", {"phase": "MOVE_OR_EXIT", "utc": utcnow()}
            )
            return None
        if not self._countdown(scene.stabilize_s, "STABILIZING"):
            atomic_json(
                a / "interrupted.json", {"phase": "STABILIZING", "utc": utcnow()}
            )
            return None
        self.state("CAPTURE")
        self.emit("beep", "capture")
        anchor = dict(
            utc=utcnow(),
            perf_counter_ns=time.perf_counter_ns(),
            meaning="host clock anchor, not RF time",
        )
        cap = capture_window(
            self.radio, self.cfg, self.stop, self.inbox, self.progress, storage
        )
        self.emit("beep", "saved_window")
        if self.stop.is_set() or cap.status != "WINDOW_FINISHED":
            self.stop.set()
            self._shutdown_radio()
        self._end_monitor()
        info = dict(
            version=VERSION,
            mode=self.store.contract["mode"],
            scene_id=scene.scene_id,
            run_id=self.run_folder.name,
            folder=str(a.resolve()),
            config=asdict(self.cfg),
            capture_clock_anchor=anchor,
            capture=capture_summary(cap, self.cfg),
            radio_settings=self.radio.info.get("settings_after", {}),
            waveform=self.wf.metadata(),
            quality_thresholds=QC,
            hardware_timestamps=False,
            rf_freshness_verified=False,
            rf_continuity_verified=False,
            within_window_note="Host copy completion <= deadline, not RF sample time",
            tx_stays_on_between_scenes=True,
        )
        self.state("SAVING_RAW")
        info["file_sha256"] = save_capture(a, cap, self.cfg)
        atomic_json(a / "raw_saved.json", info)
        self.state("OFFLINE_CSI")
        info["offline_csi"] = decode_all(a, cap, self.cfg, self.wf, self._post_notice)
        with (a / "csi_quality.csv").open(encoding="utf-8-sig", newline="") as f:
            detail = list(csv.DictReader(f))
        info["quality"] = quality_review(
            info["capture"], info["offline_csi"], detail, self.settings["workflow"]
        )
        info["live_monitor"] = {
            "counts": self.mon.counts,
            "inbox": self.inbox.counters(),
        }
        write_csv(a / "live_quality.csv", self.mon.rows)
        try:
            info["spectrum_comparison"] = save_comparison(
                a, self.mon.spectra.last, self.mon.spectra.descriptor(), info["mode"]
            )
            atomic_json(
                a / "baseline_context.json",
                dict(
                    definition=self.radio.info.get("baseline_definition"),
                    reference_run=str(self.run_folder.relative_to(self.output)),
                    off_is_absolute_rf_off=False,
                ),
            )
        except Exception as exc:
            info["spectrum_export_error"] = str(exc)
        info["finished_utc"] = utcnow()
        atomic_json(a / "summary.json", info)
        text = (
            f"{scene.scene_id} | {info['mode']}\n"
            f"원본: {info['capture']['status']} | N={len(cap.rows)}\n"
            f"CSI: {info['offline_csi']['valid']}/{info['offline_csi']['checked']}\n"
            f"QC: {info['quality']['status']}\n"
            f"사유: {info['quality']['reasons']}\n실패단계: {info['quality']['failure_counts']}\n"
            f"{self.cfg.seconds:g}초 무대기 버스트; PC 시각; RF 연속성 미검증; 실패 IQ 보존\n"
        )
        (a / "summary.txt").write_text(text, encoding="utf-8-sig")
        self.store.commit_attempt(a, info)
        if not self.blind_route:
            self.emit("review", info)
        return a, info

    def _run_blind_route(self, scenes, storage):
        self.scene = scenes[0]
        self.emit("scene", asdict(self.scene))
        self._new_monitor()
        self._clear_commands()
        name, payload = self._wait({"ready"}, "ROUTE_READY")
        if name != "ready" or not payload.get("layout_and_labels_confirmed"):
            self.info["status"] = "BLIND_ROUTE_NOT_APPROVED"
            return
        route = dict(
            route_id=self.run_folder.name,
            block=self.block,
            split="blind",
            route_index=self.route_index,
            people_count=None if self.demo_route else self.scene.people_count,
            approved_utc=utcnow(),
            approval_quality=payload.get("approval_quality"),
            status="IN_PROGRESS",
            planned_steps=[s.scene_id for s in scenes],
            completed_steps=[],
            movement_recorded=False,
            stationary_seconds_per_step=self.cfg.seconds,
            labels="operator-approved planned route; physical arrival not sensor verified",
        )
        if self.demo_route:
            route.update(demo=self.block, people_counts=[s.people_count for s in scenes],
                         stabilization_seconds_per_step=self.cfg.stabilize_s)
        path = self.run_folder / "route_manifest.json"
        atomic_json(path, route)
        for step, scene in enumerate(scenes, 1):
            if self.stop.is_set() or self.stop_after_scene.is_set():
                break
            self.scene = scene
            self.emit("scene", asdict(scene))
            self.emit("route_step", dict(step=step, total=len(scenes), scene_id=scene.scene_id))
            if (
                shutil.disk_usage(self.output).free
                < self.cfg.memory_mib * 1024**2 * 3 + 100 * 1024**2
            ):
                raise RuntimeError("다음 경로 지점의 저장 공간이 부족합니다.")
            confirmation = dict(
                method=f"operator_approved_{len(scenes)}_step_blind_route",
                route_id=route["route_id"],
                route_approved_utc=route["approved_utc"],
                route_index=self.route_index,
                route_initial_approval_quality=route["approval_quality"],
                route_step=step,
                route_steps=len(scenes),
                labels_are_planned=True,
                physical_ready_sensor_verified=False,
            )
            if self.demo_route:
                confirmation.update(demo=self.block, source_scene_id=self.schedule_report["source_scenes"][scene.scene_id])
            result = self._attempt(scene, confirmation, storage)
            if result is None:
                break
            attempt, info = result
            if self.stop.is_set() or info["capture"]["status"] != "WINDOW_FINISHED":
                break
            self.store.accept(
                scene,
                attempt,
                reason=f"single operator approval of {len(scenes)}-step blind planned route",
                automatic=True,
                approval_quality=route["approval_quality"],
            )
            route["completed_steps"].append(
                dict(
                    step=step,
                    scene_id=scene.scene_id,
                    attempt=str(attempt),
                    csi_valid_fraction=info.get("quality", {}).get(
                        "within_window_csi_fraction"
                    ),
                )
            )
            atomic_json(path, route)
            self.emit("progress_table", self.store.export_progress())
        route["status"] = (
            "BLIND_ROUTE_FINISHED"
            if len(route["completed_steps"]) == len(scenes)
            else "BLIND_ROUTE_INTERRUPTED"
        )
        route["finished_utc"] = utcnow()
        atomic_json(path, route)
        self.info["status"] = route["status"]
        self.info["blind_route"] = route

    def run(self):
        self.info = {
            "version": VERSION,
            "started_utc": utcnow(),
            "status": "STARTING",
            "block": self.block,
            "people_count_filter": self.people_count,
        }
        try:
            sources = {
                str(p.relative_to(COLLECTION_DIR)): sha256(p)
                for p in [
                    COLLECTION_DIR / "run_collection.py",
                    *sorted(PACKAGE_DIR.glob("*.py")),
                ]
            }
            binding = contract(
                self.settings, self.cfg, self.scenes, self.exclusions, sources
            )
            if self.blind_route:
                binding["mode"] = (
                    "BLIND_SIMULATED" if self.cfg.simulate else "BLIND_REAL_PLUTO"
                )
                binding["protocol"] = "one approval, ten stationary blind waypoints; excluded from training"
                if self.demo_route:
                    binding["mode"] = "DEMO_SIMULATED" if self.cfg.simulate else "DEMO_REAL_PLUTO"
                    binding["protocol"] = f"one approval, {len(self.route_scenes)} stationary demo waypoints; excluded from training"
                    binding["source_scenes"] = self.schedule_report["source_scenes"]
            manifest = self.output / "campaign.json"
            if manifest.exists():
                saved = json.loads(manifest.read_text(encoding="utf-8"))
                if saved.get("contract_sha256") != digest(binding):
                    previous = self.output
                    self.output = previous.with_name(
                        previous.name
                        + "_"
                        + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                    )
                    self.emit(
                        "log",
                        f"기존 폴더와 설정/코드가 달라 새 수집을 시작합니다. 기존 데이터 보존: {previous}\n새 결과 폴더: {self.output}",
                    )
            self.store = CampaignStore(
                self.output, binding, self.scenes, self.exclusions
            )
            selected_ids = {s.scene_id for s in self.scenes if self.store.selection(s)}
            todo = pending_scenes(
                self.scenes,
                self.block,
                self.exclusions,
                selected_ids,
                self.only_scene,
                self.people_count,
            )
            if self.blind_route:
                # Repeat the entire path on each approved run; never resume halfway silently.
                todo = self.route_scenes
            self.emit(
                "log",
                f"수집 대상: {self.block} / "
                + (
                    "전체 인원"
                    if self.people_count is None
                    else f"{self.people_count}명"
                )
                + f" / 남은 {len(todo)}장면",
            )
            self.emit("progress_table", self.store.export_progress())
            if not todo:
                self.emit(
                    "log", "선택 블록에 남은 장면이 없습니다. 장비에 연결하지 않습니다."
                )
                self.info["status"] = "NOTHING_TO_COLLECT"
                return
            self.run_folder = (
                self.output / "_runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )
            self.run_folder.mkdir(parents=True)
            atomic_json(self.run_folder / "settings.json", self.settings)
            atomic_json(self.run_folder / "schedule_report.json", self.schedule_report)
            atomic_json(self.run_folder / "exclusions.json", self.exclusions)
            shutil.copy2(
                self.schedule_path,
                self.run_folder
                / ("schedule_source" + self.schedule_path.suffix.lower()),
            )
            np.savez(
                self.run_folder / "tx_reference.npz",
                samples=self.wf.samples,
                frame=self.wf.frame,
                known_qpsk=self.wf.reference_frequency,
                training=self.wf.training_frequency,
                signed_subcarriers=self.wf.signed_bins,
            )
            atomic_json(self.run_folder / "started.json", self.info)
            if shutil.disk_usage(self.output).free < max(
                2 * 1024**3, self.cfg.memory_mib * 1024**2 * 3
            ):
                raise RuntimeError(
                    "디스크 여유가 2GiB 미만입니다. 원본 저장 공간을 확보하세요."
                )
            # Allocation/pre-touch outside all timed capture windows.
            storage = np.empty((self.cfg.capacity, self.cfg.samples), dtype="<c8")
            storage.fill(0)
            self.state("CONNECTING")
            self.radio = self.radio_factory(self.cfg)
            self.radio.connect()
            self.emit("device", self.radio.info)
            if not self._baseline_and_probe():
                return
            if self.blind_route:
                try:
                    self._run_blind_route(todo, storage)
                except Exception as exc:
                    manifest = self.run_folder / "route_manifest.json"
                    if manifest.exists():
                        route = json.loads(manifest.read_text(encoding="utf-8"))
                        route.update(
                            status="BLIND_ROUTE_ERROR",
                            error=str(exc),
                            finished_utc=utcnow(),
                        )
                        atomic_json(manifest, route)
                    raise
                return
            for scene in todo:
                if self.stop.is_set():
                    break
                self.scene = scene
                self.emit("scene", asdict(scene))
                self._clear_commands()
                while not self.stop.is_set():
                    self._new_monitor()
                    name, payload = self._wait({"ready", "defer"}, "SCENE_READY")
                    if name == "stop":
                        break
                    if name == "defer":
                        self.emit(
                            "log",
                            f"{scene.scene_id} 보류. 완료 처리하지 않으며 재실행 시 다시 제시합니다.",
                        )
                        self._end_monitor()
                        break
                    if not payload.get("layout_and_labels_confirmed"):
                        self.emit("log", "현재 장면의 수집 승인이 필요합니다.")
                        continue
                    confirmation = dict(
                        method="operator_ready_then_exit_delay",
                        utc=utcnow(),
                        physical_ready_sensor_verified=False,
                        **payload,
                    )
                    self.emit(
                        "log",
                        f"{scene.scene_id} 수집 승인 수신. 이동 대기 → 안정화 3초 → 8초 기록을 시작합니다.",
                    )
                    self._clear_commands()
                    if (
                        shutil.disk_usage(self.output).free
                        < self.cfg.memory_mib * 1024**2 * 3 + 100 * 1024**2
                    ):
                        raise RuntimeError(
                            "다음 장면 저장 공간 부족. 자동으로 원본을 삭제하지 않습니다."
                        )
                    result = self._attempt(scene, confirmation, storage)
                    if result is None:
                        break
                    a, info = result
                    complete = info["capture"]["status"] == "WINDOW_FINISHED"
                    if self.stop.is_set():
                        self.emit(
                            "log",
                            "중단 시도는 보존했지만 자동 채택하지 않습니다. 재실행하면 장면 전체를 다시 받습니다.",
                        )
                        break
                    name = "stop"
                    while not self.stop.is_set():
                        self._new_monitor()
                        name, payload = self._wait(
                            {"accept", "retry", "defer"}, "REVIEW"
                        )
                        self._end_monitor()
                        if name in {"stop", "retry", "defer"}:
                            break
                        if not payload.get("labels_confirmed"):
                            self.emit(
                                "log", "수집 중 정적 상태/정답 확인이 필요합니다."
                            )
                            continue
                        try:
                            self.store.accept(
                                scene,
                                a,
                                str(payload.get("reason", "")),
                                approval_quality=payload.get("approval_quality"),
                            )
                            break
                        except (ValueError, RuntimeError) as exc:
                            self.emit("log", str(exc))
                    if name == "retry":
                        self.emit(
                            "log",
                            "기존 시도 보존. 같은 장면을 새 attempt로 재수집합니다.",
                        )
                        continue
                    break
                self.emit("progress_table", self.store.export_progress())
                if self.stop_after_scene.is_set():
                    break
            self.info["status"] = (
                "STOPPED" if self.stop.is_set() else "BLOCK_RUN_FINISHED"
            )
        except Exception as exc:
            self.info.update(
                status="ERROR",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            self.emit("error", self.info["error"])
        finally:
            self.state("STOPPING_TX")
            # Stop TX first even if the monitoring/postprocess path raised.
            if self.radio is not None:
                try:
                    self._shutdown_radio()
                    self.info["device"] = self.radio.info
                    if any(not x.get("returned_ok") for x in self.info["cleanup"]):
                        self.emit(
                            "error",
                            "송신 정리 확인 실패. 다른 프로그램을 종료하고 실제 장비/전원을 확인하세요.",
                        )
                        self.info["cleanup_warning"] = True
                except Exception as exc:
                    self.info["cleanup_error"] = str(exc)
                    self.emit("error", "TX 정리 오류: " + str(exc))
            self._end_monitor()
            self.info["finished_utc"] = utcnow()
            try:
                if self.run_folder:
                    atomic_json(self.run_folder / "run_summary.json", self.info)
                if self.store:
                    self.emit("progress_table", self.store.export_progress())
                    if self.store.progress_export_warning:
                        self.emit("log", self.store.progress_export_warning)
            except Exception as exc:
                self.emit("error", "최종 보고서 저장 오류: " + str(exc))
            finally:
                if self.store:
                    self.store.close()
            self.state("FINISHED")
            self.done.set()

"""Field configuration. Never invent measured dimensions or final RF gains."""

from __future__ import annotations

from dataclasses import asdict
import copy
import math

from .core import Config
from .paths import DEMO_BLOCKS

VERSION = "4.0.0-NR2048"
COORDINATES = "origin=front-right; +x=left; +y=back; +z=up"
HEADINGS = "0=back(+y), 90=left(+x), 180=front(-y), 270=right(-x)"


def _number(v, name, minimum=None, maximum=None):
    if v is None or isinstance(v, bool):
        raise ValueError(f"{name}: 현장에서 확인한 값을 입력하세요.")
    try:
        x = float(v)
    except (ValueError, TypeError):
        raise ValueError(f"{name}: 숫자가 필요합니다.") from None
    if (
        not math.isfinite(x)
        or (minimum is not None and x < minimum)
        or (maximum is not None and x > maximum)
    ):
        raise ValueError(f"{name}: 유효 범위 오류 ({minimum}~{maximum})")
    return x


def capacity_for_block(block):
    return 1 if block in (*DEMO_BLOCKS, "S02", "S03", "S04", "B00", "B01", "B02", "B03") else 3


def validate_settings(settings, simulate=False, block=None):
    d = copy.deepcopy(settings)
    if d.get("schema_version") != 3:
        raise ValueError("field_settings.json schema_version=3이 필요합니다.")
    r, s, w = d["rf"], d["site"], d["workflow"]
    # Fixed experiment values requested by the operator, including older settings files.
    s.update(
        width_m=2.5,
        depth_m=2.5,
        zone_capacity={f"Z{k}": capacity_for_block(block) for k in range(1, 10)},
    )
    w["auto_approved_rows"] = False
    for key in ("center_frequency", "tx_gain", "rx_gain"):
        _number(r.get(key), key)
    cfg = Config(**r, seconds=2.0 if block in DEMO_BLOCKS else 8.0,
                 stabilize_s=2.0 if block in DEMO_BLOCKS else 3.0, simulate=simulate, offline_csi=True)
    cfg.validate()
    # This product is the reviewed 2.4 GHz experiment, not a generic RF transmitter.
    # This guard is a project limit, NOT a determination of regulatory compliance.
    if not 2410_000_000 <= cfg.center_frequency <= 2473_000_000:
        raise ValueError(
            "이 프로젝트의 소프트웨어 중심주파수 허용범위는 2410~2473MHz입니다. "
            "2400/2500MHz 자동 송신 금지. 범위 안이어도 송신 허용/출력/대역외 방사는 별도 확인해야 합니다."
        )
    for key in ("width_m", "depth_m"):
        s[key] = _number(s.get(key), key, 0.1, 100)
    # Installation information is optional metadata, not a prerequisite for IQ/CSI.
    # If a real coordinate is supplied, validate it without inventing missing values.
    for key in ("tx_xyz_m", "rx_xyz_m"):
        xyz = s.get(key)
        if xyz is None or xyz == [None, None, None] or xyz == []:
            s[key] = None
            continue
        if not isinstance(xyz, (list, tuple)) or len(xyz) != 3:
            raise ValueError(
                f"{key}: 선택적으로 입력할 때는 [x,y,z] 3개 값이 필요합니다."
            )
        xyz = [_number(v, key) for v in xyz]
        if xyz[2] <= 0:
            raise ValueError(f"{key}: 실제 안테나 높이 z는 0보다 커야 합니다.")
        if xyz[1] > 0:
            raise ValueError(f"{key}: 앞쪽 배치의 실제 위치라면 y<=0이어야 합니다.")
        s[key] = xyz
    if s["tx_xyz_m"] is not None and s["rx_xyz_m"] is not None:
        if math.dist(s["tx_xyz_m"], s["rx_xyz_m"]) < 1e-6:
            raise ValueError(
                "Tx/Rx 좌표가 동일합니다. 입력된 실제 설치 좌표를 확인하세요."
            )
    for key in (
        "tx_cable_description",
        "rx_cable_description",
        "antenna_description",
        "antenna_polarization",
    ):
        s[key] = str(s.get(key) or "").strip()
    s["min_person_spacing_m"] = _number(
        s.get("min_person_spacing_m"), "최소 사람 간격", 0.1, 3
    )
    caps = s.get("zone_capacity", {})
    for z in range(1, 10):
        v = _number(caps.get(f"Z{z}"), f"Z{z} 최대 수용 인원", 0, 3)
        if v != int(v):
            raise ValueError("구역 수용 인원은 정수여야 합니다.")
        caps[f"Z{z}"] = int(v)
    p = s.get("participant_codes") or {"A": "A", "B": "B", "C": "C"}
    s["participant_codes"] = p
    if (
        set(p) != {"A", "B", "C"}
        or not all(str(v).strip() for v in p.values())
        or len(set(map(str, p.values()))) != 3
    ):
        raise ValueError("A/B/C에 서로 다른 익명 참여자 코드를 입력하세요.")
    if (
        s.get("coordinate_convention") != COORDINATES
        or s.get("heading_convention") != HEADINGS
    ):
        raise ValueError("이 버전의 좌표/방향 규약을 바꿀 수 없습니다.")
    w["leave_or_move_s"] = _number(w.get("leave_or_move_s"), "이동/퇴실 대기", 3, 300)
    w["idle_timeout_s"] = _number(w.get("idle_timeout_s"), "무입력 송신 중단", 30, 3600)
    w["warn_valid_fraction_below"] = _number(
        w.get("warn_valid_fraction_below"), "CSI 경고 비율", 0, 1
    )
    w["warn_host_gap_above_ms"] = _number(
        w.get("warn_host_gap_above_ms"), "시간 공백 경고", 1, 10000
    )
    if type(w.get("auto_approved_rows")) is not bool:
        raise ValueError("auto_approved_rows는 true/false여야 합니다.")
    return d, cfg


def simulation_settings(template):
    """Explicit demonstration values only. Never use these as real measured geometry."""
    d = copy.deepcopy(template)
    d["rf"].update(center_frequency=2425_000_000, tx_gain=-30.0, rx_gain=40.0)
    d["site"].update(
        width_m=2.5,
        depth_m=2.5,
        tx_xyz_m=[0.9, -0.4, 1.2],
        rx_xyz_m=[1.6, -0.4, 1.2],
        tx_cable_description="SIMULATED",
        rx_cable_description="SIMULATED",
        antenna_description="SIMULATED",
        environment_notes="SYNTHETIC EXAMPLE: no real room was measured",
        zone_capacity={f"Z{k}": 3 for k in range(1, 10)},
    )
    return d


def layout_exclusions(scenes, site):
    """Reject impossible patterns consistently in all blocks, retaining an audit trail."""
    bad = {}
    for s in scenes:
        errors = s.validate_layout(site)
        if s.excluded:
            errors.append("수집표에서 제외 지정: " + (s.reason or s.approval))
        if errors:
            bad.setdefault(tuple(sorted(s.zones)), set()).update(errors)
    return {
        s.scene_id: sorted(bad[tuple(sorted(s.zones))])
        for s in scenes
        if tuple(sorted(s.zones)) in bad
    }


def contract(settings, cfg, scenes, exclusions, source_hashes):
    from .scenarios import digest

    return {
        "version": VERSION,
        "mode": "SIMULATED" if cfg.simulate else "REAL_PLUTO",
        "rf": asdict(cfg),
        "site": settings["site"],
        "workflow": settings["workflow"],
        "schedule_core_sha256": digest([s.core() for s in scenes]),
        "exclusions": exclusions,
        "source_hashes": source_hashes,
        "window_seconds": int(cfg.seconds),
        "stabilize_seconds": int(cfg.stabilize_s),
        "movement_recording_seconds": 0,
        "pacing": "none",
        "ground_truth": "operator-confirmed plan, not sensor-measured position",
        "coordinate_convention": COORDINATES,
        "heading_convention": HEADINGS,
    }

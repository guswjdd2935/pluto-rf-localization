"""Read the user's Korean 3x3 workbook/CSV without changing the source file.

XLSX is parsed using the OOXML standard library reader below. Formulas are NOT
executed: schedule fields must be literal or have an Excel cached value.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, replace
from itertools import groupby
from pathlib import Path
import csv
import hashlib
import json
import math
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile

from .paths import BLIND_SCHEDULE, DEMO_ROUTES

HEADERS = [
    "장면 ID",
    "블록",
    "분할",
    "인원수",
    "구역 조합",
    "유형",
    "참여자",
    "계획 좌표 (x/W,y/D)·방향",
    "안정화 초",
    "기록 초",
    "배치 안전 승인",
    "수집 상태",
    "실제 버스트 N",
    "제외/재측정 사유",
    "구역별 인원수 Z1~Z9",
    "점유 비트 Z1~Z9",
]
NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
APPROVED = {"APPROVED", "승인", "안전확인", "YES", "Y", "TRUE"}
EXCLUDED = {"EXCLUDED", "REJECTED", "제외", "불가"}


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def xlsx_rows(
    path: Path, sheet_name="수집순서", require_formula_cache=True
) -> list[list[str]]:
    """Small read-only XLSX parser; shared/inline strings, cached formulas supported."""
    with zipfile.ZipFile(path) as z:
        if sum(x.file_size for x in z.infolist()) > 150_000_000:
            raise ValueError("Workbook is unexpectedly large (unpacked >150MB)")
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rel = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rels = {r.attrib["Id"]: r.attrib["Target"] for r in rel}
        sheets = {
            s.attrib["name"]: s.attrib[
                "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
            ]
            for s in wb.find("m:sheets", NS)
        }
        if sheet_name not in sheets:
            raise ValueError(f"'{sheet_name}' 탭 없음. 발견한 탭: {list(sheets)}")
        target = rels[sheets[sheet_name]]
        member = (
            target.lstrip("/")
            if target.startswith("/")
            else posixpath.normpath("xl/" + target)
        )
        if not member.startswith("xl/"):
            raise ValueError("Invalid workbook relationship")
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = [
                "".join(t.text or "" for t in si.iterfind(".//m:t", NS))
                for si in root.findall("m:si", NS)
            ]
        root = ET.fromstring(z.read(member))
        rows = []
        for r in root.findall(".//m:sheetData/m:row", NS):
            cells = {}
            for c in r.findall("m:c", NS):
                ref = re.match(r"([A-Z]+)", c.attrib.get("r", ""))
                if not ref:
                    raise ValueError("XLSX cell address missing")
                idx = 0
                for ch in ref[1]:
                    idx = idx * 26 + ord(ch) - 64
                typ = c.attrib.get("t")
                v = c.find("m:v", NS)
                if typ == "inlineStr":
                    val = "".join(t.text or "" for t in c.iterfind(".//m:t", NS))
                elif typ == "s":
                    val = shared[int(v.text)] if v is not None and v.text else ""
                elif typ == "e":
                    raise ValueError(
                        f"Excel error in {sheet_name}!{c.attrib['r']}: {v.text if v is not None else ''}"
                    )
                else:
                    val = v.text if v is not None and v.text is not None else ""
                if require_formula_cache and c.find("m:f", NS) is not None and not val:
                    raise ValueError(
                        f"수식 캐시가 비어 있음: {sheet_name}!{c.attrib['r']}. Excel에서 저장하거나 CSV로 저장하세요."
                    )
                cells[idx - 1] = val
            if cells:
                rows.append([cells.get(i, "") for i in range(max(cells) + 1)])
        return rows


@dataclass(frozen=True)
class Position:
    participant: str
    x_norm: float
    y_norm: float
    heading_deg: float
    zone: int


@dataclass(frozen=True)
class Scene:
    scene_id: str
    block: str
    split: str
    order: int
    people_count: int
    zones: tuple[int, ...]
    kind: str
    positions: tuple[Position, ...]
    stabilize_s: float
    duration_s: float
    approval: str
    source_status: str
    reason: str
    zone_counts: tuple[int, ...]
    occupancy: tuple[int, ...]
    source_row: int

    @property
    def excluded(self):
        return (
            self.approval.upper() in EXCLUDED or self.source_status.upper() in EXCLUDED
        )

    @property
    def approved(self):
        return self.approval.upper() in APPROVED

    def core(self):
        d = asdict(self)
        for k in ("approval", "source_status", "reason", "source_row"):
            d.pop(k)
        return d

    def validate_layout(self, layout: dict) -> list[str]:
        """Check metric placement, not merely occupancy; no guessed room dimensions."""
        errors = []
        w, d = layout.get("width_m"), layout.get("depth_m")
        if not w or not d or w <= 0 or d <= 0:
            return ["실측 width_m/depth_m를 입력하세요."]
        caps = layout.get("zone_capacity", {})
        for i, n in enumerate(self.zone_counts, 1):
            capacity = caps.get(f"Z{i}")
            if n and capacity is None:
                errors.append(f"Z{i} 최대 인원 미확정")
            elif n and n > int(capacity):
                errors.append(f"Z{i}: {n}명 > 허용 {capacity}명")
        for i, p in enumerate(self.positions):
            for q in self.positions[i + 1 :]:
                sep = math.hypot((p.x_norm - q.x_norm) * w, (p.y_norm - q.y_norm) * d)
                if sep < layout["min_person_spacing_m"]:
                    errors.append(
                        f"{p.participant}-{q.participant}: {sep:.2f}m < 안전 확인 기준 {layout['min_person_spacing_m']:.2f}m"
                    )
        return errors


def integer(value, name):
    f = float(str(value).strip())
    if not math.isfinite(f) or f != int(f):
        raise ValueError(f"{name}: 정수가 아님: {value}")
    return int(f)


def parse_scene(r: dict, row_no: int) -> Scene:
    sid = r["장면 ID"].strip()
    match = re.fullmatch(r"([SB]\d{2})_(\d{3})", sid)
    if not match:
        raise ValueError(f"행 {row_no}: 장면 ID 형식 오류: {sid}")
    block, order = match[1], int(match[2])
    if r["블록"].strip() != block:
        raise ValueError(f"{sid}: 장면 ID와 블록 불일치")
    split = r["분할"].strip().lower()
    expected = {
        "S01": "train",
        "S02": "train",
        "S03": "val",
        "S04": "test",
        "B00": "blind",
        "B01": "blind",
        "B02": "blind",
        "B03": "blind",
    }
    split = {
        "validation": "val",
        "valid": "val",
        "검증": "val",
        "학습": "train",
        "테스트": "test",
    }.get(split, split)
    if block not in expected or split != expected[block]:
        raise ValueError(
            f"{sid}: 분할 불일치. S01/S02=train, S03=val, S04=test, B00~B03=blind"
        )
    n = integer(r["인원수"], "인원수")
    zones_text = r["구역 조합"].strip()
    zones = tuple(int(x) for x in re.findall(r"Z([1-9])(?!\d)", zones_text))
    if not 0 <= n <= 3 or len(zones) != n:
        raise ValueError(f"{sid}: 인원수/구역 조합 불일치")
    if n and not re.fullmatch(r"Z[1-9](?:\+Z[1-9])*", zones_text):
        raise ValueError(f"{sid}: 구역 조합 형식 오류")
    if n == 0 and zones_text not in ("", "빈방", "empty"):
        raise ValueError(f"{sid}: 0명인데 구역 조합이 있음")
    persons = tuple(x.strip() for x in r["참여자"].split("/") if x.strip())
    if (
        len(persons) != n
        or len(set(persons)) != n
        or any(x not in "ABC" or len(x) != 1 for x in persons)
    ):
        raise ValueError(f"{sid}: 참여자 형식/중복 오류")
    coord_text = r["계획 좌표 (x/W,y/D)·방향"].strip()
    pattern = re.compile(
        r"([ABC])\s*:\s*\(\s*([0-9.]+)\s*W\s*,\s*([0-9.]+)\s*D\s*\)\s*,\s*([0-9.]+)\s*°"
    )
    matches = list(pattern.finditer(coord_text))
    if pattern.sub("", coord_text).strip():
        raise ValueError(f"{sid}: 해석할 수 없는 좌표 표기: {coord_text}")
    if len(matches) != n or tuple(m[1] for m in matches) != persons:
        raise ValueError(f"{sid}: 좌표의 참여자 순서와 참여자 열 불일치")
    positions = []
    for m, z in zip(matches, zones):
        x, y, hd = float(m[2]), float(m[3]), float(m[4])
        if not (0 < x < 1 and 0 < y < 1 and hd in (0, 90, 180, 270)):
            raise ValueError(f"{sid}: 좌표/방향 범위 오류")
        if (
            min(abs(x - k / 3) for k in (1, 2)) < 1e-7
            or min(abs(y - k / 3) for k in (1, 2)) < 1e-7
        ):
            raise ValueError(f"{sid}: 구역 경계 위 좌표는 허용하지 않음")
        actual_z = int(y * 3) * 3 + int(x * 3) + 1
        if actual_z != z:
            raise ValueError(f"{sid}: {m[1]} 좌표는 Z{actual_z}, 표의 구역은 Z{z}")
        positions.append(Position(m[1], x, y, hd, z))
    counts = tuple(
        integer(t, "구역별 인원수") for t in r["구역별 인원수 Z1~Z9"].split(",")
    )
    computed = tuple(zones.count(i) for i in range(1, 10))
    if counts != computed:
        raise ValueError(f"{sid}: 구역별 인원수 정답 불일치")
    bits = r["점유 비트 Z1~Z9"].strip()
    # Excel may store a nine-digit binary-looking string as a number and drop leading zeros.
    if re.fullmatch(r"[01]{1,9}(?:\.0)?", bits):
        bits = bits.split(".")[0].zfill(9)
    occ = tuple(int(c > 0) for c in counts)
    if bits != "".join(map(str, occ)):
        raise ValueError(f"{sid}: 점유 비트 정답 불일치")
    stable, duration = float(r["안정화 초"]), float(r["기록 초"])
    if stable != 3.0 or duration != 8.0:
        raise ValueError(f"{sid}: 합의된 정적 규격(안정화 3초/기록 8초)과 다름")
    return Scene(
        sid,
        block,
        split,
        order,
        n,
        zones,
        r["유형"],
        tuple(positions),
        stable,
        duration,
        r["배치 안전 승인"].strip(),
        r["수집 상태"].strip(),
        r["제외/재측정 사유"].strip(),
        counts,
        occ,
        row_no,
    )


def load_demo_rows(rows):
    originals, _ = load_schedule(BLIND_SCHEDULE)
    sources = {s.scene_id: s for s in originals}
    scenes, references = [], {}
    for (block, index), group in groupby(rows, lambda r: (r["demo"], int(r["point"]))):
        group = list(group)
        first = group[0]
        source = sources[first["scene_id"]]
        by_person = {p.participant: p for p in source.positions}
        positions = []
        if len(group) != max(1, source.people_count) or source.block != first["block"]:
            raise ValueError(f"{block}/{index}: 원본 장면의 인원 또는 블록 불일치")
        for row in group:
            if (row["scene_id"] != source.scene_id or row["block"] != source.block
                    or int(row["people_count"]) != source.people_count):
                raise ValueError(f"{block}/{index}: 한 포인트에 서로 다른 장면")
            if not source.people_count:
                if any(row[k] for k in ("orig_participant", "demo_person", "zone", "x_m", "y_m", "heading_deg")):
                    raise ValueError(f"{block}/{index}: 빈 방에 배치 정보가 있습니다.")
                continue
            p = by_person.pop(row["orig_participant"])
            person = row["demo_person"]
            if (person not in ("A","B","C") or any(pos.participant==person for pos in positions)
                    or int(row["zone"]) != p.zone or float(row["heading_deg"]) != p.heading_deg
                    or abs(float(row["x_m"])-2.5*p.x_norm) > .00025
                    or abs(float(row["y_m"])-2.5*p.y_norm) > .00025):
                raise ValueError(f"{block}/{index}: 참여자·좌표·방향과 원본 계획 불일치")
            positions.append(replace(p, participant=person))
        scene_id = f"{block}_{index:03d}"
        scenes.append(replace(source, scene_id=scene_id, block=block, order=index,
                              positions=tuple(positions), zones=tuple(p.zone for p in positions),
                              kind="demo_static_waypoint", stabilize_s=2.0, duration_s=2.0))
        references[scene_id] = source.scene_id
    if not scenes or scenes[0].block not in DEMO_ROUTES:
        raise ValueError("알 수 없는 데모 수집표입니다.")
    schedule = DEMO_ROUTES[scenes[0].block].schedule
    expected = [(block, i) for block, route in DEMO_ROUTES.items() if route.schedule == schedule
                for i in range(1, route.points + 1)]
    if [(s.block, s.order) for s in scenes] != expected:
        raise ValueError("데모 수집표의 경로별 포인트 개수와 순서를 확인하세요.")
    return scenes, references


def load_schedule(path: str | Path) -> tuple[list[Scene], dict]:
    path = Path(path)
    site = {"width_m": None, "depth_m": None, "zone_capacity": {}}
    if path.suffix.lower() == ".xlsx":
        rows = xlsx_rows(path)
        for sheet in ("요약", "좌표"):
            try:
                extra = xlsx_rows(path, sheet, require_formula_cache=False)
            except ValueError as exc:
                if "탭 없음" in str(exc):
                    continue
                raise
            if sheet == "요약":
                for rr in extra:
                    if len(rr) > 1 and rr[1].strip():
                        for label, key in (
                            ("실측 가로 W [m]", "width_m"),
                            ("실측 세로 D [m]", "depth_m"),
                        ):
                            if rr[0].strip() == label:
                                site[key] = float(rr[1])
            else:
                header = next(
                    (rr for rr in extra if "최대 인원(현장)" in rr and "구역" in rr),
                    None,
                )
                if header:
                    idx = header.index("최대 인원(현장)")
                    for rr in extra:
                        if (
                            len(rr) > idx
                            and re.fullmatch("Z[1-9]", rr[0])
                            and rr[idx].strip()
                        ):
                            site["zone_capacity"][rr[0]] = integer(rr[idx], "최대 인원")
    elif path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
    else:
        raise ValueError(".xlsx 또는 UTF-8 CSV를 선택하세요.")
    header_i = next(
        (i for i, row in enumerate(rows[:30]) if "장면 ID" in row and "블록" in row),
        None,
    )
    demo_sources = {}
    if rows and "demo" in rows[0] and "point" in rows[0]:
        scenes, demo_sources = load_demo_rows(dict(zip(rows[0], r)) for r in rows[1:] if r)
    elif header_i is None:
        raise ValueError("수집순서 헤더를 찾지 못했습니다.")
    else:
        headers = [h.strip() for h in rows[header_i]]
        if len(set(headers)) != len(headers) or not set(HEADERS).issubset(headers):
            raise ValueError(f"필수 열 누락 또는 중복: {set(HEADERS)-set(headers)}")
        scenes = []
        for i, row in enumerate(rows[header_i + 1 :], header_i + 2):
            r = {h: (row[j] if j < len(row) else "") for j, h in enumerate(headers)}
            if r["장면 ID"].strip():
                scenes.append(parse_scene(r, i))
    if not scenes:
        raise ValueError("수집 장면이 없습니다.")
    ids = [s.scene_id for s in scenes]
    if len(set(ids)) != len(ids):
        raise ValueError("중복 장면 ID")
    # Preserve workbook row order; never randomize or regenerate coordinates.
    for b in sorted({s.block for s in scenes}):
        orders = [s.order for s in scenes if s.block == b]
        if orders != sorted(orders) or len(set(orders)) != len(orders):
            raise ValueError(f"{b}: 엑셀 순서/장면 ID 순서 불일치")
    # Safety-based pattern exclusions must be applied identically across blocks.
    by_pattern = {}
    for s in scenes:
        by_pattern.setdefault(tuple(sorted(s.zones)), []).append(s)
    for z, group in by_pattern.items():
        if any(s.excluded for s in group) and not all(s.excluded for s in group):
            raise ValueError(
                f"구역 조합 {z}: 일부 블록만 제외됨. 불가능한 배치는 모든 블록에서 제외하세요."
            )
    report = {
        "source": str(path.resolve()),
        "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "schedule_core_sha256": digest([s.core() for s in scenes]),
        "site_from_workbook": site,
        "total": len(scenes),
        "excluded": sum(s.excluded for s in scenes),
        "approved_in_source": sum(s.approved for s in scenes),
        "by_block": {
            b: {
                str(n): sum(s.block == b and s.people_count == n for s in scenes)
                for n in range(4)
            }
            for b in sorted({s.block for s in scenes})
        },
        "coordinate_convention": "origin=front-right; +x=left; +y=back; Z1 front-right, Z9 back-left",
    }
    if demo_sources:
        report["source_scenes"] = demo_sources
    return scenes, report

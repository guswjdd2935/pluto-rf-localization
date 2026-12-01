"""Command-line entry point for collection, simulation, and saved CSI inspection."""

from __future__ import annotations

from pathlib import Path
import argparse
import json
import queue

from .config import simulation_settings
from .engine import Collector
from .paths import SETTINGS_FILE, DEFAULT_SCHEDULE, BLIND_SCHEDULE, DATASET_DIR, DEMO_ROUTES, DEMO_OUTPUT
from .scenarios import load_schedule


def headless_demo(args, settings):
    import signal

    d = simulation_settings(settings)
    d["workflow"]["leave_or_move_s"] = 3
    d["workflow"]["auto_approved_rows"] = False
    route = args.blind_route or args.demo_route
    only = None if route else args.only or "S01_001"
    block = args.block if route else only.split("_")[0]
    tag = (DEMO_ROUTES[block].campaign + "_SIMULATED" if args.demo_route
           else "BLIND_SIMULATED" if args.blind_route else "SIMULATED")
    engine = Collector(
        d,
        args.schedule,
        args.output / tag,
        block,
        simulate=True,
        exclusions_approved=True,
        only_scene=only,
        blind_route=args.blind_route,
        people_count=args.people if args.blind_route else None,
        route_index=args.route_index,
    )
    old = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda a, b: engine.stop.set())
    engine.start()
    try:
        while not engine.done.wait(0.05):
            try:
                while True:
                    k, v = engine.events.get_nowait()
                    if k == "state":
                        print(k, v, flush=True)
                        if v == "PREFLIGHT":
                            engine.command("approve_signal", reason="SIMULATION ONLY")
                        elif v in {"SCENE_READY", "ROUTE_READY"}:
                            engine.command("ready", layout_and_labels_confirmed=True)
                        elif v == "REVIEW":
                            engine.command(
                                "accept",
                                labels_confirmed=True,
                                reason="SIMULATION ONLY",
                            )
                    elif k in ("error", "log", "review"):
                        print(k, str(v)[:1000], flush=True)
            except queue.Empty:
                pass
        engine.thread.join()
        print(json.dumps(engine.info, ensure_ascii=False, indent=2, default=str))
        return 1 if engine.info.get("status") == "ERROR" else 0
    finally:
        signal.signal(signal.SIGINT, old)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    p.add_argument("--settings", type=Path, default=SETTINGS_FILE)
    p.add_argument("--output", type=Path)
    p.add_argument("--demo-route", type=int, nargs="?", const=1, choices=range(1, len(DEMO_ROUTES) + 1),
                   help="촬영 데모 1~5(20포인트), 6 입장·7 퇴장(각 10포인트), 안정화 2초·기록 2초")
    p.add_argument(
        "--block",
        default="S01",
        choices=["S01", "S02", "S03", "S04", "B00", "B01", "B02", "B03"],
    )
    p.add_argument(
        "--blind-route",
        action="store_true",
        help="블라인드 10지점 경로: 한 번 승인 후 연속 정적 수집",
    )
    p.add_argument(
        "--route-index",
        type=int,
        choices=[1, 2, 3, 4],
        default=1,
        help="블라인드 시나리오 경로 번호",
    )
    p.add_argument("--only", help="한 장면만 재수집: 예 S01_001")
    p.add_argument(
        "--people", type=int, choices=[0, 1, 2, 3], help="선택 인원수의 장면만 수집"
    )
    p.add_argument("--simulate", action="store_true")
    p.add_argument("--live-ofdm", action="store_true", help="Show live Pluto OFDM without saving")
    p.add_argument(
        "--headless-sim", action="store_true", help="장비 미사용 통합 데모; 단일 장면"
    )
    p.add_argument("--validate", action="store_true", help="장비 미접속 시나리오 검사")
    p.add_argument(
        "--view-csi",
        action="store_true",
        help="Open saved CSI without connecting to the radio",
    )
    a = p.parse_args(argv)
    if a.live_ofdm:
        if a.simulate or a.headless_sim or a.validate or a.view_csi:
            p.error("--live-ofdm requires a real Pluto and runs independently of collection")
        from .live import show_live

        return show_live(json.loads(a.settings.read_text("utf-8-sig")))
    a.output = a.output or (DEMO_OUTPUT if a.demo_route else DATASET_DIR)
    if a.demo_route:
        if a.blind_route or a.only or a.people is not None:
            p.error("데모 수집은 선택한 시나리오의 전체 포인트를 순서대로 사용합니다.")
        a.block = f"DEMO_{a.demo_route}"
        a.schedule = DEMO_ROUTES[a.block].schedule
    if a.view_csi:
        from .viewer import main as view_saved_csi

        return view_saved_csi(["--dataset", str(a.output)])
    if a.blind_route:
        if a.only:
            p.error("블라인드 경로에서는 --only를 사용할 수 없습니다.")
        a.schedule = BLIND_SCHEDULE
        if a.people is None:
            a.people = int(a.block[1:]) if a.block.startswith("B") else 1
        a.block = f"B{a.people:02d}"
    if a.validate:
        scenes, r = load_schedule(a.schedule)
        print(json.dumps(r, ensure_ascii=False, indent=2))
        return 0
    settings = json.loads(a.settings.read_text("utf-8-sig"))
    if a.headless_sim:
        return headless_demo(a, settings)
    import tkinter as tk
    from .gui import App

    root = tk.Tk()
    App(root, a)
    root.mainloop()
    return 0

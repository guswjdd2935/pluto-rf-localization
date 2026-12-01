#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""3x3 scenario collection. Default is GUI; never transmit on startup.

Real operation requires filled field settings and explicit RF authorization.
--simulate uses synthetic data. --headless-sim is demonstration-only.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import copy
import json
import math
import queue
import sys

import numpy as np

from .config import (
    validate_settings,
    simulation_settings,
    layout_exclusions,
    VERSION,
    capacity_for_block,
)
from .core import atomic_json
from .engine import Collector
from .paths import COLLECTION_DIR, BLIND_SCHEDULE, DEFAULT_SCHEDULE, MINIMAL_SCHEDULE, DEMO_BLOCKS, DEMO_ROUTES
from .scenarios import load_schedule
from .storage import utcnow


def num(value, dec=2):
    try:
        return f"{float(value):.{dec}f}" if np.isfinite(float(value)) else "—"
    except (ValueError, TypeError):
        return "—"


class App:
    def __init__(self, root, args):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        self.tk, self.ttk = tk, ttk
        self.root, self.args = root, args
        self.demo = bool(getattr(args, "demo_route", None))
        self.timing_text = "안정화 2초 → 정적 수집 2초" if self.demo else "안정화 3초 → 정적 수집 8초"
        self.template = json.loads(args.settings.read_text("utf-8-sig"))
        self.session = None
        self.finished = True
        self.close_after = False
        self.phase = "READY"
        self.last_probe = None
        self.review = None
        self.current_scene = None
        self.last_monitor = None
        self.fields = {}
        self.edit_widgets = []
        self.sources = []
        self.site_for_display = None
        root.title("RF 3×3 시나리오 수집 v" + VERSION)
        root.geometry(
            f"{min(1460,root.winfo_screenwidth()-50)}x{min(980,root.winfo_screenheight()-60)}"
        )
        root.minsize(1000, 680)
        self.sim = tk.BooleanVar(value=args.simulate)
        self.blind = tk.BooleanVar(value=getattr(args, "blind_route", False))
        self.route_index = tk.StringVar(value=str(getattr(args, "route_index", 1)))
        self.normal_selection = None
        self.block = tk.StringVar(value=args.block)
        self.people = tk.StringVar(
            value="전체" if getattr(args, "people", None) is None else str(args.people)
        )
        self.only = tk.StringVar(value=args.only or "")
        self.path = tk.StringVar(value=str(args.schedule))
        self.output = tk.StringVar(value=str(args.output))
        self.auto = tk.BooleanVar(value=self.template["workflow"]["auto_approved_rows"])
        self.wide = tk.BooleanVar(value=False)
        self.showref = tk.BooleanVar(value=True)
        self.banner = tk.StringVar()
        self.status = tk.StringVar(
            value="시나리오/현장 설정을 확인하세요. 시작 전에는 장비 미접속·미송신입니다."
        )
        self.progress_text = tk.StringVar(
            value=self.timing_text
        )
        self.qtext = tk.StringVar(value="스펙트럼·OFDM 진단과 정답 확인은 별개입니다.")
        self.countdown = tk.StringVar(value="대기")
        self.scene_text = tk.StringVar(value="장면을 선택하거나 수집을 시작하세요.")
        self.route_plan_text = tk.StringVar(value="")
        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Label(
            top, text="RF 3×3 · 데모 시나리오 수집" if self.demo else "RF 3×3 · 엑셀 시나리오 자동 수집", font=("맑은 고딕", 17, "bold")
        ).pack(side="left")
        self.simwidget = ttk.Checkbutton(
            top,
            text="시뮬레이션 (장비 미사용)",
            variable=self.sim,
            command=self.mode_banner,
        )
        self.simwidget.pack(side="right")
        self.edit_widgets.append(self.simwidget)
        blindwidget = ttk.Checkbutton(
            top,
            text="블라인드 경로 · 승인 1회 → 10지점",
            variable=self.blind,
            command=self.collection_mode_changed,
        )
        if not self.demo:
            blindwidget.pack(side="right", padx=8)
        self.edit_widgets.append(blindwidget)
        routewidget = ttk.Combobox(
            top,
            textvariable=self.route_index,
            values=["1", "2", "3", "4"],
            width=3,
            state="readonly",
        )
        if not self.demo:
            routewidget.pack(side="right")
        routewidget.bind(
            "<<ComboboxSelected>>", lambda e: (self.mode_banner(), self.load_plan())
        )
        self.edit_widgets.append(routewidget)
        if not self.demo:
            ttk.Label(top, text="경로 번호").pack(side="right", padx=3)
        ttk.Label(root, textvariable=self.banner, font=("맑은 고딕", 11, "bold")).pack(
            fill="x", padx=12
        )
        toolbar = ttk.Frame(root, padding=(10, 6))
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="데모 선택" if self.demo else "블록").pack(side="left")
        cb = ttk.Combobox(
            toolbar,
            textvariable=None if self.demo else self.block,
            values=[route.label for route in DEMO_ROUTES.values()] if self.demo else ["S01", "S02", "S03", "S04"],
            width=16 if self.demo else 9,
            state="readonly",
        )
        if self.demo:
            cb.current(DEMO_BLOCKS.index(self.block.get()))
        cb.pack(side="left", padx=5)
        cb.bind("<<ComboboxSelected>>", self.change_block)
        self.edit_widgets.append(cb)
        self.blockwidget = cb
        if not self.demo:
            ttk.Label(toolbar, text="인원수").pack(side="left")
        pc = ttk.Combobox(
            toolbar,
            textvariable=self.people,
            values=["전체", "0", "1", "2", "3"],
            width=4,
            state="readonly",
        )
        if not self.demo:
            pc.pack(side="left", padx=4)
        pc.bind("<<ComboboxSelected>>", self.change_people)
        self.edit_widgets.append(pc)
        self.peoplewidget = pc
        self.startbtn = ttk.Button(
            toolbar, text="1. 연결·신호 점검 / 재개", command=self.start
        )
        self.startbtn.pack(side="left", padx=4)
        self.signalbtn = ttk.Button(
            toolbar,
            text="2. 신호 검토 승인",
            command=self.approve_or_capture,
            state="disabled",
        )
        self.signalbtn.pack(side="left", padx=4)
        self.recheckbtn = ttk.Button(
            toolbar,
            text="신호 재점검",
            command=lambda: self.send("recheck"),
            state="disabled",
        )
        self.recheckbtn.pack(side="left", padx=4)
        ttk.Button(toolbar, text="참여자 큰 안내창", command=self.guide_window).pack(
            side="left", padx=4
        )
        self.stopafter = ttk.Button(
            toolbar,
            text="현재 장면 후 종료",
            command=self.request_after,
            state="disabled",
        )
        self.stopafter.pack(side="right", padx=4)
        self.stopbtn = ttk.Button(
            toolbar, text="중단 / TX 종료", command=self.stop, state="disabled"
        )
        self.stopbtn.pack(side="right", padx=4)
        ttk.Label(
            root,
            textvariable=self.status,
            font=("맑은 고딕", 11, "bold"),
            wraplength=1400,
        ).pack(fill="x", padx=12, pady=3)
        nb = ttk.Notebook(root)
        nb.pack(fill="both", expand=True, padx=10, pady=5)
        self.nb = nb
        self.collect_tab = ttk.Frame(nb)
        self.setup_tab = ttk.Frame(nb)
        self.plan_tab = ttk.Frame(nb)
        nb.add(self.collect_tab, text="수집 / 실시간 신호")
        nb.add(self.setup_tab, text="현장·RF 설정")
        nb.add(self.plan_tab, text="시나리오 / 진행표")
        body = ttk.Frame(self.collect_tab)
        body.pack(fill="both", expand=True)
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=2, uniform="signal_columns")
        body.columnconfigure(1, weight=3, uniform="signal_columns")
        left = ttk.Frame(body, padding=8)
        right = ttk.Frame(body, padding=6)
        left.grid(row=0, column=0, sticky="nsew")
        right.grid(row=0, column=1, sticky="nsew")
        # Allocate both panels from available space, not Text/Matplotlib requested sizes.
        left.grid_propagate(False)
        right.grid_propagate(False)
        ttk.Label(
            left,
            textvariable=self.scene_text,
            font=("맑은 고딕", 12, "bold"),
            wraplength=510,
        ).pack(fill="x")
        self.board = tk.Canvas(
            left, width=440, height=340, background="white", highlightthickness=0
        )
        self.board.pack(fill="both", expand=True, pady=5)
        self.details = tk.Text(
            left, width=1, height=5, wrap="word", font=("맑은 고딕", 11)
        )
        self.details.pack(fill="x")
        ttk.Label(
            left, textvariable=self.countdown, font=("맑은 고딕", 22, "bold")
        ).pack(pady=3)
        self.recordbtn = ttk.Button(
            left,
            text="3. 경로 전체 수집 승인" if self.demo else "3. 이번 장면 수집 승인 → 8초 기록",
            command=self.ready,
            state="disabled",
        )
        self.recordbtn.pack(fill="x", pady=5)
        action = ttk.Frame(left)
        action.pack(fill="x")
        self.acceptbtn = ttk.Button(
            action, text="정답 확인·채택 / 다음", command=self.accept, state="disabled"
        )
        self.acceptbtn.pack(side="left", padx=3)
        self.retrybtn = ttk.Button(
            action,
            text="같은 장면 재수집",
            command=lambda: self.send("retry"),
            state="disabled",
        )
        self.retrybtn.pack(side="left", padx=3)
        self.deferbtn = ttk.Button(
            action,
            text="보류 / 다음",
            command=lambda: self.send("defer"),
            state="disabled",
        )
        self.deferbtn.pack(side="left", padx=3)
        ttk.Label(left, textvariable=self.progress_text, wraplength=510).pack(
            fill="x", pady=5
        )
        ttk.Label(
            right,
            text="기준선: DDS 비활성 + 0 샘플 DMA (완전 RF OFF 아님)",
            font=("맑은 고딕", 10, "bold"),
        ).pack(fill="x")
        opt = ttk.Frame(right)
        opt.pack(fill="x")
        ttk.Checkbutton(
            opt,
            text="±20MHz 축 (±15.36 밖 미측정)",
            variable=self.wide,
            command=self.axis_range,
        ).pack(side="left")
        ttk.Checkbutton(
            opt,
            text="디지털 TX 기준 모양",
            variable=self.showref,
            command=self.axis_range,
        ).pack(side="left")
        fig = Figure(figsize=(7, 3.4), dpi=100)
        self.ax = fig.add_subplot(111)
        (self.loff,) = self.ax.plot(
            [], [], ":", lw=1.2, label="RX zero-baseband reference"
        )
        (self.lon,) = self.ax.plot([], [], lw=1.4, label="RX OFDM rolling mean")
        (self.lref,) = self.ax.plot(
            [], [], "--", lw=1, label="Digital TX shape (level aligned)"
        )
        for x in (-9.54, 9.54):
            self.ax.axvline(x, linestyle="-.", lw=0.7, alpha=0.5)
        self.ax.set(
            xlabel="Baseband frequency (MHz)",
            ylabel="PSD (dB re 1 code²/Hz)",
            title="Measured RX comparison (not dBm)",
            xlim=(-15.36, 15.36),
            ylim=(-100, 0),
        )
        self.ax.grid(alpha=0.2)
        self.ax.legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        self.canvas = FigureCanvasTkAgg(fig, master=right)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.shades = []
        fig2 = Figure(figsize=(7, 2.0), dpi=100)
        self.ax2 = fig2.add_subplot(111)
        (self.lcsi,) = self.ax2.plot([], [])
        self.ax2.set(
            xlabel="Signed subcarrier index",
            ylabel="|H|",
            title="Latest inspected CSI",
            xlim=(-650, 650),
            ylim=(0, 1),
        )
        self.ax2.grid(alpha=0.2)
        fig2.tight_layout()
        self.canvas2 = FigureCanvasTkAgg(fig2, master=right)
        self.canvas2.get_tk_widget().pack(fill="both", expand=True)
        ttk.Label(right, textvariable=self.qtext, wraplength=760).pack(fill="x", pady=5)
        # Grid keeps decision buttons/quality labels visible on shorter laptop screens.
        left_children = left.winfo_children()
        for child in left_children:
            child.pack_forget()
        for i, child in enumerate(left_children):
            child.grid(row=i, column=0, sticky="nsew", pady=3)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        self.board.bind(
            "<Configure>",
            lambda e: (
                self.draw_board(self.board, self.current_scene)
                if self.current_scene
                else None
            ),
        )
        right_children = right.winfo_children()
        for child in right_children:
            child.pack_forget()
        for i, child in enumerate(right_children):
            child.grid(row=i, column=0, sticky="nsew", pady=2)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(2, weight=2)
        right.rowconfigure(3, weight=1)
        self.build_setup()
        self.build_plan()
        self.log = tk.Text(root, height=4, wrap="word", font=("Consolas", 9))
        self.log.pack(side="bottom", before=nb, fill="x", padx=10, pady=(2, 8))
        if self.blind.get():
            self.collection_mode_changed()
        self.mode_banner()
        self.load_plan()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(200, self.tick)

    def mode_banner(self):
        self.banner.set(
            "SIMULATED · 합성 신호 / 실제 장비 미사용 / 공간 2.5×2.5m"
            if self.sim.get()
            else f"REAL PLUTO · 중심주파수·TX/RX gain 설정 가능 / 2.5×2.5m / {self.block.get()} 칸당 {capacity_for_block(self.block.get())}명"
        )
        if self.demo:
            route = DEMO_ROUTES[self.block.get()]
            self.banner.set(self.banner.get() + f" · {route.label} · 승인 1회 → {route.points}포인트 · {self.timing_text}")
        elif self.blind.get():
            self.banner.set(
                self.banner.get()
                + f" · BLIND 경로 {self.route_index.get()}/4 / 승인 1회 → 10지점 / 학습 제외"
            )

    def collection_mode_changed(self):
        if self.session and not self.session.done.is_set():
            return
        if self.blind.get():
            if self.block.get().startswith("S"):
                self.normal_selection = (
                    self.path.get(),
                    self.block.get(),
                    self.people.get(),
                )
            n = (
                int(self.people.get())
                if self.people.get() != "전체"
                else (
                    int(self.block.get()[1:]) if self.block.get().startswith("B") else 1
                )
            )
            self.blockwidget.configure(values=["B00", "B01", "B02", "B03"])
            self.peoplewidget.configure(values=["0", "1", "2", "3"])
            self.path.set(str(BLIND_SCHEDULE))
            self.people.set(str(n))
            self.block.set(f"B{n:02d}")
        else:
            self.blockwidget.configure(values=["S01", "S02", "S03", "S04"])
            self.peoplewidget.configure(values=["전체", "0", "1", "2", "3"])
            path, block, people = self.normal_selection or (
                str(DEFAULT_SCHEDULE),
                "S01",
                "전체",
            )
            self.path.set(path)
            self.block.set(block)
            self.people.set(people)
        self.only.set("")
        self.mode_banner()
        self.load_plan()

    def change_block(self, event=None):
        if self.demo:
            block = DEMO_BLOCKS[self.blockwidget.current()]
            self.block.set(block)
            self.path.set(str(DEMO_ROUTES[block].schedule))
        elif self.blind.get():
            self.people.set(str(int(self.block.get()[1:])))
        self.only.set("")
        self.mode_banner()
        self.load_plan()

    def field(self, parent, key, label, value, row, col=0, width=18):
        ttk = self.ttk
        tk = self.tk
        ttk.Label(parent, text=label).grid(
            row=row, column=col, sticky="w", padx=6, pady=3
        )
        v = tk.StringVar(value="" if value is None else str(value))
        self.fields[key] = v
        e = ttk.Entry(parent, textvariable=v, width=width)
        e.grid(row=row, column=col + 1, sticky="ew", padx=6, pady=3)
        self.edit_widgets.append(e)

    def build_setup(self):
        ttk = self.ttk
        f = ttk.Frame(self.setup_tab, padding=10)
        f.pack(fill="both", expand=True)
        filebar = ttk.Frame(f)
        filebar.pack(fill="x")
        ttk.Label(filebar, text="시나리오").grid(row=0, column=0, sticky="w")
        e = ttk.Entry(filebar, textvariable=self.path, width=95)
        e.grid(row=0, column=1, sticky="ew")
        self.edit_widgets.append(e)
        b = ttk.Button(filebar, text="xlsx / CSV 선택", command=self.choose_plan)
        b.grid(row=0, column=2, padx=5)
        self.edit_widgets.append(b)
        b = ttk.Button(filebar, text="120장면 단축표", command=self.choose_minimal_plan)
        b.grid(row=0, column=3, padx=5)
        self.edit_widgets.append(b)
        ttk.Label(filebar, text="결과 상위 폴더").grid(row=1, column=0, sticky="w")
        e = ttk.Entry(filebar, textvariable=self.output, width=95)
        e.grid(row=1, column=1, sticky="ew")
        self.edit_widgets.append(e)
        b = ttk.Button(filebar, text="폴더 선택", command=self.choose_output)
        b.grid(row=1, column=2, padx=5)
        self.edit_widgets.append(b)
        filebar.columnconfigure(1, weight=1)
        if self.demo:
            for widget in filebar.winfo_children():
                if isinstance(widget, (ttk.Button, ttk.Entry)):
                    self.edit_widgets.remove(widget)
                    widget.configure(state="readonly" if isinstance(widget, ttk.Entry) else "disabled")
        panels = ttk.Frame(f)
        panels.pack(fill="both", expand=True, pady=8)
        rf = ttk.LabelFrame(panels, text="RF: 실행 시작 전만 수정", padding=8)
        rf.grid(row=0, column=0, sticky="nsew", padx=5)
        site = ttk.LabelFrame(panels, text="측정 영역·구역 수용 인원", padding=8)
        site.grid(row=0, column=1, sticky="nsew", padx=5)
        r, s, w = self.template["rf"], self.template["site"], self.template["workflow"]
        self.field(rf, "uri", "Pluto 주소", r["uri"], 0, width=25)
        self.field(
            rf,
            "center_mhz",
            "중심주파수 MHz",
            r["center_frequency"] / 1e6 if r["center_frequency"] is not None else 2425,
            1,
        )
        self.field(rf, "tx_gain", "TX gain dB (dBm 아님)", r["tx_gain"], 2)
        self.field(rf, "rx_gain", "RX gain dB (Manual)", r["rx_gain"], 3)
        self.field(rf, "leave", "이동/퇴실 대기 초", w["leave_or_move_s"], 4)
        self.field(rf, "spacing", "최소 사람 간격 m", s["min_person_spacing_m"], 5)
        self.field(rf, "notes", "환경/설치 메모", s["environment_notes"], 6, width=30)
        ttk.Label(
            rf,
            text=f"중심주파수 입력 범위: 2410~2473MHz\n고정: Fs 30.72MS/s · RF BW 20MHz\nFFT2048 / CP160(0,7)·144(기타) / 1272 tones / QPSK 14심볼\n65536 complex samples/burst\n{self.timing_text} / 버스트 간 인위적 대기 없음",
            wraplength=390,
        ).grid(row=7, column=0, columnspan=2, sticky="w", pady=8)
        ttk.Label(
            rf, text="데모 승인 후 선택한 경로 전체 수집" if self.demo else "매 장면 수집 승인 후 기록 · 자동 수집/자동 다음 이동 없음"
        ).grid(row=8, column=0, columnspan=2, sticky="w")
        ttk.Label(site, text="측정 영역: 2.5 × 2.5 m (고정)").grid(
            row=0, column=0, columnspan=2, sticky="w", padx=6, pady=3
        )
        ttk.Label(
            site, text="Z1~Z9 수용인원: S01 각 3명 / S02~S04·블라인드 각 1명"
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=3)
        ttk.Label(
            site,
            text="공간·수용인원은 고정값을 사용합니다.\n"
            "Tx/Rx 설치 위치·케이블·안테나 정보는 선택적 메타데이터입니다.\n"
            "참여자 식별은 기존 엑셀의 A/B/C를 사용합니다.\n"
            "0° 뒤 / 90° 왼쪽 / 180° 앞 / 270° 오른쪽",
            wraplength=460,
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=8)
        panels.columnconfigure(0, weight=1)
        panels.columnconfigure(1, weight=1)
        buttons = ttk.Frame(f)
        buttons.pack(fill="x")
        b = ttk.Button(buttons, text="현장 설정 저장", command=self.save_settings)
        b.pack(side="left", padx=4)
        self.edit_widgets.append(b)
        b = ttk.Button(
            buttons, text="시나리오·수용인원 사전 검증", command=self.check_layout
        )
        b.pack(side="left", padx=4)
        self.edit_widgets.append(b)
        ttk.Button(buttons, text="저장 CSI 보기", command=self.open_csi_viewer).pack(
            side="left", padx=4
        )
        ttk.Label(buttons, text="2.5×2.5m 고정. S02부터 구역당 최대 1명.").pack(
            side="left", padx=8
        )

    def build_plan(self):
        t = self.ttk
        bar = t.Frame(self.plan_tab, padding=6)
        bar.pack(fill="x")
        t.Label(
            bar,
            text="원래 표의 순서·좌표를 유지합니다. 진행상태는 결과 폴더 progress.csv에 별도 저장합니다.",
        ).pack(side="left")
        t.Button(bar, text="표 다시 읽기", command=self.load_plan).pack(side="right")
        cols = ("id", "count", "zones", "persons", "approval", "status")
        self.tree = t.Treeview(self.plan_tab, columns=cols, show="headings", height=19)
        titles = ["장면", "인원", "구역", "참여자", "안전 승인", "진행"]
        for key, title, width in zip(cols, titles, [110, 60, 180, 90, 130, 200]):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, anchor="w")
        scroll = t.Scrollbar(self.plan_tab, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True, padx=6)
        self.tree.bind("<<TreeviewSelect>>", self.select_scene)
        onlybar = t.Frame(self.plan_tab, padding=6)
        if self.demo:
            return
        onlybar.pack(fill="x")
        t.Label(onlybar, text="단일 재수집 ID (비우면 블록 전체 재개)").pack(
            side="left"
        )
        e = t.Entry(onlybar, textvariable=self.only, width=18)
        e.pack(side="left", padx=5)
        self.edit_widgets.append(e)
        t.Button(
            onlybar,
            text="선택 ID 넣기",
            command=lambda: self.only.set(
                self.tree.selection()[0] if self.tree.selection() else ""
            ),
        ).pack(side="left")

    def read_settings(self):
        d = copy.deepcopy(self.template)
        if self.sim.get():
            d = simulation_settings(d)
            d["rf"]["center_frequency"] = round(
                float(self.fields["center_mhz"].get()) * 1e6
            )
            # Still use user workflow choices; demonstration geometry is explicit.
            d["workflow"]["auto_approved_rows"] = self.auto.get()
            d["workflow"]["leave_or_move_s"] = float(self.fields["leave"].get())
            return validate_settings(d, True, self.block.get())[0]
        g = lambda k: self.fields[k].get().strip()
        r, s, w = d["rf"], d["site"], d["workflow"]
        required = {
            "center_mhz": "중심주파수",
            "tx_gain": "TX gain",
            "rx_gain": "RX gain",
        }
        missing = [
            label
            for k, label in required.items()
            if not g(k) or all(not x.strip() for x in g(k).split(","))
        ]
        if missing:
            raise ValueError("현장 설정 입력 필요: " + ", ".join(missing))
        r.update(
            uri=g("uri"),
            center_frequency=round(float(g("center_mhz")) * 1e6),
            tx_gain=float(g("tx_gain")),
            rx_gain=float(g("rx_gain")),
        )
        s.update(
            width_m=2.5,
            depth_m=2.5,
            min_person_spacing_m=float(g("spacing")),
            environment_notes=g("notes"),
        )
        # Hidden installation fields stay as optional metadata in the settings file.
        # They are never filled with invented physical measurements.
        s["zone_capacity"] = {f"Z{k}": 3 for k in range(1, 10)}
        # Existing anonymous IDs remain supported; otherwise use the Excel A/B/C IDs.
        participants = s.get("participant_codes") or {"A": "A", "B": "B", "C": "C"}
        s["participant_codes"] = participants
        w.update(leave_or_move_s=float(g("leave")), auto_approved_rows=self.auto.get())
        return validate_settings(d, False, self.block.get())[0]

    def message_error(self, exc):
        from tkinter import messagebox

        messagebox.showerror("확인 필요", str(exc))

    def save_settings(self):
        from tkinter import messagebox

        try:
            if self.sim.get():
                raise ValueError(
                    "시뮬레이션 예시값을 실제 현장 설정 파일에 저장하지 않습니다."
                )
            d = self.read_settings()
            atomic_json(self.args.settings, d)
            self.template = d
            messagebox.showinfo("저장", str(self.args.settings))
        except Exception as exc:
            self.message_error(exc)

    def choose_plan(self):
        from tkinter import filedialog

        p = filedialog.askopenfilename(filetypes=[("Scenario", "*.xlsx *.csv")])
        if p:
            self.path.set(p)
            self.load_plan()

    def choose_minimal_plan(self):
        if self.session and not self.session.done.is_set():
            return
        if self.blind.get():
            self.blind.set(False)
            self.collection_mode_changed()
        self.path.set(str(MINIMAL_SCHEDULE))
        self.load_plan()

    def choose_output(self):
        from tkinter import filedialog

        p = filedialog.askdirectory()
        if p:
            self.output.set(p)

    def open_csi_viewer(self):
        import subprocess

        try:
            subprocess.Popen(
                [
                    sys.executable,
                    "-B",
                    str(COLLECTION_DIR / "run_collection.py"),
                    "--view-csi",
                    "--output",
                    self.output.get(),
                ],
                cwd=str(COLLECTION_DIR),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as exc:
            self.message_error(exc)

    def scene_visible(self, scene):
        return (
            scene.block == self.block.get()
            and (
                self.people.get() == "전체"
                or scene.people_count == int(self.people.get())
            )
            and (
                not self.blind.get()
                or (int(self.route_index.get()) - 1) * 10
                < scene.order
                <= int(self.route_index.get()) * 10
            )
        )

    def load_plan(self):
        if self.session and not self.session.done.is_set():
            return
        try:
            self.sources, self.plan_report = load_schedule(self.path.get())
            if self.demo:
                route = [s for s in self.sources if self.scene_visible(s)]
                self.route_plan_text.set("인원 순서   " + " → ".join(str(s.people_count) for s in route))
            elif self.blind.get():
                route = [s for s in self.sources if self.scene_visible(s)]
                lines = []
                for person in "ABC":
                    zones = [
                        next(
                            (p.zone for p in s.positions if p.participant == person),
                            None,
                        )
                        for s in route
                    ]
                    if zones and all(z is not None for z in zones):
                        lines.append(
                            person + ": " + " → ".join("Z" + str(z) for z in zones)
                        )
                self.route_plan_text.set(
                    "\n".join(lines) or "0명: 빈방 기준 10회 연속 기록"
                )
            else:
                self.route_plan_text.set("")
            for v in self.tree.get_children():
                self.tree.delete(v)
            for s in self.sources:
                if self.scene_visible(s):
                    self.tree.insert(
                        "",
                        "end",
                        iid=s.scene_id,
                        values=(
                            s.scene_id,
                            s.people_count,
                            "+".join("Z" + str(z) for z in s.zones) or "빈방",
                            "/".join(p.participant for p in s.positions),
                            s.approval,
                            "미수집",
                        ),
                    )
            first = next((s for s in self.sources if self.scene_visible(s)), None)
            if first:
                self.display_scene(asdict(first))
        except Exception as exc:
            self.message_error(exc)

    def change_people(self, event=None):
        self.only.set("")
        if self.blind.get():
            self.block.set(f"B{int(self.people.get()):02d}")
        self.mode_banner()
        self.load_plan()

    def check_layout(self):
        from tkinter import messagebox

        try:
            d = self.read_settings()
            scenes, report = load_schedule(self.path.get())
            exc = layout_exclusions(scenes, d["site"])
            text = f"총 {len(scenes)}장면 / 수집 가능 {len(scenes)-len(exc)} / 동일 패턴 전 블록 제외 {len(exc)}\n"
            text += "\n".join(f'{k}: {"; ".join(v)}' for k, v in list(exc.items())[:12])
            if len(exc) > 12:
                text += "\n(전체 제외 이유는 실행 폴더 exclusions.json에 저장)"
            messagebox.showinfo("검증", text)
        except Exception as exc:
            self.message_error(exc)

    def lock_edit(self, on):
        for w in self.edit_widgets:
            try:
                w.configure(
                    state=(
                        "disabled"
                        if on
                        else (
                            "readonly" if isinstance(w, self.ttk.Combobox) else "normal"
                        )
                    )
                )
            except Exception:
                pass
        self.startbtn.config(state="disabled" if on else "normal")

    def start(self):
        from tkinter import messagebox

        try:
            if self.session and not self.session.done.is_set():
                return
            d = self.read_settings()
            scenes, _ = load_schedule(self.path.get())
            excluded = layout_exclusions(scenes, d["site"])
            eligible = [
                s
                for s in scenes
                if self.scene_visible(s) and s.scene_id not in excluded
            ]
            text = (
                f"{self.block.get()} / 인원수 {self.people.get()} / 대상 {len(eligible)}장면.\n"
                "실제 준비 완료는 프로그램이 자동 감지하지 않습니다.\n"
                "기록 중에는 대상자 외 인원이 퇴실하고 정적 상태를 유지해야 합니다.\n"
                "TX는 장면 사이에도 계속 켜져 있으며 중단/블록 종료 시 정리합니다.\n"
            )
            if not self.sim.get():
                text += (
                    "\n실제 RF 송신을 시작합니다. 허용된 주파수·출력·대역외 방사 조건, "
                    "실제 TX0/RX0 포트·케이블·안테나 연결, 다른 SDR 프로그램 종료를 확인했나요?\n"
                    f"\nFC={d['rf']['center_frequency']/1e6:g} MHz, TX={d['rf']['tx_gain']:g} dB, RX={d['rf']['rx_gain']:g} dB"
                )
            else:
                text += (
                    "\nSIMULATED: 이 결과를 실제 장비/센싱 성능으로 사용하면 안 됩니다."
                )
            self.logmsg(text)
            tag = "SIMULATED" if self.sim.get() else "REAL_PLUTO"
            if self.demo:
                tag = DEMO_ROUTES[self.block.get()].campaign + "_" + tag
            elif self.blind.get():
                tag = "BLIND_" + tag
            folder = Path(self.output.get()) / tag
            self.session = Collector(
                d,
                self.path.get(),
                folder,
                self.block.get(),
                simulate=self.sim.get(),
                tx_authorized=True,
                exclusions_approved=True,
                only_scene=self.only.get().strip() or None,
                people_count=(
                    None if self.people.get() == "전체" else int(self.people.get())
                ),
                blind_route=self.blind.get(),
                route_index=int(self.route_index.get()),
            )
            self.site_for_display = d["site"]
            self.review = None
            self.last_probe = None
            self.last_monitor = None
            self.finished = False
            self.lock_edit(True)
            self.stopbtn.config(state="normal")
            self.stopafter.config(state="normal")
            self.nb.select(self.collect_tab)
            self.session.start()
        except Exception as exc:
            self.message_error(exc)

    def send(self, name, **kwargs):
        if self.session and not self.session.done.is_set():
            self.session.command(name, **kwargs)

    def approval_quality(self, stage):
        m = self.last_monitor or {}
        # Never label an earlier phase's monitor result as current approval quality.
        current = m if m.get("phase") == self.phase else {}
        checked, valid = current.get("checked"), current.get("checked_valid")
        source = "live_monitor_inspected_subset"
        if stage == "signal":
            p = self.last_probe or {}
            checked, valid = p.get("checked"), p.get("valid")
            source = "preflight_all_checked_bursts"
        elif stage == "accept":
            offline = (self.review or {}).get("offline_csi", {})
            checked, valid = offline.get("within_window_checked"), offline.get(
                "within_window_valid"
            )
            source = "captured_window_offline_csi"
            current = (
                {}
            )  # REVIEW previews are not the captured window's synchronization score.
        percent = 100.0 * valid / checked if checked and valid is not None else None
        record = dict(
            clicked_utc=utcnow(),
            stage=stage,
            source=source,
            checked=checked,
            valid=valid,
            csi_valid_percent=percent,
            sync_score=current.get("sync_score"),
            repeat_score=current.get("repeat_score"),
            monitor_host_receive_ns=current.get("host_receive_ns"),
            monitor_inspected_at_ns=current.get("inspected_at_ns"),
            meaning="CSI threshold pass rate; sync_score is correlation, not sensing accuracy",
        )
        self.logmsg(
            f"승인 품질 [{stage}]: CSI 통과율 {num(percent,1)}% ({valid}/{checked}), 동기화 점수 {num(record['sync_score'],3)}"
        )
        return record

    def approve_signal(self):
        if self.phase != "PREFLIGHT":
            return
        p = self.last_probe
        if not p:
            return
        reason = "operator approved; CSI diagnostics do not gate collection"
        self.send(
            "approve_signal",
            reason=reason,
            approval_quality=self.approval_quality("signal"),
        )

    def approve_or_capture(self):
        if self.phase in {"SCENE_READY", "ROUTE_READY"}:
            self.ready()
        elif self.phase == "PREFLIGHT":
            self.approve_signal()

    def ready(self):
        if self.phase not in {"SCENE_READY", "ROUTE_READY"}:
            return
        self.send(
            "ready",
            layout_and_labels_confirmed=True,
            approval_quality=self.approval_quality("capture"),
        )

    def accept(self):
        from tkinter import messagebox

        if self.phase != "REVIEW" or not self.review:
            return
        info = self.review
        if info["capture"]["status"] != "WINDOW_FINISHED":
            messagebox.showwarning(
                "미완료",
                "기록이 끝나지 않은 시도입니다. 재수집하거나 보류하세요.",
            )
            return
        reason = "operator confirmed static scene and labels; CSI diagnostics do not gate acceptance"
        self.send(
            "accept",
            labels_confirmed=True,
            reason=reason,
            approval_quality=self.approval_quality("accept"),
        )

    def stop(self):
        if self.session and not self.session.done.is_set():
            self.session.stop.set()
            self.status.set(
                "중단 요청: 현재 rx 반환 후 TX 정리·부분 원본 저장. 강제 종료하지 마세요."
            )

    def request_after(self):
        if self.session:
            self.session.stop_after_scene.set()
            self.logmsg("현재 장면 기록·검토 완료 후 종료 예약")

    def close(self):
        from tkinter import messagebox

        if self.session and not self.session.done.is_set():
            if messagebox.askyesno(
                "종료", "중단 요청 후 TX 정리·저장을 완료하고 닫을까요?"
            ):
                self.close_after = True
                self.stop()
        else:
            self.root.destroy()

    def display_scene(self, d):
        self.current_scene = d
        self.scene_text.set(
            f"{d['scene_id']} · {d['split']} · {d['people_count']}명 · "
            + ("+".join("Z" + str(z) for z in d["zones"]) or "빈방")
        )
        site = self.site_for_display
        lines = []
        directions = {0: "뒤쪽", 90: "왼쪽", 180: "앞쪽", 270: "오른쪽"}
        for p in d["positions"]:
            text = f"{p['participant']} → Z{p['zone']} | {directions[int(p['heading_deg'])]} ({p['heading_deg']:g}°)\n"
            text += f"계획 ({p['x_norm']:.4f} W, {p['y_norm']:.4f} D)"
            if site:
                text += f" = ({p['x_norm']*site['width_m']:.3f}, {p['y_norm']*site['depth_m']:.3f}) m"
            lines.append(text)
        if not lines:
            lines = ["빈방: 운영자와 모든 참여자 퇴실. 문/가구 상태는 유지하세요."]
        lines.append("\n계획 좌표이며 실제 위치를 자동 측정한 값은 아닙니다.")
        self.details.delete("1.0", "end")
        self.details.insert("end", "\n\n".join(lines))
        self.draw_board(self.board, d)
        if hasattr(self, "guide") and self.guide.winfo_exists():
            self.guide_scene.set(self.scene_text.get())
            self.draw_board(self.guide_canvas, d, mirror=True, flip_vertical=True)

    def draw_board(self, canvas, d, mirror=False, flip_vertical=False):
        canvas.delete("all")
        width = max(canvas.winfo_width(), 250)
        height = max(canvas.winfo_height(), 150)
        x0, y0 = 35, 23
        gw = width - 70
        gh = max(50, height - 85)
        for z in range(1, 10):
            col = (z - 1) % 3
            row = (z - 1) // 3
            xx = x0 + (col if mirror else 2 - col) * gw / 3
            yy = y0 + (row if flip_vertical else 2 - row) * gh / 3
            canvas.create_rectangle(
                xx, yy, xx + gw / 3, yy + gh / 3, outline="#64748b", width=1.5
            )
            canvas.create_text(
                xx + 12,
                yy + 12,
                text="Z" + str(z),
                anchor="nw",
                font=("Arial", 10, "bold"),
            )
        front = "앞쪽 · Tx / Rx (실제 위치는 현장 설정)"
        back = "뒤쪽 (+y)"
        canvas.create_text(
            width / 2, 14, text=front if flip_vertical else back, font=("맑은 고딕", 10)
        )
        canvas.create_text(
            width / 2,
            height - 45,
            text=back if flip_vertical else front,
            font=("맑은 고딕", 10),
        )
        canvas.create_text(
            35 if mirror else width - 35,
            y0 + 3 if flip_vertical else height - 65,
            text="(0,0)",
            anchor=(
                "nw"
                if flip_vertical and mirror
                else "ne" if flip_vertical else "w" if mirror else "e"
            ),
        )
        for p in d["positions"]:
            x = x0 + (p["x_norm"] if mirror else 1 - p["x_norm"]) * gw
            y = y0 + (p["y_norm"] if flip_vertical else 1 - p["y_norm"]) * gh
            canvas.create_oval(
                x - 10,
                y - 10,
                x + 10,
                y + 10,
                fill="#dbeafe",
                outline="#1e40af",
                width=2,
            )
            canvas.create_text(x, y, text=p["participant"], font=("Arial", 10, "bold"))
            a = math.radians(p["heading_deg"])
            dx = -math.sin(a) * 23
            dy = -math.cos(a) * 23
            if mirror:
                dx = -dx
            if flip_vertical:
                dy = -dy
            canvas.create_line(x, y, x + dx, y + dy, arrow="last", width=2)
        if not d["positions"]:
            canvas.create_text(
                width / 2, y0 + gh / 2, text="EMPTY", font=("Arial", 30, "bold")
            )

    def select_scene(self, event):
        ids = self.tree.selection()
        if ids and not (self.session and not self.session.done.is_set()):
            s = next((x for x in self.sources if x.scene_id == ids[0]), None)
            if s:
                self.display_scene(asdict(s))

    def guide_window(self):
        tk = self.tk
        ttk = self.ttk
        if hasattr(self, "guide") and self.guide.winfo_exists():
            self.guide.deiconify()
            return
        self.guide = tk.Toplevel(self.root)
        self.guide.title("참여자 위치 안내 · 좌우·상하대칭 · F11 전체화면")
        self.guide.geometry("1000x800")
        self.guide_scene = tk.StringVar(value=self.scene_text.get())
        ttk.Label(
            self.guide, textvariable=self.guide_scene, font=("맑은 고딕", 25, "bold")
        ).pack(pady=10)
        ttk.Label(
            self.guide,
            text="참여자 시점 · 좌우·상하대칭 배치도",
            font=("맑은 고딕", 14),
        ).pack()
        ttk.Label(
            self.guide,
            textvariable=self.route_plan_text,
            font=("맑은 고딕", 13),
            wraplength=960,
        ).pack()
        self.guide_canvas = tk.Canvas(self.guide, background="white")
        self.guide_canvas.pack(fill="both", expand=True, padx=20)
        ttk.Label(
            self.guide, textvariable=self.countdown, font=("맑은 고딕", 35, "bold")
        ).pack(pady=10)
        self.guide.bind(
            "<F11>",
            lambda e: self.guide.attributes(
                "-fullscreen", not self.guide.attributes("-fullscreen")
            ),
        )
        self.guide.bind(
            "<Escape>", lambda e: self.guide.attributes("-fullscreen", False)
        )
        self.guide_canvas.bind(
            "<Configure>",
            lambda e: (
                self.draw_board(
                    self.guide_canvas,
                    self.current_scene,
                    mirror=True,
                    flip_vertical=True,
                )
                if self.current_scene
                else None
            ),
        )
        self.guide.after(
            100,
            lambda: (
                self.draw_board(
                    self.guide_canvas,
                    self.current_scene,
                    mirror=True,
                    flip_vertical=True,
                )
                if self.current_scene
                else None
            ),
        )

    def axis_range(self):
        for x in self.shades:
            x.remove()
        self.shades = []
        if self.wide.get():
            self.ax.set_xlim(-20, 20)
            for a, b in [(-20, -10), (10, 20)]:
                self.shades.append(self.ax.axvspan(a, b, alpha=0.08, hatch="///"))
                self.shades.append(
                    self.ax.text(
                        (a + b) / 2,
                        0.5,
                        "UNMEASURED",
                        transform=self.ax.get_xaxis_transform(),
                        ha="center",
                        rotation=90,
                        fontsize=8,
                    )
                )
        else:
            self.ax.set_xlim(-10, 10)
        self.lref.set_visible(self.showref.get())
        self.canvas.draw_idle()

    def draw_monitor(self, m):
        self.last_monitor = m
        s = m.get("spectrum_comparison")
        if s:
            f = s["frequency_mhz"]
            self.loff.set_data(f, s["off_psd_db"])
            self.lon.set_data(f, s["on_psd_db"])
            self.lref.set_data(f, s["tx_shape_db"])
            self.lref.set_visible(self.showref.get())
            self.canvas.draw_idle()
        if "csi_magnitude" in m:
            y = m["csi_magnitude"]
            self.lcsi.set_data(m["signed_subcarriers"], y)
            self.canvas2.draw_idle()
        q = m.get("quick", {})
        self.qtext.set(
            f"[{m.get('phase')}] 일부 QC {m.get('checked_valid',0)}/{m.get('checked',0)} | "
            f"repeat={num(m.get('repeat_score'))} sync={num(m.get('sync_score'))}\n"
            f"CFO {num(m.get('cfo_hz'),0)}Hz · 잔차 {num(m.get('pilot_residual_db'))}dB · "
            f"RMS {num(q.get('complex_rms_code'))} code\n"
            f"실패단계: {m.get('failure') or '최근 일부 QC 통과 (센싱 성능 아님)'}"
        )

    def set_phase(self, p):
        self.phase = p
        self.status.set(
            f"상태: {p} · "
            + ("SIMULATED" if self.sim.get() else "REAL PLUTO / TX는 종료 전까지 유지")
        )
        for b in (
            self.recordbtn,
            self.acceptbtn,
            self.retrybtn,
            self.deferbtn,
            self.signalbtn,
            self.recheckbtn,
        ):
            b.config(state="disabled")
        if p == "PREFLIGHT":
            self.signalbtn.config(state="normal", text="2. 신호 검토 승인")
            self.recheckbtn.config(state="normal")
            self.countdown.set("신호 검토 대기 — 본수집 전")
        if p == "SCENE_READY":
            self.signalbtn.config(state="normal", text="3. 이번 장면 8초 수집 승인")
            self.recordbtn.config(
                state="normal", text="3. 이번 장면 수집 승인 → 8초 기록"
            )
            self.deferbtn.config(state="normal")
            self.countdown.set("수집 승인 대기 — 아직 기록하지 않음")
        if p == "ROUTE_READY":
            steps = len(self.session.route_scenes)
            self.signalbtn.config(
                state="normal", text=f"3. {steps}지점 연속 수집 승인"
            )
            self.recordbtn.config(
                state="normal", text=f"경로 전체 승인 → {steps}지점 연속 수집"
            )
            self.countdown.set(f"{steps}지점 경로 승인 대기")
        if p == "REVIEW":
            for b in (self.acceptbtn, self.retrybtn, self.deferbtn):
                b.config(state="normal")
            self.countdown.set("저장 완료 / 정답·품질 검토")
        if p == "CAPTURE":
            self.countdown.set("정적 기록 중 — 움직이지 마세요")

    def logmsg(self, msg):
        self.log.insert("end", str(msg) + "\n")
        self.log.see("end")
        if int(self.log.index("end-1c").split(".")[0]) > 800:
            self.log.delete("1.0", "201.0")

    def tick(self):
        s = self.session
        if s:
            try:
                for _ in range(80):
                    kind, v = s.events.get_nowait()
                    if kind == "state":
                        self.set_phase(v)
                    elif kind == "scene":
                        self.display_scene(v)
                    elif kind == "route_step":
                        self.scene_text.set(
                            f"블라인드 경로 {v['step']}/{v['total']} · "
                            + self.scene_text.get()
                        )
                        if hasattr(self, "guide") and self.guide.winfo_exists():
                            self.guide_scene.set(self.scene_text.get())
                        self.logmsg(
                            f"블라인드 {v['step']}/{v['total']} — {v['scene_id']}: 이동 후 정지하세요."
                        )
                    elif kind == "preflight":
                        self.last_probe = v
                        self.logmsg(
                            f"사전 검사: {v['valid']}/{v['checked']} | {v['failure_counts']} | {v['raw_folder']}"
                        )
                    elif kind == "countdown":
                        self.countdown.set(f"{v['phase']} · {v['remaining_s']}초")
                    elif kind == "review":
                        self.review = v
                        self.logmsg(
                            f"{v['scene_id']} 원본 {v['capture']['status']} | QC {v['quality']['status']}\n{v['quality']['reasons']}\n{v['quality']['failure_counts']}"
                        )
                    elif kind == "progress_table":
                        for r in v:
                            if self.tree.exists(r["scene_id"]):
                                old = list(self.tree.item(r["scene_id"], "values"))
                                old[-1] = r["status"]
                                self.tree.item(r["scene_id"], values=old)
                    elif kind == "beep":
                        self.root.bell()
                    elif kind == "postprogress":
                        self.status.set(str(v))
                    else:
                        self.logmsg(f"[{kind}] {v}")
            except queue.Empty:
                pass
            m = s.monitor_out.take()
            if m:
                self.draw_monitor(m)
            p = s.progress.take()
            if p:
                self.progress_text.set(
                    f"{p['phase']} | N={p['n']} | {p['elapsed_s']:.2f}s | {p['mean_hz']:.1f} bursts/s\n일정한 RF 시간 간격을 보장하지 않음"
                )
                if p["phase"] == "CAPTURE":
                    seconds = s.cfg.seconds
                    self.countdown.set(f"정적 기록 {min(p['elapsed_s'],seconds):.1f} / {seconds:g}초")
            if s.done.is_set() and not self.finished:
                self.finished = True
                self.lock_edit(False)
                self.stopbtn.config(state="disabled")
                self.stopafter.config(state="disabled")
                self.set_phase("FINISHED")
                self.status.set(f"종료: {s.info.get('status')} | 결과 {s.output}")
                self.logmsg(
                    f"정리 결과: {s.info.get('cleanup')}\n결과 폴더: {s.output}"
                )
                if self.close_after:
                    self.root.destroy()
                    return
        self.root.after(200, self.tick)

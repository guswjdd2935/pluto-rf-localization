"""Saved CSI viewer. No radio connection, transmission or dataset modification."""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import csv
import json

import numpy as np

from .csi_data import index_dataset, Reader, draw, stage, detection_audit
from .paths import DATASET_DIR, RESULTS_DIR


def number(value, digits=3):
    try:
        v = float(value)
        return f"{v:.{digits}f}" if np.isfinite(v) else "—"
    except (TypeError, ValueError):
        return "—"


class Viewer:
    def __init__(self, root, dataset):
        import tkinter as tk
        from tkinter import ttk, filedialog
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.dialog = filedialog
        self.reader = None
        self.records = []
        self.filtered = []
        self.visible_bursts = []
        self.position = 0
        root.title("저장 CSI 뷰어 · 읽기 전용 / 장비 미접속")
        root.geometry("1480x930")
        root.minsize(1050, 700)
        self.folder = tk.StringVar(value=str(dataset))
        self.mode = tk.StringVar(value="전체")
        self.kind = tk.StringVar(value="본수집")
        self.people = tk.StringVar(value="전체")
        self.accepted = tk.StringVar(value="전체")
        self.block = tk.StringVar(value="전체")
        self.burst_filter = tk.StringVar(value="전체")
        self.symbols = tk.BooleanVar(value=False)
        self.fixed = tk.BooleanVar(value=True)
        self.ymax = tk.StringVar(value="0.01")
        self.burst_number = tk.StringVar(value="1")
        self.info = tk.StringVar()
        self.quality = tk.StringVar()
        self.status = tk.StringVar(
            value="저장 파일만 읽습니다. CSI 진단 실패도 탐색할 수 있습니다."
        )
        bar = ttk.Frame(root, padding=8)
        bar.pack(fill="x")
        ttk.Entry(bar, textvariable=self.folder).pack(
            side="left", fill="x", expand=True
        )
        ttk.Button(bar, text="폴더 선택", command=self.choose_folder).pack(
            side="left", padx=4
        )
        ttk.Button(bar, text="새 데이터 새로고침", command=self.refresh).pack(
            side="left"
        )
        filters = ttk.Frame(root, padding=(8, 0))
        filters.pack(fill="x")
        for text, var, values, width in [
            ("데이터", self.mode, ["전체", "좌표 조합", "블라인드", "합성"], 10),
            ("종류", self.kind, ["전체", "본수집", "사전점검"], 8),
            ("인원", self.people, ["전체", "0", "1", "2", "3"], 5),
            ("채택", self.accepted, ["전체", "채택만", "미채택만"], 8),
        ]:
            ttk.Label(filters, text=text).pack(side="left", padx=(8, 3))
            cb = ttk.Combobox(
                filters, textvariable=var, values=values, width=width, state="readonly"
            )
            cb.pack(side="left")
            cb.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())
        ttk.Label(filters, text="블록").pack(side="left", padx=8)
        self.block_cb = ttk.Combobox(
            filters, textvariable=self.block, values=["전체"], width=7, state="readonly"
        )
        self.block_cb.pack(side="left")
        self.block_cb.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())
        ttk.Label(root, textvariable=self.status, wraplength=1400).pack(
            fill="x", padx=10, pady=4
        )
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True, padx=8, pady=4)
        body.columnconfigure(0, weight=1, minsize=280)
        body.columnconfigure(1, weight=4)
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_propagate(False)
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(
            left,
            columns=["scene", "people", "accepted"],
            show="headings",
            selectmode="browse",
        )
        for key, text, width in [
            ("scene", "장면 / 시도", 180),
            ("people", "인원", 45),
            ("accepted", "채택", 50),
        ]:
            self.tree.heading(key, text=text)
            self.tree.column(key, width=width, minwidth=30, stretch=key == "scene")
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(left, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self.select_record)
        nav = ttk.Frame(right)
        nav.grid(row=0, column=0, sticky="ew")
        ttk.Button(nav, text="◀ 이전 장면", command=lambda: self.move_record(-1)).pack(
            side="left"
        )
        ttk.Button(nav, text="다음 장면 ▶", command=lambda: self.move_record(1)).pack(
            side="left", padx=3
        )
        ttk.Button(nav, text="◀ 이전 버스트", command=lambda: self.move_burst(-1)).pack(
            side="left", padx=(12, 3)
        )
        ttk.Button(nav, text="다음 버스트 ▶", command=lambda: self.move_burst(1)).pack(
            side="left"
        )
        entry = ttk.Entry(nav, textvariable=self.burst_number, width=6)
        entry.pack(side="left", padx=6)
        entry.bind("<Return>", lambda e: self.goto_burst())
        ttk.Button(nav, text="이동", command=self.goto_burst).pack(side="left")
        options = ttk.Frame(right)
        options.grid(row=1, column=0, sticky="ew", pady=5)
        cb = ttk.Combobox(
            options,
            textvariable=self.burst_filter,
            values=[
                "전체",
                "CSI 통과",
                "CSI 실패",
                "프리앰블 통과",
                "프리앰블 실패",
                "평균 CSI만",
                "원신호 기준 통과만",
            ],
            width=18,
            state="readonly",
        )
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self.reset_bursts())
        ttk.Checkbutton(
            options, text="14심볼 CSI 보기", variable=self.symbols, command=self.render
        ).pack(side="left", padx=6)
        ttk.Checkbutton(
            options, text="진폭 Y축 고정", variable=self.fixed, command=self.render
        ).pack(side="left")
        ttk.Entry(options, textvariable=self.ymax, width=7).pack(side="left", padx=4)
        ttk.Button(options, text="축 적용", command=self.render).pack(side="left")
        ttk.Label(right, textvariable=self.info, wraplength=1120).grid(
            row=2, column=0, sticky="ew"
        )
        self.qlabel = ttk.Label(right, textvariable=self.quality, wraplength=1120)
        self.qlabel.grid(row=3, column=0, sticky="ew", pady=4)
        self.figure = Figure(figsize=(10, 6), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().grid(row=4, column=0, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(4, weight=1)
        ttk.Label(
            root,
            text="←/→ 버스트 이동 · PageUp/PageDown 장면 이동 · 버스트 번호는 1부터 · 원본/라벨은 변경하지 않습니다.",
        ).pack(pady=4)
        root.bind("<Left>", lambda e: self.key_move(e, -1))
        root.bind("<Right>", lambda e: self.key_move(e, 1))
        root.bind("<Prior>", lambda e: self.move_record(-1))
        root.bind("<Next>", lambda e: self.move_record(1))
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()

    def choose_folder(self):
        p = self.dialog.askdirectory(initialdir=self.folder.get())
        if p:
            self.folder.set(p)
            self.refresh()

    def refresh(self):
        self.root.config(cursor="watch")
        self.root.update_idletasks()
        try:
            self.records, errors = index_dataset(self.folder.get())
            self.block_cb.configure(
                values=["전체"] + sorted({r.block for r in self.records})
            )
            self.status.set(
                f"총 {len(self.records)}개 저장 시도/사전점검 · 인덱스 참고 사항 {len(errors)}개 · 프리앰블 통과율은 검출기 기준이며 실제 정확도 검증값은 아닙니다."
            )
            self.apply_filters()
        except Exception as exc:
            self.status.set("읽기 오류: " + str(exc))
        finally:
            self.root.config(cursor="")

    def apply_filters(self):
        def visible(r):
            mode = self.mode.get()
            if mode == "좌표 조합" and r.mode != "REAL_PLUTO":
                return False
            if mode == "블라인드" and r.mode != "BLIND_REAL_PLUTO":
                return False
            if mode == "합성" and "SIMULATED" not in r.mode:
                return False
            if self.kind.get() == "본수집" and r.kind != "capture":
                return False
            if self.kind.get() == "사전점검" and r.kind != "preflight":
                return False
            if self.people.get() != "전체" and r.people != int(self.people.get()):
                return False
            if self.block.get() != "전체" and r.block != self.block.get():
                return False
            if self.accepted.get() == "채택만" and not r.selected:
                return False
            if self.accepted.get() == "미채택만" and r.selected:
                return False
            return True

        if self.reader:
            self.reader.close()
            self.reader = None
        self.filtered = [r for r in self.records if visible(r)]
        self.tree.delete(*self.tree.get_children())
        for i, r in enumerate(self.filtered):
            self.tree.insert(
                "",
                "end",
                iid=str(i),
                values=(
                    r.label,
                    "—" if r.people is None else r.people,
                    "예" if r.selected else "아니오",
                ),
            )
        self.info.set(f"필터 결과 {len(self.filtered)}개")
        self.quality.set("")
        if self.filtered:
            self.tree.selection_set("0")
            self.tree.focus("0")
        else:
            self.figure.clear()
            self.canvas.draw_idle()

    def select_record(self, event=None):
        selected = self.tree.selection()
        if not selected:
            return
        try:
            if self.reader:
                self.reader.close()
            self.reader = Reader(self.filtered[int(selected[0])])
            self.reset_bursts()
        except Exception as exc:
            self.reader = None
            self.status.set("이 파일을 열 수 없습니다: " + str(exc))

    def reset_bursts(self):
        if not self.reader:
            return
        self.visible_bursts = self.reader.indices(self.burst_filter.get())
        self.position = 0
        if not self.visible_bursts:
            self.figure.clear()
            self.canvas.draw_idle()
            self.quality.set("이 조건에 해당하는 버스트가 없습니다.")
            return
        self.render()

    def move_record(self, delta):
        if not self.filtered:
            return
        selected = self.tree.selection()
        old = int(selected[0]) if selected else 0
        index = max(0, min(len(self.filtered) - 1, old + delta))
        self.tree.selection_set(str(index))
        self.tree.focus(str(index))
        self.tree.see(str(index))

    def move_burst(self, delta):
        if not self.visible_bursts:
            return
        self.position = max(0, min(len(self.visible_bursts) - 1, self.position + delta))
        self.render()

    def key_move(self, event, delta):
        if event.widget.winfo_class() not in {"TEntry", "Entry", "TCombobox"}:
            self.move_burst(delta)

    def goto_burst(self):
        if not self.reader:
            return
        try:
            index = int(self.burst_number.get()) - 1
            self.position = self.visible_bursts.index(index)
            self.render()
        except (ValueError, IndexError):
            self.status.set("현재 필터에 포함된 버스트 번호를 입력하세요.")

    def render(self):
        if not self.reader or not self.visible_bursts:
            return
        try:
            ymax = float(self.ymax.get()) if self.fixed.get() else None
            if ymax is not None and (not np.isfinite(ymax) or ymax <= 0):
                raise ValueError("Y축 최대값은 양수여야 합니다.")
            index = self.visible_bursts[self.position]
            r = self.reader.record
            row = self.reader.rows[index]
            long, preamble, valid = stage(row)
            self.burst_number.set(str(index + 1))
            checked = sum(bool(x) for x in self.reader.within)
            stats = [
                stage(q)
                for i, q in enumerate(self.reader.rows)
                if self.reader.within[i]
            ]
            rates = [
                100 * sum(s[k] for s in stats) / checked if checked else float("nan")
                for k in range(3)
            ]
            self.info.set(
                f'{r.mode} / {r.block} / {r.label} / {r.people if r.people is not None else "?"}명 / 구역 {r.zones}\n'
                f"버스트 {index+1}/{len(self.reader.rows)} · 필터 내 {self.position+1}/{len(self.visible_bursts)} · "
                f"이 파일의 긴 검출 {rates[0]:.1f}% / 반복 확인까지 {rates[1]:.1f}% / CSI {rates[2]:.1f}%\n{r.folder}"
            )
            if self.reader.summary.get("reprocessed"):
                notice = (
                    "원본 및 복구 CSI 결합 · 검증된 버퍼만 표시합니다."
                    if self.reader.summary.get("merged_dataset")
                    else "오프라인 재탐색 부분집합 · 원본 전체 통과율과 다릅니다."
                )
                self.info.set(
                    notice
                    + "\n"
                    + f"{r.mode} / {r.block} / {r.label} / {r.people}명 / 구역 {r.zones}\n"
                    + f"복구 버스트 {index+1}/{len(self.reader.rows)} · 이 부분집합의 검증 통과 {rates[2]:.1f}%\n{r.folder}"
                    + f"\n원본 버스트 번호(0부터): {row.get('original_iq_index','?')}"
                )
            self.quality.set(
                f'현재: 프리앰블 {"통과" if preamble else "실패"} / CSI {"통과" if valid else "실패"} / '
                f'{"8초 창 안" if self.reader.within[index] else "8초 창 밖"} · 실패 사유: {row.get("failure") or "없음"}\n'
                f'sync={number(row.get("sync_score"))} / repeat={number(row.get("repeat_score"))} / '
                f'CFO={number(row.get("cfo_hz"),0)} Hz / 잔차={number(row.get("pilot_residual_db"),1)} dB'
            )
            if row.get("cp_score"):
                self.quality.set(
                    self.quality.get()
                    + f" / CP={number(row['cp_score'])} / 검증 4심볼 잔차={number(row.get('heldout_residual_db'),1)} dB"
                )
            if row.get("donor_count"):
                self.quality.set(
                    self.quality.get()
                    + f"\n같은 기록 참고 버퍼 {row['donor_count']}개 / "
                    f"측정 프리앰블 일치={number(row.get('empirical_sync_score'))} / "
                    f"참고 CFO={number(row.get('prior_cfo_hz'),1)} Hz"
                )
            tier = row.get("validation_tier", "")
            if row.get("sync_evidence") == "first10_known_symbols":
                self.quality.set(
                    self.quality.get() + f"\n동기화: CP + 알려진 OFDM 10심볼 / "
                    f"평균 채널 검증 잔차={number(row.get('channel_mean_residual_db'),1)} dB"
                )
            if tier == "averaged_channel_only":
                self.quality.set(
                    "평균 CSI 검증 통과 · 원신호 품질 기준은 미통과\n"
                    + self.quality.get()
                )
            elif tier:
                self.quality.set(f"검증 등급: {tier}\n" + self.quality.get())
            self.qlabel.configure(
                foreground=(
                    "#a16207"
                    if tier == "averaged_channel_only"
                    else "#166534" if valid else "#b91c1c"
                )
            )
            plotted = draw(self.figure, self.reader, index, ymax, self.symbols.get())
            self.quality.set(
                self.quality.get()
                + f" / |H| 최고값={number(plotted['component_peak'],5)}"
            )
            self.canvas.draw_idle()
        except Exception as exc:
            self.status.set("표시 오류: " + str(exc))

    def close(self):
        if self.reader:
            self.reader.close()
        self.root.destroy()


def save_audit(dataset):
    records, index_errors = index_dataset(dataset)
    report = detection_audit(records)
    report.update(
        created_utc=datetime.now(timezone.utc).isoformat(), index_errors=index_errors
    )
    output = RESULTS_DIR / (
        "preamble_audit_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if report["files"]:
        with (output / "files.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(report["files"][0]))
            writer.writeheader()
            writer.writerows(report["files"])
    print(output)
    print(json.dumps(report["groups"], ensure_ascii=False, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args(argv)
    if args.audit_only:
        save_audit(args.dataset)
        return
    import tkinter as tk

    root = tk.Tk()
    Viewer(root, args.dataset)
    root.mainloop()


if __name__ == "__main__":
    main()

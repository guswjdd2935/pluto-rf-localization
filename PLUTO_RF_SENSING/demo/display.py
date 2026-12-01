"""Audience widgets and plotting routines from the GUIv2 Home screen."""
from pathlib import Path
import tkinter as tk
from tkinter import font as tkfont, ttk
import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
from PIL import Image, ImageGrab, ImageOps

ROOM_IMAGE_NAME = "assets/rf_room.png"
ROOM_HAS_BAKED_ZONE_LABELS = True
BAKED_ZONE_LABEL_CENTERS = (
    (325.0, 586.0), (491.0, 519.0), (646.0, 457.0),
    (460.0, 694.0), (635.0, 616.0), (796.0, 542.0),
    (617.0, 812.0), (800.0, 728.0), (969.0, 647.0),
)

FLOOR_CORNERS_BASE = (
    (225.0, 611.0),
    (704.0, 418.0),
    (1230.0, 709.0),
    (683.0, 1001.0),
)

def set_korean_font():
    """Best-effort Korean font setup for matplotlib on Windows/Linux."""
    candidates = [
        'Malgun Gothic', '맑은 고딕',
        'NanumGothic', 'Nanum Gothic',
        'AppleGothic', 'Noto Sans CJK KR', 'Noto Sans KR',
        'UnDotum', 'Batang', 'Dotum',
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            rcParams['font.family'] = name
            break
    rcParams['axes.unicode_minus'] = False

set_korean_font()

AUTO_COUNT = -1
SCENARIO_COUNT = -2
TRACK_COLORS = ("#1D69AD", "#D16B10", "#15825C", "#8452A3", "#9F436D", "#526F25")


def match_tracks(frames):
    """Use the assignments from the latest backtrace, including intermediate doorway states."""
    tracks = []
    active = []
    for frame in frames:
        for step in frame["steps"]:
            previous, active = active, []
            for i, point in zip(step["links"], step["xy"]):
                if i < 0:
                    track = len(tracks)
                    tracks.append([])
                else:
                    track = previous[i]
                tracks[track].append((point, step["inferred"]))
                active.append(track)
    return tracks, active


class Display:
    def __init__(self, root, count_mode, on_count_change, open_controls):
        self.root = root
        self.count_mode = count_mode
        self.on_count_change = on_count_change
        self.open_controls = open_controls
        self.flip_horizontal = tk.BooleanVar(value=False)
        self.flip_vertical = tk.BooleanVar(value=False)
        self.show_xy_grid = tk.BooleanVar(value=False)
        self.show_ground_truth = tk.BooleanVar(value=True)
        self.show_tracks = tk.BooleanVar(value=True)
        self.position_frames = []
        self.current_text = tk.StringVar(value="-- 명  /  WAITING")
        self.model_name = tk.StringVar(value="Tiny CNN")
        self.count_locked = False
        self.count_buttons = []
        self.detail_text = tk.StringVar()
        self.status = tk.StringVar()
        self.overlay_text = tk.StringVar(value="대기 중")
        self.route_info = tk.StringVar()
        self.window_info = tk.StringVar()
        self.progress_text = tk.StringVar()
        self.fixed_count_status = tk.StringVar()
        self._room_image = None
        self.last_result = None
        self.last_point = None
        self.total_points = 0
        self.last_mode = None
        self.spec_im = None
        for name in ('TkDefaultFont', 'TkTextFont', 'TkMenuFont', 'TkHeadingFont',
                     'TkCaptionFont', 'TkSmallCaptionFont', 'TkTooltipFont'):
            tkfont.nametofont(name).configure(family='Malgun Gothic', size=10)
        self._layout()

    def _layout(self):
        self._theme()
        shell = tk.Frame(self.root, bg=self.bg)
        shell.pack(fill='both', expand=True, padx=15, pady=13)
        header = tk.Frame(shell, bg=self.panel, height=65)
        header.pack(fill='x', pady=(0, 12)); header.pack_propagate(False)
        tk.Label(header, text='RF \uc13c\uc2f1', bg=self.panel, fg=self.fg, font=('Malgun Gothic', 19, 'bold')).pack(side='left', padx=22)
        tk.Label(header, text='\uc2e4\uc2dc\uac04 \uc778\uc6d0\uc218 \ubc0f \uc704\uce58 \ucd94\uc815', bg=self.panel, fg=self.muted, font=('Malgun Gothic', 10)).pack(side='left')
        tk.Label(header, text='\uc2e4\uc2dc\uac04 \u00b7 3D \uc2dc\uac01\ud654', bg=self.panel, fg=self.accent,
                 font=('Consolas', 10, 'bold')).pack(side='right', padx=23)
        content = tk.Frame(shell, bg=self.bg)
        content.pack(fill='both', expand=True)
        left = ttk.Frame(content, width=295, style='Side.TFrame')
        left.pack(side='left', fill='y', padx=(0, 12)); left.pack_propagate(False)
        right = ttk.Frame(content, width=295, style='Side.TFrame')
        right.pack(side='right', fill='y', padx=(12, 0)); right.pack_propagate(False)
        main = ttk.Frame(content, style='Main.TFrame'); main.pack(side='left', fill='both', expand=True)

        lc = tk.Canvas(left, bg=self.bg, highlightthickness=0)
        ls = ttk.Scrollbar(left, orient='vertical', command=lc.yview)
        lc.configure(yscrollcommand=ls.set)
        ls.pack(side='right', fill='y'); lc.pack(side='left', fill='both', expand=True)
        settings = ttk.Frame(lc, style='Side.TFrame', padding=2)
        win = lc.create_window((0, 0), window=settings, anchor='nw')
        settings.bind('<Configure>', lambda e: lc.configure(scrollregion=lc.bbox('all')))
        lc.bind('<Configure>', lambda e: lc.itemconfigure(win, width=e.width))

        def mw(e):
            if e.delta:
                lc.yview_scroll(-int(e.delta/120), 'units')
        lc.bind('<Enter>', lambda e: lc.bind_all('<MouseWheel>', mw))
        lc.bind('<Leave>', lambda e: lc.unbind_all('<MouseWheel>'))
        ttk.Label(settings, text='INPUT SOURCE', style='Side.TLabel', font=('Malgun Gothic', 11, 'bold')).pack(anchor='w', pady=(10, 7))
        modes = ttk.LabelFrame(settings, text='입력 방식', padding=9); modes.pack(fill='x', pady=(0, 10))
        ttk.Label(modes, text='Pluto+ 실측 신호 재생').pack(anchor='w', pady=4)
        blind_box = ttk.LabelFrame(settings, text='블라인드 경로 선택', padding=8)
        blind_box.pack(fill='x', pady=(0, 8))
        ttk.Label(blind_box, textvariable=self.route_info, wraplength=240).pack(anchor='w', pady=(2, 6))
        ttk.Button(blind_box, text='데모 조작 창 열기 (F2)', command=self.open_controls,
                   style='Accent.TButton').pack(fill='x', pady=(2, 4))
        ttk.Checkbutton(settings, text='좌표 격자 표시 (x,y)', variable=self.show_xy_grid,
                        command=self.draw_result).pack(anchor='w', pady=(0, 2))
        ttk.Label(settings, text='좌표 표시 기준: 오른쪽 아래 (0,0), 단위 m',
                  style='SideMuted.TLabel', wraplength=260).pack(anchor='w', pady=(0, 12))
        sdr = ttk.LabelFrame(settings, text='RF SETTINGS  /  PLUTO+', padding=8)
        sdr.pack(fill='x', pady=(0, 10))
        for name, value in [('중심 주파수', '2425 MHz'), ('TX / RX gain', '0 / 25 dB'),
                            ('IQ WINDOW', '40 bursts / 2 s'), ('추론 모델', self.model_name)]:
            row = ttk.Frame(sdr)
            row.pack(fill='x', pady=3)
            ttk.Label(row, text=name, width=12).pack(side='left')
            if value is self.model_name:
                ttk.Label(row, textvariable=value).pack(side='left')
            else:
                ttk.Label(row, text=value).pack(side='left')
        ttk.Label(sdr, textvariable=self.window_info, foreground=self.muted).pack(anchor='w', pady=(5, 2))
        ttk.Label(settings, text='SYSTEM LOG', style='Side.TLabel', font=('Malgun Gothic', 10, 'bold')).pack(anchor='w', pady=(5, 3))
        self.log = tk.Text(settings, height=6, wrap='word', bg=self.panel, fg=self.muted, relief='flat', font=('Consolas', 9))
        self.log.configure(state='disabled')
        self.log.pack(fill='x')
        ttk.Label(settings, textvariable=self.progress_text, style='SideMuted.TLabel', wraplength=260).pack(anchor='w', pady=(8, 10))

        ttk.Label(main, text='Home', style='H1.TLabel').pack(anchor='w', pady=(11, 1))
        ttk.Label(main, text='Real-time People Counting & Localization', style='Small.TLabel').pack(anchor='w', pady=(0, 10))
        room_head = ttk.Frame(main, style='Main.TFrame')
        room_head.pack(fill='x', pady=(0, 5))
        room_title = ttk.Label(room_head, text='ROOM VIEW   /   3 × 3 ZONE OCCUPANCY', style='SideMuted.TLabel')
        room_status = ttk.Label(room_head, textvariable=self.overlay_text, style='SideMuted.TLabel', foreground='#148C7A')
        mirrors = ttk.Frame(room_head, style='Main.TFrame')
        ttk.Button(mirrors, text='180도 대칭 · Z1 왼쪽 위', command=self._set_monitor_180).pack(side='left', padx=(0, 5))
        ttk.Checkbutton(mirrors, text='상하 대칭', variable=self.flip_vertical,
                        style='Toolbutton', command=self._on_display_flip).pack(side='left', padx=(0, 5))
        ttk.Checkbutton(mirrors, text='좌우 대칭', variable=self.flip_horizontal,
                        style='Toolbutton', command=self._on_display_flip).pack(side='left', padx=(0, 5))
        room_head.columnconfigure(0, weight=1)
        room_title.grid(row=0, column=0, sticky='w')

        def fit_room_header(event):
            needed = room_title.winfo_reqwidth() + mirrors.winfo_reqwidth() + max(215, room_status.winfo_reqwidth()) + 12
            if event.width >= needed:
                mirrors.grid(row=0, column=1, sticky='e')
                room_status.grid(row=0, column=2, sticky='e')
            else:
                room_status.grid(row=1, column=0, sticky='w')
                mirrors.grid(row=2, column=0, sticky='w')
        room_head.bind('<Configure>', fit_room_header)
        self.fig = Figure(figsize=(8, 8), dpi=100, facecolor=self.bg)
        self.ax_map = self.fig.add_axes([.015, .10, .97, .87])
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        cw = self.canvas.get_tk_widget(); cw.configure(bg=self.bg, highlightthickness=0)
        ttk.Label(main, textvariable=self.status, style='Small.TLabel', wraplength=750).pack(side='bottom', fill='x', pady=(4, 6))
        ttk.Label(main, text='표시 좌표 기준: 오른쪽 아래 (0,0), 단위 m',
                  style='Small.TLabel').pack(side='bottom', anchor='w', pady=(3, 1))
        compact_detail = ttk.Label(main, textvariable=self.detail_text, style='Small.TLabel', wraplength=320)
        cw.pack(fill='both', expand=True)

        countbox = ttk.LabelFrame(right, text='PEOPLE COUNT', padding=14); countbox.pack(fill='x', pady=(8, 11))
        ttk.Label(countbox, textvariable=self.current_text, style='Value.TLabel', wraplength=250).pack(anchor='w')
        detail = ttk.Label(countbox, textvariable=self.detail_text, style='Data.TLabel', wraplength=240)
        detail.pack(anchor='w', pady=(3, 3))
        count_heading = ttk.Label(countbox, text='인원 수 설정', style='Data.TLabel')
        count_heading.pack(anchor='w', pady=(9, 3))
        fixed_row = ttk.Frame(countbox); fixed_row.pack(fill='x')
        for value, label in ((-1, 'AUTO'), (0, '0'), (1, '1'), (2, '2'), (3, '3')):
            button = ttk.Radiobutton(fixed_row, text=label, value=value,
                                     variable=self.count_mode, style='Toolbutton')
            button.pack(side='left', fill='x', expand=True, padx=(0 if value == -1 else 3, 0))
            button.configure(command=self.on_count_change)
            self.count_buttons.append(button)
        ttk.Label(countbox, textvariable=self.fixed_count_status,
                  style='Small.TLabel', wraplength=240).pack(anchor='w', pady=(4, 1))
        self.freeze_count_button = ttk.Button(countbox, text='현재 추정 인원 고정',
                                              command=self._freeze_latest_count, state='disabled')
        self.freeze_count_button.pack(fill='x', pady=(2, 0))
        zbox = ttk.LabelFrame(right, text='ZONE OCCUPANCY / ROOM VIEW', padding=10); zbox.pack(fill='x', pady=(0, 11))
        self.zone_labels = []
        for z in range(9):
            label = tk.Label(zbox,text=f"Z{z+1}\n--",bg="#EDF3F8",fg=self.fg,
                             font=("Malgun Gothic",10,"bold"),width=8,height=3)
            self.zone_labels.append(label)
        for k in range(3):
            zbox.columnconfigure(k,weight=1,uniform="zone")
        self._refresh_zone_tile_layout()
        spbox = ttk.LabelFrame(right, text='LIVE CSI / RF SPECTRUM', padding=8); spbox.pack(fill='both', expand=True, pady=(0, 9))
        self.spec_fig = Figure(figsize=(3, 2), dpi=100, facecolor=self.panel)
        self.ax_spec = self.spec_fig.add_subplot(111)
        self.spec_fig.subplots_adjust(left=.18, right=.97, top=.84, bottom=.22)
        self.spec_canvas = FigureCanvasTkAgg(self.spec_fig, master=spbox)
        self.spec_canvas.get_tk_widget().pack(fill='both', expand=True)
        def fit_cards(event):
            compact = event.height < 700
            lines = 2 if compact else 3
            if int(self.zone_labels[0].cget('height')) == lines:
                return
            for label in self.zone_labels:
                label.configure(height=lines)
            countbox.configure(padding=6 if compact else 14)
            zbox.configure(padding=5 if compact else 10)
            if compact:
                detail.pack_forget()
                count_heading.pack_forget()
                compact_detail.pack(side='bottom', anchor='w', before=cw)
            else:
                compact_detail.pack_forget()
                detail.pack(anchor='w', pady=(3,3), before=fixed_row)
                count_heading.pack(anchor='w', pady=(9,3), before=fixed_row)
        right.bind('<Configure>', fit_cards)
        self.spec_im = None
        self._init_map_ax()
        self._paint_zones(np.zeros((3,3)),None)
        self._ax_dark(self.ax_spec)
        self.ax_spec.set_title("CSI MAGNITUDE | WAITING",loc="left",fontsize=9)
        self.ax_spec.set_xlabel("CSI frequency bin (256)")
        self.ax_spec.set_ylabel("Burst")

    def _theme(self):
        self.bg = '#F2F4F7'; self.panel = '#FFFFFF'; self.panel2 = '#F7F9FB'
        self.line = '#E4E9EE'; self.fg = '#1C2933'; self.muted = '#7B8998'
        self.accent = '#35BAA3'; self.blue = '#6D93C5'
        self.root.configure(bg=self.bg)
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('.', background=self.panel, foreground=self.fg, font=('Malgun Gothic', 9))
        for name, bg in [('Side.TFrame', self.bg), ('Main.TFrame', self.bg), ('Card.TFrame', self.panel)]:
            style.configure(name, background=bg)
        style.configure('Side.TLabel', background=self.bg, foreground=self.fg)
        style.configure('SideMuted.TLabel', background=self.bg, foreground=self.muted)
        style.configure('H1.TLabel', background=self.bg, foreground=self.fg, font=('Malgun Gothic', 19, 'bold'))
        style.configure('Small.TLabel', background=self.bg, foreground=self.muted)
        style.configure('Value.TLabel', background=self.panel, foreground=self.fg, font=('Malgun Gothic', 25, 'bold'))
        style.configure('Data.TLabel', background=self.panel, foreground=self.fg)
        style.configure('TLabelframe', background=self.panel, bordercolor=self.line)
        style.configure('TLabelframe.Label', background=self.panel, foreground=self.fg, font=('Malgun Gothic', 10, 'bold'))
        style.configure('TLabel', background=self.panel, foreground=self.fg)
        style.configure('TRadiobutton', background=self.panel, foreground=self.fg)
        style.configure('TCheckbutton', background=self.panel, foreground=self.fg)
        style.configure('TEntry', fieldbackground=self.panel2, foreground=self.fg, padding=5)
        style.configure('TButton', background=self.panel2, foreground=self.fg, bordercolor=self.line, padding=(9, 7))
        style.map('TButton', background=[('active', '#E5F5F1')])
        style.configure('Accent.TButton', background=self.accent, foreground='white', padding=(12, 11), font=('Malgun Gothic', 10, 'bold'))
        style.map('Accent.TButton', background=[('active', '#259F8A'), ('disabled', '#BCDAD4')])
        style.configure('Danger.TButton', background='#E6E9EE', foreground=self.fg, padding=(10, 11))
        style.configure('Vertical.TScrollbar', background=self.panel2)

    def _display_flip_flags(self):
        return self.flip_horizontal.get(), self.flip_vertical.get()

    def _refresh_zone_tile_layout(self):
        horizontal, vertical = self._display_flip_flags()
        for i, label in enumerate(self.zone_labels):
            row, col = divmod(i, 3)
            label.grid(row=row if vertical else 2-row, column=col if horizontal else 2-col,
                       padx=2, pady=3, sticky="ew")

    def _on_display_flip(self):
        self._refresh_zone_tile_layout()
        self.draw_result()

    def _set_monitor_180(self):
        self.flip_horizontal.set(True)
        self.flip_vertical.set(True)
        self._on_display_flip()

    def _freeze_latest_count(self):
        if self.last_result is not None and not self.count_locked:
            self.count_mode.set(self.last_result["auto"])
            self.on_count_change()

    def set_count_locked(self, locked):
        self.count_locked = locked
        for button in self.count_buttons:
            button.configure(state="disabled" if locked else "normal")
        self.freeze_count_button.configure(state="disabled" if locked or self.last_result is None else "normal")

    def select(self, route, version):
        self.position_frames.clear()
        self.total_points = len(route["steps"])
        name = route["id"]
        if name != route["name"]:
            name += " · " + route["name"]
        self.route_info.set(f"{version}  /  {name}  ·  {self.total_points}포인트")
        self.window_info.set("재생 구간  3–5초" if version == "VER1" else "안정화 후 2초 수집")
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        self.log.configure(state="disabled")
        self.last_point = None

    def refresh_ground_truth(self):
        self.log.tag_configure("ground_truth", elide=not self.show_ground_truth.get())
        self.draw_result()

    def draw_result(self):
        r = self.last_result
        gt = r["plan"] if r is not None and self.show_ground_truth.get() else None
        mode = self.count_mode.get()
        mode_text = "시나리오 인원 고정" if mode == SCENARIO_COUNT else (
            "AUTO · 인원 수 추정" if mode == AUTO_COUNT else f"{mode}명 고정")
        if gt is not None:
            mode_text += f"  /  정답 {gt['count']}명"
        self.fixed_count_status.set(mode_text)
        if r is None:
            self.current_text.set("-- 명  /  WAITING")
            self.detail_text.set("")
            self.overlay_text.set("대기 중")
            self._init_map_ax()
            self._paint_zones(np.zeros((3,3)), None)
            if self.show_xy_grid.get():
                self._draw_waypoint_grid()
            for i, label in enumerate(self.zone_labels, 1):
                label.configure(text=f"Z{i}\n--", bg="#EDF3F8")
            self.canvas.draw_idle()
            return
        support = np.zeros(9)
        indices = np.asarray(r["zones"], dtype=int) - 1
        support[indices] = r["probabilities"][indices]
        self.current_text.set(f"{r['count']} 명")
        self.detail_text.set(self._coordinate_text(r["xy"], gt))
        self._draw_coord_map(None, None, support, gt=gt, pred_count=r["count"], predicted_coordinates_m=r["xy"])

    def update_view(self, result, history, state, sampled, valid, elapsed, point):
        mode = self.count_mode.get()
        self.status.set(f"{state}   |   IQ {sampled}/40   ·   유효 CSI {valid}   |   {int(elapsed)}초")
        progress = f"{point} / {self.total_points} 포인트"
        if result and result["gate_xy"] is not None and result["exits"]:
            progress += f"  ·  퇴장 역산으로 이전 {result['revised_points']}개 지점 변경"
        self.progress_text.set(progress)
        if point != self.last_point:
            self.log.configure(state="normal")
            if point == 0:
                self.log.delete("1.0", "end")
            elif result is not None:
                self.log.insert("end", f"[{point:02d}] 표시 {result['count']}명", (),
                                f" / 정답 {result['plan']['count']}명", ("ground_truth",), "\n", ())
                self.log.see("end")
            self.log.configure(state="disabled")
            self.last_point = point
        if result is not self.last_result or mode != self.last_mode:
            self.last_result, self.last_mode = result, mode
            self.freeze_count_button.configure(state="disabled" if result is None or self.count_locked else "normal")
            self.draw_result()
        if history is None:
            if self.spec_im is not None:
                self.spec_im.remove()
                self.spec_im = None
                self.ax_spec.set_title("CSI MAGNITUDE | WAITING", loc="left", fontsize=9)
                self.spec_canvas.draw_idle()
            return
        if self.spec_im is None:
            self.spec_im = self.ax_spec.imshow(history, origin="lower", aspect="auto",
                                               interpolation="nearest", extent=[0,256,0,40],
                                               cmap="viridis", vmin=-55, vmax=-35)
        else:
            self.spec_im.set_data(history)
        values = history[np.isfinite(history)]
        if len(values):
            low, high = np.percentile(values, [5,95])
            self.spec_im.set_clim(low, max(high,low+.01))
        self.ax_spec.set_title(f"CSI MAGNITUDE (dB) | {valid} valid bursts", loc="left", fontsize=9)
        self.spec_canvas.draw_idle()

    def capture(self):
        self.root.update_idletasks()
        image = ImageGrab.grab(window=self.root.winfo_id())
        return ImageOps.pad(image, (1280,720), method=Image.Resampling.LANCZOS, color=self.bg)

    def _ax_dark(self, ax):
        ax.set_facecolor(self.panel)
        ax.tick_params(colors=self.muted, labelsize=8, length=0)
        for spine in ax.spines.values():
            spine.set_color(self.line)
        ax.xaxis.label.set_color(self.muted); ax.yaxis.label.set_color(self.muted)
        ax.title.set_color(self.fg)

    def _init_map_ax(self):
        ax = self.ax_map
        ax.clear()
        ax.set_axis_off()
        image_path = Path(__file__).resolve().parent / ROOM_IMAGE_NAME
        if image_path.exists():
            import matplotlib.image as mpimg
            if self._room_image is None:
                self._room_image = mpimg.imread(str(image_path))
            h, w = self._room_image.shape[:2]
            horizontal, vertical = self._display_flip_flags()
            display_image = np.flip(self._room_image,
                axis=tuple(axis for axis, enabled in ((1, horizontal), (0, vertical)) if enabled)) if horizontal or vertical else self._room_image
            ax.imshow(display_image, extent=[0, w, h, 0], interpolation='bilinear')
            ax.set_xlim(0, w); ax.set_ylim(h, 0)
            # Perspective floor quadrilateral in the provided 1408 x 1056 room image.
            # Order: far-left / far-right / near-right / near-left.
            self._floor_corners = np.asarray(FLOOR_CORNERS_BASE, dtype=float).copy()
            self._floor_corners[:, 0] *= w / 1408
            self._floor_corners[:, 1] *= h / 1056
            if horizontal:
                self._floor_corners[:, 0] = w - self._floor_corners[:, 0]
            if vertical:
                self._floor_corners[:, 1] = h - self._floor_corners[:, 1]
        else:
            ax.text(.5, .5, f'{ROOM_IMAGE_NAME} \ud30c\uc77c\uc744 \ucc3e\uc744 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4.',
                    transform=ax.transAxes, ha='center', va='center')
            self._floor_corners = None
        ax.set_aspect('equal', adjustable='box')

    def _coordinate_for_display(self, model_x_m, model_y_m):
        # From the front-right origin, x increases to the left and y to the back.
        x, y = float(model_x_m), float(model_y_m)
        horizontal, vertical = self._display_flip_flags()
        if horizontal:
            x = 2.5 - x
        if vertical:
            y = 2.5 - y
        return x, y

    def _floor_point(self, u, v):
        """Project model (x, y) from the front-right origin onto the room floor."""
        room_u = 1.0 - float(u)
        room_v = 1.0 - float(v)
        p = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        q = self._floor_corners
        A = []
        for (x, y), (X, Y) in zip(p, q):
            A.extend([[x, y, 1, 0, 0, 0, -x*X, -y*X, -X],
                      [0, 0, 0, x, y, 1, -x*Y, -y*Y, -Y]])
        _, _, vt = np.linalg.svd(np.array(A, dtype=float))
        H = vt[-1].reshape(3, 3)
        t = H @ np.array([room_u, room_v, 1.0])
        return t[:2] / t[2]

    def _paint_zones(self, prob, gt):
        if self._floor_corners is None:
            return
        for row in range(3):
            for col in range(3):
                p = float(prob[row, col]); u = col/3; v = row/3
                points = np.array([self._floor_point(u, v), self._floor_point(u+1/3, v),
                                   self._floor_point(u+1/3, v+1/3), self._floor_point(u, v+1/3)])
                filled = p > 0
                color = '#24B99E' if filled else '#81ACDB'
                self.ax_map.add_patch(Polygon(points, closed=True, facecolor=color,
                    alpha=(.10+.18*p) if filled else .035,
                    edgecolor='#158F7A' if filled else '#388FEB',
                    linewidth=1.4 if filled else .7, zorder=5))
                # Place the zone label toward the rear side of its cell so the
                # standing person icon does not cover the label.
                px, py = self._floor_point(u+1/6, v+0.11/3)
                if not ROOM_HAS_BAKED_ZONE_LABELS:
                    self.ax_map.text(px, py, f'Z{row*3+col+1}', ha='center', va='center', fontsize=10,
                        fontweight='bold', color='#FFFFFF' if filled else '#263C50',
                        bbox=dict(boxstyle='round,pad=.35', fc='#298E7D' if filled else '#FFFFFF',
                                  alpha=.90, ec='none'), zorder=12)
                if gt is not None and np.asarray(gt['zone'])[row, col]:
                    self.ax_map.add_patch(Polygon(points, closed=True, fill=False,
                        edgecolor='#F04F67', linewidth=2.4, linestyle='--', zorder=8))
        if ROOM_HAS_BAKED_ZONE_LABELS:
            self._replace_embedded_zone_labels(prob)

    def _replace_embedded_zone_labels(self, prob):
        """Paint correctly numbered badges over labels baked into rf_room.png.

        The PNG has its own Z1..Z9 labels in the OLD orientation. We do not
        overwrite/change the user's image file on disk: just add visible UI
        badges over those old text spots using the NEW room orientation.
        """
        h, w = self._room_image.shape[:2]
        scale_x, scale_y = w/1408.0, h/1056.0
        z = np.asarray(prob, dtype=float).reshape(3, 3)
        for old_idx, (ox, oy) in enumerate(BAKED_ZONE_LABEL_CENTERS):
            physical_row, physical_col = divmod(old_idx, 3)
            model_row = 2 - physical_row
            model_col = 2 - physical_col
            label = f'Z{3 * model_row + model_col + 1}'
            active = z[model_row, model_col] > 0
            x, y = ox*scale_x, oy*scale_y
            horizontal, vertical = self._display_flip_flags()
            if horizontal:
                x = w - x
            if vertical:
                y = h - y
            width, height = 58*scale_x, 46*scale_y
            self.ax_map.add_patch(FancyBboxPatch((x-width/2, y-height/2),
                width, height, boxstyle='round,pad=0,rounding_size=8',
                fc='#248F7A' if active else '#FFFFFF', ec='none',
                alpha=1.0, zorder=13))
            self.ax_map.text(x, y, label, ha='center', va='center',
                fontsize=12, fontweight='bold',
                color='white' if active else '#263C50', zorder=14)

    def _draw_waypoint_grid(self):
        """Draw the 30 coordinate grid points."""
        if self._floor_corners is None:
            return
        for y in range(5):
            for x in range(6):
                u = (x + 0.5) / 6
                v = (y + 0.5) / 6 if y < 4 else 5 / 6
                px, py = self._floor_point(u, v)
                display_x, display_y = self._coordinate_for_display(2.5 * u, 2.5 * v)
                self.ax_map.scatter([px], [py], s=18, c='#FBCB62',
                                    edgecolors='#204D74', linewidths=.8,
                                    zorder=15)
                self.ax_map.text(px+7, py-6, f'{display_x:.1f},{display_y:.1f}', fontsize=7, ha='left',
                    va='center', color='#14334C', fontweight='bold',
                    bbox=dict(boxstyle='round,pad=.14', fc='white', ec='none',
                              alpha=.73), zorder=16)
        # Axis meaning independent of perspective distortion.
        self.ax_map.text(0.03, 0.98,
            '표시 좌표: 오른쪽 아래 (0,0)  |  단위 m  |  밝은 점 = 예측 좌표 대표값',
            transform=self.ax_map.transAxes, ha='left', va='top',
            fontsize=10, fontweight='bold', color='#17364D', zorder=30,
            bbox=dict(fc='white', alpha=.88, ec='#DDE7EE', pad=6))

    def _coordinate_text(self, model_coordinates, gt=None):
        coords = [self._coordinate_for_display(*point) for point in model_coordinates
                  if len(point) == 2 and min(point) >= 0]
        if coords:
            text = '예측 좌표 (x,y) m: ' + ', '.join(f'({x:.2f}, {y:.2f})' for x, y in coords)
        else:
            text = '예측 좌표 (x,y) m: (-1, -1) · 빈 공간'
        if gt:
            gt_coords = ', '.join(f'({x:.2f}, {y:.2f})' for x, y in
                [self._coordinate_for_display(*point) for point in gt.get('coords_m', [])])
            if gt_coords:
                text += '   /   정답 좌표: ' + gt_coords
        return text

    def _draw_tracks(self):
        tracks, active = match_tracks(self.position_frames)
        for track, points in enumerate(tracks):
            pixels = np.array([self._floor_point(x / 2.5, y / 2.5) for (x, y), _ in points])
            inferred = np.array([virtual for _, virtual in points])
            color = TRACK_COLORS[track % len(TRACK_COLORS)]
            alpha = .95 if track in active else .45
            if len(points) > 1:
                segments = np.stack((pixels[:-1], pixels[1:]), axis=1)
                styles = ['dashed' if flag else 'solid' for flag in (inferred[:-1] | inferred[1:])]
                self.ax_map.add_collection(LineCollection(segments, colors=color, linestyles=styles,
                                                          linewidths=2.3, alpha=alpha, zorder=10))
            self.ax_map.plot(*pixels[~inferred].T, linestyle='none', marker='o', markersize=3.5,
                             color=color, alpha=alpha, zorder=10)
        return active

    def _draw_prediction_points(self, coordinates_m, active_tracks=()):
        if self._floor_corners is None:
            return
        h, w = self._room_image.shape[:2]
        radius = max(13.0, min(w, h) * 0.012)
        for index, point in enumerate(coordinates_m or []):
            if len(point) != 2 or min(point) < 0:
                continue
            model_x, model_y = map(float, point)
            px, py = self._floor_point(model_x / 2.5, model_y / 2.5)
            x, y = self._coordinate_for_display(model_x, model_y)
            track = active_tracks[index] if active_tracks else index
            color = TRACK_COLORS[track % len(TRACK_COLORS)] if active_tracks else '#FF315A'
            self.ax_map.add_patch(Circle((px, py), radius=radius,
                facecolor='#FF315A', edgecolor='#FFFFFF', linewidth=3.0,
                zorder=25))
            self.ax_map.add_patch(Circle((px, py), radius=radius * 1.55,
                fill=False, edgecolor=color if active_tracks else '#7A1028', linewidth=1.4,
                alpha=.9, zorder=24))
            self.ax_map.text(px + radius * 1.35, py - radius * 1.25,
                f'P{track+1} ({x:.2f}, {y:.2f})m', ha='left', va='bottom',
                fontsize=9, fontweight='bold', color='#6E1025',
                bbox=dict(boxstyle='round,pad=.30', fc='white', ec=color,
                          alpha=.95, linewidth=1.5), zorder=26)

    def _draw_coord_map(self, coord_prob, coord_candidates, zone_prob, gt=None,
                        pred_count=0, predicted_coordinates_m=None):
        # Pale zones show classifier support; bright markers show representative coordinates.
        self._init_map_ax()
        zone = np.asarray(zone_prob, dtype=float).reshape(3, 3)
        self._paint_zones(zone, gt)
        if self.show_xy_grid.get():
            self._draw_waypoint_grid()
        if predicted_coordinates_m is None:
            selected = np.argsort(zone.reshape(-1))[-int(pred_count):] if pred_count else []
            predicted_coordinates_m = [[.4167 + .8333 * (int(i) % 3),
                                        .4167 + .8333 * (int(i) // 3)] for i in selected]
        active_tracks = self._draw_tracks() if self.show_tracks.get() and self._floor_corners is not None else ()
        self._draw_prediction_points(predicted_coordinates_m, active_tracks)
        event = self.last_result
        if event and event["gate_xy"] is not None and (event["entries"] or event["exits"]) and self._floor_corners is not None:
            action, number = ("입장", event["entries"]) if event["entries"] else ("퇴장", event["exits"])
            x, y = event["gate_xy"]
            gate = self._floor_point(x / 2.5, y / 2.5)
            self.ax_map.annotate(f'Z3 {action} {number}명', xy=gate, xytext=(0, -22),
                                 textcoords='offset points', ha='center', va='top', zorder=28,
                                 fontsize=9, color='white', arrowprops=dict(arrowstyle='-', color='#48586A'),
                                 bbox=dict(boxstyle='round,pad=.28', fc='#48586A', ec='white'))

        for i, p in enumerate(zone.flat):
            self.zone_labels[i].configure(text=f'Z{i+1}\n{p:.0%}',
                bg='#B5EBDD' if p > 0 else '#EDF3F8')

        active = int(np.count_nonzero(zone > 0))
        self.overlay_text.set(f'\uc88c\ud45c \ud45c\uc2dc  |  {pred_count}\uba85 \uc608\uce21, \uad6c\uc5ed {active}\uac1c \uc9c0\uc9c0')

        # Critical fix: previous code deferred canvas drawing until *after*
        # save_eval(), so an error or stall there could leave the initial map
        # onscreen while the right-side Tk labels had already been updated.
        # Draw on the Tk main thread immediately before evaluating/saving.
        self.canvas.draw()


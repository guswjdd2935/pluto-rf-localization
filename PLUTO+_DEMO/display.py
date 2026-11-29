"""Audience widgets and plotting routines from the original RF 3×3 demo GUI."""
from pathlib import Path
import tkinter as tk
from tkinter import ttk
import numpy as np
from matplotlib import font_manager, rcParams
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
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

PERSON_COLORS = {"P1": "#cf242a", "P2": "#1874b7", "P3": "#238438"}

def draw_demo_route_map(app, route, upto_step):
    canvas = getattr(app, "demo_map_canvas", None)
    if canvas is None:
        return
    canvas.delete("all")
    canvas.create_text(
        110, 10, text="PLANNED ROUTE  /  Z1 AT TOP LEFT",
        fill="#5B6573", font=("Segoe UI", 8, "bold"),
    )
    left, top, width, height = 19, 25, 180, 100
    for row in range(3):
        for col in range(3):
            x0, y0 = left + col * width / 3, top + row * height / 3
            zone = row * 3 + col + 1
            fill = "#F1F7FC" if zone == 3 else "#F7F9FC"
            canvas.create_rectangle(
                x0, y0, x0 + width / 3, y0 + height / 3,
                fill=fill, outline="#B9C5D3", width=1,
            )
            canvas.create_text(x0 + 5, y0 + 4, text=f"Z{zone}", anchor="nw",
                               fill="#718095", font=("Segoe UI", 8))

    steps = route.get("steps", []) if route else []
    upto_step = min(max(0, upto_step), len(steps))
    tracks = {person: [] for person in PERSON_COLORS}
    current = {}
    count = 0
    visible_steps = steps[upto_step-1:upto_step] if route and route["fixed_default"] else steps[:upto_step]
    for step in visible_steps:
        people = step["positions"]
        current = {person["role"]: person for person in people}
        count = int(step["count"])
        for person in people:
            pid = person["role"]
            if pid in tracks:
                tracks[pid].append((float(person["x_m"]), float(person["y_m"])))

    def point_xy(position):
        x = left + max(0.0, min(2.5, position[0])) / 2.5 * width
        # This viewing transform places Z1 upper-left and Z3 upper-right.
        y = top + max(0.0, min(2.5, position[1])) / 2.5 * height
        return x, y

    for pid, points in tracks.items():
        if not points:
            continue
        color = PERSON_COLORS[pid]
        pixels = [point_xy(point) for point in points]
        if len(pixels) > 1:
            canvas.create_line(*[coordinate for point in pixels for coordinate in point],
                               fill=color, width=3, smooth=True, arrow=tk.LAST)
        for x, y in pixels[:-1]:
            canvas.create_oval(x - 3, y - 3, x + 3, y + 3,
                               fill=color, outline="white", width=1)
        if pid in current:
            x, y = point_xy((float(current[pid]["x_m"]), float(current[pid]["y_m"])))
            canvas.create_oval(x - 7, y - 7, x + 7, y + 7,
                               fill=color, outline="white", width=2)
            canvas.create_text(x, y - 13, text=pid, fill=color,
                               font=("Segoe UI", 8, "bold"))

    if upto_step:
        line = f"POINT {upto_step}/{len(steps)}   |   PLAN: {count} PERSON"
    else:
        line = "SELECT A DEMO ROUTE  |  PLANNED PATH"
    canvas.create_text(110, 143, text=line, fill="#253247",
                       font=("Segoe UI", 9, "bold"))
    for index, (pid, color) in enumerate(PERSON_COLORS.items()):
        x = 29 + index * 67
        canvas.create_oval(x, 164, x + 10, 174, fill=color, outline="")
        canvas.create_text(x + 15, 169, text=pid, anchor="w",
                           fill="#4D596A", font=("Segoe UI", 8))

class Display:
    def __init__(self, root):
        self.root = root
        self.flip_horizontal = tk.BooleanVar(value=True)
        self.flip_vertical = tk.BooleanVar(value=True)
        self.current_text = tk.StringVar(value="-- 명  /  WAITING")
        self.detail_text = tk.StringVar()
        self.status = tk.StringVar()
        self.overlay_text = tk.StringVar(value="대기 중")
        self.route_info = tk.StringVar()
        self.link = tk.StringVar()
        self.window_info = tk.StringVar()
        self._room_image = None
        self.route = None
        self.last_result = None
        self.last_point = None
        self.fixed = False
        self.spec_im = None
        self._layout()

    def _layout(self):
        self._theme()
        shell = tk.Frame(self.root, bg=self.bg)
        shell.pack(fill='both', expand=True, padx=15, pady=13)
        header = tk.Frame(shell, bg=self.panel, height=65)
        header.pack(fill='x', pady=(0, 12)); header.pack_propagate(False)
        tk.Label(header, text='RF 3x3  |  Pluto+ DEMO', bg=self.panel, fg=self.fg, font=('Malgun Gothic', 19, 'bold')).pack(side='left', padx=22)
        tk.Label(header, text='실측 신호 재생  ·  인원수 및 위치 추정', bg=self.panel, fg=self.muted, font=('Malgun Gothic', 10)).pack(side='left')
        tk.Label(header, text='REPLAY  ·  3D', bg=self.panel, fg=self.accent,
                 font=('Consolas', 10, 'bold')).pack(side='right', padx=23)
        content = tk.Frame(shell, bg=self.bg)
        content.pack(fill='both', expand=True)
        right = ttk.Frame(content, width=295, style='Side.TFrame')
        right.pack(side='right', fill='y', padx=(12, 0)); right.pack_propagate(False)
        main = ttk.Frame(content, style='Main.TFrame'); main.pack(side='left', fill='both', expand=True)

        left = ttk.Frame(content, width=255, style="Side.TFrame", padding=14)
        left.pack(side="left", fill="y", padx=(0,12), before=main)
        left.pack_propagate(False)
        ttk.Label(left, text="PLUTO+  /  DEMO", style="Side.TLabel",
                  font=("Malgun Gothic",14,"bold")).pack(anchor="w",pady=(8,1))
        ttk.Label(left, text="실제 Pluto+ 취득 IQ 재생", style="SideMuted.TLabel").pack(anchor="w",pady=(0,14))
        link = ttk.LabelFrame(left,text="TX / RX LINK",padding=10)
        link.pack(fill="x",pady=(0,14))
        for text in ("TX  |  2425 MHz ref  /  gain 0 dB", "RX  |  IQ replay  /  gain 25 dB"):
            ttk.Label(link,text=text).pack(anchor="w",pady=2)
        ttk.Label(link,textvariable=self.window_info).pack(anchor="w",pady=2)
        ttk.Label(link,textvariable=self.link,foreground="#138A63").pack(anchor="w",pady=(8,1))
        ttk.Label(left,text="데모 시나리오",style="Side.TLabel").pack(anchor="w",pady=(0,4))
        ttk.Label(left,textvariable=self.route_info,style="SideMuted.TLabel",wraplength=220).pack(anchor="w",pady=(0,10))
        ttk.Label(left,text="계획 경로  /  사람별 트랙",style="Side.TLabel").pack(anchor="w",pady=(0,3))
        self.demo_map_canvas = tk.Canvas(left,width=220,height=190,background="white",
                                         highlightthickness=1,highlightbackground="#D8DEE8")
        self.demo_map_canvas.pack(fill="x",pady=(0,12))
        ttk.Label(main, text='Demo console', style='H1.TLabel').pack(anchor='w', pady=(11, 1))
        ttk.Label(main, text='Recorded Pluto+ IQ  |  People count + zone localization', style='Small.TLabel').pack(anchor='w', pady=(0, 10))
        room_head = ttk.Frame(main, style='Main.TFrame')
        room_head.pack(fill='x', pady=(0, 5))
        ttk.Label(room_head, text='ROOM VIEW  /  3x3 ZONE OCCUPANCY',
                  style='SideMuted.TLabel').pack(side='left')
        ttk.Label(room_head, textvariable=self.overlay_text,
                  style='SideMuted.TLabel', foreground='#148C7A').pack(side='right')
        ttk.Checkbutton(room_head, text='\uC88C\uC6B0 \uB300\uCE6D', variable=self.flip_horizontal,
                        style='Toolbutton', command=self._on_display_flip).pack(side='right', padx=(0, 5))
        ttk.Checkbutton(room_head, text='\uC0C1\uD558 \uB300\uCE6D', variable=self.flip_vertical,
                        style='Toolbutton', command=self._on_display_flip).pack(side='right', padx=(0, 5))
        ttk.Button(room_head, text='180도 대칭 · Z1 왼쪽 위', command=self._set_monitor_180).pack(side='right', padx=(0, 5))
        self.fig = Figure(figsize=(8, 8), dpi=100, facecolor=self.bg)
        self.ax_map = self.fig.add_axes([.015, .10, .97, .87])
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        cw = self.canvas.get_tk_widget(); cw.configure(bg=self.bg, highlightthickness=0)
        cw.pack(fill='both', expand=True)
        ttk.Label(main,text="표시 좌표 기준: 오른쪽 아래 (0,0), 단위 m",style="Small.TLabel").pack(anchor="w",pady=(3,1))
        ttk.Label(main,textvariable=self.status,style="Small.TLabel").pack(anchor="w",pady=(4,8))
        countbox = ttk.LabelFrame(right, text='PEOPLE COUNT', padding=14); countbox.pack(fill='x', pady=(8, 11))
        ttk.Label(countbox, textvariable=self.current_text, style='Value.TLabel', wraplength=250).pack(anchor='w')
        ttk.Label(countbox, textvariable=self.detail_text, style='Data.TLabel', wraplength=240).pack(anchor='w', pady=(3, 3))
        zbox = ttk.LabelFrame(right, text='ZONE OCCUPANCY / ROOM VIEW', padding=10); zbox.pack(fill='x', pady=(0, 11))
        self.zone_labels = []
        for z in range(9):
            label = tk.Label(zbox,text=f"Z{z+1}\n--",bg="#EDF3F8",fg=self.fg,
                             font=("Malgun Gothic",10,"bold"),width=8,height=3)
            self.zone_labels.append(label)
        for k in range(3):
            zbox.columnconfigure(k,weight=1,uniform="zone")
        self._refresh_zone_tile_layout()
        spbox = ttk.LabelFrame(right, text='PLUTO+ CSI / RF SPECTRUM', padding=8); spbox.pack(fill='both', expand=True, pady=(0, 9))
        self.spec_fig = Figure(figsize=(3, 2), dpi=100, facecolor=self.panel)
        self.ax_spec = self.spec_fig.add_subplot(111)
        self.spec_fig.subplots_adjust(left=.18, right=.97, top=.84, bottom=.22)
        self.spec_canvas = FigureCanvasTkAgg(self.spec_fig, master=spbox)
        self.spec_canvas.get_tk_widget().pack(fill='both', expand=True)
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
            label.grid(row=col if vertical else 2-col, column=row if horizontal else 2-row,
                       padx=2, pady=3, sticky="ew")

    def _on_display_flip(self):
        self._refresh_zone_tile_layout()
        self.draw_result()

    def _set_monitor_180(self):
        self.flip_horizontal.set(True)
        self.flip_vertical.set(True)
        self._on_display_flip()

    def select(self, route, version):
        self.route = route
        self.route_info.set(f"{route['id']}  ·  {route['name']}  ·  {len(route['steps'])}포인트"
                            if route["id"] != route["name"] else f"{route['name']}  ·  {len(route['steps'])}포인트")
        window = "3–5 s" if version == "VER1" else "안정화 후 2초"
        self.window_info.set(f"Window  |  {window}  /  40 bursts")
        self.last_point = None

    def draw_result(self):
        r = self.last_result
        if r is None:
            self.current_text.set("-- 명  /  WAITING")
            self.detail_text.set("")
            self.overlay_text.set("대기 중")
            self._init_map_ax()
            self._paint_zones(np.zeros((3,3)), None)
            for i, label in enumerate(self.zone_labels, 1):
                label.configure(text=f"Z{i}\n--", bg="#EDF3F8")
            self.canvas.draw_idle()
            return
        gt = r["plan"]
        support = np.zeros(9)
        indices = np.asarray(r["zones"], dtype=int) - 1
        support[indices] = r["probabilities"][indices]
        label = f"고정 인원 {r['count']}명" if self.fixed else f"예측 {r['count']}명 / 정답 {gt['count']}명"
        self.current_text.set(f"{label}  /  {len(r['xy'])} 좌표")
        self.detail_text.set(self._coordinate_text(r["xy"], gt))
        self._draw_coord_map(None, None, support, gt=gt, pred_count=r["count"], predicted_coordinates_m=r["xy"])

    def update_view(self, result, history, state, fixed, sampled, valid, elapsed, point):
        self.link.set(state)
        self.status.set(f"{state}   |   IQ {sampled}/40   ·   유효 CSI {valid}   |   {int(elapsed)}초")
        if point != self.last_point:
            draw_demo_route_map(self, self.route, point)
            self.last_point = point
        if result is not self.last_result or self.fixed != fixed:
            self.last_result, self.fixed = result, fixed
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
        # Model x is room depth and model y is horizontal. The display uses
        # (horizontal, depth), with the lower-right corner as (0, 0).
        x, y = float(model_y_m), float(model_x_m)
        horizontal, vertical = self._display_flip_flags()
        if horizontal:
            x = 2.5 - x
        if vertical:
            y = 2.5 - y
        return x, y

    def _floor_point(self, u, v):
        """Map 3x3 *model* UV to user's physically oriented room image.

        Model UV: u increases as model_x (Z1 -> Z2 -> Z3),
                  v increases as model_y (Z1 -> Z4 -> Z7).
        Room UV:  u increases from left(4) to right(0),
                  v increases from back(5) to front(0).
        So model (u,v) -> physical (1-v, 1-u).
        No training labels, model outputs, RF/feature pipeline are changed.
        """
        room_u = 1.0 - float(v)
        room_v = 1.0 - float(u)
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
                filled = p >= getattr(self, 'occupancy_threshold', 0.1)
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
            model_row = 2 - physical_col
            model_col = 2 - physical_row
            label = f'Z{3 * model_row + model_col + 1}'
            active = z[model_row, model_col] >= .5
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

    def _draw_prediction_points(self, coordinates_m):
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
            self.ax_map.add_patch(Circle((px, py), radius=radius,
                facecolor='#FF315A', edgecolor='#FFFFFF', linewidth=3.0,
                zorder=25))
            self.ax_map.add_patch(Circle((px, py), radius=radius * 1.55,
                fill=False, edgecolor='#7A1028', linewidth=1.4,
                alpha=.9, zorder=24))
            self.ax_map.text(px + radius * 1.35, py - radius * 1.25,
                f'P{index+1} ({x:.2f}, {y:.2f})m', ha='left', va='bottom',
                fontsize=9, fontweight='bold', color='#6E1025',
                bbox=dict(boxstyle='round,pad=.30', fc='white', ec='#FF315A',
                          alpha=.95, linewidth=1.5), zorder=26)

    def _draw_coord_map(self, coord_prob, coord_candidates, zone_prob, gt=None,
                        pred_count=0, predicted_coordinates_m=None):
        # Pale zones show classifier support; bright markers show representative coordinates.
        self._init_map_ax()
        zone = np.asarray(zone_prob, dtype=float).reshape(3, 3)
        self._paint_zones(zone, gt)
        if predicted_coordinates_m is None:
            selected = np.argsort(zone.reshape(-1))[-int(pred_count):] if pred_count else []
            predicted_coordinates_m = [[.4167 + .8333 * (int(i) % 3),
                                        .4167 + .8333 * (int(i) // 3)] for i in selected]
        self._draw_prediction_points(predicted_coordinates_m)

        for i, p in enumerate(zone.flat):
            self.zone_labels[i].configure(text=f'Z{i+1}\n{p:.0%}',
                bg='#B5EBDD' if p >= getattr(self, 'occupancy_threshold', 0.1) else '#EDF3F8')

        active = int(np.count_nonzero(zone >= getattr(self, 'occupancy_threshold', 0.1)))
        self.overlay_text.set(f'\uc88c\ud45c \ud45c\uc2dc  |  {pred_count}\uba85 \uc608\uce21, \uad6c\uc5ed {active}\uac1c \uc9c0\uc9c0')

        # Critical fix: previous code deferred canvas drawing until *after*
        # save_eval(), so an error or stall there could leave the initial map
        # onscreen while the right-side Tk labels had already been updated.
        # Draw on the Tk main thread immediately before evaluating/saving.
        self.canvas.draw()

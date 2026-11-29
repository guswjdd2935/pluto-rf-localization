import json
import sys
import time

if __name__ == "__main__" and sys.platform == "win32" and sys.stderr is None:
    def startup_error(kind, error, trace):
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, f"{kind.__name__}: {error}", "PLUTO+ 데모 실행 오류", 16)
    sys.excepthook = startup_error

import tkinter as tk
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import ttk

import numpy as np
from display import Display
from recording import Recording


ROOT = Path(__file__).resolve().parent
VERSIONS = {"VER1 · 편집본": "VER1", "VER2 · 현장 재수집": "VER2"}
WINDOW = 2.0


def load_model():
    from inference import TinyCNN
    return TinyCNN()


def load_windows(version, route):
    windows = []
    for step in route["steps"]:
        path = ROOT / "data" / version / "clips" / (step["clip"] + ".npz")
        with np.load(path, allow_pickle=False) as z:
            csi = z["csi"]
            selected, valid = z["sampled_indices"], z["valid_indices"]
            if (len(selected) != 40 or not np.all(np.diff(selected)>0) or not len(valid)
                    or csi.shape != (len(valid),256) or not np.isfinite(csi).all()
                    or not np.all(np.isin(valid,selected)) or not np.all(np.diff(valid)>0)):
                raise ValueError(f"{step['clip']} 신호 데이터가 올바르지 않습니다.")
            arrival = (z["received_ms"][selected] / 1000 if "received_ms" in z
                       else (np.arange(40)+1) * WINDOW / 40)
        heat = np.full((40,256), np.nan, dtype=np.float32)
        heat[np.searchsorted(selected,valid)] = 20*np.log10(np.maximum(np.abs(csi),1e-12))
        windows.append((csi, heat, arrival, step["count"]))
    return windows


class Demo:
    def __init__(self, root):
        self.root = root
        root.title("RF 3x3 Pluto+ Demo")
        self.panel = tk.Toplevel(root)
        self.panel.title("PLUTO+ · 데모 조작")
        self.panel.configure(bg="#f1f5f5")
        self.panel.protocol("WM_DELETE_WINDOW", self.panel.withdraw)
        sw,sh = root.winfo_screenwidth(),root.winfo_screenheight()
        w = min(1570,max(980,sw-48))
        h = min(900,max(620,sh-90))
        root.geometry(f"{w}x{h}+12+38")
        root.minsize(980,620)
        self.panel.geometry(f"344x{min(605,max(490,sh-110))}+{max(0,min(sw-365,w+28))}+38")
        self.panel.minsize(315,483)
        self.renderer = Display(root)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.initializing = self.pool.submit(load_model)
        self.model = None
        self.future = self.rec = self.windows = self.result = self.history = None
        self.sampled = self.valid = self.index = 0
        self.elapsed = 0.0
        self.state = "대기"
        self.dirty = True
        self.closed = False
        self.version = tk.StringVar(value=next(iter(VERSIONS)))
        self.scenario = tk.StringVar()
        self.fixed = tk.BooleanVar()
        self.note = tk.StringVar(value="Tiny CNN 준비 중…")
        self.rec_note = tk.StringVar(value="")
        self.plan = tk.StringVar()
        self.library = {v:json.loads((ROOT/"data"/v/"routes.json").read_text(encoding="utf-8"))
                        for v in VERSIONS.values()}
        self.build_panel()
        self.set_version()
        root.bind("<F2>",lambda _: self.show_panel())
        root.bind("<F11>",lambda _: self.fullscreen())
        root.bind("<Escape>",lambda _: root.attributes("-fullscreen",False))
        root.protocol("WM_DELETE_WINDOW",self.close)
        self.job = root.after(20,self.tick)

    def build_panel(self):
        body = tk.Frame(self.panel,bg="#f1f5f5",padx=20,pady=15)
        body.pack(fill="both",expand=True)
        def label(text=None,var=None,size=11,color="#294653",bold=False):
            w = tk.Label(body,text=text,textvariable=var,bg="#f1f5f5",fg=color,anchor="w",
                         justify="left",wraplength=305,font=("Malgun Gothic",size,"bold" if bold else "normal"))
            w.pack(fill="x",pady=(4,2))
        label("데모 조작",size=19,bold=True)
        label("데이터 버전")
        self.versions = ttk.Combobox(body,state="readonly",values=tuple(VERSIONS),textvariable=self.version)
        self.versions.pack(fill="x",ipady=3)
        self.versions.bind("<<ComboboxSelected>>",lambda _: self.set_version())
        label("시나리오")
        self.routes = ttk.Combobox(body,state="readonly",textvariable=self.scenario)
        self.routes.pack(fill="x",ipady=3)
        self.routes.bind("<<ComboboxSelected>>",lambda _: self.select_route())
        label(var=self.plan,size=10,color="#476975")
        self.fixed_btn = ttk.Checkbutton(body,text="시나리오 인원 고정",variable=self.fixed,command=self.reset_view)
        self.fixed_btn.pack(anchor="w",pady=(7,2))
        row = tk.Frame(body,bg="#f1f5f5")
        row.pack(fill="x",pady=(11,4))
        self.play_btn = ttk.Button(row,text="재생 시작",command=self.start,state="disabled")
        self.play_btn.pack(side="left",expand=True,fill="x",ipady=4,padx=(0,5))
        self.stop_btn = ttk.Button(row,text="중지",command=self.stop,state="disabled")
        self.stop_btn.pack(side="left",expand=True,fill="x",ipady=4)
        label(var=self.note,size=10,color="#007466")
        ttk.Separator(body).pack(fill="x",pady=9)
        self.record_btn = ttk.Button(body,text="관객 화면 녹화 시작",command=self.record)
        self.record_btn.pack(fill="x",ipady=4)
        label(var=self.rec_note,size=9)
        ttk.Button(body,text="관객 화면 전체 화면 (F11)",command=self.fullscreen).pack(fill="x",pady=5)

    def redraw(self):
        self.dirty = True

    def fullscreen(self):
        self.root.attributes("-fullscreen",not self.root.attributes("-fullscreen"))

    def show_panel(self):
        self.panel.deiconify()
        self.panel.lift()

    def set_version(self):
        previous = getattr(self,"choices",{}).get(self.scenario.get(),{}).get("id","DEMO_6")
        routes = self.library[VERSIONS[self.version.get()]]
        self.choices = {}
        for route in sorted(routes,key=lambda r: (not r["fixed_default"],r["id"])):
            name = route["id"]
            if route["name"] != name:
                name += " · "+route["name"]
            self.choices[f"{name}   /   {len(route['steps'])}포인트"] = route
        self.routes.configure(values=list(self.choices))
        selected = next((i for i,r in enumerate(self.choices.values()) if r["id"]==previous),0)
        self.routes.current(selected)
        self.select_route()

    def select_route(self):
        route = self.choices[self.scenario.get()]
        self.renderer.select(route,VERSIONS[self.version.get()])
        counts = [s["count"] for s in route["steps"]]
        flow = [n for i,n in enumerate(counts) if not i or n!=counts[i-1]]
        self.plan.set(" → ".join(map(str,flow))+f"명   ·   {len(counts)*2}초")
        self.fixed.set(route["fixed_default"])
        self.reset_view()

    def reset_view(self):
        self.result = self.history = None
        self.elapsed = self.sampled = self.valid = 0
        self.index = 0
        self.state = "대기"
        if self.model:
            self.note.set("재생 준비 완료")
        self.redraw()

    def lock(self, playing):
        for w in (self.versions,self.routes):
            w.configure(state="disabled" if playing else "readonly")
        self.fixed_btn.configure(state="disabled" if playing else "normal")
        self.play_btn.configure(state="disabled" if playing or self.model is None else "normal")
        self.stop_btn.configure(state="normal" if playing else "disabled")

    def start(self):
        if self.windows is not None or self.model is None:
            return
        self.reset_view()
        route = self.choices[self.scenario.get()]
        try:
            self.windows = load_windows(VERSIONS[self.version.get()], route)
        except (OSError,ValueError,KeyError) as exc:
            self.note.set(f"데이터 오류 · {exc}")
            return
        self.index = 0
        self.future = None
        self.started = time.monotonic()
        self.state = "신호 재생 중"
        self.lock(True)

    def stop(self, completed=False):
        if self.future:
            self.future.cancel()
            self.future = None
        self.windows = None
        self.state = "재생 완료" if completed else "재생 중지"
        self.note.set(self.state)
        self.lock(False)
        self.redraw()

    def advance(self, now):
        self.elapsed = min(now-self.started,len(self.windows)*WINDOW)
        t = max(0,self.elapsed-self.index*WINDOW)
        csi,heat,arrival,count = self.windows[self.index]
        self.sampled = int(np.searchsorted(arrival,t,side="right"))
        self.valid = int(np.isfinite(heat[:self.sampled,0]).sum())
        prior = self.windows[self.index-1][1] if self.index else np.full_like(heat,np.nan)
        self.history = np.concatenate((prior[self.sampled:],heat[:self.sampled]))
        self.note.set(f"{self.index+1} / {len(self.windows)} 포인트   ·   {self.elapsed:.1f}초")
        if t>=WINDOW and self.future is None:
            self.future = self.pool.submit(self.model.predict,csi,count if self.fixed.get() else None)
        if self.future is not None and self.future.done():
            self.result = self.future.result()
            point = self.choices[self.scenario.get()]["steps"][self.index]
            truth = np.zeros((3,3),dtype=bool)
            for person in point["positions"]:
                truth.flat[person["zone"]-1] = True
            self.result["plan"] = {"count": point["count"], "zone": truth,
                                   "coords_m":[(p["x_m"],p["y_m"]) for p in point["positions"]]}
            self.future = None
            self.index += 1
            if self.index == len(self.windows):
                self.stop(completed=True)
        self.redraw()

    def record(self):
        if self.rec:
            self.finish_recording()
            return
        try:
            self.rec = Recording(ROOT/"recordings",self.renderer.capture())
            self.next_capture = time.monotonic() + 1 / self.rec.fps
            self.record_btn.configure(text="녹화 종료 및 저장")
            self.rec_note.set("녹화 중 · 관객 화면 1280 × 720")
        except OSError as exc:
            self.rec_note.set(f"녹화 시작 오류 · {exc}")

    def finish_recording(self):
        rec,self.rec = self.rec,None
        try:
            path = rec.finish()
            self.rec_note.set(f"저장 완료 · recordings/{path.name}")
        except OSError as exc:
            self.rec_note.set(f"영상 저장 오류 · {exc}")
        self.record_btn.configure(text="관객 화면 녹화 시작")

    def tick(self):
        if self.initializing is not None and self.initializing.done():
            try:
                self.model = self.initializing.result()
                self.note.set("재생 준비 완료")
                self.lock(False)
            except Exception as exc:
                self.note.set(f"모델 준비 오류 · {exc}")
            self.initializing = None
        if self.windows is not None:
            try:
                self.advance(time.monotonic())
            except Exception as exc:
                self.stop()
                self.note.set(f"추론 오류 · {exc}")
        if self.dirty:
            self.renderer.update_view(self.result,self.history,self.state,self.fixed.get(),
                                      self.sampled,self.valid,self.elapsed,self.index)
            self.dirty = False
        if self.rec and time.monotonic() >= self.next_capture:
            try:
                self.next_capture = time.monotonic() + 1 / self.rec.fps
                self.rec.append(self.renderer.capture())
            except (OSError,OverflowError) as exc:
                self.finish_recording()
                self.rec_note.set(f"{self.rec_note.get()} · {exc}")
        self.job = self.root.after(55,self.tick)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.root.after_cancel(self.job)
        if self.rec:
            self.finish_recording()
        self.pool.shutdown(wait=False,cancel_futures=True)
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = Demo(root)
    root.mainloop()

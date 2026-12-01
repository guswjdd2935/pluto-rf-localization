import csv
import tkinter as tk
from tkinter import ttk


def show_scores(panel, csv_path, presets):
    name = "top10_scores"
    if name in panel.children:
        panel.children[name].deiconify()
        panel.children[name].lift()
        return
    with csv_path.open(encoding="utf-8-sig", newline="") as handle:
        scores = {(r["version"], r["route"], int(r["first"]), int(r["last"]),
                   r["model"], r["method"], r["gate"] == "True"): r for r in csv.DictReader(handle)}
    rows = [scores[s["version"], s["route"], s["first"], s["last"], s["model"],
                   s["method"], s["gate"] == "on"] for s in presets]

    view = tk.Toplevel(panel, name=name)
    view.title("TOP 10 평가표 · 포인트별 계획 인원 고정")
    view.bind("<Escape>", lambda _: view.destroy())
    body = ttk.Frame(view, padding=12)
    body.pack(fill="both", expand=True)
    headings = ("순번", "데이터", "시나리오", "원본 구간", "모델", "빈방", "평균 오차", "유인 평균", "구역 일치", "한 칸 이내")
    table = ttk.Treeview(body, columns=headings, show="headings", height=len(rows)+1, selectmode="browse")
    for col, width in zip(headings, (48, 76, 84, 76, 88, 56, 90, 90, 82, 82)):
        table.heading(col, text=col)
        table.column(col, width=width, minwidth=width, anchor="center")
    table.pack(fill="both", expand=True)
    total = empty = exact = near = 0
    error_sum = 0.0
    for rank, r in enumerate(rows, 1):
        n = int(r["last"]) - int(r["first"]) + 1
        e = int(r["empty"])
        error = float(r["error_m"]) * 100
        occupied = float(r["occupied_error_m"]) * 100
        total += n
        empty += e
        exact += int(r["exact"])
        near += int(r["near"])
        error_sum += error * n
        table.insert("", "end", values=(rank, "편집본" if r["version"] == "VER1" else "재수집본",
                     r["route"], f"{r['first']}–{r['last']}", r["model"], e, f"{error:.2f} cm", f"{occupied:.2f} cm",
                     f"{r['exact']}/{n}", f"{r['near']}/{n}"))
    table.insert("", "end", values=("전체", "", "", "", "", empty, f"{error_sum/total:.2f} cm",
                 f"{error_sum/(total-empty):.2f} cm", f"{exact}/{total}", f"{near}/{total}"))
    ttk.Label(body, text="빈방은 오차 0 cm로 집계합니다. 한 칸 이내는 전원이 정답 구역 또는 상하좌우 이웃에 있는 포인트입니다.").pack(anchor="w", pady=(8, 0))

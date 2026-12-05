"""
results/ 의 CSV를 읽어 보고서용 그래프를 figures/ 에 PNG로 저장한다.

  python plot.py                    # 고른 배치(uniform) 결과로 그리기
  python plot.py --layout clustered # 몰린 배치 결과로 그리기

필요: matplotlib (pip install matplotlib)
"""

import argparse
import csv
import os
import statistics
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

import nn_two_opt
import simulated_annealing
from main import SA_PARAMS, instance_seed
from tsp_utils import distance_matrix, make_cities

# ---------- 한글 글꼴: 있는 것 중 첫 번째를 쓴다 (윈도우/맥/리눅스) ----------
_KOREAN_FONTS = ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]
_available = {f.name for f in font_manager.fontManager.ttflist}
for _name in _KOREAN_FONTS:
    if _name in _available:
        plt.rcParams["font.family"] = _name
        break
plt.rcParams["axes.unicode_minus"] = False

# ---------- 방식마다 색과 표식을 고정한다 (어느 그래프에서나 같은 방식 = 같은 색) ----------
STYLE = {
    "brute_force": {"label": "완전탐색", "color": "#257de0", "marker": "o"},
    "nn_2opt": {"label": "최근접 이웃 + 2-opt", "color": "#f47230", "marker": "s"},
    "sa": {"label": "시뮬레이티드 어닐링", "color": "#00b894", "marker": "^"},
    "nn_only": {"label": "최근접 이웃만", "color": "#9c9c9c", "marker": "D"},
}
INK = "#333333"
GRID = "#e5e5e5"
FIG_DIR = "figures"


def setup_axes(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=13, color=INK, loc="left", pad=12)
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=INK)


def save(fig, name, rect=None):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout(rect=rect)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  → 저장: {path}")


def read_csv(path):
    if not os.path.exists(path):
        print(f"  (건너뜀: {path} 없음 — main.py를 먼저 실행하세요)")
        return None
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def median_by(rows, key_n, method, field):
    """같은 n, 같은 방식의 여러 배치 결과 중 중앙값."""
    vals = [float(r[field]) for r in rows if int(r["n"]) == key_n and r["method"] == method]
    return statistics.median(vals) if vals else None


def line_chart(rows, methods, field, title, ylabel, name, log=True, xlog=False):
    sizes = sorted({int(r["n"]) for r in rows})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in methods:
        st = STYLE[m]
        ys = [median_by(rows, n, m, field) for n in sizes]
        ax.plot(sizes, ys, color=st["color"], marker=st["marker"], markersize=7,
                linewidth=2, label=st["label"])
        # 끝점에 직접 이름표
        ax.annotate(st["label"], (sizes[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    if log:
        ax.set_yscale("log")
    if xlog:
        ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlim(right=sizes[-1] * (1.5 if xlog else 1.15))
    setup_axes(ax, title, "도시 수 n", ylabel)
    ax.legend(frameon=False, loc="upper left")
    save(fig, name)


# ------------------------------------------------------------
def plot_a(layout):
    rows = read_csv(f"results/exp_A_accuracy_{layout}.csv")
    if not rows:
        return
    methods = ["brute_force", "nn_2opt", "sa"]
    line_chart(rows, methods, "time_sec", "실험 A · 실행 시간 (배치 10개의 중앙값, 로그 눈금)",
               "시간 (초)", f"A_time_{layout}.png")
    line_chart(rows, methods, "ops", "실험 A · 거리 계산 횟수 (로그 눈금)",
               "거리 계산 횟수", f"A_ops_{layout}.png")
    line_chart(rows, methods, "peak_mem_kb", "실험 A · 최대 메모리 (tracemalloc)",
               "최대 메모리 (KB)", f"A_mem_{layout}.png", log=False)

    # 격차: 평균 막대 (완전탐색은 정의상 0%라 제외)
    sizes = sorted({int(r["n"]) for r in rows})
    series = {"nn_only": [], "nn_2opt": [], "sa": []}
    for n in sizes:
        nn = [float(r["extra"].split("=")[1].rstrip("%")) for r in rows
              if int(r["n"]) == n and r["method"] == "nn_2opt"]
        series["nn_only"].append(statistics.mean(nn))
        for m in ["nn_2opt", "sa"]:
            series[m].append(statistics.mean(float(r["gap_pct"]) for r in rows
                                             if int(r["n"]) == n and r["method"] == m))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.26
    for k, m in enumerate(series):
        xs = [i + (k - 1) * width for i in range(len(sizes))]
        ax.bar(xs, series[m], width=width - 0.03, color=STYLE[m]["color"], label=STYLE[m]["label"])
        # 0%인 막대도 보이도록 값을 막대 위에 적는다
        for x, v in zip(xs, series[m]):
            ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(n) for n in sizes])
    setup_axes(ax, "실험 A · 정답과의 격차 평균 (완전탐색 = 0%)", "도시 수 n", "격차 (%)")
    ax.legend(frameon=False)
    save(fig, f"A_gap_{layout}.png")


def plot_b(layout):
    rows = read_csv(f"results/exp_B_scaling_{layout}.csv")
    if not rows:
        return
    methods = ["nn_2opt", "sa"]
    line_chart(rows, methods, "time_sec", "실험 B · 실행 시간 (배치 5개의 중앙값, 양쪽 로그 눈금)",
               "시간 (초)", f"B_time_{layout}.png", xlog=True)
    line_chart(rows, methods, "ops", "실험 B · 거리 계산 횟수 (양쪽 로그 눈금)",
               "거리 계산 횟수", f"B_ops_{layout}.png", xlog=True)

    sizes = sorted({int(r["n"]) for r in rows})
    fig, ax = plt.subplots(figsize=(7, 4.5))
    width = 0.38
    for k, m in enumerate(methods):
        ys = [statistics.mean(float(r["gap_vs_best_pct"]) for r in rows
                              if int(r["n"]) == n and r["method"] == m) for n in sizes]
        xs = [i + (k - 0.5) * width for i in range(len(sizes))]
        ax.bar(xs, ys, width=width - 0.04, color=STYLE[m]["color"], label=STYLE[m]["label"])
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(n) for n in sizes])
    setup_axes(ax, "실험 B · 두 방식 중 짧은 쪽 대비 격차 평균 (정답 아님)", "도시 수 n", "격차 (%)")
    ax.legend(frameon=False)
    save(fig, f"B_gap_{layout}.png")


def plot_d(layout):
    rows = read_csv(f"results/exp_D_sa_tuning_{layout}.csv")
    if not rows:
        return
    sizes = sorted({int(r["n"]) for r in rows})
    budgets = sorted({int(r["iters_per_city"]) for r in rows})
    colors = ["#257de0", "#f47230"]
    markers = ["o", "s"]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.axhline(0, color="#888888", linewidth=1, linestyle="--")
    ax.annotate("최근접 이웃 + 2-opt 수준", (budgets[0], 0), xytext=(0, 6),
                textcoords="offset points", fontsize=9, color="#666666")
    for k, n in enumerate(sizes):
        ys = [statistics.mean(float(r["vs_2opt_pct"]) for r in rows
                              if int(r["n"]) == n and int(r["iters_per_city"]) == b) for b in budgets]
        ax.plot(budgets, ys, color=colors[k % 2], marker=markers[k % 2], markersize=7,
                linewidth=2, label=f"n = {n}")
    ax.set_xscale("log")
    ax.set_xticks(budgets)
    ax.set_xticklabels([str(b) for b in budgets])
    setup_axes(ax, "실험 D · SA 시도 횟수에 따른 품질 (0보다 아래 = 2-opt보다 짧음)",
               "도시 1개당 시도 횟수 (로그 눈금)", "2-opt 대비 길이 차이 (%)")
    ax.legend(frameon=False)
    save(fig, f"D_sa_tuning_{layout}.png")


def plot_tours(layout, n=100, idx=0):
    """같은 도시 배치에서 두 방식이 만든 경로를 나란히 그린다 (실행 결과 캡처용)."""
    cities = make_cities(n, instance_seed(n, idx), layout)
    dist = distance_matrix(cities)
    results = {
        "nn_only": {"tour": nn_two_opt.nearest_neighbor(dist)[0]},
        "nn_2opt": nn_two_opt.solve(dist),
        "sa": simulated_annealing.solve(dist, **SA_PARAMS),
    }
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    for ax, (m, r) in zip(axes, results.items()):
        tour = r["tour"] + [r["tour"][0]]
        length = sum(dist[tour[k]][tour[k + 1]] for k in range(n))
        ax.plot([cities[c][0] for c in tour], [cities[c][1] for c in tour],
                color=STYLE[m]["color"], linewidth=1.5)
        ax.scatter([x for x, _ in cities], [y for _, y in cities], s=12, color=INK, zorder=3)
        ax.scatter([cities[0][0]], [cities[0][1]], s=60, color=INK, marker="*", zorder=4)
        ax.set_title(f"{STYLE[m]['label']}\n길이 {length:.1f}", fontsize=11, color=INK)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#dddddd")
    fig.suptitle(f"같은 도시 {n}개에서 만든 경로 (★ = 출발 도시)", fontsize=13, color=INK)
    save(fig, f"tours_n{n}_{layout}.png", rect=(0, 0, 1, 0.93))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=["uniform", "clustered"], default="uniform")
    args = parser.parse_args()
    plot_a(args.layout)
    plot_b(args.layout)
    plot_d(args.layout)
    plot_tours(args.layout)


if __name__ == "__main__":
    main()

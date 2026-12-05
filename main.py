"""
외판원 문제(TSP) 세 방식 비교 실험 — 실행 파일

  python main.py              # 실험 C → A → B → D 전부
  python main.py --exp A      # 실험 A만
  python main.py --quick      # 빠르게 확인 (반복 1회, 크기 축소)
  python main.py --layout clustered   # 몰린 배치로 실험

결과는 results/ 폴더에 CSV로, 입력 도시는 data/ 폴더에 저장된다.

측정 방법 
  - 시간  : time.perf_counter, 같은 입력을 REPEAT번 돌려 중앙값
  - 메모리: tracemalloc 최대 사용량, 시간 측정과 따로 한 번 더 실행
  - 연산 횟수: 거리표에서 거리를 꺼내 쓴 횟수 (각 방식이 직접 셈)
  - 격차: (경로 길이 − 기준 길이) ÷ 기준 길이 × 100
"""

import argparse
import csv
import os
import platform
import statistics
import sys
import time
import tracemalloc

import brute_force
import nn_two_opt
import simulated_annealing
from tsp_utils import (distance_matrix, is_valid_tour, make_circle_cities, make_cities,
                       save_cities, tour_length)

RESULT_DIR = "results"
DATA_DIR = "data"

# SA 매개변수
SA_PARAMS = {"iters_per_city": 2000, "seed": 0}


# ------------------------------------------------------------
# 측정 도구
# ------------------------------------------------------------
def measure(solver, dist, repeat):
    times = []
    result = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        result = solver(dist)
        times.append(time.perf_counter() - t0)

    # 메모리는 tracemalloc이 실행을 느리게 하므로 시간 측정과 따로 잰다
    tracemalloc.start()
    tracemalloc.reset_peak()
    solver(dist)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 결과가 올바른 경로인지 늘 확인
    n = len(dist)
    assert is_valid_tour(result["tour"], n), "잘못된 경로가 나왔습니다"
    assert abs(tour_length(dist, result["tour"]) - result["length"]) < 1e-6, "길이 계산이 맞지 않습니다"

    return {
        "time_sec": statistics.median(times),
        "peak_mem_kb": peak / 1024,
        "length": result["length"],
        "ops": result["ops"],
        "raw": result,
    }


def gap(length, ref):
    return (length - ref) / ref * 100.0


METHODS = {
    "brute_force": lambda d: brute_force.solve(d),
    "nn_2opt": lambda d: nn_two_opt.solve(d),
    "sa": lambda d: simulated_annealing.solve(d, **SA_PARAMS),
}


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"  → 저장: {path}")


def instance_seed(n, idx):
    #도시 수와 배치 번호로 시드를 정한다. 누가 돌려도 같은 도시가 나온다.
    return 1000 * n + idx


# ------------------------------------------------------------
# 실험 C: 검증
# ------------------------------------------------------------
def experiment_c(args):
    print("\n[실험 C] 구현 검증")
    rows = []
    ok = True

    # (1) 원 위의 도시: 정답이 정n각형 둘레라는 것을 미리 안다
    for n in [4, 5, 6, 7, 8]:
        cities = make_circle_cities(n)
        dist = distance_matrix(cities)
        expected = tour_length(dist, list(range(n)))
        for name, solver in METHODS.items():
            r = solver(dist)
            match = abs(r["length"] - expected) < 1e-9
            ok &= match if name == "brute_force" else True
            rows.append({"case": f"circle_n{n}", "method": name, "length": round(r["length"], 6),
                         "expected": round(expected, 6), "match": match})

    # (2) 무작위 도시 4~5개: 완전탐색 정답보다 짧은 답이 나오면 구현이 틀린 것
    for n in [4, 5]:
        for idx in range(10):
            dist = distance_matrix(make_cities(n, instance_seed(n, idx), args.layout))
            opt = brute_force.solve(dist)["length"]
            for name in ["nn_2opt", "sa"]:
                r = METHODS[name](dist)
                not_shorter = r["length"] >= opt - 1e-9
                ok &= not_shorter
                rows.append({"case": f"random_n{n}_{idx}", "method": name,
                             "length": round(r["length"], 6), "expected": round(opt, 6),
                             "match": abs(r["length"] - opt) < 1e-9})

    write_csv(os.path.join(RESULT_DIR, f"exp_C_verify_{args.layout}.csv"), rows)
    print("  검증 결과:", "통과" if ok else "실패 — 구현을 확인하세요")
    return ok


# ------------------------------------------------------------
# 실험 A: 정확도 (작은 n, 세 방식 모두)
# ------------------------------------------------------------
def experiment_a(args):
    print("\n[실험 A] 정확도 — 정답과의 격차")
    sizes = [5, 6, 7, 8] if args.quick else [5, 6, 7, 8, 9, 10]
    count = 3 if args.quick else 10
    rows = []

    for n in sizes:
        for idx in range(count):
            cities = make_cities(n, instance_seed(n, idx), args.layout)
            save_cities(os.path.join(DATA_DIR, f"{args.layout}_n{n}_{idx}.csv"), cities)
            dist = distance_matrix(cities)

            results = {name: measure(solver, dist, args.repeat) for name, solver in METHODS.items()}
            opt = results["brute_force"]["length"]

            for name, m in results.items():
                row = {"n": n, "instance": idx, "method": name,
                       "length": round(m["length"], 4), "gap_pct": round(gap(m["length"], opt), 4),
                       "time_sec": m["time_sec"], "peak_mem_kb": round(m["peak_mem_kb"], 2),
                       "ops": m["ops"]}
                if name == "nn_2opt":
                    row["extra"] = f"nn_only_gap={gap(m['raw']['nn_length'], opt):.2f}%"
                else:
                    row["extra"] = ""
                rows.append(row)

        bf_t = statistics.median(r["time_sec"] for r in rows if r["n"] == n and r["method"] == "brute_force")
        print(f"  n={n:2d} 완료 (완전탐색 시간 중앙값 {bf_t:.4f}초)")

    write_csv(os.path.join(RESULT_DIR, f"exp_A_accuracy_{args.layout}.csv"), rows)


# ------------------------------------------------------------
# 실험 B: 도시가 많을 때 (완전탐색 제외)
# ------------------------------------------------------------
def experiment_b(args):
    print("\n[실험 B] 도시 수가 커질 때 — 최근접 이웃+2-opt vs SA")
    sizes = [10, 50, 100] if args.quick else [10, 50, 100, 200, 500]
    count = 2 if args.quick else 5
    rows = []

    for n in sizes:
        for idx in range(count):
            cities = make_cities(n, instance_seed(n, idx), args.layout)
            save_cities(os.path.join(DATA_DIR, f"{args.layout}_n{n}_{idx}.csv"), cities)
            dist = distance_matrix(cities)

            results = {name: measure(METHODS[name], dist, args.repeat) for name in ["nn_2opt", "sa"]}
            # 정답을 모르므로 두 방식 중 더 짧은 값을 기준으로 삼는다 (정답이 아님!)
            ref = min(m["length"] for m in results.values())

            for name, m in results.items():
                raw = m["raw"]
                if name == "nn_2opt":
                    extra = (f"nn_length={raw['nn_length']:.2f};passes={raw['passes']};"
                             f"improvements={raw['improvements']}")
                else:
                    extra = f"init_length={raw['init_length']:.2f};accepted={raw['accepted']};iters={raw['iters']}"
                rows.append({"n": n, "instance": idx, "method": name,
                             "length": round(m["length"], 4),
                             "gap_vs_best_pct": round(gap(m["length"], ref), 4),
                             "time_sec": m["time_sec"], "peak_mem_kb": round(m["peak_mem_kb"], 2),
                             "ops": m["ops"], "extra": extra})
            print(f"  n={n:3d} #{idx} 완료  "
                  f"2opt {results['nn_2opt']['length']:.1f} ({results['nn_2opt']['time_sec']:.3f}s)  "
                  f"SA {results['sa']['length']:.1f} ({results['sa']['time_sec']:.3f}s)")

    write_csv(os.path.join(RESULT_DIR, f"exp_B_scaling_{args.layout}.csv"), rows)


# ------------------------------------------------------------
# 실험 D: SA 매개변수에 따른 변화 (추가 실험)
# ------------------------------------------------------------
def experiment_d(args):
    print("\n[실험 D] SA 시도 횟수(iters_per_city)에 따른 품질과 시간")
    sizes = [100] if args.quick else [100, 500]
    budgets = [200, 1000, 2000, 8000] if args.quick else [200, 1000, 2000, 8000, 20000]
    count = 2 if args.quick else 5
    rows = []

    for n in sizes:
        for idx in range(count):
            dist = distance_matrix(make_cities(n, instance_seed(n, idx), args.layout))
            base = nn_two_opt.solve(dist)["length"]  # 비교 기준: 최근접 이웃+2-opt
            for ipc in budgets:
                t0 = time.perf_counter()
                r = simulated_annealing.solve(dist, seed=0, iters_per_city=ipc)
                t = time.perf_counter() - t0
                rows.append({"n": n, "instance": idx, "iters_per_city": ipc,
                             "length": round(r["length"], 4),
                             "vs_2opt_pct": round(gap(r["length"], base), 4),
                             "time_sec": t, "ops": r["ops"]})
        for ipc in budgets:
            v = statistics.mean(x["vs_2opt_pct"] for x in rows if x["n"] == n and x["iters_per_city"] == ipc)
            print(f"  n={n:3d} iters/city={ipc:6d}  2-opt 대비 평균 {v:+.2f}%")

    write_csv(os.path.join(RESULT_DIR, f"exp_D_sa_tuning_{args.layout}.csv"), rows)


# ------------------------------------------------------------
# 실행 환경과 코드 줄 수 기록 (구현 난이도 참고용)
# ------------------------------------------------------------
def count_code_lines(path):
    """빈 줄, 주석, 문서 문자열을 뺀 코드 줄 수."""
    lines = 0
    in_doc = False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if '"""' in s:
                # 홀수 번 나오면 문서 문자열이 열리거나 닫힌다
                if s.count('"""') % 2 == 1:
                    in_doc = not in_doc
                continue
            if in_doc or not s or s.startswith("#"):
                continue
            lines += 1
    return lines


def write_env(args):
    path = os.path.join(RESULT_DIR, "environment.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"python   : {sys.version.split()[0]}\n")
        f.write(f"platform : {platform.platform()}\n")
        f.write(f"processor: {platform.processor() or platform.machine()}\n")
        f.write(f"repeat   : {args.repeat}\n")
        f.write(f"layout   : {args.layout}\n")
        f.write(f"SA params: {SA_PARAMS}\n")
        f.write("code lines (빈 줄·주석 제외):\n")
        for file in ["brute_force.py", "nn_two_opt.py", "simulated_annealing.py"]:
            f.write(f"  {file:26s} {count_code_lines(file)}\n")
    print(f"  → 저장: {path}")


def main():
    parser = argparse.ArgumentParser(description="TSP 세 방식 비교 실험")
    parser.add_argument("--exp", choices=["A", "B", "C", "D", "all"], default="all")
    parser.add_argument("--repeat", type=int, default=5, help="시간 측정 반복 횟수 (중앙값 사용)")
    parser.add_argument("--layout", choices=["uniform", "clustered"], default="uniform")
    parser.add_argument("--quick", action="store_true", help="작은 크기로 빠르게 확인")
    args = parser.parse_args()
    if args.quick:
        args.repeat = 1

    os.makedirs(RESULT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    write_env(args)

    if args.exp in ("C", "all"):
        if not experiment_c(args):
            sys.exit(1)
    if args.exp in ("A", "all"):
        experiment_a(args)
    if args.exp in ("B", "all"):
        experiment_b(args)
    if args.exp in ("D", "all"):
        experiment_d(args)

    print("\n끝. 그래프는 python plot.py 로 그립니다.")


if __name__ == "__main__":
    main()

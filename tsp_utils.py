"""
세 방식이 함께 쓰는 공통 도구.

- 도시 좌표 만들기 (고르게 흩어진 배치 / 몇 군데에 몰린 배치)
- 거리표 만들기 (처음에 한 번만 계산해서 세 방식이 같이 쓴다)
- 경로 길이 계산, 경로가 올바른지 검사
"""

import csv
import math
import random


def make_cities(n, seed, layout="uniform", size=100.0):
    """도시 n개의 (x, y) 좌표를 만든다. 시드가 같으면 항상 같은 배치가 나온다.

    layout
      - "uniform"   : 0~size 범위에서 고르게 무작위로 뽑는다.
      - "clustered" : 무리 중심 몇 개를 정하고, 그 주변에 도시를 몰아서 뽑는다.
    """
    rng = random.Random(seed)

    if layout == "uniform":
        return [(rng.uniform(0, size), rng.uniform(0, size)) for _ in range(n)]

    if layout == "clustered":
        k = max(2, n // 25)  # 무리 개수: 도시 25개당 1개, 최소 2개
        centers = [(rng.uniform(10, size - 10), rng.uniform(10, size - 10)) for _ in range(k)]
        cities = []
        for _ in range(n):
            cx, cy = rng.choice(centers)
            x = min(max(rng.gauss(cx, size * 0.04), 0.0), size)
            y = min(max(rng.gauss(cy, size * 0.04), 0.0), size)
            cities.append((x, y))
        return cities

    raise ValueError(f"알 수 없는 배치: {layout}")


def make_circle_cities(n, radius=50.0):
    """원 위에 도시를 같은 간격으로 놓는다. 정답(정n각형 둘레)을 미리 알 수 있어 검증용으로 쓴다."""
    return [
        (50 + radius * math.cos(2 * math.pi * k / n), 50 + radius * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]


def distance_matrix(cities):
    """모든 도시 쌍의 유클리드 거리를 담은 n×n 표."""
    n = len(cities)
    dist = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = cities[i]
        for j in range(i + 1, n):
            xj, yj = cities[j]
            d = math.hypot(xi - xj, yi - yj)
            dist[i][j] = d
            dist[j][i] = d
    return dist


def tour_length(dist, tour):
    """순회 경로의 총 길이 (마지막 도시에서 출발 도시로 돌아오는 거리 포함)."""
    total = 0.0
    n = len(tour)
    for k in range(n):
        total += dist[tour[k]][tour[(k + 1) % n]]
    return total


def is_valid_tour(tour, n):
    """모든 도시를 정확히 한 번씩 방문하는지 검사."""
    return len(tour) == n and sorted(tour) == list(range(n))


def save_cities(path, cities):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "x", "y"])
        for i, (x, y) in enumerate(cities):
            w.writerow([i, f"{x:.6f}", f"{y:.6f}"])

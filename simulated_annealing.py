"""
방식 3: 시뮬레이티드 어닐링 (Simulated Annealing, SA)

원리
  최근접 이웃으로 만든 경로에서 시작한다.
  매 단계 무작위로 구간 하나를 골라 뒤집어 본다(2-opt와 같은 움직임).
    - 경로가 짧아지면 무조건 받아들인다.
    - 경로가 길어져도 확률 exp(-증가량 / T) 로 받아들인다.
  온도 T는 처음엔 높아서 나쁜 움직임도 자주 받아들이고(넓게 탐색),
  점점 낮아져서 끝에는 좋아지는 움직임만 받아들인다(국소 개선).
  이 덕분에 2-opt처럼 "더 고칠 곳이 없는 지점(국소 최적)"에 갇히는 것을 피할 수 있다.

매개변수
  iters_per_city : 도시 1개당 시도 횟수. 총 시도 횟수 = iters_per_city × n
  alpha          : 냉각률. 매 단계 T ← T × (α 를 총 단계 수에 맞춰 조정한 값)
  t_start, t_end : 시작/끝 온도. 지정하지 않으면 입력에서 자동으로 정한다.
  seed           : 난수 시드. 같으면 결과가 똑같이 재현된다.

복잡도
  시도 1번 = 거리 4번 비교로 O(1), 받아들여서 구간을 뒤집으면 O(n).
  총 시간은 시도 횟수에 비례하고, 시도 횟수는 사람이 정하는 값이다.
  공간: O(n)

연산 횟수(ops)
  최근접 이웃에서 쓴 거리 + SA에서 비교할 때 쓴 거리.
"""

import math
import random

from nn_two_opt import nearest_neighbor


def _auto_start_temperature(dist, tour, rng, samples=200):
    #무작위 움직임 몇 개를 시험해 보고, 나빠지는 움직임의 평균 증가량을 시작 온도로 사용.
    # 이렇게 하면 처음에 평균만큼 나빠지는 움직임을 약 37%(=e⁻¹) 확률로 가정
    n = len(tour)
    ups = []
    for _ in range(samples):
        i = rng.randrange(0, n - 1)
        j = rng.randrange(i + 1, n)
        if i == 0 and j == n - 1:
            continue
        a, b = tour[i - 1], tour[i]
        c, d = tour[j], tour[(j + 1) % n]
        delta = dist[a][c] + dist[b][d] - dist[a][b] - dist[c][d]
        if delta > 0:
            ups.append(delta)
    return (sum(ups) / len(ups)) if ups else 1.0


def solve(dist, seed=0, iters_per_city=2000, t_start=None, t_end=None, init="nn"):
    n = len(dist)
    rng = random.Random(seed)

    # (1) 처음 경로
    if init == "nn":
        tour, ops = nearest_neighbor(dist, 0)
    else:  # "random"
        tour = list(range(n))
        rng.shuffle(tour)
        ops = 0

    current_len = sum(dist[tour[k]][tour[(k + 1) % n]] for k in range(n))
    init_len = current_len

    if n < 4:
        return {"tour": tour, "length": current_len, "ops": ops, "init_length": init_len,
                "accepted": 0, "iters": 0}

    # (2) 온도 설정
    if t_start is None:
        t_start = _auto_start_temperature(dist, tour, rng)
    if t_end is None:
        t_end = t_start * 1e-4
    total_iters = iters_per_city * n

    # 총 시도 횟수 동안 t_start 에서 t_end 까지 기하급수적으로 내려가도록 냉각률을 설정
    alpha = (t_end / t_start) ** (1.0 / total_iters)

    best_tour = tour[:]
    best_len = current_len
    T = t_start
    accepted = 0

    # (3) 반복
    for _ in range(total_iters):
        # 위치 i..j 구간을 뒤집는 움직임. 바뀌는 간선은 (i-1,i), (j,j+1)
        i = rng.randrange(0, n - 1)
        j = rng.randrange(i + 1, n)
        if not (i == 0 and j == n - 1):  # 경로 전체를 뒤집는 것은 같은 경로라 건너뜀
            a, b = tour[i - 1], tour[i]
            c, d = tour[j], tour[(j + 1) % n]
            ops += 4
            delta = dist[a][c] + dist[b][d] - dist[a][b] - dist[c][d]

            if delta < 0 or rng.random() < math.exp(-delta / T):
                tour[i : j + 1] = reversed(tour[i : j + 1])
                current_len += delta
                accepted += 1
                if current_len < best_len - 1e-12:
                    best_len = current_len
                    best_tour = tour[:]
        T *= alpha

    # 누적 덧셈 오차를 없애기 위해 최종 길이는 다시 계산
    best_len = sum(dist[best_tour[k]][best_tour[(k + 1) % n]] for k in range(n))

    return {
        "tour": best_tour,
        "length": best_len,
        "ops": ops,
        "init_length": init_len,   # SA 시작 전 길이
        "accepted": accepted,      # 받아들인 움직임 수
        "iters": total_iters,
        "t_start": t_start,
    }

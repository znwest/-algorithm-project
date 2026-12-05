"""
방식 2: 최근접 이웃 (Nearest Neighbor) + 2-opt

원리
  ① 최근접 이웃: 출발 도시에서 시작해, 아직 안 간 도시 중 가장 가까운 곳으로 계속 이동해
     처음 경로를 만든다.
  ② 2-opt: 경로의 두 간선 (a,b), (c,d)를 (a,c), (b,d)로 바꿨을 때 더 짧아지면
     b~c 구간을 뒤집는다. 한 바퀴 훑는 동안 개선이 하나도 없을 때까지 반복한다.
   -> x자로 꼬여있는 경로를 ||로 푸는 느낌 (더 짧다면)
복잡도
  최근접 이웃: O(n²)
  2-opt: 한 바퀴 훑기에 O(n²) 번의 비교. 몇 바퀴 도는지는 입력에 따라 달라 실측한다.
  공간: O(n)

연산 횟수(ops)
  거리표에서 거리를 꺼내 쓴 횟수를 센다. (2-opt 비교 한 번 = 거리 4번)
"""


def nearest_neighbor(dist, start=0):
    #최근접 이웃으로 처음 경로를 만들기. 리턴값: (경로, 연산 횟수)
    n = len(dist)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    ops = 0

    current = start
    for _ in range(n - 1):
        row = dist[current]
        best_city = -1
        best_d = float("inf")
        for city in range(n):
            if not visited[city]:
                ops += 1
                if row[city] < best_d:
                    best_d = row[city]
                    best_city = city
        tour.append(best_city)
        visited[best_city] = True
        current = best_city

    return tour, ops


def two_opt(dist, tour):
    #2-opt로 경로를 고치기. 리턴값 : (고친 경로, 연산 횟수, 훑은 바퀴 수, 개선 횟수)
    tour = tour[:]
    n = len(tour)
    ops = 0
    passes = 0
    improvements = 0
    eps = 1e-12  # 부동소수점 오차 없게 하는?거

    if n < 4:
        return tour, ops, passes, improvements

    improved = True
    while improved:
        improved = False
        passes += 1
        for i in range(n - 1):
            a = tour[i]
            b = tour[i + 1]
            d_ab = dist[a][b]
            # i=0일 때 j=n-1이면 두 간선이 이웃하므로 제외
            j_end = n if i > 0 else (n - 1)
            for j in range(i + 2, j_end):
                c = tour[j]
                d = tour[(j + 1) % n]
                ops += 4
                delta = dist[a][c] + dist[b][d] - d_ab - dist[c][d]
                if delta < -eps:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    improvements += 1
                    improved = True
                    b = tour[i + 1]
                    d_ab = dist[a][b]

    return tour, ops, passes, improvements


def solve(dist, start=0):
    nn_tour, ops_nn = nearest_neighbor(dist, start)
    tour, ops_2opt, passes, improvements = two_opt(dist, nn_tour)

    n = len(tour)
    length = sum(dist[tour[k]][tour[(k + 1) % n]] for k in range(n))
    nn_length = sum(dist[nn_tour[k]][nn_tour[(k + 1) % n]] for k in range(n))

    return {
        "tour": tour,
        "length": length,
        "ops": ops_nn + ops_2opt,
        "nn_length": nn_length,      # 2-opt 전 길이 (최근접 이웃만 썼을 때)
        "passes": passes,            # 2-opt가 훑은 바퀴 수
        "improvements": improvements,
    }

"""
방식 1: 완전탐색 (Brute Force)

원리
  출발 도시(0번)를 고정하고, 나머지 n-1개 도시를 방문하는 모든 순서(순열)를 만든다.
  각 순서의 총 거리를 계산해서 가장 짧은 것을 정답으로 한다.

복잡도
  경우의 수 (n-1)!, 경우마다 거리 n번을 더하므로 시간 O(n · (n-1)!) = O(n!)
  순열을 하나씩 만들어 쓰고 버리므로 추가 공간은 O(n)

연산 횟수(ops)
  거리표에서 거리를 꺼내 쓴 횟수를 센다.
"""

from itertools import permutations   #순열을 만들기 위한 라이브러리


def solve(dist):
    n = len(dist)
    if n <= 3:  #도시가 3개 이하이면 따로 계산
        tour = list(range(n))
        length = sum(dist[tour[k]][tour[(k + 1) % n]] for k in range(n)) if n > 1 else 0.0
        return {"tour": tour, "length": length, "ops": n}

    best_len = float("inf") 
    best_order = None
    ops = 0

    for order in permutations(range(1, n)):
        # 0 -> order[0] -> ... -> order[-1] -> 0
        length = dist[0][order[0]]
        prev = order[0]  #출발점
        for city in order[1:]: #첫번째 도시 빼고 나머지 도시 방문
            length += dist[prev][city] #거리 추가
            prev = city #출발 도시 업데이트
        length += dist[prev][0] #모든 도시 방문하고 맨처음 도시로 가야함
        ops += n

        if length < best_len:
            best_len = length
            best_order = order

    return {"tour": [0, *best_order], "length": best_len, "ops": ops}

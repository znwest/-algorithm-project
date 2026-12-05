# 외판원 문제(TSP) 풀이 방식 비교

고급알고리즘 개인 프로젝트 · 2026193025 서아연

평면 위 도시 n개를 한 번씩 방문하고 출발 도시로 돌아오는 가장 짧은 경로를 찾는 문제에서,
세 가지 방식의 속도 · 거리 계산 횟수 · 메모리 · 경로 품질을 같은 조건에서 비교한다.

| 방식                | 파일                     | 정답 보장 | 시간 복잡도                    |
|---|---|---|---|
| 완전탐색            | `brute_force.py`         | O         | O(n!)                         |
| 최근접 이웃 + 2-opt | `nn_two_opt.py`          | X         | O(n²) + 2-opt 반복 (실측)     |
| 시뮬레이티드 어닐링 | `simulated_annealing.py` | X         | 시도 횟수에 비례 (사람이 정함) |

## 파일 구성

```
tsp_utils.py             공통 도구 (도시 생성, 거리표, 경로 길이, 검사)
brute_force.py           방식 1: 완전탐색
nn_two_opt.py            방식 2: 최근접 이웃 + 2-opt
simulated_annealing.py   방식 3: 시뮬레이티드 어닐링
main.py                  실험 실행 (결과를 results/에 CSV로 저장)
plot.py                  그래프 그리기 (figures/에 PNG로 저장)
data/                    실험에 쓴 도시 좌표 (main.py가 자동 생성)
results/                 실험 결과 CSV, 실행 환경 기록
figures/                 보고서용 그래프
```

## 실행 방법

Python 3.10 이상. 실험 자체는 표준 라이브러리만 쓰고, 그래프에만 matplotlib이 필요하다.

```bash
pip install -r requirements.txt

python main.py --quick     # 1) 빠르게 동작 확인 (수 초)
python main.py             # 2) 전체 실험 C → A → B → D (보통 수 분)
python plot.py             # 3) 그래프 그리기
```

선택 사항:

```bash
python main.py --exp A                 # 실험 하나만
python main.py --layout clustered      # 도시가 몇 군데에 몰린 배치
python plot.py --layout clustered
python main.py --repeat 3              # 시간 측정 반복 횟수 변경 (기본 5)
```

## 실험 구성

| 실험       | 목적                          | 도시 수 n              | 배치 수    | 비교 대상        |
|---|---|---|---|---|
| C. 검증    | 구현이 맞는지 확인             | 원 위 4~8, 무작위 4~5 | 10          | 세 방식         |
| A. 정확도  | 빠른 방식이 정답보다 몇 % 긴가 | 5~10                  | 크기마다 10 | 세 방식          |
| B. 규모    | n이 커질 때 시간·길이 변화     | 10, 50, 100, 200, 500 | 크기마다 5  | 2-opt, SA       |
| D. SA 조정 | 시도 횟수에 따른 SA 품질       | 100, 500              | 크기마다 5  | SA (2-opt 대비) |

## 측정 방법

- 시간: `time.perf_counter`, 같은 입력으로 5번 돌린 값의 중앙값
- 메모리: `tracemalloc` 최대 사용량. 측정 자체가 실행을 느리게 하므로 시간 측정과 따로 한 번 더 돌림
- 거리 계산 횟수: 거리표에서 거리를 꺼내 쓴 횟수. 컴퓨터가 달라도 같게 나온다
- 격차(gap): (경로 길이 − 기준 길이) ÷ 기준 길이 × 100 (%)
  - 실험 A: 기준 = 완전탐색의 정답
  - 실험 B: 기준 = 두 방식 중 더 짧은 값 (정답이 아님)
- 거리는 처음에 한 번 계산해 표로 만들고 세 방식이 함께 쓴다
- 도시 배치 시드 = `1000 × n + 배치 번호`, SA 시드 = 0 으로 고정 → 다시 돌려도 같은 경로가 나온다

## SA 매개변수

`main.py`의 `SA_PARAMS`에서 바꿀 수 있다.

| 이름             | 기본값      | 의미                                    |
|---|---|---|
| `iters_per_city` | 2000        | 도시 1개당 시도 횟수 (총 시도 = 값 × n)  |
| 시작 온도        | 자동        | 나빠지는 무작위 움직임의 평균 증가량      |
| 끝 온도          | 시작 × 10⁻⁴ |                                         |
| 냉각             | 기하급수    | 총 시도 횟수 동안 시작 → 끝 온도로 내려감 |
| 처음 경로        | 최근접 이웃 |                                         |
| `seed`           | 0          |                                          |

## 라이브러리와 직접 작성한 부분

- 세 방식과 측정 코드는 AI(Claude)의 도움을 받아 작성했다 (보고서 8장 AI 사용 내역 참고). Python 표준 라이브러리만 사용한다.
  - `itertools.permutations`: 완전탐색에서 순열을 만드는 데 사용
  - `random`, `math`, `time`, `tracemalloc`, `statistics`, `csv`: 표준 라이브러리
- `matplotlib`: 그래프 그리기에만 사용

## 실행 환경

`python main.py`를 실행하면 `results/environment.txt`에 파이썬 버전, 운영체제, CPU, 코드 줄 수가 기록된다.

# 폴더 구조 개편 계획

2026-12-24 KST. **계획만 정했고 아직 옮긴 파일은 없다.** 도는 학습 대기열이 `tools/review*`, `conf`, `src`의 경로와 파일 해시를 확인하므로, 본학습 102건과 다시 하는 학습이 모두 끝나고 결과를 회수한 뒤에 실행한다.

## 지금 구조의 문제

- 회차마다 `tools/review15`~`review38` 폴더를 새로 만들어 같은 역할의 코드가 여러 벌이다. 어느 것이 지금 쓰는 코드인지 이름만으로 알 수 없다.
- `src/`에 `worker9.py`, `worker10.py`처럼 번호만 다른 파일이 있다.
- `src/armadillo`는 [crashtral](https://github.com/pikachu444/crashtral) 저장소와 같은 구현을 복사해 둔 것이다.
- 시험 대부분이 서버의 `out/` 파일을 읽어 새 환경에서 실행되지 않는다.

## 바꿀 구조

| 새 위치 | 내용 | 지금 위치 |
|---|---|---|
| `caebench/data/` | 분할, 입력 표준화, 학습 자료 묶기 | `src/pack*.py`, `src/data10.py`, `src/dataset9.py`, `tools/review38/pack38.py` |
| `caebench/models/` | PhysicsNeMo 모델 연결. Crashtral과 HiDeNN은 패키지로 설치 | `src/nemo8`, `src/ar*.py`, `src/armadillo`(삭제) |
| `caebench/train/` | 학습 실행기 하나와 설정 | `src/worker*.py`, `src/runner10.py`, `tools/review21`, `tools/review26` |
| `caebench/queue/` | 장부, 배차, 중단과 이어받기 | `tools/review26`, `review34`~`review38` |
| `caebench/score/` | 0.5 ms 채점, Tmax 비교, 보고용 내보내기 | `tools/review36/fine36.py`, `shell36.py`, `tools/export` |
| `fe/`, `study2/`, `conf/`, `docs/` | 그대로 | 그대로 |
| 태그 `archive/review-rounds` | 회차별 폴더의 마지막 상태 | `tools/review15`~`review38`, `tools/decision16` |

## 순서

1. 대기열이 끝났는지 장부로 확인하고, 그때의 `main`에 `archive/review-rounds` 태그를 붙인다.
2. 태그 `archive/deps-split`(5560b45)의 방식으로 `src/armadillo`를 `crashtral` 패키지로 바꾼다. 저장된 체크포인트의 예측이 바꾸기 전과 같은지 먼저 확인한다.
3. 최종 결과에 쓴 코드만 `caebench/`로 옮긴다. 한 번에 폴더 하나씩, 시험과 함께 옮긴다.
4. 끝난 학습 몇 건을 새 코드로 다시 채점해 점수가 같은지 확인한다.
5. 회차별 폴더를 `main`에서 지우고, `out/`을 읽는 시험은 작은 합성 자료로 바꾸거나 지운다.

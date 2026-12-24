# 38차: PhysicsNeMo 모델의 조건 통일과 중단된 학습 재개

2026-12-24 KST. 근거는 [SCALE_AUDIT.md](SCALE_AUDIT.md)에 있고, 사용자가 12월 23일에 적용을 승인했다. 12월 24일 오전 Oracle 장부에 적용했고, 09시 36분에 네 모델이 모두 새 설정으로 바뀐 것을 확인했다. 첫 학습 Transolver E08의 검증 오차는 6.5%, 0.46 mm다(이전 설정 6.4%, 0.46 mm).

### 바꾸는 내용

|대상|변경|새 ID|
|---|---|---|
|Transolver, MeshGraphNet, FIGConvUNet 충돌 12개 예제|출력 `x + s·f`. `s`는 GeoTransolver에 쓴 `out/review36/units/training.json`의 값|`eq38-…`|
|MGN-AR 충돌 12개 예제|학습 잡음을 포함한 정규화 통계(`recalibrate.py`)|`eq38-…`|
|GeoTransolver, Crashtral 두 크기, 정적 예제|없음|그대로|

학습률, 시드 41, 8,000회, 배치 1, 설계 입력, 분할, 채점은 바꾸지 않는다. 이전 설정으로 끝난 학습은 점수와 파일을 그대로 두고 비교표에서만 새 결과로 바꾼다. 적용 전까지 이전 설정으로 끝나 다시 하는 학습은 18건이다.

- Transolver: E01~E10
- MeshGraphNet: E02, E07, E08, E10
- FIGConvUNet: E07, E08
- MGN-AR: E07, E08

37차의 `retain` 판정과 다른 결정이다. 37차 규칙은 E08과 E09에서 네 쌍 모두 5% 이상 좋아져야 채택한다. 세 모델 모두 E09는 크게 좋아졌지만 E08은 거의 같거나 0.1~0.3%p 나빠졌다. GeoTransolver만 고치면 모델 사이의 조건이 달라지므로 네 모델에 같은 식을 쓴다. 37차 판정 파일은 지우지 않으며, 결과를 본 뒤 내린 결정임을 보고서에 적는다.

### 중단 규칙

지금 장부는 검증 오차가 기준보다 큰 예제가 하나 나오면 그 모델의 남은 학습을 모두 멈춘다. E02는 저각도 설계에서 모든 모델이 크게 틀리므로 Crashtral 두 크기의 나머지 14건까지 멈췄다.

- 정확도 때문에 걸린 경우(`above_matched_mean`, `over_three_times_track_median`): 해당 학습은 `investigate`로 남기고 다른 예제는 이어서 돌린다.
- 발산(`nonfinite`), 실행 실패, 검증 실패: 지금처럼 모델 전체를 멈춘다.

오차가 큰 결과도 비교 대상이다. 빼거나 숨기지 않고 표에 싣는다.

### 실행 순서

Oracle의 `Phase01/v2`에서 실행한다. 실행 중인 학습은 끝까지 두며, 한 번에 한 건만 돌린다.

1. 이 브랜치의 `tools/review38`, `tools/scale_audit`, `docs/PROTOCOL38.md`, `fe/study1/extra_e02_index.csv`, `conf/index.csv`(없을 때만)를 가져온다. `PYTHONPATH`는 37차 실행에 쓰던 값 앞에 `tools/review38`을 더한다.
2. `python statistics38.py --train-only`: MGN-AR 통계 12개를 만든다. torch가 있는 환경에서 실행한다. 학습 설계만 읽는다. 이미 만든 파일은 다시 쓴다.
3. `python cycles38.py --check`: 장부를 읽기만 한다. 모델별 상태, 다시 할 예제, 새 ID가 102건 명세에 맞는지를 출력한다. 오류가 나면 여기서 멈춘다.
4. `python cycles38.py --approved`: 새 학습과 GeoTransolver의 남은 학습을 돌린다. 37차 실행이 끝난 뒤에만 시작된다.
5. `python cycles38.py --parent`: 별도 프로세스로 켠다. 기존 배차가 끝나기를 기다렸다가 Crashtral과 정적 예제를 이어서 돌린다.

기존 배차를 원래 명령으로 다시 켜면 안 된다. `ledger26.initialize`가 멈춘 모델의 대기 작업을 모두 `diagnose`로 닫는다.

첫 학습이 시작되면 노트북 기록에서 `output scale` 또는 `noisy statistics` 줄의 값을 확인한다. 중지는 `out/review38/STOP` 파일을 만든다.

실행 중이던 모델은 그 학습이 끝난 뒤 바뀐다. 그 사이 이전 설정의 학습이 한두 건 더 끝날 수 있고, 그 학습은 새 ID로 다시 돈다. 실행 실패로 멈춘 모델은 자동으로 바뀌지 않는다.

### 끊긴 대기열 잇기

12월 24일 09시 41분에 기존 배차가 상태 조회 중 `PermissionError`로 끝났다. 학습이 `state.json`을 바꿔 쓰는 순간과 겹친 것으로 추정한다. 노트북 학습은 계속 돌았지만 결과를 회수할 프로그램이 없었고, `--parent`는 장부에 진행 중인 작업이 남아 있어 시작을 거부했다.

`steady38.py`는 상태 조회만 최대 6번, 10초 간격으로 다시 시도한다. `--parent`는 남은 작업을 먼저 이어받아 회수한 뒤 다음 작업을 배차한다. 학습을 다시 시작하지 않는다.

1. `tools/review38`의 `cycles38.py`, `rollout38.py`, `steady38.py`를 새로 가져온다.
2. `python cycles38.py --check`를 통과시킨다.
3. `--parent`가 꺼져 있으면 켠다. 기록에 `taking over`가 나오고, 진행 중이던 학습이 끝나면 `verified`로 회수되는지 확인한다.
4. `--approved`는 자기 학습(`eq38-…`, GeoTransolver)을 돌리지 않고 기다리는 동안에만 껐다 켠다. 돌리는 중이면 그 학습이 끝난 뒤에 한다.

### E02 추가 해석

`tools/review38/pack38.py`가 저각도 학습 설계 12건을 더한 E02 학습 자료를 만든다. 학습은 40건에서 52건이 되고, 검증 6건과 시험 10건은 그대로다. 표준화, 출력 배율, MGN-AR 통계도 52건으로 다시 구한다. 추가 해석 8건으로 만든 작은 묶음에서 끝까지 돌아가는 것을 확인했다.

    python pack38.py RAW EXTRA OUTPUT

40건 결과는 그대로 두고, 7개 모델을 52건으로 한 번씩 더 돌려 전후를 함께 보고한다. 이 7건의 실행 명세는 아직 없다. 위 대기열이 정상으로 도는 것을 확인한 뒤 추가한다.

# 동적 E08 입력 경로 및 GeoTransolver 적용 감사

대상은 OpenCourant 연구 1의 입력 수정본이다. 설치된 PhysicsNeMo 2.3.0과 NVIDIA의 [공식 범퍼 설정](https://github.com/NVIDIA/physicsnemo/blob/84ffe103a9e228335ca59987ed3674c0c2715195/examples/structural_mechanics/crash/conf/bumper_geotransolver_time_conditional.yaml#L28-L79)을 대조했다. 표에서 R은 해당 커밋의 `examples/structural_mechanics/crash/`, G는 설치본 `physicsnemo/models/geotransolver/`, L은 이 저장소의 `tools/review16/`이다. 공식 파일의 기준은 `out/review24/official/tree.json`의 Git 객체다. 노트북 학습 묶음은 `969733d` 기준이다.

## 코드와 실제 호출

| 항목 | 공식값과 근거 | 우리값과 근거 | 판정 및 이유 |
|---|---|---|---|
| 모델 선택 | R/conf/model/geotransolver_time_conditional.yaml:20–34의 기본 출력 3, 전역 없음. 실제 범퍼는 R/conf/bumper_geotransolver_time_conditional.yaml:28–33,40–52,62–79에서 출력 5, 전역 3으로 덮어씀 | conf/nemo8.json:53–86,167–199에 기본·범퍼 구분. L/shared16.py:108–125에서 기본 모델의 입력을 확장 | 의도적 차이. 범퍼용 3개 변수로 여러 충돌 조건을 구분할 수 없음 |
| 인자와 좌표 | R/models/rollout.py:441–471, G/geotransolver.py:773–790,1023–1037. geometry와 local_positions에 같은 초기 좌표 [1,N,3] | L/shared16.py:132–145, L/shell16.py:110–125에서 두 인자 모두 학습 통계로 표준화한 초기 좌표 [1,N,3] | 공식과 일치 |
| local_embedding | R/models/rollout.py:397–425,459–471. 기본 범퍼 [1,N,4], xyz와 시간, 별도 절점 정적 특징 없음 | [1,N,31], xyz·시간 뒤에 두께(mm), 재료, 장벽 거리, 법선, 구속, 부품, 연결 등 27개. L/shared16.py:25–71,137–145 | 의도적 차이. 모든 계열에 절점 정보를 제공. 시간 열 위치도 정적 특징 뒤에서 앞으로 이동 |
| global_embedding | R/conf/bumper_geotransolver_time_conditional.yaml:62–79, R/models/rollout.py:444–467. 속도·두께 배율·벽 원점 [1,1,3] | [1,1,27]. 기존 19개와 부품별 평균 두께 8개. L/shared16.py:21–25,64–71,117–125,143. 재료는 절점 경로 | 의도적 차이. 동일 정보 제공을 위한 연구 각색 |
| 좌표 정규화 | R/datapipes/datapipe.py:510–519,545–560. 설계별 위치 모멘트를 같은 비중으로 합산 | src/pack10.py:74–92,128–158,192–208, src/nemo8/reference.py:25–42. 학습 설계만 사용, 축별 평균을 빼고 표준편차로 나눔 | 공식과 일치. 예측을 mm로 돌린 뒤 초기 좌표를 빼서 변위 산출 |
| 전역 정규화 | R/datapipes/datapipe.py:619–663. 훈련 통계 기반 표준화 | crashbench/data/schema.py:11–19의 고정 척도. 속도 /10, 질량 /100, 마찰 /0.2, pole_x /45, panel_gap /20. 평균 두께는 mm. L/shared16.py:64–71 | 의도적 차이. 모델 간 공통 척도. 훈련 통계만 쓰는 대조 실험으로 영향 확인 |
| 시간 조건 | R/models/rollout.py:397–425,499–505. 미래 첫 시각이 0, t/T. 범퍼 시간점 51 | src/nemo8/reference.py:94–98, L/shell16.py:41–60,101–108,176–194. 0.5 ms 명목 격자에서 (j−1)/T. 검증은 2 ms 간격. E03·E08·E10의 T는 20·16·72 | 공식과 일치하는 시간 코드. 프레임 수와 검증 간격은 데이터별 의도적 차이 |
| 폭·깊이·슬라이스 | G/geotransolver.py:417–435의 클래스 기본 4층·32슬라이스. R/conf/model/geotransolver_time_conditional.yaml:20–34는 6층·128슬라이스 | conf/nemo8.json:53–86. 6층·128슬라이스, 8헤드, 폭 256, MLP 배율 4, 국소 폭 32 | 공식과 일치. 실제 예제 설정 적용 |
| 국소 이웃 | G/geotransolver.py:432–435,462–465, G/context_projector.py:544–551,597–604,1034–1048,1065–1067, physicsnemo/nn/module/ball_query.py:98–111 | include_local_features=True, 반경 0.05·0.25, 최대 이웃 8·32, 좌표 표준화 뒤의 유클리드 거리. tools/review24/geo24.py:42–75에서 실제 BQWarp 확인 | 공식과 일치. 메시 간격 차이로 주변을 보지 못하는 노드가 있음 |
| 학습 목표 | R/conf/training/default.yaml:58–61, R/metrics/losses.py:154–163. 정규화 MSE. 범퍼는 위치와 소성변형률·응력 | L/shell16.py:154–172, src/nemo8/reference.py:115–129. 초기 좌표에 잔차를 더한 위치 3개만 MSE. 검증은 변형체 전용 | 의도적 차이. 공통 평가량은 변위. 부가 목표 생략은 한계 |
| 최적화 | 범퍼는 R/conf/bumper_geotransolver_time_conditional.yaml:40–45, R/utils/optimizers.py:40–63에 따라 2차원 행렬 Muon, 나머지 AdamW, 감쇠 1e-4. 공통 기본은 Adam | L/shell16.py:89–99, src/nemo8/models.py:118–134. 일반 프리셋의 Adam, CUDA에서 fused. Adam에 weight_decay를 전달하지 않아 실제 0 | 의도적 차이. 직접 예측형의 공통 기본을 선택. 범퍼 최적화기 재현으로 인용 불가 |
| 학습률·예산 | R/conf/training/default.yaml:30–46, R/train.py:501–546,847. 시작 1e-4, 끝 3e-7, 워밍업 0, 에포크 단위 코사인. 범퍼 1,000에포크 | L/shell16.py:96–99,168–172. 5e-5 → 3e-7, 워밍업 0, 갱신 단위 코사인. 본실행 8,000회, 배치 1, 시드 41 | 의도적 차이. 공통 갱신 예산 및 800회 검증 탐색. out/review16/decision/selected.json에서 2.5e-5는 MGN-AR 값 |
| 정밀도와 로더 | R/conf/training/default.yaml:67–70, R/train.py:246–251,657–666. AMP fp16, 로더 8개 | L/shell16.py:101–110,125–173, tools/review25/worker25.py의 생성 결과 out/review25/node25.py. FP32, 요청 시 케이스 하나씩 읽음. 별도 로더 프로세스와 고정 메모리 없음 | 의도적 차이. 기기 간 조건과 노트북 메모리 한도 |

현재 확인한 호출에서 인자 누락, 차원 교환, 좌표 단위 혼용 버그를 발견하지 못했다. 공식 범퍼 자체도 전역 입력이 있다. ‘공식 레시피에는 전역 입력이 없다’는 설명은 이 설정에 적용할 수 없다.

## 훈련 설계에서 관측한 입력 범위와 이웃

| 예제 | 설계 수 | 표준화 xyz | 전역 | 절점 27열 | 반경 0.05에서 자신만 포함 | 두 반경의 이웃 수 중앙값 | 반경 0.25에서 32개 이상 |
|---|---:|---|---|---|---:|---:|---:|
| E03 | 113 | −1.983 ~ 3.298 | 0 ~ 1.797 | −1 ~ 2.520 | 26.08% | 3 / 39 | 62.58% |
| E08 | 112 | −1.922 ~ 3.892 | −0.994 ~ 1.598 | −1 ~ 1.655 | 100% | 1 / 17 | 3.24% |
| E10 | 56 | −2.263 ~ 2.342 | 0 ~ 2.393 | −1 ~ 2.447 | 6.58% | 3 / 87 | 99.95% |

`tools/review24/scales24.py:21–125`와 `out/review24/scales/E{03,08,10}.json` 기준이다. 이웃 수는 중복 좌표 배열을 한 번만 세고 자기 자신을 포함해 상한을 적용하기 전에 집계했다. E08의 축별 표준편차는 72.95·31.41·16.54 mm다. 반경 0.05는 물리 좌표에서 반축 3.65·1.57·0.83 mm의 타원체에 대응한다. 작은 반경은 이 메시에서 인접 절점을 전혀 모으지 못한다. 큰 반경 경로는 작동한다. 이것만으로 오차 원인을 확정할 수 없다.

Oracle CPU에서 E03과 E10을 각각 800회씩 비교한다. 같은 초기화, 설계 순서, FP32, 시드 41, LR 5e-5로 원 설정, 전역만 훈련 z점수로 변경, 반경만 변경한 세 조건을 분리했다. 반경 대조는 훈련 좌표의 8·32번째 거리 중앙값(E03 0.11312·0.23005, E10 0.06772·0.15226)을 쓰며 이웃 수는 고정한다. `out/review24/geo/{E03,E10}/{control,global_z,radii}/verified.json`이 생성된 조건만 완료로 센다. 공식 본실행에는 대조값을 적용하지 않았다.

## E08 입력 단독 변경 시험

`tools/review24/wiring24.py:19–64,96–134`와 `out/review24/wiring/*/changes.csv` 기준이다. CPU 초기 모델의 같은 형상에서 한 채널만 10% 키우거나 부품 3 재료 범주를 교체했다. 표의 값은 2 ms 변형체 변위 출력의 변화율 100 × ‖변경 출력 − 원 출력‖ / ‖원 출력‖이다. **예측 오차가 아니다.** 질량처럼 설계에서 고정된 채널도 배선 진단을 위해 바꿨다.

| 모델 | 속도 | 마찰 | 기둥 위치 | 패널 간격 | 평균 두께 3 | 질량 | 절점 두께 3 | 절점 재료 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GeoTransolver | 0.207 | 0.416 | 0.236 | 0.389 | 0.885 | 0.058 | 1.474 | 13.254 |
| FIGConvUNet | 0.894 | 1.372 | 0.722 | 1.022 | 2.031 | 0.312 | 1.333 | 16.630 |
| MGN-AR | 0.427 | 0.521 | 0.300 | 0.328 | 0.473 | 0.075 | 0.525 | 2.057 |
| lite-5M | 0.247 | 0.340 | 0.183 | 0.233 | 0.326 | 0.031 | 0.733 | 10.727 |
| lite-29M | 0.414 | 0.718 | 0.373 | 0.764 | 0.604 | 0.021 | 1.286 | 11.527 |

반복 입력의 변화는 0, 개별 변경 40개 모두 출력이 달라졌다. 이는 입력 경로가 연결된 증거다. 설계 변경의 정확도와 실물 재료 변경 효과는 별도 검증이 필요하다.

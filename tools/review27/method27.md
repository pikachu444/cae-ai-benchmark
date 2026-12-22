# 15개 예제의 메시 크기와 이웃 설정 검산

학습 설계 TRAIN_COUNT건의 입력 해시와 분할을 확인했다. 각 셀은 설계별 통계의 중앙값이다. 절점·간선 수에 소수점이 생길 수 있다. 동적 E01~E10과 연구 2의 01·02는 OpenCourant, 정적 E8·E9와 09는 CalculiX다. 정적은 실제 모델이 쓰는 C3D10 꼭짓점으로 집계했다. 중간절점은 공통 사상으로 복원한다. 원자료는 비공개 경로 `out/review27/mesh/<예제>/{geometry.csv,verified.json}`에 있다.

R은 [NVIDIA 공식 범퍼 예제](https://github.com/NVIDIA/physicsnemo/tree/84ffe103a9e228335ca59987ed3674c0c2715195/examples/structural_mechanics/crash/conf/model)이며 P는 설치된 physicsnemo 2.3.0의 models, C는 conf/nemo8.json이다. 입력 규모 이외의 각색은 REVIEW24와 FIDELITY_AUDIT을 따른다.

| 계열 | 공식값과 적용 근거 | 실측에 따른 판정과 다음 조치 |
|---|---|---|
| GeoTransolver | R/geotransolver_time_conditional.yaml 및 P/geotransolver/geotransolver.py:432–435, C:73–80. 0.05·0.25, 최대 8·32, 위치는 학습 축별 표준화 | 작은 반경에서 E08은 100%가 자신만 본다. PROTOCOL27의 동시드 대조로만 결정한다. |
| FIGConvUNet | R/figconvunet_one_shot.yaml:25–49, P/figconvnet/figconvunet.py:313–315,365–366,506–507, C:93–158, src/nemo8/models.py:42–61. 2×64×64 세 방향, 커널 3, kNN 16이므로 고정 검색 반경 없음. 공식 ±2를 학습 경계와 5% 여백으로 변경 | 모든 학습점이 현재 경계 안이다. 09·E10에서 투영 시 밀집이 크고 E8에서는 희소하다. 해상도 민감도 의심으로 후순위. |
| MGN | R/mgn_one_shot.yaml:19–25, P/meshgraphnet/meshgraphnet.py:161,232,376, C:18–22, src/pack10.py:23–52,153, tools/review16/solid16.py:99–110. 구조 간선 15단계, 직접형 추가 반경 없음 | 고립점 0건. 큰 메시 E10과 02에서 성분 내부 15단계 도달률도 10% 미만이다. 장거리 전달 민감도 확인 전 후순위. |
| MGN-AR | Pfaff §3, C:203–220, src/nemo8/autoregressive.py:11–29,56–61,137–143. 15단계, cloth 0.05, plate 0.03 중 전자 적용. 현재 위치에서 구조 간선과 자기를 제외 | 변형체와 지지·충돌체 사이의 추가 연결이 있으나 참여율 차이가 크다. AR의 실제 전개 도달률은 더 조사한다. E08 우선 검증 뒤 후순위. |
| Transolver | R/transolver_one_shot.yaml:23–24, C:36–37. 128 슬라이스, 6층. 연속 할당으로 모든 절점을 사용 | N/128은 크기 지표다. 경계 누락이나 고정 이웃 단절 근거가 없다. 유지. |
| lite-5M·29M | Crashtral 부록 A.2·B.1.2 그림 19c, conf/armadillo.json:6,14,59–60, src/armadillo/geometry.py:209–236,255–317, decoder.py:56–78. 최대 128 요소, 자기와 동일 부품 근접 3패치, 커넥터 30 mm 안 최단 2개 | 모든 요소를 패치에 배정하고 주변 요소를 무작위로 버리지 않는다. K 초과가 없고 E09는 평균 조회 수가 4보다 작아도 같은 부품 내 후보 수 제약에 부합한다. 현 설정 유지. 고체 사상은 별도 각색이다. |

제안만 하는 실험은 각각 E03·E10, 800회, 시드 41, 양쪽 동일 초기값·순서·선정 LR로 한다. FIG는 주축 64→96만 변경하고 약 0.20 GPU-h, MGN은 기존 가중치를 공유한 추가 15회 전달만 넣고 약 0.28 GPU-h, AR은 반경만 구조 변 길이 중앙값과 같은 비율로 바꿔 약 0.34 GPU-h다. 시간은 tools/review16/gate16.py:102–126의 T4 기존 속도에서 두 조건 모두를 계산한 기준 비용이다. 해상도·깊이 증가 비용과 검증 오버헤드에 따라 늘 수 있다. 결함 판정이나 본실행 설정 변경은 하지 않았다.

## 공간 표본과 투영

tools/review27/mesh27.py의 학습점 전체로 계산했다. 자기 포함 반경별 수는 상한 적용 전이다. 후보 반경은 각 설계의 절점을 합쳐 k번째 이웃 거리 중앙값을 쓴다. 점유는 최근접 격자점으로 보낸 세 방향의 평균이며 d16은 표준화 절점 간 거리다. 둘 다 실제 격자 질의의 이웃 수를 대체하지 않는다. 구조 간선 도달률은 절점 번호를 등간격으로 뽑은 8개 시작점에서 계산해 연결 성분과 전체에 대해 각각 평균했다.

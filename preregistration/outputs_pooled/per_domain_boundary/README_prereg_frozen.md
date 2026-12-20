# per_domain_boundary 사전 등록 (고정)

- 작성 시각: **2026-09-29 19:49 KST**
- 고정 방법: 이 파일의 sha256을 `experiments/E09_multidomain/analyze_per_domain_boundary.py`에 적어 두고 실행할 때 확인합니다. 해시가 다르면 스크립트가 멈춥니다.
- 작성 시점까지 본 것:
  - 런 폴더 구조
  - log.txt의 epoch별 val/test 줄
    - best는 epoch 70에 저장됐고, `last/`는 epoch 100입니다.
    - epoch 100의 val/test 혼동 행렬도 봤습니다.
  - 기존 `multidomain_threshold_eval.npz`의 GDRNet 값
    - best 체크포인트 기준 crossval의 default, severity, bias bAcc입니다.
  - split 파일의 등급별 장수
- 작성 시점까지 계산하지 않은 것: last 가중치로 낸 출력은 아직 없습니다. 아래 Part 1–4의 어떤 수치도 계산하지 않았습니다.

## 입력

- 런: `/data_ssd/DR_GM/runs/20260909_GDRNet_ce_resnet50_all6`
  - legacy 이름은 GDRNet_multidomain입니다.
  - 소스는 6개 도메인의 train입니다.
- 가중치: `last/best_model.pth`와 `last/best_classifier.pth`
  - epoch 100 상태입니다(`DGDR/main.py`가 학습 루프 뒤에 저장합니다).
  - root의 best(epoch 70)는 쓰지 않습니다. 각 도메인 crossval로 선택된 체크포인트이기 때문입니다.
- 추론:
  - 스크립트: `experiments/E09_multidomain/prep_per_domain_boundary_outputs.py`
  - GPU 2, batch 16
  - 로더: `GDRBench(mode='test', target_domains=[d])`
    - 이 로더는 train을 먼저, crossval을 뒤에 읽습니다. split 파일 줄 수로 둘을 나눕니다.
  - 변환: tra_test (Resize 256, CenterCrop 224)
  - 저장: GAP 특징, logits, labels, images
- 자체 점검:
  - 6개 crossval을 합친 argmax 혼동 행렬이 log의 `val - epoch: 100` 혼동 행렬과 정확히 같아야 합니다.
  - APTOS train+crossval의 argmax 혼동 행렬이 log의 `test - epoch: 100` 혼동 행렬과 정확히 같아야 합니다.
  - 둘 중 하나라도 다르면 분석을 멈추고 보고합니다.
- 점수: E = Σ_j j·softmax(logits)_j
- bAcc: sklearn `balanced_accuracy_score`입니다. 평가 집합에 있는 등급들의 recall 평균입니다.

## 경계 탐색 (공통)

- 예측: 등급 = Σ_k 1[E > c_k]. 이는 `FC.predict_with_boundaries`와 같습니다.
- **C2 (도메인별)**: `analyze_fewshot_coral.oracle_boundaries`와 같은 탐색입니다.
  - 후보: 적합 데이터 E의 [min, max]를 200등분한 격자
  - 초기값: 등급별 평균 E의 인접 중점
  - 탐색: 좌표별로 3회 순회합니다. 순서를 어기는 후보는 건너뜁니다. 동점이면 먼저 나온 후보를 씁니다.
  - 목적: 그 도메인의 bAcc
- **C1 (공통)**: 탐색 절차는 C2와 같고, 아래만 다릅니다.
  - 후보 격자: 6개 적합 집합을 합친 E의 [min, max]를 200등분
  - 초기값: 합친 데이터의 등급별 평균 E의 인접 중점
  - 목적: 6개 도메인 bAcc의 단순 평균(도메인마다 같은 가중치)
- **빠른 구현**: 부트스트랩과 반복 분할 때문에 벡터화 구현을 씁니다.
  - 전체 데이터로 적합한 C2(train과 crossval 기준, 6×2개)에서, 벡터화 결과와 원 `FC.oracle_boundaries`의 경계가 같은지 확인합니다.
  - 다르면 그 사실과 차이를 보고하고, 주 표에는 원 함수의 결과를 씁니다.
- **C0**: argmax(logits)
- **C3 (참고)**: `analyze_fewshot_ce.optimize_bias_only(W_last, feats_train_d, y_train_d)`
  - bias 5개를 0에서 시작해 L-BFGS로 CE를 최소화합니다. W는 고정합니다.
  - 예측: argmax(feats·Wᵀ + b_d)

## Part 1 (train 적합도)

- 도메인별 train에서 구합니다.
  - argmax bAcc
  - 인접 등급(k 대 k+1, k = 0..3) AUC: E로 계산하며, 두 등급 영상만 씁니다.
- "암기" 표기: train argmax bAcc ≥ 0.95인 도메인이 있으면, README와 summary에 "모델이 학습 데이터를 암기함 (해당 도메인 목록)"이라고 적습니다.
  - 0.95는 사용자가 쓴 "1에 가까우면"을 수치로 정한 값입니다.
- 참고로 crossval argmax bAcc를 best 체크포인트 값 옆에 나란히 적습니다.
  - best 값: APTOS .647, DEEPDR .680, FGADR .619, IDRID .516, MESSIDOR .574, RLDR .458

## Part 2 (주: train 적합, crossval 평가)

- C0–C3을 각 도메인의 crossval 전체에서 평가합니다. Δ_d = bAcc(C2) − bAcc(C1)입니다.
- **판정 (사용자 기준, 원문 요지)**:
  - 6개 도메인 Δ의 평균이 +0.02 이상이고 Δ > 0인 도메인이 6개 중 5개 이상 → "기관별 경계 필요함"
  - 0 ≤ 평균 < +0.02 → "작은 차이"
  - 평균 < 0 → "필요하지 않음"
- **여기서 정한 보충 규칙** (사용자 규칙에 없는 경우):
  - 평균이 +0.02 이상이지만 양수 도메인이 4개 이하 → "기준 미충족 (평균 ≥ +0.02, 양수 k/6)"
  - 양수는 Δ > 0을 뜻합니다. Δ = 0은 양수가 아닙니다.
- **IDRiD를 뺀 5개 보조 판정**:
  - C1을 다시 적합하지 않습니다. 6개로 적합한 C1을 그대로 쓰고, 평균과 개수에서 IDRiD만 뺍니다.
  - 기준: 평균 ≥ +0.02이고 양수가 5개 중 4개 이상 → "필요함". 나머지 구간은 위와 같습니다.

## Part 3 (보조: crossval 교차 적합)

- 분할:
  - 도메인마다, 등급마다 crossval 영상을 섞습니다.
  - 앞쪽 ⌊n/2⌋장은 A, 나머지는 B입니다.
- 반복:
  - rng = `np.random.default_rng(20260929)` 하나로 20회 분할합니다.
  - 분할 순서: 반복 → 도메인 → 등급.
- 적합과 평가:
  - 각 반복에서 A로 적합하고 B에서 평가한 뒤, 방향을 바꿔 한 번 더 합니다.
  - C2는 도메인별 A로 적합합니다.
  - C1은 6개 도메인의 A를 모두 써서 같은 가중치 목적으로 적합합니다.
- 집계:
  - 도메인별 bAcc는 40개 평가(20회 × 2방향)의 평균입니다. Δ_d도 같은 방식으로 구합니다.
  - C0는 참고용으로 같은 평가 절반에서 같이 구합니다.
- 판정: Part 2와 같은 규칙을 씁니다(6개 판정과 IDRiD 제외 5개 판정). Part 2 판정과 같은지를 적습니다.
- 적합 절반에 없는 등급이 있으면 초기값은 FC와 같이 보간합니다. 평가 bAcc는 평가 절반에 있는 등급만 씁니다.

## Part 4 (경계 위치와 순서 품질)

- 점추정: 전체 데이터로 적합한 경계입니다.
  - train 기준: Part 2에서 쓴 경계
  - crossval 기준: crossval 전체로 적합한 C2와 C1
- 부트스트랩:
  - 1,000회, 도메인 안에서 등급별 층화 복원추출
  - seed 20260929이며 Part 3과 별도의 generator를 씁니다.
  - 반복마다 6개 도메인 C2와 C1을 다시 적합합니다.
  - CI는 percentile 2.5–97.5%입니다.
  - train 기준과 crossval 기준을 각각 이렇게 구합니다.
- CI 겹침: 경계 k(1–4)마다, 기준마다, 15개 도메인 쌍 중 C2 95% CI가 서로 겹치지 않는 쌍의 수를 셉니다.
  - IDRiD를 뺀 10쌍의 수도 같이 적습니다.
  - 판정은 없습니다.
- 표 1개(경계 위치와 CI)와 그림 1개:
  - x축은 E입니다.
  - 행은 도메인 6개와 C1 공통 경계입니다.
  - 경계 4개에 CI 막대를 그립니다.
  - train 기준과 crossval 기준은 표식으로 구분합니다.
- 순서 품질 (crossval, 보정 없음, E 기준):
  - 경계 AUC 4개: 등급 ≤ k−1 대 ≥ k (k = 1..4), 그리고 그 평균
  - 참고: 인접 등급 AUC 4개도 같이 적습니다.
  - Spearman ρ(E, 등급)
  - 등급별 평균 E가 0→4로 엄격히 증가하는지(예/아니오), 그리고 역전된 인접 쌍의 수

## train과 crossval의 "뚜렷한 우위" 비교 (해석 없이 보고)

- train 쪽: C1과 C2를 train으로 적합하고 train에서 평가합니다(표본 내).
- crossval 쪽: Part 2의 결과입니다.
- 두 쪽 모두에 Part 2 규칙의 첫 번째 조건을 적용해 충족 여부를 나란히 적습니다. 첫 번째 조건은 평균 Δ ≥ +0.02이고 양수가 5/6 이상인 것입니다.
- 해석은 하지 않습니다.

## 기타

- FGADR: 사용자 판정 규칙이 6개 도메인 기준이라 표와 판정에는 넣습니다. 논문에 실을 때는 기존 약속대로 부록으로 보냅니다.
- 학습은 하지 않습니다. GPU는 2번만, 추론에만 씁니다.
- 여기에 없는 사후 선택이 생기면 summary에 "사후"라고 표시합니다.

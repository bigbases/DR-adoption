# E11 calibration_benchmark: 사전 등록 (frozen)

- 작성 시각: 2026-09-29 22:27 KST
- 이 파일은 벤치마크 수치를 하나도 계산하기 전에 작성했고, 작성 직후 읽기 전용(chmod a-w)으로 고정합니다.
- 분석 스크립트 `experiments/E11_calibration_benchmark/analyze_calibration_benchmark.py`는 실행할 때 이 파일의 sha256을 확인합니다.
- 0단계 재현 확인 결과(`../reproduce/reproduce_check.csv`)
  - S1 CORAL, S2, S3는 소수점 넷째 자리까지 모두 일치했습니다.
  - S1 CE는 LBFGS로 맞춘 값(bias-only k10·k20, full-head 전체)에서 차이가 났습니다: ResNet-50 374/1200개(최대 .0035), ViT 116/1200개(최대 .0069), RETFound 102/1200개(최대 .0005). Raw 값은 일치했습니다.
  - 원인 확인: 재계산은 torch 스레드 1개, 원래 실행은 기본 스레드(24)로 보입니다. 백본별로 차이가 가장 컸던 쌍을 24 스레드로 다시 돌린 결과는 `../reproduce/threads_recheck.csv`에 있습니다(ResNet-50 APTOS→RLDR, ViT FGADR→IDRID, RETFound IDRID→MESSIDOR: 쌍마다 40개 값 모두 원래 값과 차이 0). 따라서 "스레드 수에 의한 반올림 차이"로 확정했습니다.
  - 사용자 결정(2026-09-29): 이 차이를 스레드 수에 의한 반올림 차이로 받아들이고 진행합니다.
  - 따라서 스크립트는 0단계 전체 일치를 요구하지 않습니다. 대신 이 파일의 sha256만 확인합니다.
- 학습 없음, GPU 사용 없음. 기존 출력만 사용합니다.

## 1. 모델과 출력

| 설정 | 모델 | 체크포인트 | 대상 | 쌍 수 |
|---|---|---|---|---|
| S1 | 단일 출처 ERM CORAL, ResNet-50 / ViT / RETFound × 6개 출처 | last (기존 `all_domains.npz`가 last head와 일치) | 출처 외 5개 도메인 전체 | 백본당 30 |
| S1 | 단일 출처 ERM CE, 같은 구성 | best (source crossval, epoch>30로 선택; 기존 `all_domains.npz`가 best head와 일치) | 같음 | 백본당 30 |
| S2 | GDRNet ResNet-50 LODO 6개 (CE) | last (E01 `target_outputs`) | 빠진 도메인 전체 | 6 |
| S3 | GDRNet ResNet-50 all-6 (CE) | last (`runs/20260909_GDRNet_ce_resnet50_all6/last/`) | 각 도메인 crossval | 6 |

- S1 CE는 best, CORAL은 last입니다. 기존 출력을 그대로 쓰라는 지시에 따른 것이며, 헤드 사이 평균은 내지 않으므로 판정에는 섞이지 않습니다. 결과에 이 차이를 적습니다.
- 점수 E = Σ j·p_j. CE는 softmax, CORAL은 누적확률 차이로 얻은 등급 확률(= Σ_k σ(logit_k)).
- 각 헤드는 저장된 특징에서 logit이 재현되는지 코드에서 확인합니다(최대 오차 < 1e-3).

## 1b. 스레드 수와 재현성

- 본 분석은 torch 스레드 수를 **1**로 고정합니다(`TORCH_THREADS = 1`, 모든 작업 프로세스에서 확인). 과거 S2 결과(1 스레드로 정확히 재현)와 같은 조건입니다.
- 같은 입력이면 같은 숫자가 나오는지, 한 쌍(S2 lodo-IDRID → IDRID)을 새 프로세스에서 다시 돌려 모든 값이 비트 단위로 같은지 확인합니다(`check_determinism.csv`). 다르면 스크립트가 멈춥니다.
- LBFGS를 쓰는 결과(M4, M5)는 스레드 수에 따라 최대 약 0.007 달라질 수 있습니다(0단계 S1 CE 최대 차이 .0069, ViT bias-only k20의 std_f1; mean bAcc 최대 차이는 .0024).
- 이 크기는 H1 기준(+0.02)과 H2 기준(±0.01)의 판정 폭보다 작습니다.
- 판정값이 기준값에서 ±0.007 이내이면 `borderline` 열에 "경계선"으로 따로 표시합니다. H1의 기준값은 0과 +0.02, H2의 기준값은 −0.01과 +0.01입니다. 판정 자체는 바꾸지 않습니다. H1(M3 − M0)은 LBFGS를 쓰지 않지만 같은 규칙으로 표시합니다.

## 2. 공통 분할

- 대상(S3는 각 도메인 crossval)을 등급별로 층화해 보정 절반 / 평가 절반으로 나눕니다. 등급마다 무작위 순열 후 앞의 ⌊n_c/2⌋장이 보정 절반입니다.
- 20회 반복. 난수: `np.random.default_rng([20260929, set_code, 도메인 번호, 반복])`. set_code는 도메인 전체 = 0 (S1, S2), crossval = 1 (S3).
- S1과 S2는 같은 도메인이면 같은 분할을 씁니다(이미지 순서와 라벨이 같은지 코드에서 확인).
- 모든 방법이 같은 분할을 씁니다. 보정은 보정 절반에서만, 평가는 평가 절반에서만 합니다. 두 인덱스 집합이 겹치지 않음을 코드에서 확인합니다.
- 라벨 양
  - k-shot: 보정 절반에서 등급당 k장, k = 1, 5, 10, 20. 분할마다 10회 추출. 난수 `default_rng([20260929, set_code, 도메인, 반복, k, 추출])`. 등급 표본이 k보다 적으면 있는 만큼 쓰고 `kshot_shortfall.csv`에 기록합니다.
  - half: 보정 절반 전체.
  - in-sample: 대상 전체에서 맞추고 같은 전체에서 평가. 과거 Oracle과의 연결용 참고이며 판정에 쓰지 않습니다.

## 3. 방법 (모두 미리 정했고 모두 보고)

| 기호 | 방법 |
|---|---|
| M0 | 원래 예측. CE argmax, CORAL은 σ(logit_k) > 0.5의 개수 |
| M1 | E에 기본 경계 0.5 / 1.5 / 2.5 / 3.5 |
| M1q | 보정 절반 전체 E의 20/40/60/80% 분위수 경계. 라벨을 쓰지 않으므로 모든 k와 half에서 같은 경계입니다. in-sample에서는 대상 전체 E의 분위수 |
| M2 | 인접 등급 E 평균의 중점 (`FC.estimate_boundaries_midpoint`) |
| M3 | 좌표별 격자 탐색으로 보정 데이터 bAcc 최대화 (과거 Oracle과 같은 절차: 후보 200개, 3회 반복, 중점에서 시작). 벡터화 구현을 쓰고, in-sample 적합에서 원 `FC.oracle_boundaries`와 경계가 같은지 모든 쌍에서 확인합니다 |
| M4 | bias 재추정. CE는 bias 5개를 CE로 LBFGS 재학습 후 argmax (`FCE.optimize_bias_only`, 기존 CE bias-only와 같음). CORAL은 s = wᵀf를 고정하고 누적 bias 4개를 CORAL 손실(누적 BCE의 합, 이미지 평균)로 LBFGS(lr 0.1, max_iter 200, 출처 bias에서 시작) 재추정. 예측은 s + b_k > 0의 개수 |
| M5 | CE만. 헤드 전체 재학습 (`FCE.optimize_full_head`, 기존 CE full-head와 같음). 참고용 |

## 4. 지표

- 평가 절반에서 bAcc (주), macro F1, QWK (등급 0–4).
- 의뢰(등급 ≥ 2): 민감도, 특이도, 이진 bAcc, 경보율(예측 ≥ 2 비율). 예측 등급에서 계산합니다.
- 순서 지표(보정과 무관): 평가 절반에서 경계 AUC 4개(y ≥ k 대 E)와 평균, Spearman ρ. 분할마다 한 번 계산해 평균합니다.
- 집계: 모델·대상마다 분할과 추출을 먼저 평균 → 설정·백본·헤드마다 대상 평균 ± SD (ddof = 0). 백본 사이, 헤드 사이 평균은 내지 않습니다.
- 양수 수: 대상별 (방법 − M0) > 0인 대상 수.

## 5. 판정 기준

- **H1 (half)**: 설정·백본·헤드마다 대상 평균 (M3 − M0) bAcc
  - 평균 ≥ +0.02이고 대상의 2/3 이상에서 양수 → "재학습 없이 의미 있는 향상"
  - 평균 ≥ +0.02이지만 양수가 2/3 미만 → "기준 미충족 (평균 ≥ +0.02, 양수 k/n)" (위 기준의 빈칸을 채우는 보조 표기)
  - 0 ≤ 평균 < +0.02 → "작은 향상"
  - 평균 < 0 → "향상 없음"
  - 2/3 이상: S1은 30개 중 20개 이상, S2·S3는 6개 중 4개 이상.
- **H2**: k = 5, k = 20, half에서 (M3 − M4)와 (M2 − M4) bAcc
  - 대상 평균이 ±0.01 이내 → "동등"
  - 그 밖에는 큰 쪽이 "우세" (양수면 순서형 경계, 음수면 bias 보정)
  - S1(30쌍)만 부호 검정(양측 정확 이항, 동률 제외)을 별도로 보고합니다. 판정은 바꾸지 않습니다. S2·S3는 차이와 양수 대상 수만 보고합니다.
- **H3**: S2와 S3의 H1 값(평균 M3 − M0, 양수 수)을 나란히 적습니다. 판정 없음.
- **H4**: CE 셀에서 라벨 양(k1, k5, k10, k20, half)마다 (M5 − 가장 좋은 경계 보정). 가장 좋은 경계 보정은 {M1, M1q, M2, M3} 중 그 라벨 양에서 대상 평균 bAcc가 가장 높은 방법입니다. 판정 없음.
- 그 밖의 비교는 서술만 합니다. 결과를 본 뒤 새 기준을 만들지 않습니다.

## 6. 산출물

- `master_table.csv`: 설정 × 백본 × 헤드 × 방법 × 라벨 양 × 지표의 평균, SD, 대상 수, M0 대비 평균 차이, 양수 수
- `per_target_long.csv`, `per_target.json`, `order_quality.csv`
- `H1_M3_minus_M0_half.csv`, `H2_boundary_vs_bias.csv`, `H3_S2_vs_S3.csv`, `H4_M5_minus_best_boundary.csv`
- `kshot_shortfall.csv`, `check_grid_fast_vs_original.csv`, `check_determinism.csv`, `manifest.json`, `summary.md`
- FGADR은 표에 포함하되, 논문에서는 부록으로 보냅니다.

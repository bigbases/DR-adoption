# E11 calibration_benchmark 추가 사전 등록: 등급 가중 M4b, M5b (frozen)

- 작성 시각: 2026-09-30 10:40 KST
- 이 파일은 M4b와 M5b의 수치를 하나도 계산하기 전에 작성했고, 작성 직후 읽기 전용(chmod a-w)으로 고정합니다.
- 분석 스크립트 `experiments/E11_calibration_benchmark/analyze_calibration_benchmark_weighted.py`는 실행할 때 이 파일과 원래 사전 등록 파일(`../benchmark/README_prereg_frozen.md`, sha256 `9a3b34bc…`)의 sha256을 모두 확인합니다.
- 원래 사전 등록 파일은 읽기 전용으로 고정돼 있어 수정하지 않습니다. 이 파일이 그 부록입니다.
- 원래 결과(`../benchmark/`)와 설정은 그대로 둡니다. 새 결과는 `weighted/` 아래에만 씁니다.

## 1. 추가하는 방법 (이 두 가지뿐)

- 보정용 라벨 집합(k-shot, half, in-sample)의 등급 빈도 n_c로 가중치를 정합니다.
  - 등급 가중치 w_c = N / (G · n_c)
    - N: 보정용 이미지 수
    - G: 보정용 데이터에 있는 등급 수
  - 이미지 i의 가중치는 w_{y_i}이고, 이미지 평균이 1입니다(빈도의 역수를 평균 1로 정규화).
  - 손실은 Σ_i w_{y_i} · ℓ_i / N입니다. 이미지 평균 가중치가 1이므로 Σ w ℓ / Σ w와 같습니다.

| 기호 | 방법 |
|---|---|
| M4b | M4와 같되 등급 가중 손실. CE는 bias 5개를 가중 CE로, CORAL은 s = wᵀf를 고정하고 누적 bias 4개를 가중 CORAL 손실로 맞춤. 이미지 i의 CORAL 손실(누적 BCE 4개의 합)에 w_{y_i}를 곱합니다. 나머지(LBFGS lr 0.1, max_iter 200, 허용오차, 초기값: CE는 0, CORAL은 출처 bias)는 M4와 같습니다 |
| M5b | M5와 같되 등급 가중 CE. 손실 = 가중 CE + 1e-3·‖W‖²; LBFGS lr 0.1, max_iter 300, 출처 W·b에서 시작. CE 헤드만 |

- k-shot에서 모든 등급이 k장이면 가중치가 모두 1입니다. 따라서 M4b와 M5b는 M4와 M5와 같은 목적함수가 됩니다. 다만 손실을 `reduction='none'`으로 계산해 합하므로 부동소수점 수준의 차이는 날 수 있습니다. 등급 표본이 부족한 경우(`kshot_shortfall.csv`)에만 가중치가 1이 아닙니다.
- 분할, 추출, 평가 절반, 지표, 집계 방식은 원래 사전 등록과 같습니다. 같은 난수 식을 쓰므로 분할과 추출도 같습니다.
- torch 스레드 1.
- 점검
  - 한 작업(S2 lodo-IDRID)에서 가중치 없는 M4를 다시 계산해 기존 `per_target.json` 값과 비트 단위로 같은지 확인합니다(분할·추출·스레드가 같다는 확인). 다르면 멈춥니다.
  - 같은 작업의 M4b와 M5b를 새 프로세스에서 다시 돌려 비트 단위로 같은지 확인합니다. 다르면 멈춥니다.
- M1, M1q, M2, M3, M0 값은 새로 계산하지 않고 기존 `per_target.json`에서 가져옵니다. 이 값들은 결정적이고 같은 분할을 씁니다.

## 2. 판정

- **H2b**: 원래 H2와 같은 규칙으로 (M3 − M4b)와 (M2 − M4b)를 판정합니다.
  - 대상: k = 5, 20, half. 설정·백본·헤드마다.
  - 대상 평균이 ±0.01 이내면 "동등", 그 밖에는 큰 쪽이 "우세".
  - S1만 부호 검정(양측 정확 이항, 동률 제외)을 별도 보고합니다.
  - 기준값(−0.01, +0.01)에서 ±0.007 이내면 "경계선"으로 표시합니다.
  - 원래 H2(M4)와 나란히 적습니다.
- **H4b**: CE 셀에서 라벨 양(k1, k5, k10, k20, half)마다 (M5b − 가장 좋은 경계 보정). 판정은 없습니다.
  - 가장 좋은 경계 보정은 원래 H4와 같은 규칙({M1, M1q, M2, M3} 중 대상 평균 bAcc가 가장 높은 것)으로 정하므로 원래와 같은 방법입니다.
  - 원래 H4(M5)와 나란히 적습니다.
- 이 두 변형 외에 다른 변형은 추가하지 않습니다. 결과를 본 뒤 새 기준을 만들지 않습니다. M4b·M5b의 나머지 지표(F1, QWK, 의뢰)는 서술만 합니다.

## 3. 산출물 (`weighted/`)

- `per_target.json`, `per_target_long.csv`: M4b, M5b 모델·대상별 값
- `master_table_weighted.csv`: 원래 `master_table.csv`와 같은 형식의 M4b, M5b 행 (M0 대비 차이 포함)
- `H2b_side_by_side.csv`, `H4b_side_by_side.csv`
- `check_m4_matches_original.csv`, `check_determinism.csv`, `manifest.json`, `summary.md`

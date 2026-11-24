# E18 사전 기준 (최종 실행 1차: ResNet-50 · ViT-B/16, DDR 포함, 조정 전 점검)

이 파일은 실제 데이터로 무엇이든 실행하기 전에 저장한다. 저장 시각과 sha256은 `prereg_record.json`에 적고,
모든 E18 스크립트가 sha256을 확인한다. 작업마다 한 번만 실행한다(잠금 `<작업 폴더>/ran.json`).
오류 확인용 시험 실행은 무작위 데이터로만, scratch 폴더에서 하고 결과는 버린다.

## 0. 공통

- CPU만 사용한다(`CUDA_VISIBLE_DEVICES=''`). torch/BLAS 스레드 1. 학습·추론 없음. 저장된 출력 파일만 읽는다.
  예외: E11/E15/E16과 같은 마지막 층·편향 재적합(M4, M4b, M5, M5b; CPU, 같은 함수).
- 기존 결과 파일은 수정하지 않는다. 코드 `experiments/E18_final`, 결과 `/data_ssd/DR_GM/analyses/E18`.
- **본문 백본은 ResNet-50 CE**이고 이번 결과를 보고 바꾸지 않는다. 본문 기본값: ResNet-50 CE, M2(중점), k20(등급당 20장),
  split 포함 CI.
- 백본끼리 평균하지 않는다. 요약 단위는 항상 (모델 유형 × 백본 × 헤드) 안이다.
- 모델 목록은 `config_e18_models.json`이 정한다. RETFound를 config에 추가하면(E19) 같은 절차가 그대로 돈다.
  **모든 시드는 (세트 코드, 기관 번호, split, 레이블 양, draw)로만 정해지고 모델 순서와 무관하다.**
- 기관 번호(dom_idx): APTOS 0, DEEPDR 1, FGADR 2, IDRID 3, MESSIDOR 4, RLDR 5 (E11과 같음), DDR 6, DDRs(민감도) 7.
  세트 코드: full 0, crossval 1.

### 모델 유형
- S1: 단일 기관 ERM (ResNet-50, ViT-B/16 × CE, CORAL × 6 기관). GDRBench 표적 = 학습 기관 제외 5곳 + DDR.
- S2: GDRNet lodo (ResNet-50, ViT-B/16, CE). 표적 = 빠진 기관 + DDR.
- S3: GDRNet all6 (ResNet-50, ViT-B/16, CE). 표적 = 6 기관 crossval(“학습에 포함된 기관”) + DDR(“학습에 없던 기관”).
- DDR은 모든 모델에서 학습에 없던 기관이다.

### 방법
M0 고정(원 출력), M1 기본 절단점, M1q 유병률 맞춤 절단점, **M2 중점(본문)**, M3 정확도 최적화 절단점,
M4b 등급 가중 편향 재적합, M5b 등급 가중 마지막 층 재적합(CE만), T0 민감도 목표 의뢰 임계값
(레이블된 양성의 P0(≥2) 중 ceil(0.85·n+)번째로 큰 값; P0 = 보정 전 P(등급 ≥ 2)).
M4, M5는 계산하되 요약에서 뺀다. 함수는 E11/E15와 같다(`fit_all`).

레이블 양: k1, k5, k10, k20(등급당 장수), half(보정 후보 전체).
지표: 5등급 bAcc, mAUC(점수 E의 등급 절단 1–4 AUC 평균; M5/M5b는 재학습 후 E), 의뢰 민감도·특이도(등급 ≥ 2).

## 작업 0. 입력과 제외

- 입력: S1 = `runs/<run>/all_domains.npz` + 헤드(.pth; CE best, CORAL last) + E14 DDR 출력; S2 ResNet = E01
  target_outputs + E14 DDR; S2 ViT = E14 출력; S3 ResNet = E09 last_outputs(crossval) + E14 DDR; S3 ViT = E14 출력.
- E14 파일: `expected`가 재계산한 기대 등급(CE softmax, CORAL 누적 확률)과 1e-4 안에서 같은지 확인한다.
  E14 레이블이 split 파일 레이블과 같은지, 로짓이 저장된 헤드로 재현되는지(1e-3) 확인한다. 다르면 멈춘다.
- 표적별 이미지 순서(정준 순서) = split 파일 순서(train 다음 crossval; S3는 crossval만). E14 배열은 경로로 정렬해 맞춘다.
  DDR 정준 순서 = E16 `task5/ddr_split.csv` 행 순서. 입력 sha256 확인: `ddr_split.csv` e96b48f95f8cedef77fd4743d2ee64b2772fdfc90944c132ec839e5a54e67f1d, `idrid_exclusions.csv` 60aa39f408bb505b02f6c7edff5c0fe0a287cf29fc2d62dab85aae8b24ec7f71, `task5/features.csv` 1929dad6f41abb926fe87f389ecb259f83d0d37223f34384768c9f42396ce661.
- 제외:
  - IDRiD: 등급이 서로 다른 동일 사진 3쌍(6장; E16 `idrid_exclusions.csv`)을 IDRiD 표적에서 뺀다. all6 IDRiD crossval
    평가에서는 IDRiD_064를 뺀다(crossval에 있는 것은 064뿐).
  - DDR: 전처리 오류 35장과 등급 충돌 그룹 8장을 뺀다(use = excluded 43장). 이름만 연결된 85장(sensitivity_only)은
    민감도 분석(DDRs, 작업 1만)에서만 쓴다.
  - 본문 요약은 FGADR 표적을 뺀다. FGADR 표적은 부록에 함께 낸다.
  - 병변 분석(작업 2·3)에서 FGADR로 학습한 S1 모델은 본문 요약에서 빼고 부록에 낸다.
  - 표적별 제외 전·후 장수를 표로 낸다.

### split과 draw
- GDRBench 6곳: E11의 20 split × draw를 그대로 쓴다. split과 draw는 제외 전 원래 레이블 배열로 E11과 똑같이 만든 뒤
  (`B.make_split`, `B.draw_shots`), 제외 이미지를 평가 세트와 레이블 세트에서 지운다. 제외로 장수가 바뀐 draw 수를 기록한다.
- DDR: split 1개 = `ddr_split.csv`의 cal(8,659) / eval(3,734). draw는 k마다 20개,
  `B.draw_shots(y, cal, k, 0, 6, rep=0, draw=0..19)`. DDR의 half = 보정 후보 전체 8,659장(단위 1개).
- DDRs(민감도): use ∈ {main, sensitivity_only}, cal 8,725 / eval 3,753, dom_idx 7, 나머지 같음.

## 작업 1. 보정 벤치마크 재실행 (E15 T1 + E16 T1, T2, T4)

- 모든 모델 × 학습에 없던 표적 + DDR; S3는 crossval 6곳도. 이미지별 결과를 저장한다.
- bAcc, mAUC, 의뢰 민감도·특이도; 도달률(민감도 > 0.85 그리고 특이도 > 0.825인 단위의 비율);
  결정 곡선(문턱 0.01–0.50, 본문 범위 0.05–0.30, 대표 0.05/0.10/0.20, 기준 = P0 문턱);
  재학습 전·후 mAUC(M5, M5b; 차이); 표본 내 최적 bAcc(표적 전체에 맞추고 같은 이미지로 평가, 점추정만).
- **본문 CI (split 포함)**: 2,000회. 회차 b마다 단위(split × draw; half와 레이블 없는 방법은 split; DDR은 draw)를
  복원 추출하고(개수 = 단위 수), 평가 이미지에 이미지 가중치 b를 준다. 통계량 = 뽑힌 단위의 평균
  (= Σ c_u · m_u(b) / Σ c_u). 백분위 2.5/97.5.
  - 이미지 가중치: 표적 세트(제외 후)마다 multinomial(n, 1/n), 시드 [20260930, 세트 코드, dom_idx] (E15 규칙).
  - 단위 추출: 시드 [20260931, 세트 코드, dom_idx, 레이블 번호(none 0, k1 1, k5 2, k10 3, k20 4, half 5)].
    같은 표적·레이블이면 모든 모델·방법이 같은 추출을 쓴다. 방법 − M0 차이는 회차마다 단위별로 뺀다.
    M0의 k 레이블 단위 값 = 그 split의 값.
  - 칸(cell) 평균(표적·모델에 걸친 평균)은 회차마다 평균한다. 무효(NaN) 회차는 빼고 수를 기록한다.
- 이전 방식(이미지만 재추출, 단위는 모두 평균)의 CI도 같이 저장하고 폭 비율(split 포함 / 이미지만)을 보고한다.
  **모든 판정은 split 포함 CI로 한다.** DDR half는 단위가 1개라 두 CI가 같다(주석으로 표시).
- 판정(E15/E16 기준): 방법 − M0의 CI 하한 > 0 “보정 이득”, 상한 < 0 “보정 손해”, 그 외 “차이 불명확”.
  재학습 mAUC 차이: 하한 > 0 “순서 좋아짐”, 상한 < 0 “순서 나빠짐”, 그 외 “차이 불명확”.
- DDRs 민감도: 같은 계산을 DDRs로 하고 DDR과 판정이 바뀐 칸만 보고한다.

## 작업 2. 등급 안 병변 추적 (E15 방법)

- Retinal-Lesions(본문): E15 2-2와 같다. 모델 점수(CE = E, CORAL = s = wᵀf, 편향 없음)를 1,593장에서 표준화하고
  OLS z ~ 합의 등급 더미 + 18개 gt0 특징(표준화). 부트스트랩 B = rng(20260930).integers(0, 1593, (2000, 1593)),
  모든 모델이 공유. 모델: S1 RLDR 표적(백본 × 헤드 × RLDR 외 5곳), S2 lodo-RLDR(ResNet, ViT 추가).
  E15와 겹치는 ResNet/ViT 모델은 E15 계수를 재현하는지 확인한다(차이 기록).
- 칸 요약: (백본 × 헤드)마다 FGADR 아닌 S1 4개 모델의 계수 평균, 회차마다 평균한 CI(ci_type image).
  FGADR 학습 모델은 부록.
- DDR(부록): 병변 이미지 754장(E16 5-3 main 세트), 모든 모델의 DDR 점수(754장에서 표준화).
  등급 1–4 안(더미: 절편 + 등급 2, 3, 4; 등급은 DDR 공식 등급 = GDRBench 등급, 754장 모두 일치), 특징은
  MA, HE, EX, SE × 유무 / log(1+연결 성분 수) / log(1+면적 ‰)(표준화; 유무 20장 미만 유형은 뺀다).
  부트스트랩 rng([20260930, 18, 2]).integers(0, 754, (2000, 754)).
- 연결 성분 개수가 본문. DDR 상자 개수로 바꾼 민감도: 판정(CI 방향)이 바뀐 칸만 보고.
- 판정: CI 하한 > 0 “따라감(+)”, 상한 < 0 “반대(−)”, 그 외 “불명확”.

## 작업 3. 판정자별 병변 기준 거리 D (E16 T3 방법)

- 판정자 d_k = (판정자의 경계 k−1|k 위치) − (기관 레이블의 위치), 위치 = θ/β (가중 누적 로짓, 등급 ~ 축 점수).
  D = 두 판정자 모두 추정 가능한 경계의 |d_k| 합. dD(방법) = D(M0) − D(방법)(기관, M0, 방법 모두 추정 가능한 경계).
  **추정 가능성**: 점추정 평가 세트에서 어떤 등급이 5장 미만이면 그 등급에 붙은 경계 둘은 추정 불가; β ≤ 0 또는
  수렴 실패면 모두 추정 불가. 회차마다 재적합(시작값 = 점추정), 수렴 실패·비유한 회차는 버리고 수를 기록한다
  (어느 단위에서든 무효면 그 회차를 버린다).
- split 포함 CI는 작업 1과 같은 단위 추출·이미지 가중치를 쓴다(D가 없는 단위는 분모에서 빠진다).
- 판정: dD의 split 포함 CI 하한 > 0이면 “기관 기준 쪽으로 옮김”, 상한 < 0 “기관 기준에서 멀어짐”, 그 외 “차이 불명확”.

### 3-1 Retinal-Lesions
- 축 L: E16 `task3/axis_L_coefs.csv`(sha256 cec5556e95fae855f0a589c3b8fd47cde45f77bd5643059c1385164fadc7e085) 계수 그대로, E15 `task2/features.csv`(sha256 9f9ab874b522b27af3c206fb724e5343edece7a1ba9ab80b259c2176325c9c2a)의 18개 gt0 특징.
- 판정자: EyePACS, M0, M2, M3, M4b, M5b(CE). 레이블 k20, half. 기관 레이블 = 45인 합의.
- 모델: S1 RLDR 표적, S2 lodo-RLDR(ResNet, ViT), S3 all6 crossval(ResNet, ViT; 학습에 포함된 기관).
- 본문 D = 경계 4개 합. 경계 3개(1|2, 2|3, 3|4) 합도 저장한다.

### 3-2 DDR (본문 그림 5 둘째 줄)
- L_DDR = DDR 등급 1–4의 누적 로짓, 12특징(4유형 × 유무·개수·면적; E16 5-3 3단계와 같은 모델·함수, LF.K = 4).
  754장으로 한 번 적합하고 고정한다. 계수 파일과 sha256을 기록한다(E16 reader_coefs main과 같아야 함; 차이 기록).
- 평가 = 754장(전부). 754장 중 보정 후보(cal)에 있는 것은 보정 후보에서 빼고 수를 기록한다.
- 보정: k20 × 20 draw(본문; `B.draw_shots(y, cal', 20, 0, 6, rep=1, draw)`, rep=1로 작업 1과 구분) +
  남은 후보 전체(보조, 단위 1개; 장수 기록). 방법 M2, M3, M4b, M5b(CE)를 다시 맞추고 754장을 예측한다.
- 판정자: 기관 레이블(DDR 등급), M0, M2, M3, M4b, M5b. 경계 3개(1|2, 2|3, 3|4)만 쓴다(기관 레이블에 등급 0이 없다).
- 이미지 가중치: 754장 multinomial, 시드 [20260930, 32, 6]; draw 추출 시드 [20260931, 32, 6, 레이블 번호].
- 민감도: 개수를 상자 개수로 바꿔 L_DDR을 다시 맞추고 같은 계산; 판정이 바뀐 칸만 보고.

### 요약
- S1: 학습 기관별 + 평균(FGADR 학습 모델 제외 = 본문 / 포함 = 부록). S2: 모델별 + 6개 평균(DDR). S3: 단일 모델.

## 작업 4. 견고성 표 (본문 표 4)

열 = 백본 × 헤드(ResNet-50 CE, ResNet-50 CORAL, ViT CE, ViT CORAL; RETFound 열은 비움). 칸마다 추정값,
split 포함 CI, 기준 충족(예/아니오/추정 불가), 판정(ResNet-50 CE 칸과 기준 충족이 같으면 “같음”, 다르면 “다름”,
어느 한쪽이 추정 불가면 “추정 불가”). ResNet-50 CE와 다른 칸을 목록으로 낸다. S2·S3는 CE만 있으므로 CORAL 열은
“해당 없음”; 비교용으로 S1 보조 행(3s, 8s, 9s)을 둔다.

| # | 결론 | 값 | 기준 |
|---|---|---|---|
| 1 | HE 면적을 등급 안에서 따라감 | 작업 2 RL, area_HE 계수, FGADR 아닌 S1 4개 평균 | CI 하한 > 0 |
| 2 | NV 면적은 따라가지 않음 | 작업 2 RL, area_NV 계수, 같은 평균 | CI가 0 포함 또는 상한 < 0 |
| 3 | S2 M2 이득 | 작업 1, M2 − M0 bAcc, k20과 half, GDRBench 표적(FGADR 제외) 평균; DDR은 별도 행 | CI 하한 > 0 |
| 4 | E17 R | E17 `summary_cells.csv` S1 M2 main, 소스 5개 중 same_scale ≥ 3이면 “same_scale”, 아니면 “smaller” (**사후 규칙**: E17 결과를 본 뒤 정함) | ResNet-50 CE와 같은 범주 |
| 5 | S1 D(M0) − D(M2) | 작업 3 k20, FGADR 학습 제외 평균; 5a RL, 5b DDR | CI 하한 > 0 |
| 6 | S2 D 변화 | 작업 3 dD(M2) k20; RL(lodo-RLDR), DDR(6개 평균) | 기술만 |
| 7 | S2 M5b 재학습 mAUC 변화 | 작업 1, M5b − 재학습 전 mAUC, GDRBench 표적(FGADR 제외) 평균; 추정값은 k20 | k1, k5, k10, k20 모두 CI 상한 < 0 |
| 8 | 등급당 20장으로 목표 도달 | 작업 1, T0 k20 도달률, S2 GDRBench(FGADR 제외) 평균 (M2도 표시) | < 0.8 |
| 9 | 작업 5 주 비교 | 작업 5, S2, M2, k20, (점검 − 항상 조정), GDRBench(FGADR 제외) 평균 | 작업 5 판정 범주가 같음 |

## 작업 5. 조정 전 점검 (신규)

- 범위: 작업 1 모델 × 학습에 없던 표적(S1·S2 GDRBench + DDR, S3는 DDR만). 레이블 k5, k10, k20, half.
  방법 M2(본문), M4b.
- split × draw마다:
  1. 레이블된 보정 이미지로 층화 5겹 CV. 겹 수 = min(5, 레이블 세트에 있는 등급들 중 최소 장수). 겹 배정은 등급마다
     시드 [20260932, 세트 코드, dom_idx, split, 레이블 번호, draw]로 섞어 차례로 나눈다(모델 무관). 겹 밖 예측을 모은
     bAcc − 같은 이미지의 고정(M0) bAcc = **예상 이득**. 겹 수 < 2면 점검 불가 → 기본값 “조정”(수를 따로 센다).
  2. 규칙: 본문 = 예상 이득 > 0이면 조정; 보조 1 = 예상 이득 > 0.02; 보조 2 = 레이블 이미지 200회 부트스트랩
     (겹 밖 예측과 M0 예측을 같이 재추출, 시드 [20260933, 세트 코드, dom_idx, split, 레이블 번호, draw])의 2.5% 하한 > 0.
  3. **실제 이득** = 평가 이미지에서 (보정 세트 전체로 맞춘 방법; 작업 1 예측) − 고정 bAcc.
- 보고: 일치율(조정 결정 = 실제 이득 > 0인 단위 비율), 항상 고정 / 항상 조정 / 점검 후 조정의 평균 bAcc,
  (점검 − 항상 조정)과 (점검 − 항상 고정)의 split 포함 CI를 유형 × 백본 × 헤드 × 레이블 × 방법별로
  (GDRBench 표적 FGADR 제외 평균 = 본문, 포함 = 부록, DDR 별도). 표적별 표(Retinal-Lesions 행 포함).
  의뢰 민감도·특이도는 기술만.
- 판정(점검 − 항상 조정): 하한 > 0 “점검이 손해를 줄임”, CI가 0 포함 “차이 없음”, 상한 < 0 “점검이 오히려 손해”.
  (점검 − 항상 고정)도 같은 경계로 “점검이 고정보다 나음 / 차이 없음 / 점검이 고정보다 못함”.

## 작업 6. 정리 CSV

공통 열: model_type, backbone, head, train_site_or_heldout, target, method, label_amount, metric, estimate, lo, hi,
ci_type, n_units, fgadr_flag. 파일: table1.csv(작업 1 보정 벤치마크), fig2_tracking.csv(작업 2), fig5_distance.csv(작업 3),
table3.csv(재학습 전·후 mAUC와 표본 내 최적 bAcc), fig6_referral.csv(의뢰 민감도·특이도·도달률), fig6_dca.csv(결정 곡선),
table4_robustness.csv, check.csv(작업 5), 열 설명 README.

## 미리 정하지 못한 것의 처리
- 위에 없는 모호한 경우는 보고서 “이상·모호·사후 변경” 절에 적고 사후 결정으로 표시한다.

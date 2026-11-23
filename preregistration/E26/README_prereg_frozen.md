# E26 사전 기준: 받은 모델의 seed 반복

이 파일은 seed 43·44 학습과 모든 분석 전에 저장한다. 저장 시각과 sha256은 `prereg_record.json`에 적는다. 분석은 작업마다 한 번만 실행한다.
seed만 바꾼다. 분할·추첨·분석 절차·판정 규칙은 원래 실험 그대로다.

**전체 예상 시간: 약 1일.**
- 학습 14회: 원래 run의 log 기준 58–85분씩이었으므로 약 14–20시간이다. GPU 2가 원래 GPU보다 느리면 더 걸린다.
- 점수 추출: 약 1시간.
- CPU 분석: 약 2시간.

## 0. 공통
- GPU 2만 쓴다(학습·점수 추출). 분석은 CPU, 스레드 1이다. 본문 백본 ResNet-50 CE만 다룬다(단일 기관·ViT·RETFound 없음).
- 새 run은 `/data_ssd/DR_GM/runs/E26_seed/s<seed>/20261013_GDRNet_ce_resnet50_{lodo-T, all6}`, 출력은 `/data_ssd/DR_GM/analyses/E26/`다. 기존 run·결과는 덮어쓰지 않는다.
- 코드 `experiments/E26_seed/`. 원래 코드는 고치지 않고, 경로·모델 목록·seed만 바꾸는 래퍼로 불러 쓴다.

## 1. 작업 1: 다시 학습 (GPU 2)
- 대상: 다기관 GDRNet ResNet-50 CE lodo 6개(APTOS, DEEPDR, FGADR, IDRID, MESSIDOR, RLDR), 통합 all6 1개. seed 43, 44. 모두 14회다.
- 설정: 원래 run(`20260901_GDRNet_ce_resnet50_lodo-*`, `20260909_GDRNet_ce_resnet50_all6`; E14 1단계 보고서 1절)과 같다.
  - `DGDR/main.py`를 그대로 실행한다. 인자는 `--root datasets/GDRBench --algorithm GDRNet --backbone resnet50 --dg_mode DG --source-domains … --target-domains … --num_classes 5 --val_ep 10 --save_ckpt --override`이고, `--output`만 다르다.
  - lodo는 그 기관을 뺀 5곳이 학습, 그 기관이 대상이다. all6는 6곳이 학습, APTOS가 자리 채움 대상이다.
  - SGD lr 1e-3, MultiStepLR(50, 0.1), 배치 16, 100 epoch, 입력 224, 같은 증강이다(DGDR 기본값).
- seed: DGDR에는 seed 인자가 없다. `e26_train_one.py`가 `configs.defaults._C.SEED`를 43·44로 바꾼 뒤 main.py를 실행한다.
  setup_cfg가 이 기본값을 복사하므로, setup_seed와 도메인 균형 배치 샘플러가 모두 이 seed를 쓴다(학습 없이 확인함: cfg.SEED = 43).
- 분석에는 last 체크포인트를 쓴다. 학습 기록(log.txt, stdout)은 `train_log/`에 원래 run과 나란히 비교한다.

## 2. 작업 2: 점수 추출 (GPU 2)
- E14 `infer_outputs.py`의 `run_model`을 그대로 쓴다. 대상은 6개 GDRBench 기관 train + crossval과 DDR이고, epoch 100 혼동행렬 점검을 포함한다.
- NMC는 E21 `infer_nmc.py`의 `load`·`infer`를 그대로 쓴다(1단계 전처리 영상, 같은 키).
- run·출력 폴더만 E26으로 돌린다. 점검: 저장한 기대 등급과 확률로 다시 계산한 값의 차이 < 1e-4.

## 3. 작업 3: 같은 분석 (CPU, seed 43·44 모델만; seed 42는 기존 결과)
seed마다 따로 실행한다(모델 목록이 seed마다 다르다). locked 판정은 저장된 확률에서 다시 계산한다(E22·E24 정정과 같다).

| 절차 | 실행 | 결론(판정 규칙은 원래 그대로) |
|---|---|---|
| E18 작업 1 | E18 `calib_run`·`task1_boot`(E19식 래퍼, 설정: S2 lodo 6개 + S3 all6, loader e14_outputs) | (a) S2 M2 − M0 bAcc, k20·half, GDRBench(FGADR 제외) 평균: 하한 > 0 "이득"; DDR 따로. (b) S2 M5b 재학습 mAUC 변화: k1·k5·k10·k20 모두 상한 < 0. (c) S2 T0 k20 목표 달성률 < 0.8 |
| E18 작업 3 | E18 `distance`(같은 래퍼) | S2 RL(lodo-RLDR)과 DDR(lodo 평균)의 D(M0)·D(M2 k20)와 dD 판정. S1 행은 없다 |
| E18 작업 5 | E18 `precheck`(같은 래퍼) | S2 M2 k20 (점검 − 항상 조정) GDRBench(FGADR 제외) 판정, DDR 따로 |
| E17 작업 2 | E17 `boundary_shift` 함수(E20 방식: lodo-RLDR, kind e14, seed [20261001, 2, 30], 같은 학습 기관 분할) | lodo-RLDR M2 R 판정(same_scale / smaller) |
| E21 2단계 | E21 `s2_analysis` q1·q3(모델 목록·점수 폴더만 바꿈) | S2·S3 locked 의뢰 민감도·특이도·bAcc(기술). M2 k20 Δ의뢰 bAcc 판정(개선/차이 없음/악화). 점검 − 항상 조정 k20 판정. 주분석 집합 |
| E22 작업 1 | E22 `diag`의 task 1 함수(locked은 확률에서, `fix_locked_20261013` 방식) | 기관별 분류(목표 달성 / threshold 문제 / 순서 문제), spec@sens85, 경계 |

- **seed 42 값:**
  - E18·E19 결과(E18 표 4·작업 결과 파일)
  - E20 `E17/task2/resnet50_s2`
  - E21 2단계
  - E22 정정본(`E22/correction_20261013/diag_site_corrected.csv`)
- **모델 요약:** 기존과 같은 방식(S2 lodo 평균 / 해당 lodo, S3 all6)으로 seed마다 따로 낸다. seed 평균값도 함께 적되, 주 판단은 seed별로 한다.
- E18 작업 2(병변 추적)와 표 4 전체, E23–E25는 이번 범위가 아니다.

## 4. 견고성 판정 (고정)
- 결론마다 seed 42·43·44의 판정이 모두 같으면 "견고", 하나라도 다르면 "seed에 따라 달라짐"이다.
- 기술만 하는 수치(locked 의뢰 지표, D 값)는 seed별 값과 범위(최소–최대)를 적는다.
- E22 분류는 기관마다 세 seed의 분류를 나란히 적고, 경계(\*)는 따로 표시한다. 분류가 모두 같으면 "견고"다.

## 5. 결과 파일
- `seed_conclusions.csv`(결론 × seed × 값·구간·판정·견고성), `seed_site_category.csv`(기관 × seed × 분류·spec@sens85·경계).
- `train_log/`(학습 기록과 원래 run 비교), seed별 분석 폴더(`e18_s43` 등).
- `report.md`: 결론마다 견고 / seed에 따라 달라짐 표를 맨 앞에. 달라진 결론은 어느 seed에서 얼마나 달라졌는지 적는다. 이상한 점과 사후 변경은 따로 적는다.

## 6. 미리 정하지 못한 것
- 위에 없는 모호한 경우는 보고서 "이상·모호·사후 변경" 절에 적고 사후 결정으로 표시한다.

# E19 사전 기준 (RETFound 추가: E18 절차 그대로)

이 파일은 실제 데이터로 무엇이든 실행하기 전에 저장한다. 저장 시각과 sha256은 `prereg_record.json`에 적고,
E19 래퍼가 이 파일과 E18 사전 기준 파일의 sha256을 모두 확인한다. 작업마다 한 번만 실행한다(잠금 `<작업 폴더>/ran.json`).
오류 확인용 시험 실행은 무작위 데이터로만, scratch 폴더에서 하고 결과는 버린다.

## 1. 절차
- 절차·방법·기준·시드·출력 형식은 모두 E18 사전 기준(`/data_ssd/DR_GM/analyses/E18/README_prereg_frozen.md`,
  sha256 ae6cd003cc4f9b94483094140f9cfc7b8fa8f757b1e6d45230f559f6a7a0b4bc) 그대로다. E18 §0의
  "RETFound를 config에 추가하면(E19) 같은 절차가 그대로 돈다"를 실행한다.
- CPU만 사용(`CUDA_VISIBLE_DEVICES=''`), torch/BLAS 스레드 1, 학습·추론 없음(마지막 층·편향 CPU 재적합만 예외).
- 백본끼리 평균하지 않는다. **본문 백본은 ResNet-50 CE**이고 이번 결과를 보고 바꾸지 않는다.

## 2. E18과 다른 점 (이것뿐)
1. 모델 목록: `experiments/E19_retfound/config_e19_models.json`
   (sha256 316b0918563f54df35c95770a0156fd28c88a4a18ad530422a46fb7cd0403fce)
   = E18 목록 + RETFound: S1 ERM CE·CORAL × 6 기관(runs/20260911_ERM_ce_retfound_single-*, 20260821_ERM_coral_retfound_single-*),
   S2 GDRNet CE lodo × 6(E14 outputs 20260930_GDRNet_ce_retfound_lodo-*), S3 GDRNet CE all6(E14 outputs, crossval).
   작업 수 330(E18 220 + RETFound 110).
2. 코드: `experiments/E19_retfound/e19.py`가 E18 스크립트(`experiments/E18_final/*.py`, 수정하지 않음)를 그대로 불러
   출력 폴더·사전 기준·설정 경로만 E19로 바꿔 실행한다. 작업 4·6은 `robustness_tidy_e19.py`
   (sha256 e9c005dc650495c0714c33876854ae37950f2b033becd1c1cfb58fee006f5f6e)로 실행한다. E18 `robustness_tidy.py`와의
   차이는 RETFound 열을 비우지 않고 채우는 한 줄과 설명 문구뿐이다.
3. 결과: `/data_ssd/DR_GM/analyses/E19` (task0–task6, E18과 같은 구성).
4. 표 4: RETFound CE·CORAL 열을 채운다(S2·S3 CORAL은 "해당 없음"). 판정 기준과 비교 기준 열(ResNet-50 CE)은 E18과 같다.
   4행은 E17 `task2/summary_cells.csv`의 S1 RETFound M2 main 행을 쓴다(E18과 같은 사후 규칙: n_same_scale ≥ 3/5).

## 3. 재현 점검 (판정 기준 아님)
- 시드는 모델 순서와 무관하므로 E19의 ResNet-50·ViT 결과는 E18과 같아야 한다.
- 비교: task1 summary/per_target.csv·per_cell.csv, task2 coefs_per_model.csv·coefs_per_cell.csv, task3 rl/ddr_per_job.csv·per_cell.csv,
  task5 per_target.csv·per_cell.csv의 ResNet-50·ViT 행(수치 열 최대 절대 차, 판정 열 일치 수). 결과는 `reproduce_e18/`.
- 차이가 있으면 보고만 하고, ResNet-50·ViT 결과는 E18을 기준으로 한다.

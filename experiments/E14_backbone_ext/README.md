# E14 backbone extension: GDRNet with ViT-B/16 and RETFound (2026-09-30)

## 목적
GDRNet LODO 6개와 all6 1개를 ViT-B/16과 RETFound로 다시 학습합니다(seed 1개). 새 모델 14개와 기존 모델 43개의 영상별 출력을 만들고, DDR(평가 전용 외부 기관, 2026-09-30 확정)에 대해서는 추론만 합니다.

## 원칙
- 학습 방법, 손실, 증강, epoch, 분할, seed 42, 체크포인트 규칙은 ResNet-50 GDRNet run과 같습니다.
- 입력 224, 정규화, lr 1e-3, wd 5e-4, 사전학습 가중치는 E06에서 가져왔습니다.
- `DGDR/`는 수정하지 않았습니다. 바꾼 것은 `backbone_patch.py`로 백본을 교체한 것뿐입니다.
- GPU는 2번만 씁니다(스크립트가 `CUDA_VISIBLE_DEVICES=2`인지 확인합니다).
- 기존 run과 체크포인트는 건드리지 않습니다. 새 run 이름은 `20260930_GDRNet_ce_{vit,retfound}_{lodo-T,all6}`입니다.
- DDR로는 학습, 검증, 체크포인트 선택을 하지 않고, 성능 지표도 계산하지 않습니다.

## 파일
| 파일 | 역할 |
|---|---|
| `backbone_patch.py` | DGDR의 `get_backbone`과 `get_normalize`를 교체합니다(timm vit / RETFound) |
| `train_gdrnet_ext.py` | 패치를 적용한 뒤 `DGDR/main.py`를 그대로 실행합니다 |
| `bench_speed.py` | 1단계 속도와 메모리 측정용입니다(가중치는 저장하지 않음) |
| `infer_outputs.py` | 영상별 출력을 만듭니다(6개 기관 또는 DDR). 따로 실행할 수 있습니다 |
| `run_all.sh` | 2단계 학습과 run별 출력, 3단계 DDR 추론을 차례로 실행합니다 |
| `run_reorder.sh` | 2026-10-02 13:19 사용자 요청으로 순서 변경: `run_all.sh`를 RETFound lodo-FGADR 학습 중에 멈추고, FGADR 출력 → ViT all6 → DDR 1차(`DDR_part1`) → RETFound lodo-IDRID/MESSIDOR/RLDR, all6 → DDR 2차(`DDR_part2`)로 이어서 실행합니다. 학습·출력 명령은 `run_all.sh`와 같습니다 |

## 출력 (`$DR_OUT`)
- `runs/20260930_GDRNet_ce_*`: `log.txt`, `last/best_{model,classifier}.pth`(epoch 100), `best_*.pth`, tensorboard
- `analyses/E14/outputs/<run_id>/<DOMAIN>.npz`
  - 키: images(절대 경로), labels, split(train/crossval), feats, logits, probs, expected(Σ j·p_j), head, checkpoint, W/b(CORAL은 w/biases)
  - E01 target_outputs 키를 모두 포함합니다.
- `analyses/E14/outputs/manifest_*.json`: 가중치 sha256, 변환, 영상 수, 재현 확인 결과
- `analyses/E14/driver.log`, `analyses/E14/stdout/<run_id>.txt`
- `analyses/E14/stage1_report.md`, 이후 `report.md`

## DDR만 다시 추론하기 (E13에서 DDR 교체가 필요할 때)
```
CUDA_VISIBLE_DEVICES=2 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 \
  python experiments/E14_backbone_ext/infer_outputs.py --models e14,gdrnet,single --domains DDR --tag DDR
```
- 이 명령은 기존 `<run_id>/DDR.npz`를 덮어씁니다. 이전 결과를 남기려면 먼저 옮기거나 `E14_OUT`으로 다른 위치를 지정합니다.
- DDR은 `datasets/GDRBench/splits/DDR_{train,crossval}.txt`와 `images/DDR`를 읽습니다.

## 재현 확인 (2026-09-30, 학습 전)
- ResNet LODO-IDRID: E01 target_outputs와 logits·feats·W 차이가 0이고, 로그의 epoch 100 test confusion matrix와 같습니다.
- ResNet all6: E09 last_outputs와 logits 차이가 0이고, 로그의 epoch 100 pooled val confusion matrix와 같습니다.
- 단일 소스 모델: `all_domains.npz`와의 IDRID logits 차이가 최대 5e-6입니다.

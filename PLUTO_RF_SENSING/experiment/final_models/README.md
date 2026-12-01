# 2초 창으로 재학습한 인원·점유 모델

8초 녹화 463건을 각각 0~2초, 2~4초, 4~6초, 6~8초로 나눴습니다. 각 창은 시작 시각을 포함하고 끝 시각을 제외합니다. 같은 장면의 네 창은 원래 지정된 하나의 분할에만 들어갑니다. 모델은 매 2초 창의 CSI만 보고 인원 수와 점유 구역을 추정합니다.

최종 위치 오차는 모델이 자동으로 인원 수를 정확히 맞힌 2초 창에서 계산합니다. 사람이 있는 창은 예측 좌표와 계획 좌표를 일대일로 짝지어 거리 합이 최소가 되도록 한 뒤 사람당 평균 거리를 구합니다. 빈방을 0명으로 맞힌 창은 0 m로 포함하고, 선택된 각 창에 같은 가중치를 줍니다. 인원 정확도의 분모는 전체 창입니다. 모델마다 위치 평가에 포함된 창과 그중 빈방의 비율이 다를 수 있습니다.

| 분할 | 장면 | 2초 창 / 출력 | 모델 | 인원 정답 (정확도) | 정답 중 빈방 | 최종 위치 오차 · 인원 정답 시 | ±1명 | 구역 전체 일치 | 전원 한 칸 이내 | 전체 창 OSPA |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 159 | 636 / 631 | Mantis+TCN | 514 (80.82%) | 96 | 0.269 m | 95.60% | 53.14% | 67.45% | 0.580 m |
| Train | 159 | 636 / 631 | U-Net2D | 406 (63.84%) | 93 | 0.641 m | 88.36% | 19.34% | 41.04% | 1.209 m |
| Validation | 72 | 288 / 288 | Mantis+TCN | 176 (61.11%) | 47 | 0.356 m | 93.75% | 32.64% | 51.74% | 1.005 m |
| Validation | 72 | 288 / 288 | U-Net2D | 87 (30.21%) | 48 | 0.307 m | 86.11% | 17.36% | 25.35% | 1.515 m |
| Test | 72 | 288 / 288 | Mantis+TCN | 179 (62.15%) | 47 | 0.433 m | 91.67% | 32.64% | 47.92% | 1.048 m |
| Test | 72 | 288 / 288 | U-Net2D | 85 (29.51%) | 34 | 0.486 m | 77.43% | 12.85% | 22.57% | 2.025 m |
| Blind | 160 | 640 / 640 | Mantis+TCN | 384 (60.00%) | 159 | 0.407 m | 92.97% | 34.38% | 47.34% | 1.054 m |
| Blind | 160 | 640 / 640 | U-Net2D | 247 (38.59%) | 82 | 0.540 m | 90.94% | 15.47% | 28.28% | 1.705 m |

Blind는 160개 녹화에서 나온 640개 창입니다. 창 단위로 인원을 정확히 맞힌 횟수는 Mantis+TCN 384회, U-Net2D 247회입니다. OSPA는 창마다 최적 일대일 대응 거리와 인원 차이 × 방 대각선(3.536 m)을 합쳐 정답·예측 인원 중 큰 값으로 나눈 거리입니다. 빈방을 빈방으로 맞히면 0 m입니다. 구역 전체 일치와 전원 한 칸 이내는 인원이 일치하고 모든 사람이 해당 조건을 만족해야 성공입니다. 한 칸은 앞·뒤·좌·우를 뜻합니다. 기준 좌표는 수집 계획의 위치이며 각 예측 구역에는 학습 데이터에서 구한 대표 좌표를 사용합니다. [분할별 결과](results.csv) · [모델별 2초 창 예측](predictions.csv)

## 데이터와 모델

- `RF_3x3_AutoCollector_v4_FFT2048/dataset/`의 실제 녹화 길이는 모두 8초입니다. 수신 완료 시각을 기준으로 창마다 40개 버스트를 균등 선택하고, 승인된 버스트 중 최대 32개를 각 창 내에서 시간순으로 균등 선택했습니다. 학습 대상 636개 창 중 631개에서 2개 이상의 유효 CSI를 확보했습니다. 나머지 5개는 학습에서 제외했고, 평가에서는 무응답으로 집계하고 방 대각선의 오차를 부여했습니다. Validation·Test·Blind는 모든 창에서 출력이 나왔습니다.
- 두 모델은 동일한 버스트를 사용합니다. 원본 IQ에 승인된 프리앰블 위치와 공동 탐색 CFO를 적용해 PDP-LMMSE 복소 CSI를 복원했습니다. 1,272개 측정 톤을 256개 빈으로 줄인 결과가 기존 CSI 캐시와 일치하는지 모든 선택 버스트에서 검사했습니다.
- **Mantis+TCN**은 32×256 로그 진폭과 CSI 통계 72개를 입력으로 사용합니다. Mantis가 0~3명의 인원 수를, TCN이 9개 구역의 점수를 추정합니다. 버스트가 32개보다 적으면 관측 순서를 유지해 32행으로 확장합니다.
- **공유 인코더 U-Net2D**는 발표본의 5×1584 구조와 인원·점유 두 헤드를 사용합니다. 측정 대역은 1,272톤이므로 로그 진폭, 상대 로그 진폭, 정규화한 실수·허수, 로그 산포를 해당 톤에서 계산하고 정규화 후 바깥 양쪽 156열씩을 0으로 채웠습니다. 따라서 측정 톤 수는 1,272개입니다. [U-Net2D 정의](unet2d.py)
- 이전 가중치를 불러오지 않고 시드 42·43·44로 각 네트워크를 처음부터 학습했습니다. 정규화와 구역 대표 좌표는 Train에서 계산했고, 검증 손실이 가장 낮은 epoch의 확률을 세 시드에 걸쳐 평균했습니다. 분할 사이에 같은 장면 ID나 같은 첫 IQ 버스트 해시가 없음을 검사했습니다. Test·Blind는 이번 재학습의 가중치나 epoch 선택에 사용하지 않았습니다. Blind는 앞선 프로젝트 실험에서도 확인했던 데이터입니다.

## 데모 평가

확정 재생 목록 10편의 실측 클립 99개를 배포 GUI와 같은 가중치와 위치 보정 설정으로 평가했습니다. 7번은 원본 9–19번(11포인트), 8·9번은 각각 12–20번(9포인트), 나머지 7편은 10포인트입니다. 계획 인원 고정 시 평균 위치 오차는 **32.79 cm**, 사람이 있는 81포인트의 평균은 **40.08 cm**입니다. 빈방 18개를 포함해 48/99포인트에서 전원의 구역이 일치했고, 86/99포인트에서 전원이 정답 구역 또는 상하좌우 한 칸 이내였습니다. [최종 시나리오별 성능표](../../demo/README.md#최종-데모-성능표)

시연 구간 선정 당시 시작점, 모델, Z3 제약 및 위치 보정 조합을 바꿔 1,938개 설정을 비교했습니다. 114개 구간 중 빈방이 3개 이하인 104개를 후보로 삼아 버전·경로별로 20초 구간을 고른 뒤, 7·8·9번을 지정 구간으로 조정했습니다. 최종 평가는 각 구간 첫 포인트에서 이력을 초기화하고, 그 시점까지의 관측으로 표시한 좌표를 원본 수집 계획의 좌표와 대조했습니다. 성능표는 이렇게 선정한 시연 경로의 결과입니다. [10개 구간과 보정 설정](demo_top10.csv) · [99포인트별 계획·추정 구역과 오차](demo_top10_points.csv)

이전 5개 경로의 별도 평가에서 U-Net2D 자동 인원은 80포인트 중 33개(41.25%)를 맞혔고, 72개(90.00%)에서 ±1명 이내였습니다. 인원 정답 33개(빈방 16개 포함)의 평균 위치 오차는 27.1 cm였습니다. 당시 계획 인원을 지정한 시연은 27.9 cm였습니다. [이전 80포인트 고정 인원 결과](demo_fixed_points.csv)

## 재현

원본 수집 프로젝트의 `dataset/`, 승인 검출 표, `preprocessing/06_burst_utilization/all_burst_csi.npz`, `people_count/detection_extension.csv`와 CUDA GPU가 필요합니다. 다음 명령은 `PLUTO_RF_SENSING/`에서 실행합니다. [학습 환경](../requirements-training.txt)

```powershell
$source = '..\RF_3x3_AutoCollector_v4_FFT2048'
$work = "$source/reports/two_second_windows"
python experiment/final_models/prepare.py $source "$work/inputs.npz"
python experiment/final_models/train.py "$work/inputs.npz" "$work/models"
python experiment/final_models/train.py "$work/inputs.npz" "$work/verification" --weights experiment/final_models/weights
```

이전 3~5초 단일 창을 재현하려면 `prepare.py`에 `--single-window`를 지정합니다. 체크포인트마다 세 시드의 가중치와 학습 데이터로 계산한 정규화 값이 들어 있습니다. [Mantis+TCN](weights/mantis_tcn.pt) · [U-Net2D](weights/unet2d.pt)

데모를 오프라인 평가할 때는 원본 프로젝트의 `demo_data/`와 배포본의 `demo/data/`도 필요합니다. 아래 명령은 재생 목록의 원본 IQ와 수집 라벨을 대조하고, 자동 인원 및 계획 인원을 입력했을 때의 위치 지표를 각각 기록합니다.

```powershell
python experiment/final_models/prepare_demo.py $source "$work/demo_inputs.npz"
python experiment/final_models/train.py "$work/demo_inputs.npz" "$work/demo" --weights experiment/final_models/weights --demo
```


다음 명령은 전체 원본에서 자동 선정한 10포인트 구간을 재현합니다. 최종 7·8·9번의 수동 구간은 배포 재생 목록의 first·last에 기록되어 있습니다.

```powershell
$catalog = '../PLUTO+_DEMO/data'
$ranking = "$work/all_demo_10"
python experiment/final_models/prepare_demo.py $source "$ranking/inputs.npz" --demo-data $catalog --all-routes
python experiment/final_models/select_demo_clips.py $catalog "$ranking/tiny.csv" --model "Tiny CNN"
python experiment/final_models/select_demo_clips.py $catalog "$ranking/unet.csv" --model U-Net2D --inputs "$ranking/inputs.npz"
python experiment/final_models/rank_demo_windows.py $catalog $ranking "$ranking/automatic_top10.csv"
```

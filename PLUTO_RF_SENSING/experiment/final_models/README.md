# 최종 모델 재학습 및 평가

**Mantis+TCN이 Blind 160건 중 인원 수를 90건, 공유 인코더 U-Net2D가 56건 맞혔습니다.** 같은 녹화 구간의 평균 OSPA는 각각 **1.218 m**, **1.860 m**입니다. 두 모델 모두 인원 수를 CSI로 추정하고 그 수만큼 점유 구역을 출력했습니다.

| 분할 | 전체 / 출력 건수 | 모델 | 인원 정확 | ±1명 | 구역 전체 일치 | 전원 한 칸 이내 | OSPA | 대응된 사람 평균 거리 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Train | 159 / 158 | Mantis+TCN | 91.19% | 97.48% | 59.12% | 74.21% | 0.463 m | 0.353 m |
| Train | 159 / 158 | U-Net2D | 84.28% | 93.08% | 24.53% | 51.57% | 0.924 m | 0.688 m |
| Validation | 72 / 72 | Mantis+TCN | 66.67% | 91.67% | 36.11% | 52.78% | 0.985 m | 0.469 m |
| Validation | 72 / 72 | U-Net2D | 47.22% | 91.67% | 20.83% | 31.94% | 1.389 m | 0.744 m |
| Test | 72 / 72 | Mantis+TCN | 55.56% | 91.67% | 29.17% | 43.06% | 1.111 m | 0.507 m |
| Test | 72 / 72 | U-Net2D | 29.17% | 77.78% | 13.89% | 20.83% | 1.971 m | 0.603 m |
| Blind | 160 / 160 | Mantis+TCN | 56.25% | 91.25% | 28.75% | 42.50% | 1.218 m | 0.556 m |
| Blind | 160 / 160 | U-Net2D | 35.00% | 88.75% | 11.25% | 19.38% | 1.860 m | 0.671 m |

Blind의 실제 사람 관측은 240건입니다. Mantis+TCN은 188건, U-Net2D는 174건에서 정답과 예측 좌표가 대응됐습니다. OSPA는 장면마다 최적 일대일 대응 거리와 인원 차이 × 방 대각선(3.536 m)을 더한 뒤 정답·예측 인원 중 큰 값으로 나눕니다. 빈방을 빈방으로 맞히면 0 m입니다. 구역 전체 일치와 한 칸 이내는 인원이 일치하고 모든 사람이 해당 조건을 만족해야 성공입니다. 비교 좌표는 수집 시 계획 좌표와 학습 데이터에서 구한 구역 대표 좌표입니다. [분할별 원수치](results.csv) · [926개 모델·장면별 결과](predictions.csv)

## 데이터와 모델

- `RF_3x3_AutoCollector_v4_FFT2048/dataset/`에서 수집기가 선택한 측정 기록 463건을 사용했습니다. 녹화마다 수신 시각 3초 이상 5초 미만에서 최대 40개 버스트를 균등 선택하고, 승인된 버스트 중 최대 32개를 시간순으로 균등 선택했습니다. 유효 버스트가 2개 미만인 Train 1건은 학습에서 제외하고 평가에는 무응답으로 포함했습니다. 시연용 `demo_data/`는 평가 대상에서 제외했습니다.
- 두 모델은 동일한 버스트를 사용합니다. 원본 IQ에 승인된 프리앰블 위치와 공동 탐색 CFO를 적용해 PDP-LMMSE 복소 CSI를 복원했습니다. 1,272개 측정 톤을 256개 빈으로 줄인 결과가 기존 CSI 캐시와 일치하는지 모든 선택 버스트에서 검사했습니다.
- **Mantis+TCN**은 32×256 로그 진폭과 CSI 통계 72개를 입력으로 사용합니다. Mantis가 0~3명의 인원 수를, TCN이 9개 구역의 점수를 추정합니다. 버스트가 32개보다 적으면 관측 순서를 유지해 32행으로 확장합니다.
- **공유 인코더 U-Net2D**는 발표본의 5×1584 구조와 인원·점유 두 헤드를 사용합니다. 측정 대역은 1,272톤이므로 로그 진폭, 상대 로그 진폭, 정규화한 실수·허수, 로그 산포를 해당 톤에서 계산하고 정규화 후 바깥 양쪽 156열씩을 0으로 채웠습니다. 따라서 측정 톤 수는 1,272개입니다. [U-Net2D 정의](unet2d.py)
- 이전 가중치를 불러오지 않고 시드 42·43·44로 각 네트워크를 처음부터 학습했습니다. 정규화와 구역 대표 좌표는 Train에서 계산했고, 검증 손실이 가장 낮은 epoch의 확률을 세 시드에 걸쳐 평균했습니다. 분할 사이에 같은 장면 ID나 같은 첫 IQ 버스트 해시가 없음을 검사했습니다. Test·Blind는 이번 재학습의 가중치나 epoch 선택에 사용하지 않았습니다. Blind는 앞선 프로젝트 실험에서도 확인했던 데이터입니다.

## 재현

준비물은 Python 학습 환경, CUDA GPU, 원본 프로젝트의 `dataset/`, 승인 검출 표, `preprocessing/06_burst_utilization/all_burst_csi.npz`와 `people_count/detection_extension.csv`입니다. 필요한 파이썬 패키지는 [학습용 목록](../requirements-training.txt)에 있습니다. 다음 명령은 `PLUTO_RF_SENSING/`에서 실행합니다. `$source`를 원본 프로젝트 경로로 설정하세요.

```powershell
$source = '..\RF_3x3_AutoCollector_v4_FFT2048'
$work = 'experiment/final_models/work'
python experiment/final_models/prepare.py $source "$work/inputs.npz"
python experiment/final_models/train.py "$work/inputs.npz" "$work/retrain"
```

배포한 가중치로 재평가할 때는 마지막 명령 대신 아래를 실행합니다. 3개 시드의 가중치와 정규화 값이 체크포인트에 포함됩니다. [Mantis+TCN](weights/mantis_tcn.pt) · [U-Net2D](weights/unet2d.pt)

```powershell
python experiment/final_models/train.py "$work/inputs.npz" "$work/verify" --weights experiment/final_models/weights
```

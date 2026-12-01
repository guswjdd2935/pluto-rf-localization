# Pluto+ 실내 인원·위치 추정

**[최종 발표 바로 열기 · 보지 않고, 안다](https://guswjdd2935.github.io/pluto-rf-presentation/)**

Pluto+로 측정한 CSI를 사용해 2.5 × 2.5 m 공간의 재실 인원(0~3명)과 3×3 구역 점유 위치를 추정합니다. 최종 실험은 Mantis+TCN과 발표본의 공유 인코더 U-Net2D를 같은 수집 데이터로 재학습해 비교했습니다.

## 최종 성능

| 분할 | 모델 | 인원 정확 | ±1명 이내 | 구역 전체 일치 | 위치 오차(OSPA) |
|---|---|---:|---:|---:|---:|
| Test · 72건 | Mantis+TCN | 55.56% | 91.67% | 29.17% | **1.111 m** |
| Test · 72건 | 공유 인코더 U-Net2D | 29.17% | 77.78% | 13.89% | 1.971 m |
| Blind · 160건 | Mantis+TCN | **56.25%** | **91.25%** | **28.75%** | **1.218 m** |
| Blind · 160건 | 공유 인코더 U-Net2D | 35.00% | 88.75% | 11.25% | 1.860 m |

실제 인원 수는 두 모델 모두 CSI에서 자동으로 추정했습니다. OSPA는 인원 누락·과다 추정을 포함한 장면별 거리 오차입니다. Blind에서 대응된 사람만 계산한 평균 위치 오차는 Mantis+TCN 0.556 m(188/240건), U-Net2D 0.671 m(174/240건)입니다. U-Net은 원래 5×1584 구조를 사용하며, 이번 장비의 유효 측정 톤 1,272개에 맞춰 입력 가장자리를 0으로 채웠습니다. [실험 방법과 전체 결과](PLUTO_RF_SENSING/experiment/final_models/README.md) · [재학습 가중치](PLUTO_RF_SENSING/experiment/final_models/weights/) · [장면별 예측](PLUTO_RF_SENSING/experiment/final_models/predictions.csv)

## Windows 시연

저장한 실측 RF 신호를 2초씩 재생하며 인원·위치·CSI를 화면에 표시합니다. 시연 입력은 정답 라벨을 사용하지 않습니다. 재생·녹화에 필요한 클립과 가중치가 포함되어 있습니다. [설치 및 실행](PLUTO_RF_SENSING/README.md) · [시연 화면 조작](PLUTO_RF_SENSING/demo/README.md)

[실측 IQ 전처리 예제](PLUTO_RF_SENSING/experiment/README.md) · [초기 실험 자료](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/README.md) · [개발 과정과 기여](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/PLUTO%2B_DEMO/PROJECT_SUMMARY.md)

# Pluto+ 실내 인원·위치 추정

**[최종 발표 바로 열기 · 보지 않고, 안다](https://guswjdd2935.github.io/pluto-rf-presentation/)**

Pluto+로 측정한 CSI를 사용해 2.5 × 2.5 m 공간의 재실 인원(0~3명)과 3×3 구역 점유 위치를 추정합니다. 최종 실험은 Mantis+TCN과 발표본의 공유 인코더 U-Net2D를 같은 수집 데이터로 재학습해 비교했습니다.

## 최종 데모

[최종 데모 폴더](PLUTO_RF_SENSING/demo/) · [실행 방법과 확정한 10편의 구간](PLUTO_RF_SENSING/demo/README.md) · [재생 목록](PLUTO_RF_SENSING/demo/data/top10.json)

재생 데이터는 편집본 40포인트와 재수집본 59포인트로 총 3분 18초입니다. 3번 재수집본 DEMO_7은 원본 1~10번을 재생합니다. Windows에서 데모 폴더의 run_demo.bat를 실행합니다.

## 최종 성능

### 자동 인원·위치 추정

| 평가 데이터 | 모델 | 인원 정확 일치 | 인원 ±1명 이내 | 인원 정답 시 위치 오차 | 전체 위치·인원 오차 (OSPA) |
|---|---|---:|---:|---:|---:|
| Test · 288포인트 | Mantis+TCN | 179/288 (62.15%) | 91.67% | 43.3 cm | 1.048 m |
| Test · 288포인트 | 공유 인코더 U-Net2D | 85/288 (29.51%) | 77.43% | 48.6 cm | 2.025 m |
| Blind · 640포인트 | Mantis+TCN | 384/640 (60.00%) | 92.97% | 40.7 cm | 1.054 m |
| Blind · 640포인트 | 공유 인코더 U-Net2D | 247/640 (38.59%) | 90.94% | 54.0 cm | 1.705 m |

각 포인트는 2초입니다. 위치 오차는 인원을 정확히 맞힌 포인트에서 계산하며, 맞힌 빈방은 0 cm로 포함합니다. Blind에서 해당 빈방은 Mantis+TCN 159개, U-Net2D 82개입니다. OSPA는 전체 포인트에서 위치 거리와 누락·추가 인원을 함께 반영합니다. [전체 분할 성능표와 평가 방법](PLUTO_RF_SENSING/experiment/final_models/README.md) · [포인트별 예측](PLUTO_RF_SENSING/experiment/final_models/predictions.csv)

### 최종 데모 · 계획 인원 고정

| 평가 대상 | 포인트 | 평균 위치 오차 | 유인 평균 위치 오차 | 전원 구역 일치 | 전원 한 칸 이내 |
|---|---:|---:|---:|---:|---:|
| 선정된 10편 · Tiny CNN 8편, U-Net2D 2편 | 99 | **32.79 cm** | **40.08 cm** (81포인트) | 48/99 (48.48%) | 86/99 (86.87%) |

데모에서는 포인트마다 계획 인원을 입력하고 위치를 추정했습니다. 빈방 18개는 오차 0 cm로 집계했습니다. 한 칸 이내는 전원이 정답 구역 또는 상하좌우 이웃 구역에 있는 경우입니다. [데모 10편의 구간별 성능표](PLUTO_RF_SENSING/demo/README.md#최종-데모-성능표) · [99포인트별 결과](PLUTO_RF_SENSING/demo/evaluation/demo_top10_points.csv) · [녹화본](PLUTO_RF_SENSING/demo/recordings/)

## Windows 시연

저장한 실측 RF 신호를 2초씩 재생하며 인원·위치·CSI를 화면에 표시합니다. AUTO는 CSI로 인원을 추정합니다. TOP 10은 포인트별 계획 인원을 기본으로 적용하며 AUTO와 0~3명 수동 고정도 선택할 수 있습니다. 재생·녹화에 필요한 클립과 가중치가 포함되어 있습니다. [설치 및 실행](PLUTO_RF_SENSING/README.md) · [시연 화면 조작](PLUTO_RF_SENSING/demo/README.md)

[실측 IQ 전처리 예제](PLUTO_RF_SENSING/experiment/README.md) · [초기 실험 자료](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/README.md) · [개발 과정과 기여](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/PLUTO%2B_DEMO/PROJECT_SUMMARY.md)

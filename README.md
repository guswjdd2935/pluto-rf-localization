# Pluto+ 실내 인원·위치 추정

2.5 × 2.5 m 공간을 3×3 구역으로 나누고, Pluto+ 송수신기로 측정한 CSI에서 0~3명의 인원 수와 점유 위치를 추정합니다. Windows 데모는 저장된 2초 RF 클립을 재생하면서 Tiny CNN 또는 LWM으로 추론합니다.

**[최종 발표 바로 열기 · 보지 않고, 안다](https://guswjdd2935.github.io/pluto-rf-presentation/)**

[데모 설치와 실행](PLUTO_RF_SENSING/README.md) · [시나리오 선택과 녹화](PLUTO_RF_SENSING/demo/README.md) · [실측 IQ 전처리 예제](PLUTO_RF_SENSING/experiment/README.md)

## TOP 5 데모 평가

편집본 DEMO_6와 현장 재수집본 DEMO_7·2·1·5의 **80포인트**를 재생했습니다. 인원 고정 성능으로 선정한 다섯 경로에 대한 결과입니다. 두 조건에서 같은 CSI, 모델, Z3 제약과 위치 보정을 사용했고, 각 포인트가 화면에 처음 표시될 때의 인원·위치를 채점했습니다.

| 지표 | 시나리오 인원 고정 | 인원 자동 추정 |
|---|---:|---:|
| 인원 수 정확 일치 | 실제 인원 수 입력 | 34/80 (42.50%) |
| 인원 수 ±1명 이내 | 실제 인원 수 입력 | 74/80 (92.50%) |
| 점유 구역 전체 정확 일치 | 46/80 (57.50%) | 20/80 (25.00%) |
| 전원 상하좌우 한 칸 이내 | 71/80 (88.75%) | 29/80 (36.25%) |
| 평균 OSPA | 0.279 m | 1.591 m |

인원 고정 시 **사람별 평균 위치 오차는 0.409 m**입니다. 이 값은 실제 사람 관측 104건을 기준으로 계산합니다. OSPA는 80포인트 각각에 같은 비중을 주며 인원 과소·과대 추정에 거리 페널티를 적용합니다. 구역 지표는 인원 수가 일치하고 장면 안의 모든 사람이 조건을 충족할 때 성공입니다. 빈방을 빈방으로 예측한 경우도 포함합니다. [경로별 평가 CSV](PLUTO_RF_SENSING/demo/evaluation/top5_results.csv) · [평가 코드](PLUTO_RF_SENSING/demo/evaluation/evaluate_top5.py)

## 폴더 안내

| 경로 | 내용 |
|---|---|
| [PLUTO_RF_SENSING/demo](PLUTO_RF_SENSING/demo/) | TOP 5 클립 80개와 모델 가중치, 관객 화면·녹화, 데모 평가 |
| [PLUTO_RF_SENSING/experiment](PLUTO_RF_SENSING/experiment/) | 수집·전처리·모델 실험 코드와 0~3명 실측 버스트 예제 |

초기 3×2 실험의 설계와 기존 데모 개발 기록은 아래 문서에서 확인할 수 있습니다. [초기 실험 문서](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/README.md) · [문제 해결 과정과 기여](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/PLUTO%2B_DEMO/PROJECT_SUMMARY.md)

# Pluto+ 실내 인원·위치 추정

**[최종 발표 바로 열기 · 보지 않고, 안다](https://guswjdd2935.github.io/pluto-rf-presentation/)**

Pluto+로 측정한 CSI를 사용해 2.5 × 2.5 m 공간의 재실 인원(0~3명)과 3×3 구역 점유 위치를 추정합니다. 최종 실험은 Mantis+TCN과 발표본의 공유 인코더 U-Net2D를 같은 수집 데이터로 재학습해 비교했습니다.

## 최종 데모

[최종 데모 폴더](PLUTO_RF_SENSING/demo/) · [실행 방법과 확정한 10편의 구간](PLUTO_RF_SENSING/demo/README.md) · [재생 목록](PLUTO_RF_SENSING/demo/data/top10.json)

재생 데이터는 편집본 40포인트와 재수집본 59포인트로 총 3분 18초입니다. 3번 재수집본 DEMO_7은 원본 1~10번을 재생합니다. Windows에서 데모 폴더의 run_demo.bat를 실행합니다.

## 최종 성능

- **자동 인원 추정** · Mantis+TCN은 블라인드 640포인트 중 595개(92.97%)에서 인원 오차가 ±1명 이내였습니다. 인원 수 정확 일치는 60.00%(384/640), 실제 빈방 재현율은 99.38%(159/160)였습니다. 인원을 맞힌 384개에서 평균 위치 오차는 40.7 cm였습니다(빈방 159개 포함).
- **기존 인원 고정 시연 평가** · 측정 당시 평균 위치 오차는 33.35 cm였습니다. 7·8번의 기존 평가 구간은 각각 4~13번과 10~19번이며, 최종 재생 구간은 9~19번과 12~20번입니다. [측정 구간별 결과](PLUTO_RF_SENSING/demo/evaluation/demo_top10.csv)
- **U-Net2D 별도 평가** · 이전 5개 데모의 80포인트에서 인원 오차 ±1명 이내는 90.00%(72/80), 정확 일치는 41.25%(33/80)였습니다. 인원 정답 33개에서 위치 오차는 27.1 cm였습니다(빈방 16개 포함). [전체 분할과 평가 방법](PLUTO_RF_SENSING/experiment/final_models/README.md) · [가중치](PLUTO_RF_SENSING/experiment/final_models/weights/) · [포인트별 예측](PLUTO_RF_SENSING/experiment/final_models/predictions.csv)

## Windows 시연

저장한 실측 RF 신호를 2초씩 재생하며 인원·위치·CSI를 화면에 표시합니다. AUTO는 CSI로 인원을 추정합니다. TOP 10은 포인트별 계획 인원을 기본으로 적용하며 AUTO와 0~3명 수동 고정도 선택할 수 있습니다. 재생·녹화에 필요한 클립과 가중치가 포함되어 있습니다. [설치 및 실행](PLUTO_RF_SENSING/README.md) · [시연 화면 조작](PLUTO_RF_SENSING/demo/README.md)

[실측 IQ 전처리 예제](PLUTO_RF_SENSING/experiment/README.md) · [초기 실험 자료](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/README.md) · [개발 과정과 기여](https://github.com/guswjdd2935/pluto-rf-localization/blob/4260d09bfb591b15fa90680ad872e39e3786bf11/PLUTO%2B_DEMO/PROJECT_SUMMARY.md)

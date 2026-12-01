# PLUTO+ 실내 인원·위치 추정

Pluto+로 측정한 채널 상태 정보(CSI)에서 0~3명의 인원과 3×3 구역의 점유 위치를 추정합니다. 방 크기는 2.5 × 2.5 m입니다. Mantis+TCN과 발표본의 공유 인코더 U-Net2D를 같은 수집 데이터로 재학습했습니다.

## 최종 실험 결과

**블라인드에서 Mantis+TCN의 인원 오차는 640포인트 중 595개(92.97%)에서 ±1명 이내였습니다.** 인원을 정확히 맞힌 비율은 60.00%(384/640)이며, 이 384개에서 평균 위치 오차는 40.7 cm였습니다. 실제 빈방 160개 중 159개를 빈방으로 판정했습니다. [발표 슬라이드](https://guswjdd2935.github.io/pluto-rf-presentation/)

최종 위치 오차는 모델이 자동으로 인원 수를 정확히 맞힌 2초 창에서 계산합니다. 사람이 있는 창은 예측 좌표와 계획 좌표를 일대일로 짝지어 거리 합이 최소가 되도록 한 뒤 사람당 평균 거리를 구합니다. 빈방을 0명으로 맞힌 창은 0 m로 포함하고, 선택된 각 창에 같은 가중치를 줍니다. 인원 정확도의 분모는 전체 창입니다. 모델마다 위치 평가에 포함된 창과 그중 빈방의 비율이 다를 수 있습니다.

| 평가 데이터 | 모델 | 인원 정답 / 전체 (정확도) | 정답 중 빈방 | 최종 위치 오차 · 인원 정답 시 | 전체 창 OSPA |
|---|---|---:|---:|---:|---:|
| Test · 72장면 | Mantis+TCN | 179 / 288 (62.15%) | 47 | 0.433 m | 1.048 m |
| Test · 72장면 | U-Net2D | 85 / 288 (29.51%) | 34 | 0.486 m | 2.025 m |
| Blind · 160장면 | Mantis+TCN | 384 / 640 (60.00%) | 159 | 0.407 m | 1.054 m |
| Blind · 160장면 | U-Net2D | 247 / 640 (38.59%) | 82 | 0.540 m | 1.705 m |

각 모델이 CSI에서 인원 수를 추정했습니다. OSPA에는 누락되거나 추가로 예측한 사람도 반영합니다. 학습에는 원본 수집 폴더의 Train을, 체크포인트 선택에는 Validation을 사용했습니다. [전체 분할 결과와 재현 방법](experiment/final_models/README.md) · [창별 추정값](experiment/final_models/predictions.csv)

## 최종 데모

[최종 데모 폴더](demo/)에 실측 클립 99개, 두 모델의 가중치, GUI와 기존 평가표를 모았습니다. 10편의 신호 재생 시간은 총 3분 18초입니다. 3번은 재수집본 DEMO_7의 원본 1~10번입니다. [전체 재생 구간 및 실행 방법](demo/README.md)

기존 계획 인원 고정 평가에서 평균 위치 오차는 33.35 cm였습니다. 평가에 사용한 7번은 4~13번, 8번은 10~19번입니다. 최종 재생 구간은 각각 9~19번과 12~20번입니다. [기존 데모 평가 조건과 결과](experiment/final_models/README.md#데모-평가)

## 폴더 안내

| 경로 | 내용 |
|---|---|
| [experiment/final_models](experiment/final_models/) | 두 모델의 재학습·재평가 코드, 가중치, Train·Validation·Test·Blind 결과 |
| [experiment](experiment/) | 신호 수집·전처리 코드와 0~3명 실측 IQ 예제 |
| [demo](demo/) | 저장된 실측 신호를 2초 단위로 재생하고 추정 인원·좌표·CSI를 보여주는 Windows 시연 GUI |

## Windows에서 시연 실행

Git으로 복제한 경우 Git LFS로 클립과 가중치를 내려받습니다. 아래 명령은 이 README가 있는 폴더에서 실행합니다. Windows용 Python 3.10 이상과 Tk가 필요합니다.

```powershell
git lfs install
git lfs pull
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
.\demo\run_demo.bat
```

조작 창에서 경로를 고른 뒤 **재생 시작**을 누릅니다. [시연 조작 및 녹화 안내](demo/README.md)

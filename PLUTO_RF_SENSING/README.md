# PLUTO+ 실내 인원·위치 추정

Pluto+로 측정한 채널 상태 정보(CSI)에서 0~3명의 인원과 3×3 구역의 점유 위치를 추정합니다. 방 크기는 2.5 × 2.5 m입니다. Mantis+TCN과 발표본의 공유 인코더 U-Net2D를 같은 수집 데이터로 재학습했습니다.

## 최종 실험 결과

| 평가 데이터 | 모델 | 인원 정확 | ±1명 이내 | 점유 구역 전체 일치 | 평균 위치 오차(OSPA) |
|---|---|---:|---:|---:|---:|
| Test · 72건 | Mantis+TCN | 55.56% | 91.67% | 29.17% | **1.111 m** |
| Test · 72건 | 공유 인코더 U-Net2D | 29.17% | 77.78% | 13.89% | 1.971 m |
| Blind · 160건 | Mantis+TCN | **56.25%** | **91.25%** | **28.75%** | **1.218 m** |
| Blind · 160건 | 공유 인코더 U-Net2D | 35.00% | 88.75% | 11.25% | 1.860 m |

각 모델이 CSI에서 인원 수를 먼저 추정했습니다. 위치 오차에는 누락되거나 추가로 예측한 사람도 반영합니다. 학습 데이터는 `RF_3x3_AutoCollector_v4_FFT2048/dataset`의 Train 분할이며, 체크포인트는 Validation으로 선택했습니다. [전체 분할 결과와 실험 방법](experiment/final_models/README.md) · [장면별 추정값](experiment/final_models/predictions.csv)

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

프로젝트명 : Pluto+ 기반 고정 실내 공간 재실 인원 및 위치 추정

**[최종 발표 바로 열기 · 보지 않고, 안다](https://guswjdd2935.github.io/pluto-rf-presentation/)**

## 3×3 Tiny CNN 데모와 현장 검증 (2026년 11월)

후속 실험에서는 2.5 × 2.5 m 공간을 3×3 구역으로 나누고, 0~3명의 인원과 점유 위치를 2초마다 추정했다. Windows에서 장비 없이 실측 CSI를 재생할 수 있다. 입장·퇴장 경로를 현장에서 다시 측정한 20포인트에서, 실제 인원 수를 고정했을 때의 평균 위치 오차는 **0.451 m**였다.

[데모 실행 방법](PLUTO+_DEMO/README.md) · [문제 해결 과정과 기여](PLUTO+_DEMO/PROJECT_SUMMARY.md) · [포인트별 평가 결과](PLUTO+_DEMO/evaluation/tiny_replay_vs_collected.csv)

아래는 초기 3×2 실험의 구성과 결과다.

## 📌 프로젝트 개요

본 프로젝트는 **RF(Radio Frequency) 신호를 활용하여 카메라 없이 실내 인원수와 공간 점유 상태를 추정하는 비접촉식 실내 센싱 시스템**을 개발하는 것을 목표로 합니다.

캡스톤디자인 1에서는 USRP 기반의 40 MHz 대역폭을 활용하여 RF 신호 기반 실내 위치 추정을 수행하였습니다. 이를 바탕으로 캡스톤디자인 2에서는 보다 소형화되고 저비용인 **ADALM-Pluto SDR 기반 시스템**으로 전환하여 실제 환경에서의 활용 가능성을 탐색하였습니다.

그러나 사용 가능한 신호 대역폭이 약 10 MHz로 감소하면서 기존의 세밀한 위치 추정 방식에 한계가 발생하였습니다. 이에 따라 정확한 좌표를 예측하는 방식에서 벗어나, 공간을 여러 구역(Zone)으로 분할하고 각 구역의 점유 여부를 추정하는 방식으로 문제를 재정의하였습니다.

최종적으로 **1Tx–1Rx OFDM 통신 구조**에서 수집한 RF 신호를 분석하고, 머신러닝 및 딥러닝 기반 모델을 통해 다음 두 가지 정보를 추정하는 시스템을 구현하고자 합니다.

- **인원수 추정 (People Counting):** 실내에 존재하는 인원을 0~3명 범위에서 추정
- **공간 점유 추정 (Zone Occupancy Estimation):** 실내 공간을 3×2 격자로 분할하여 구역별 점유 여부 추정

이를 통해 RF 센싱 시스템의 소형화 가능성을 검토하고, 제한된 대역폭 환경에서 인원수 및 공간 점유 추정의 성능과 한계를 분석합니다.


## 🛠️ Tech Stack

### Language & Framework
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

### Data Processing
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge)

### RF Signal Processing
![OFDM](https://img.shields.io/badge/OFDM-34495E?style=for-the-badge)
![CSI](https://img.shields.io/badge/CSI-34495E?style=for-the-badge)
![STFT](https://img.shields.io/badge/STFT-34495E?style=for-the-badge)

### Hardware
![ADALM-Pluto](https://img.shields.io/badge/ADALM--Pluto_SDR-2C3E50?style=for-the-badge)

### GUI
![Tkinter](https://img.shields.io/badge/Tkinter-3776AB?style=for-the-badge&logo=python&logoColor=white)
## 🏗️ 시스템 아키텍처 (System Architecture)

본 시스템은 **RF 신호 수집 → 신호 전처리 → CSI 추출 → 특징 집계 → 인원수 및 공간 점유 추정**의 단계로 구성됩니다.

<p align="center">
  <img src="ChatGPT 이미지 2026년 11월 5일 오후 03_37_56.png" width="100%" alt="RF Indoor Sensing System Architecture">
</p>

### 1. RF 데이터 수집 (Data Acquisition)
- ADALM-Pluto SDR 기반 1Tx–1Rx OFDM 신호 송수신
- 실내 측정 지점(Waypoint)별 복소 I/Q 데이터 20개 수집
- 각 I/Q 데이터는 70개 OFDM 심볼로 구성

### 2. 신호 전처리 (Signal Preprocessing)
- DC Offset 제거 및 송신 Reference 신호 로드
- Cyclic Prefix(CP) 기반 프레임 동기화
- CP 제거 후 4,096-point FFT 수행
- 활성 부반송파 1,584개 추출

### 3. 채널 상태 정보 추출 (CSI Extraction)
- 수신 신호와 송신 Reference를 이용한 채널 추정
- 주파수 영역에서 CSI 계산 및 위상 정렬
- 연속 수집한 20개 I/Q 데이터의 CSI 특징 집계

### 4. 특징 추출 (Feature Extraction)

CSI로부터 다음 5가지 특징을 추출하여 모델 입력으로 사용합니다.

| 특징 | 설명 |
|---|---|
| Log Magnitude | CSI 크기의 로그 변환 |
| Centered Log Magnitude | 로그 크기의 중심화 |
| Normalized Real | CSI 실수부 정규화 |
| Normalized Imaginary | CSI 허수부 정규화 |
| Log Noise | 잡음 성분의 로그 특징 |

- **최종 입력:** `5 × 1584` CSI 특징 행렬

### 5. 인원수 및 공간 점유 추정 (Multi-Task Estimation)

**U-Net2D 기반 공유 인코더(Shared Encoder)**를 활용하여 인원수와 공간 점유 상태를 추정합니다.

- **Shared Encoder:** CSI 특징으로부터 공통 잠재 표현 추출
- **Occupancy Decoder:** U-Net 디코더를 통해 구역별 점유 확률 예측
- **People Counting Head:** Global Average Pooling(GAP), Fully Connected(FC), Softmax를 통해 0~3명 인원수 확률 예측
- **Post-processing:** 예측 인원수 정보를 활용하여 공간 점유 결과 보정

두 예측 작업이 공통 인코더의 특징을 활용하도록 구성하여, RF 신호에 포함된 공간 점유 정보와 인원수 관련 특징을 함께 학습합니다.

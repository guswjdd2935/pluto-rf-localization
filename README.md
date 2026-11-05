프로젝트명 : Pluto+ 기반 고정 실내 공간 재실 인원 및 위치 추정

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

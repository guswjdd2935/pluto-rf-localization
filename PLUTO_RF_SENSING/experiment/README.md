# 실험

최종 모델은 Mantis+TCN과 발표본의 공유 인코더 U-Net2D입니다. `dataset/`의 원래 분할로 재학습한 결과, 체크포인트와 재현 명령을 함께 제공합니다. [최종 평가와 가중치](final_models/README.md)

0·1·2·3명이 있는 방에서 측정한 IQ 버스트를 하나씩 열어 프리앰블 검출, 주파수 오프셋(CFO) 보정, CSI 추정을 다시 실행할 수 있습니다. 예제의 목적은 신호 처리 결과를 재현하는 것입니다. 모델 성능 평가는 장면 단위로 분리한 전체 학습·검증·테스트 데이터와 별도의 블라인드 데이터가 필요합니다.

## 실측 버스트 4개로 전처리 확인

저장소 최상위 폴더에서 다음을 실행합니다. `.venv`는 최상위 README의 Windows 설정을 사용합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install -r experiment/requirements.txt
.\.venv\Scripts\python.exe experiment/run_sample.py
```

실행 결과에는 장면 ID, 인원 수, 추정 프리앰블 시작 샘플, CFO(Hz), CSI 빈 개수가 표시됩니다. 각 장면의 복소 CSI 256개가 기존 실험 결과와 허용 오차 내에서 일치하면 `OK`가 출력됩니다.

| 파일 | 내용 |
|---|---|
| [sample/sample_iq.npz](sample/sample_iq.npz) | S01 학습 장면 001·002·005·020에서 버스트 각 1개. 복소 IQ 65,536샘플, 샘플링 속도, CP 길이, 인원 라벨, 원본 버스트 번호, 비교용 CSI 포함 |
| [sample/tx_reference.npz](sample/tx_reference.npz) | 수집 당시 송신 파형, 프레임, 훈련 시퀀스, 알려진 QPSK 심볼, 유효 부반송파 인덱스 |

## 코드 경로

| 단계 | 코드 | 입력·출력 |
|---|---|---|
| 수집 | [collection/run_collection.py](collection/run_collection.py) | 현장 설정·시나리오로 IQ와 장면 라벨 기록. Windows 메뉴는 [collection/run.bat](collection/run.bat) |
| 신호 분석 | [preprocessing](preprocessing/)의 `01`~`06` 폴더 | 원신호 확인 → 프리앰블 후보 비교 → OFDM 구조 기반 동기화 → CFO 비교 → CSI 추정 → 버스트 활용도 분석 |
| 인원·위치 추정 | [people_count](people_count/) | 장면·버스트 단위 CSI 입력, 머신러닝·딥러닝·파운데이션 모델 학습 및 평가 |
| Tiny CNN 학습 | [people_count/train_burst_model.py](people_count/train_burst_model.py) | 전체 데이터로 생성한 `preprocessing/06_burst_utilization/all_burst_csi.npz` 입력 → `people_count/checkpoints/burst_count_occupancy.pt` 출력 |

전체 실험을 다시 수행하려면 원래의 수집 폴더 구조를 `experiment/dataset/`에 두고, 각 전처리 단계의 노트북과 스크립트로 중간 결과를 생성합니다. 학습용 Python 패키지는 [requirements-training.txt](requirements-training.txt), 장비 수집용 패키지는 [collection/requirements.txt](collection/requirements.txt)에 있습니다. Pluto+ 하드웨어 수집에는 네이티브 libiio도 필요합니다. 네트워크로 받는 사전학습 가중치와 생성되는 캐시는 로컬 실험 폴더에 저장됩니다.

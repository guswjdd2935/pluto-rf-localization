# PLUTO+ 실내 인원·위치 추정

2.5 × 2.5 m 실내를 9개 구역으로 나누고, Pluto+로 측정한 무선 신호의 채널 상태 정보(CSI)로 인원과 점유 위치를 추정하는 프로젝트입니다.

| 폴더 | 포함한 내용 | 시작점 |
|---|---|---|
| [demo](demo/) | 인원 고정 TOP 5 시나리오, 실측 클립 80개, Tiny CNN·LWM 가중치, 관객 화면과 조작 창 | [재생 방법과 경로별 점수](demo/README.md) |
| [experiment](experiment/) | 신호 수집·전처리·학습·평가 코드, 0~3명 실측 IQ 버스트 각 1개, 송신 기준 파형 | [IQ에서 CSI 재현하기](experiment/README.md) |

## TOP 5 데모 실측 결과

같은 80포인트를 두 번 평가했습니다. 고정 모드는 매 포인트의 실제 인원 수를 입력하고, 자동 모드는 같은 모델이 CSI에서 인원 수도 추정합니다. 위치와 인원은 해당 포인트가 처음 화면에 표시되는 시점의 결과로 채점했습니다.

| 지표 | 시나리오 인원 고정 | 인원 자동 추정 |
|---|---:|---:|
| 인원 수 정확 일치 | 시나리오 값 입력 | 34/80 (42.50%) |
| 인원 수 ±1명 이내 | 시나리오 값 입력 | 74/80 (92.50%) |
| 점유 구역 전체 정확 일치 | 46/80 (57.50%) | 20/80 (25.00%) |
| 전원 상하좌우 한 칸 이내 | 71/80 (88.75%) | 29/80 (36.25%) |
| 인원 차이를 포함한 평균 위치 오차(OSPA) | 0.279 m | 1.591 m |

인원 고정 시 실제 사람 관측 104건을 일대일로 대응한 평균 위치 오차는 **0.409 m**입니다. 두 구역 지표는 인원이 일치해야 성공이며, 빈방을 빈방으로 예측한 경우도 포함합니다. 평가 대상은 인원 고정 성능으로 선별한 시연 경로 5개입니다. [경로별 측정값 CSV](demo/evaluation/top5_results.csv) · [재현 코드](demo/evaluation/evaluate_top5.py)

## Windows에서 데모 실행

Git으로 복제할 때 클립과 모델 가중치는 Git LFS로 받습니다. 아래 명령은 이 README가 있는 폴더에서 실행합니다. Python 3.10 이상과 Tk가 필요합니다. 로컬 복사본에 실제 데이터가 이미 있으면 Python 환경 설정부터 시작할 수 있습니다. [Git LFS 설치 안내](https://docs.github.com/en/repositories/working-with-files/managing-large-files/installing-git-large-file-storage)

```powershell
git lfs install
git lfs pull
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
.\demo\run_demo.bat
```

조작 창에서 **추천 TOP 5 · 시나리오 인원 고정**과 원하는 경로를 선택하고 **재생 시작**을 누르세요. 저장된 CSI를 2초 단위로 모델에 넣어 위치를 계산합니다. 매 포인트의 인원 수는 시나리오 라벨에서 가져옵니다. 데모 재생은 Pluto+ 연결 없이 가능합니다.

## 데이터 구성

추천 순서는 [top5.json](demo/data/top5.json)에 기록되어 있습니다. 편집본은 `VER1/DEMO_6` 10포인트이며, 현장 재수집본은 `VER2/DEMO_7·2·1·5` 70포인트입니다. 버전별 `routes.json`이 포인트 순서·클립 이름·정답 좌표를 연결합니다. 실험용 IQ 예제는 학습 분할에서 가져왔습니다.

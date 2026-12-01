# PLUTO+ 최종 데모

확정한 10편의 실측 신호를 2초에 한 포인트씩 재생합니다. 전체 99포인트(3분 18초)이며, VER1은 편집본이고 VER2는 현장 재수집본입니다. 재생에 필요한 클립, 두 모델의 가중치, GUI, 기존 평가표가 이 폴더에 들어 있습니다.

## 실행

이 PC에서는 [run_demo.bat](run_demo.bat)를 실행합니다. 새 Windows PC에서는 Git LFS로 데이터를 받은 뒤 이 `demo` 폴더에서 다음 명령을 실행합니다. Python 3.10 이상과 Tk가 필요합니다.

```powershell
git lfs pull --include="PLUTO_RF_SENSING/demo/**"
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run_demo.bat
```

조작 창의 **TOP 10 · 인원 고정 시연**에서 번호를 고르고 **재생 시작**을 누릅니다. 기본값 **계획**은 포인트별 계획 인원을 사용합니다. 관객 화면에서 **AUTO** 또는 0~3명 버튼을 선택할 수 있습니다. **F2**는 조작 창, **F11**은 전체 화면입니다. **관객 화면 녹화 시작**과 **녹화 종료 및 저장**을 누르면 `recordings/`에 AVI가 저장됩니다.

## 최종 재생 목록

| 번호 | 데이터 | 시나리오 | 원본 포인트 | 포인트 수 | 재생 시간 | 모델 |
|---:|---|---|---:|---:|---:|---|
| 1 | VER1 | DEMO_6 | 1~10 | 10 | 20초 | Tiny CNN |
| 2 | VER1 | DEMO_2 | 2~11 | 10 | 20초 | Tiny CNN |
| 3 | VER2 | DEMO_7 | 1~10 | 10 | 20초 | Tiny CNN |
| 4 | VER1 | DEMO_5 | 2~11 | 10 | 20초 | Tiny CNN |
| 5 | VER2 | DEMO_6 | 1~10 | 10 | 20초 | U-Net2D |
| 6 | VER2 | DEMO_1 | 4~13 | 10 | 20초 | Tiny CNN |
| 7 | VER2 | DEMO_2 | 9~19 | 11 | 22초 | Tiny CNN |
| 8 | VER2 | DEMO_5 | 12~20 | 9 | 18초 | Tiny CNN |
| 9 | VER2 | DEMO_3 | 12~20 | 9 | 18초 | U-Net2D |
| 10 | VER1 | DEMO_1 | 6~15 | 10 | 20초 | Tiny CNN |

[재생 목록과 구간별 보정 설정](data/top10.json) · [편집본 클립 순서](data/VER1/routes.json) · [재수집본 클립 순서](data/VER2/routes.json)

## 폴더 구성

| 폴더 | 내용 |
|---|---|
| `data/` | 실측 클립 99개(편집본 40개, 재수집본 59개), 클립 순서와 계획 인원, U-Net2D용 CSI 입력 |
| `model/` | Tiny CNN과 U-Net2D의 모델 정의 및 가중치 |
| `assets/` | 관객 화면에 사용하는 지도·아이콘과 화면 예시 |
| `evaluation/` | 조작 창에서 열 수 있는 기존 구간별 평가표와 포인트별 측정 기록 |
| [recordings/](recordings/) | 데모별 관객 화면 녹화본 (AVI). 파일명에 데모 번호와 재생 포인트 구간을 표시했습니다. |
| `tests/` | 재생 목록과 위치 디코더 검증 코드 |

**TOP 10 평가표**에는 측정 당시의 원본 구간이 표시됩니다. 7번의 최종 재생은 9~19번이고 기존 평가는 4~13번입니다. 8번의 최종 재생은 12~20번이고 기존 평가는 10~19번입니다. [기존 평가표](evaluation/demo_top10.csv) · [포인트별 기록](evaluation/demo_top10_points.csv)

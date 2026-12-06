# HTGR_minilite

MHTGR-350의 정상상태와 사고 과도를 계산하는 minilite 기반 열수력 모델입니다. S1·S1b·S2는 `s0-loop`의 장치 구성과 정격 정상상태를 공유합니다. 사례별 입력에서 유량 이력, 원자로 정지, 증기발생기 격리, 정지냉각계통 기동을 지정합니다. [MHTGR-350 입력 덱](htgr_lite/mhtgr350.inp)

모든 기본 시나리오는 공통 입력의 내측·중간·외측 연료 링(201·202·203)과 9개 우회유로를 사용합니다. 350 MW 정격 출력은 링별 기둥 수(18·24·24)와 축방향 코사인 분포에 따라 30개 발열 셀에 배분합니다. 정지냉각 분기를 설치한 시나리오는 8셀 열교환기를 사용합니다. [노심 입력과 3D 결과 보기](htgr_lite/README.md)

노심 판단 전용 시나리오 `python -m htgr_lite S-core`는 INL 350 MW 가압 전도냉각 사고를 150시간 계산해 연료 피크 온도와 도달 시각을 판정합니다. [S-core 실행법과 붕괴열 비교](htgr_lite/README.md#s-core)

`python -m htgr_lite S-primary --output output/primary`는 같은 용기를 순환기와 증기발생기가 있는 1차계통에 연결해 150시간 계산합니다. [연결 구성과 사고 조건](htgr_lite/README.md#s-primary-1차계통-연결)

교차덕트는 고온관과 저온 환형로 각각 축방향 4셀, 용기 측벽은 높이별로 두께 방향 1셀입니다. INL 정격값과 시간별 판독값은 벤치마크 자료에, 사고별 경계조건과 조사보고서는 시나리오 자료에 모았습니다. [벤치마크 자료](benchmarks/) · [시나리오 자료](scenarios/)

저장소 루트에서 Python 3.10 이상으로 실행합니다.

```powershell
python -m pip install -r htgr_lite/requirements.txt
python -m htgr_lite --list
python -m htgr_lite s0-loop
python -m htgr_lite S-primary --output output/primary
python -m htgr_lite.plot_results output/primary/s-primary --geometry system-temperature --time-unit h
```

기본 결과 경로는 `htgr_lite/outputs/<사례>/`입니다. `--output`으로 다른 출력 루트를 지정할 수 있습니다. 계산으로 생성하는 이력, 요약 JSON, 그림은 Git에서 제외합니다. [입력 형식과 결과 항목](htgr_lite/README.md)

S2 노드화도가 필요하면 저장소 루트에서 `python -m htgr_lite.s2_nodal_diagram`을 실행합니다. 기본·보완형 SVG 두 장은 `output/diagrams/`에 생성됩니다.

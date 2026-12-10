# HTGR_minilite

한양대학교 소형모듈형원자로 안전해석 수업의 팀프로젝트를 위한 프로그램
MHTGR-350의 정상상태와 사고 과도를 계산하는 minilite 기반 열수력 모델

발표용 기본 사례 S0-loop, S1, S1u, S1b, S2는 하나의 3링 플랜트와 정격 정상상태(`s0-loop`)를 공유한다. S1과 S1u는 같은 유량 손실에서 스크램 성공·실패에 따른 초기 300초의 열응답을 비교한다. [시나리오 실행표](htgr_lite/README.md#시나리오-실행표) · [MHTGR-350 입력 덱](htgr_lite/mhtgr350.inp)

모든 기본 시나리오는 공통 입력의 내측·중간·외측 연료 링(201·202·203)과 9개 우회유로를 사용.
Bypass flow area는 Secondary side의 증기발생기의 bypass 같은 느낌이 아님.
Helium이 Core를 지날 때 사이사이 공간이 있는데 이들을 통채로 모사하여 bypass라고 하며 INL의 밴치마크에서는 약 11%로 지정함.

노심의 경우 INL의 밴치마크 데이터를 참고했음.

350 MW 정격 출력은 링별 기둥 수(18·24·24)와 축방향 코사인 분포에 따라 30개 발열 셀에 배분
열수에서 배운 Axial sinusodailly generated heat으로 해석가능함.

정지냉각 분기는 공통 플랜트에 설치되어 있다. 기동한 시나리오에서는 이 분기의 열교환기가 열을 제거한다. [노심 입력과 3D 결과 보기](htgr_lite/README.md)

교차덕트는 고온관과 저온 환형로 각각 축방향 4셀, 용기 측벽은 높이별로 두께 방향 1셀.
굳이 더 쪼갤 필요는 없어보임.

사고별 실행 조건은 공통 입력 덱의 `case` 카드에서 읽는다. `--list`로 실행 가능한 사례를 확인한다. [벤치마크 자료](benchmarks/)

저장소 루트에서 Python 3.10 이상으로 실행.

```powershell
python -m pip install -r htgr_lite/requirements.txt
python -m htgr_lite --list
python -m htgr_lite s0-loop
python -m htgr_lite s1b --output output/presentation
python -m htgr_lite.plot_results output/presentation/s1b --geometry system-temperature --time-unit min
```

기본 결과 경로는 `htgr_lite/outputs/<사례>/`입니다. `--output`으로 다른 출력 루트를 지정 가능
계산으로 생성하는 이력, 요약 JSON, 그림은 Git에서 제외
[입력 형식과 결과 항목](htgr_lite/README.md)

## S2 스크램 시각 민감도

네 사람이 저장소 루트에서 자신에게 배정된 명령을 실행합니다. [개별 입력 덱](scenarios/s2-scram/decks/)은 제어봉 삽입 시작 시각 `scram_s`를 샘플마다 지정합니다.

| 담당 | 실행 순서 (초) | 실행 명령 |
| --- | --- | --- |
| A | 42, 72 | `python scenarios/s2-scram/run_group.py A` |
| B | 47, 67 | `python scenarios/s2-scram/run_group.py B` |
| C | 52, 62 | `python scenarios/s2-scram/run_group.py C` |
| D | 57 | `python scenarios/s2-scram/run_group.py D` |

각 계산은 `--dt 0.1 --end 360000 --save-interval 10`으로 실행하며 결과는 `output/s2-scram/scram-NNNs/s2/`에 저장합니다. 명령 끝에 `--dry-run`을 붙이면 케이스별 실행 명령이 출력됩니다. 특정 케이스만 실행하려면 출력된 해당 명령을 사용합니다. 취합할 파일은 각 결과 폴더의 `summary.json`과 `history.csv`입니다.

Python에서는 `htgr_lite.plot_results.write_plots`에 결과 폴더를 전달하면 시간 그래프와 3D 뷰를 HTML로 저장하고 생성한 파일 경로 반환

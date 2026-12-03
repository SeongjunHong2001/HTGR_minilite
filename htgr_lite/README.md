# HTGR Lite

MHTGR-350의 정상·과도 사례를 `final_project_example`의 minilite 구성으로 계산한다. 예제의 `sfr30.inp`처럼 형상·운전점·사고 입력을 한 줄 카드로 적는다. 냉각재 물성 상수와 운동량식은 `loop.py`, 고체 물성과 열전달식은 `core.py`에 둔다. `htgr_lite` 폴더만 복사해 실행할 수 있다.

## 실행

`htgr_lite`의 상위 폴더에서 실행한다. 필요한 Python 패키지는 NumPy와 SciPy다.

```powershell
python -m pip install -r htgr_lite/requirements.txt
python -m htgr_lite --list
python -m htgr_lite s0
python -m htgr_lite s3 --end 600
python -m htgr_lite s2 --inspect
python -m htgr_lite feature-matrix --inspect
python -m pytest -q htgr_lite/tests
```

`--deck`으로 카드 덱, `--end`로 종료 시각, `--dt`로 시간 간격을 지정한다. 기본 결과 폴더는 `htgr_lite/outputs/<사례>/`다. [MHTGR-350 입력 덱](mhtgr350.inp)

## 입력과 코드 배치

`mhtgr350.inp`은 `종류 이름 키=값` 한 줄 카드다. 배열은 콜론으로 구분한다. 단위는 SI이며 온도는 K, 압력은 절대압 Pa다. 배관은 `z0`와 `dz`로 균일하게 나누고, 축 방향 경계가 불균일한 노심과 증기발생기에는 고도 배열 `z`를 쓴다.

```text
volume    150  label=upper_plenum V=92.5 A=33.7 L=2.744 z=13.59:13.4339 center=14.8059
pipe      120  label=cold_annulus n=2 A=1.122 D=0.454 L=5.52 z0=1.58 dz=0 V_ref=6.193
junction  J05  from=140 to=150
```

| 기존 파일 | 내용 |
| --- | --- |
| `mhtgr350.inp` | 체적·배관·접합부, 노심 축방향 격자와 S2 우회유로, 연료공·반사체·벽 층 치수, SG 전열 면적·운전값, 시간 이력과 사고 조건 |
| `minilite/deck.py` | `read_deck`에서 한 줄씩 읽어 숫자·배열·문자 값을 해석 |
| `minilite/loop.py` | 셀 격자, 헬륨과 건조공기 물성, 유로별 부력·마찰과 운동량, 순환기와 밸브, 파단 방출, 상류 엔탈피 수송 |
| `minilite/core.py` | 연료·흑연·금속 물성, McEligot 대류, 간극 전도·복사, SG·SCHE·RPV·RCCS 열수지 |
| `minilite/sim.py` | 정상상태를 맞춘 뒤 출력, 재고량·유량, 셀 온도 순으로 진행. 열수지 행렬은 `numpy.linalg.solve`로 계산 |

형상과 정격값은 HAMSTER 입력에서 옮겼다. 예를 들어 150번 플레넘의 92.5 m³와 정체 공간의 19.6 m³·22.9 m³는 각각의 카드에 있다. 배관 체적은 단면적과 길이로, 전열관과 고체의 열용량은 형상과 비열로 계산한다. 헬륨 계수와 고체 물성은 R1 표를, 건조공기는 기존 건조공기 표의 값을 계산 코드에 두었다.

기본 노심은 평균·고온·우회 유로에 각각 17셀을 둔다. S2 계열의 `split_bypass`는 220번을 17셀짜리 틈새·제어봉 통로 6개로 펼친다. 각 유로는 상·하부 플레넘의 공통 차압을 만족하는 개별 운동량식을 쓰며, 독립적으로 정·역류할 수 있다. `feature-matrix`는 RPV 측벽에 축방향 5셀과 반경방향 4셀을 사용한다. 기본 RPV 측벽은 높이별 반경 1셀이다.

S1b의 순환기·밸브 포트는 원본 접합부 ID로 출력한다. 체적이 없는 장치는 두 포트에서 같은 질량유량을 공유한다. 접합부 압력은 평균 계통 압력과 장치별 수두·손실로 계산한다. SCS 유량은 사고 입력을 따르며, SLSV에는 개폐 시간이 적용된다. SCHE 냉각수의 출구 온도는 헬륨 흐름에 역행하는 두 셀의 열수지로 계산한다.

변온 RCCS는 패널 축열과 공기 자연통풍의 부력·마찰 수지를 쓴다. S2와 S1b SG의 관벽 및 격리된 2차측은 각각 9셀을 사용한다. 격리 재고 열용량에는 원본의 증기 3셀과 물 6셀에 지정된 질량과 비열을 적용한다.

## 결과 확인

| 파일 | 내용 |
| --- | --- |
| `geometry.json` | 셀별 치수, 활성 접합부와 장치, 노심 유로, RPV 반경 경계, SG 열용량, 정격 압력손실 보정값 |
| `properties.csv` | 초기·최종 셀별 온도, 밀도, 비열, 열전도도, 기체 점도 |
| `history.csv` | 시간별 온도와 열량률, 접합부·노심 유로별 부호 있는 유량, 장치 압력과 밸브 개도, SCHE 냉각수와 RCCS 공기 상태 |
| `temperatures.csv` | 초기·최종 셀 온도 |
| `summary.json` | 사건 시각, 최대·최소값, 수지 오차, 물성 적용 범위 |

회귀시험은 카드 변경, 정상 초기화, S2 역류와 SG 열용량 배분, S1b 밸브·냉각수 열수지, RPV 반경 격자와 RCCS 공기 상태 출력을 확인한다. 독립 실행 시험은 네 계산 모듈과 덱, 실행 파일을 임시 폴더에 복사해 감압 초기 구간을 계산한다. [회귀시험](tests/test_minilite.py)

## 모델 범위

주루프는 단일 운동량식과 평균 압력으로 계산한다. `parallel_core`는 노심 유로별 관성, 부력, 마찰 및 정격에서 보정한 형상손실을 사용하고, 나머지 사례는 Type-I 유량 분배를 사용한다. SG 2차측은 유효 열용량으로 표현하며 EES 관 재료에는 Alloy 800H를 대용한다. 사고 전체의 온도·압력 이력은 원본과의 정량 검증이 남아 있다.

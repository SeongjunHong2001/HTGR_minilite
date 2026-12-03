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
| `mhtgr350.inp` | 체적·배관·접합부, 노심 3개 유로의 축 방향 17셀, 연료공·반사체·벽 층 치수, SG 전열 면적·운전값, 시간 이력과 사고 조건 |
| `minilite/deck.py` | `read_deck`에서 한 줄씩 읽어 숫자·배열·문자 값을 해석 |
| `minilite/loop.py` | 카드 치수로 셀을 구성. 헬륨 상태식과 건조공기 표, Churchill 마찰, 부력, 파단 방출, 상류 엔탈피 수송 |
| `minilite/core.py` | 연료·흑연·금속 물성과 조사량에 따른 전도도, McEligot 대류, 간극 전도·복사, 증기발생기·열구조·RCCS 열수지 |
| `minilite/sim.py` | 정상상태를 맞춘 뒤 지정 출력, 재고량·유량, 셀 온도 순으로 진행. 열수지 행렬은 `numpy.linalg.solve`로 계산 |

형상과 정격값은 HAMSTER 입력에서 옮겼다. 예를 들어 150번 플레넘의 92.5 m³와 정체 공간의 19.6 m³·22.9 m³는 각각의 카드에 있다. 배관 체적은 단면적과 길이로, 전열관과 고체의 열용량은 형상과 비열로 계산한다. 헬륨 계수와 고체 물성은 R1 표를, 건조공기는 기존 건조공기 표의 값을 계산 코드에 두었다.

첨부 강의자료 ① 5–6장의 카드와 셀 에너지식, ② 7–8장의 루프 운동량과 열저항, 10–11장의 정상 초기화와 시간 간격 검산을 따랐다.

## 결과 확인

| 파일 | 내용 |
| --- | --- |
| `geometry.json` | 덱에서 조립한 셀별 치수, 접합부, 반사체 및 용기 반경, 정격 압력손실 보정값 |
| `properties.csv` | 초기·최종 셀별 온도, 밀도, 비열, 열전도도, 기체 점도 |
| `history.csv` | 시간별 상태와 열량률, Reynolds 수, 마찰·형상손실, 노심 열컨덕턴스 |
| `temperatures.csv` | 초기·최종 셀 온도 |
| `summary.json` | 사건 시각, 최대·최소값, 수지 오차, 물성 적용 범위 |

기존 회귀시험으로 카드 수정이 마찰과 노심 열전달에 반영되는지, 정상상태와 사고 시각이 유지되는지, SCS와 공기 치환의 수지가 맞는지 확인한다. 독립 실행 시험은 네 계산 모듈과 덱, 실행 파일을 임시 폴더에 복사해 감압 초기 구간을 계산한다. [회귀시험](tests/test_minilite.py)

26개 사례를 기본 종료 시각까지 실행하고 직전판의 결과와 대조했다. 최고온도 차이의 최댓값은 0.000001 K 미만, 최고압력 차이는 0.001 Pa 미만이었다. 독립 실행을 포함한 회귀시험 14개가 통과했다.

## 모델 범위

주루프 운동량과 평균 압력을 계산하며, 노심에는 기준 Type-I 유량 분배를 쓴다. SG 2차측은 유효 열용량으로 표현하고 EES 관 재료에는 기존과 같이 Alloy 800H를 대용한다. RCCS 패널에서 외기로 나가는 열은 등가 계수로 계산한다. S2 용기 최고온도와 S3 감압 응답은 참고값과 차이가 있으며, 사고 응답의 독립 검증은 남아 있다.

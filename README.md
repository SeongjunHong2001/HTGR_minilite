# HTGR_minilite

MHTGR-350의 정상상태와 사고 과도를 계산하는 minilite 기반 열수력 모델입니다. S1·S1b·S2는 `s0-loop`의 장치 구성과 정격 정상상태를 공유합니다. 사례별 입력에서 유량 이력, 원자로 정지, 증기발생기 격리, 정지냉각계통 기동을 지정합니다. [MHTGR-350 입력 덱](htgr_lite/mhtgr350.inp)

공통 노심은 내측·중간·외측 연료 링의 유량과 온도를 각각 계산합니다. 총출력을 링별 연료 기둥 수와 축방향 코사인 분포에 따라 30개 발열 셀에 배분합니다. [노심 입력과 3D 결과 보기](htgr_lite/README.md)

저장소 루트에서 Python 3.10 이상으로 실행합니다.

```powershell
python -m pip install -r htgr_lite/requirements.txt
python -m htgr_lite --list
python -m htgr_lite s0-loop
```

사례별 결과는 기본적으로 `htgr_lite/outputs/`에 저장됩니다. [입력 형식, 출력 항목과 모델 범위](htgr_lite/README.md)를 참고하세요.

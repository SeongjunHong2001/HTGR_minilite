# HTGR_minilite

MHTGR-350의 정상상태와 사고 과도를 계산하는 minilite 기반 열수력 모델입니다. 형상, 운전점, 사고 조건은 [MHTGR-350 입력 덱](htgr_lite/mhtgr350.inp)에 들어 있습니다.

저장소 루트에서 Python 3.10 이상으로 실행합니다.

```powershell
python -m pip install -r htgr_lite/requirements.txt
python -m htgr_lite --list
python -m htgr_lite s0
```

사례별 결과는 기본적으로 `htgr_lite/outputs/`에 저장됩니다. [입력 형식, 출력 항목과 모델 범위](htgr_lite/README.md)를 참고하세요.

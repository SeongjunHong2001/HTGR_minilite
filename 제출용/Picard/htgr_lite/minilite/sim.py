"""MiniLite transient sequence: prescribed power, fuel, flow, then coolant energy."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from .core import Core, FuelStep, Heat, SolidProperties, SolidStorage, SteamGenerator, WaterCooler, structures
from .deck import DEFAULT_DECK, SIGNAL_FIELDS, Deck, grid, grid_index, node_id, number
from .loop import (Air, Circulator, Geometry, GRAVITY, Helium,
                   Loop, NodalPressure, ParallelCore, Valve, friction_dp, outlet_discharge)


@dataclass(frozen=True)
class Step:
    # flow와 scs는 주루프와 정지냉각 분기의 질량유량 [kg/s]이다.
    # power and pump are the heat input rates [W] from the core and the main circulator, respectively.
    flow: float
    scs: float
    power: float
    pump: float
    # 이 스텝의 방출·경계 교환을 반영한 기체 총질량 [kg]. 셀별 몫은 각 셀의 체적과 온도로 정한다.
    mass: float
    releases: tuple[float, float] = (0.0, 0.0)  # 순서대로 파단과 안전밸브의 방출유량(kg/s)
    isolated: bool = False
    core_flow: np.ndarray | None = None
    # speed는 정격 회전수에 대한 비다. 두 밸브의 개도는 0이 완전 닫힘, 1이 완전 열림이다.
    speed: float = 1.0
    mlsv_opening: float = 1.0
    slsv_opening: float = 0.0
    pump_head: float | None = None
    scs_pump_heat: float = 0.0
    fuel: FuelStep | None = None

    @property
    def release(self):
        return sum(self.releases)


class EnergySystem:
    """Keep the cell ordering fixed, but rebuild the coefficients at every step."""

    def __init__(self, size, cells, solver):
        self.cells = cells
        self.solver = solver
        self.shape = (len(cells), len(cells))
        if solver == "dense":
            # 연료 셀 묶음 사이의 연속 구간을 한 번만 찾는다. 각 블록을 바로 정규화해
            # np.ix_로 큰 부분행렬을 복사한 뒤 다시 나누는 중간 배열을 없앤다.
            self.scaled = np.empty(self.shape)
            self.blocks = []
            for block in np.split(cells, np.flatnonzero(np.diff(cells) != 1) + 1):
                start = np.searchsorted(cells, block[0])
                self.blocks.append((slice(block[0], block[-1] + 1), slice(start, start + len(block))))
        elif solver == "sparse":
            self.index = np.full(size, -1, dtype=np.int32)
            self.index[cells] = np.arange(len(cells))
        else:
            raise ValueError(f"Unknown transient linear solver: {solver}")

    def solve(self, matrix, rhs):
        diagonal = matrix.diagonal()
        d = diagonal[self.cells]
        if np.any(d <= 0) or not np.all(np.isfinite(d)):
            raise FloatingPointError("Invalid diagonal in the heat balance")
        b = rhs[self.cells] / d
        if self.solver == "dense":
            for rows, dest_rows in self.blocks:
                for cols, dest_cols in self.blocks:
                    np.divide(matrix[rows, cols], diagonal[rows, None], out=self.scaled[dest_rows, dest_cols])
            return np.linalg.solve(self.scaled, b)

        # 역류하면 상류 셀이 바뀌고 냉각기 기동 시 새 항이 생기므로 최초 스텝의
        # 비영 위치를 고정하지 않는다. 연료 행과 열은 조립 후 양쪽에서 제외한다.
        rows, cols = np.divmod(np.flatnonzero(matrix != 0.), matrix.shape[1])
        i, j = self.index[rows], self.index[cols]
        keep = (i >= 0) & (j >= 0)
        i, j = i[keep], j[keep]
        values = matrix[rows[keep], cols[keep]] / d[i]
        a = csr_matrix((values, (i, j)), shape=self.shape)
        result = spsolve(a, b, use_umfpack=False)
        if not np.isfinite(result).all():
            raise np.linalg.LinAlgError("Non-finite sparse heat balance solution")
        return result


class Simulation:
    def __init__(self, deck=DEFAULT_DECK, case="s0-loop", *, cell_pressure=False, linear_solver="dense"):
        # 공통 플랜트의 장치와 유로를 먼저 정하고 그 위에 선택한 사건을 적용한다.
        # 셀은 기체나 고체의 온도를 하나로 대표하는 구역이다.
        if not isinstance(deck, Deck):
            # 경로로 받은 경우 파일을 읽어 장치 카드와 시간 신호를 구성한다.
            deck = Deck(deck)
        # 상위 사례의 설정까지 합쳐 이번 계산에 사용할 조건을 정한다.
        self.case = deck.case(case)
        self.scenario_path = deck.scenario_files.get(case)
        # Hash the model inputs so equipment and signal definitions can be compared with earlier runs.
        self.model_input_sha256 = deck.model_input_sha256(case)
        # Use the plant hash to identify the same plant configuration across different event schedules.
        self.plant_sha256 = deck.plant_sha256(self.case)
        # Record whether the run is a plant scenario, a model check or a case from a legacy deck.
        self.run_kind = "check" if case in deck.cards["check"] else ("case" if deck.cards["model"] else "legacy")
        # 연료 링을 먼저 펼치고 반사체와 간극을 나눠야 새 유로가 어느 고체 벽과 열을 주고받는지 정할 수 있다.
        if self.case.get("fuel_rings"):
            # 평균·고온 기둥의 형상을 새 연료 링별 채널로 펼친다.
            deck = deck.with_fuel_rings()
        # 외측 반사체를 반경 방향 두 줄로 해석할지 확인한다.
        if self.case.get("outer_reflector_rows"):
            # 두 줄 사이를 흐를 헬륨 간극을 따로 계산할 수 있어야 한다.
            if not self.case.get("split_bypass"):
                # 간극이 합쳐진 채로 반사체만 분할한 입력은 거른다.
                raise ValueError("Outer reflector rows require explicit bypass paths")
            # 두 흑연 줄과 그 사이 간극의 치수를 구성한다.
            deck = deck.with_outer_reflector_rows()
        # Check whether the individual bypass openings must match the areas removed from the solid cross sections.
        if self.case.get("resolved_bypass_geometry"):
            # 개별 간극을 찾아 수정할 수 있는 덱인지 확인한다.
            if not self.case.get("split_bypass"):
                # 하나로 묶인 우회유로에 세부 형상 처리를 요청한 경우를 거른다.
                raise ValueError("Resolved bypass geometry requires split bypass paths")
            # 반사체 경계와 유로의 면적·젖은 둘레를 함께 갱신한다.
            deck = deck.with_resolved_bypass_geometry(self.case)
        # Check for a request to use the retired coupled cell-pressure solver.
        if cell_pressure or self.case.get("cell_pressure"):
            # 현재 시간 적분에서 지원하는 압력 모형을 사용하도록 알린다.
            raise ValueError("The coupled cell-pressure solver was retired; run the MiniLite case without --cell-pressure")
        # 관측값·결과 파일에 붙일 사례 이름이다.
        self.name = case
        # 계산 경계가 전체 회로인지 용기 내부인지 읽는다.
        domain = self.case["domain"]
        # 질량·에너지 경계를 정의할 수 있는 영역 이름인지 확인한다.
        if domain not in ("loop", "core"):
            # 지원하는 두 영역 밖의 입력은 초기화 단계에서 멈춘다.
            raise ValueError("Case domain must be loop or core")
        # loop이면 출구에서 주순환기로 돌아오는 폐회로를 구성한다.
        self.closed = domain == "loop"
        # loop에는 주순환기와 증기발생기를 지나는 귀환 경로가 있다.
        # core에서는 용기 입구로 들어오거나 출구로 나간 헬륨이 계산 영역 밖과 질량·열을 주고받는다.
        self.fixed_outlet_pressure = self.case.get("fixed_outlet_pressure", False)
        # 출구 정압을 줄 때 다른 압력 경계 조건이 동시에 지정됐는지 본다.
        if self.fixed_outlet_pressure and (not self.closed or self.case.get("nodal_pressure")
                                           or "pressure" in self.case):
            # A fixed loop outlet requires one pressure for the whole circuit.
            raise ValueError("A fixed loop outlet requires a single circuit pressure")
        # 정격 출력·입구 온도·압력 등 플랜트 기준값을 읽는다.
        plant = deck.one("plant")
        # 주순환기의 정격 발열·감속 시간·성능곡선을 읽는다.
        pump = deck.one("pump")
        # 선택한 덱의 장치를 유체 셀과 연결면으로 펼친다.
        self.geometry = Geometry(deck, split_bypass=self.case.get("split_bypass", False),
                                 # 간극 형상을 상세화한 경우 유로 저항으로 정격 우회유량을 분배한다.
                                 resistance_split=self.case.get("resolved_bypass_geometry", False))
        # 재료별 밀도·비열·전도도를 계산할 물성 모형을 만든다.
        self.solid_properties = SolidProperties(self.case)
        # Select whether stagnant volumes have state variables or are used only for inventory comparisons.
        stagnant = self.case.get("stagnant_volumes", "state")
        # 덱의 정체 공간 처리 방식이 두 모형 중 하나인지 본다.
        if stagnant not in ("state", "comparison_only"):
            # The stagnant-volume mode determines which gas mass is included in the modeled inventory.
            raise ValueError("stagnant_volumes must be state or comparison_only")
        # 장치 설치 설정을 읽고, 생략한 덱은 SCS 신호 유무를 따른다.
        scs_installed = self.case.get("scs_installed", "scs" in self.case)
        # 주계통으로 돌아올 경로가 있는 경우에만 정지냉각 분기를 설치한다.
        if scs_installed and not self.closed:
            # The SCS branch needs the return path of a closed primary loop.
            raise ValueError("An installed SCS requires a closed loop")
        # 기하 형상과 설치 상태에 맞춰 유량을 계산할 회로를 만든다.
        self.loop = loop = Loop(deck, self.geometry, self.closed, scs_installed,
                                # Only state-mode stagnant volumes have mass and a flow connection in this loop.
                                include_stagnant=stagnant == "state")
        # 정격 노심 차압으로 각 우회유량을 역산하는 옵션을 확인한다.
        if self.case.get("rated_bypass_at_core_dp"):
            # 개별 우회유로가 있어야 각각의 마찰과 정수압차를 구할 수 있다.
            if not self.geometry.bypass_paths:
                # 경로가 합쳐져 있으면 개별 유량 보정을 시작할 수 없다.
                raise ValueError("Rated bypass pressure balance requires resolved bypass paths")
            # 노심 구간의 정격 목표 차압 [Pa]을 유로 분배에 넘긴다.
            loop.rated_plenum_drop = number(loop.loss_cards["core"], "dp", strict=True)
        # 모든 출력 신호에 곱할 정격 노심 열출력 [W]이다.
        self.rated_power = number(plant, "power_W", strict=True)
        # Heat added to the primary gas by the main circulator at rated conditions [W].
        self.rated_pump_heat = number(pump, "heat_W") if self.closed else 0.0
        # 초기 헬륨과 감압 후 치환 사례용 건조공기의 물성을 준비한다.
        self.gases = {"helium": Helium(), "air": Air()}
        # 정격 초기 상태의 1차계통 기체는 헬륨이다.
        self.gas = self.gases["helium"]
        # 사례의 초기 절대압을 쓰고 없으면 플랜트 정격 압력 [Pa]을 쓴다.
        self.initial_pressure = number(self.case, "pressure_Pa", default=plant["pressure_Pa"], strict=True)
        # 덱에서 정한 계산 종료 시각 [s]이다.
        self.duration = number(self.case, "end_s", default=0.0)
        # 각 시간 구간의 시작 시각과 적분 간격을 읽는다.
        self.grid = grid(self.case)
        # 시간 구간이 하나면 한 실행 전체에 고정 간격을 쓴다.
        self.fixed_step = len(self.grid[0]) == 1
        # 실제 적용할 고정 간격은 첫 스텝이 끝날 때 기록한다.
        self.fixed_dt = None
        # 이번 사례가 참조하는 시간표만 담을 공간이다.
        self.signals = {}
        signals = deck.signals_for(case)
        # 선택한 사례에서 쓸 시간표를 연결한다.
        # power·flow·shutdown은 정격 대비 비율이고 pressure는 Pa, break는 m², scs는 kg/s다.
        for target in SIGNAL_FIELDS:
            # 덱의 해당 입력이 이 사례에 지정됐는지 본다.
            if target in self.case:
                # 이름으로 실제 시간표와 보간 방식을 가져온다.
                signal = signals[self.case[target]]
                # 유량비·면적 등의 음수와 절대압 0을 검사한다.
                if min(signal.values) < 0 or (target == "pressure" and min(signal.values) == 0):
                    # 어느 시간 신호의 값이 잘못됐는지 표시한다.
                    raise ValueError(f"Invalid {target} signal values")
                # 검사를 통과한 신호를 물리 입력 이름에 연결한다.
                self.signals[target] = signal
        # 사건 시각의 −1은 그 사건이 예약되지 않았다는 표시다.
        # 0초이면 정격 정상상태를 만든 직후에 작동한다.
        self.trip = number(self.case, "trip_s", default=-1.0, minimum=-1.0)
        # 원자로 정지 후 출력표의 시간 원점이 될 스크램 시각 [s]이다.
        self.scram = number(self.case, "scram_s", default=-1.0, minimum=-1.0)
        # 증기발생기가 외부 냉각원으로부터 격리되는 시각 [s]이다.
        self.sg_isolation = number(self.case, "isolate_s", default=-1.0, minimum=-1.0)
        # 정지냉각 분기에 기동 명령이 내려오는 시각 [s]이다.
        self.scs_start = number(self.case, "scs_start_s", default=-1.0, minimum=-1.0)
        # 정상 정지 명령으로 정지냉각 유량을 끊는 시각 [s]이다.
        self.scs_stop = number(self.case, "scs_stop_s", default=-1.0, minimum=-1.0)
        # 고장으로 정지냉각 기동이나 운전이 차단되는 시각 [s]이다.
        self.scs_fail = number(self.case, "scs_fail_s", default=-1.0, minimum=-1.0)
        # Time constant [s] for the prescribed circulator coastdown after a trip.
        self.coastdown = number(self.case, "coastdown_s", default=pump["tau"], strict=True)
        # 주유량이 이 값 [kg/s] 아래로 떨어지면 저유량 스크램을 예약한다.
        self.scram_flow = number(self.case, "scram_below_kg_s", default=0.0)
        # 저유량을 감지한 때부터 스크램까지 기다리는 지연시간 [s]이다.
        self.scram_delay = number(self.case, "scram_delay_s", default=0.0)
        # 감압 중 헬륨을 공기로 바꾸는 절대압 [Pa]이며 0이면 치환을 끈다.
        self.air_threshold = number(self.case, "air_below_Pa", default=0.0)
        # 안전밸브 개폐·방출을 풀지 정한다.
        self.use_relief = self.case.get("relief", False)
        # 격리된 SG-R에서 헬륨과 관벽 사이의 열 연결을 끊을지 정한다.
        self.fixed_sg = self.case.get("fixed_sg", False)
        # 역류를 제한하는 주루프 체크밸브 모형을 켤지 정한다.
        self.check_valve = self.case.get("check_valve", False)
        # 폐루프에 회전자 관성이 주어지면 펌프 곡선과 관성으로 감속을 계산한다.
        self.circulator = Circulator(pump, loop.rated_flow, self.rated_pump_heat) if self.closed and "rotor_J" in pump else None
        # 덱의 장치 번호로 각 밸브와 정지냉각 순환기를 찾는다.
        devices = deck.cards["device"]
        # 입력 덱의 장치 번호 350은 주루프 밸브(MLSV), 410은 정지냉각 순환기, 420은 그 분기의 밸브(SLSV)다.
        self.mlsv = Valve(devices["350"]) if self.check_valve and "350" in devices else None
        # 설치된 SCS의 420번 밸브는 개도와 작동 시간을 따로 추적한다.
        self.slsv = Valve(devices["420"]) if scs_installed and "420" in devices else None
        # 410번 카드에서 정지냉각 순환기 정격 조건을 읽는다.
        scs_pump = devices.get("410", {})
        # 11.6 kg/s는 카드에서 생략했을 때 쓰는 정지냉각 순환기의 정격 유량이다.
        # Use this rated flow to scale SCS pump heating with flow.
        self.scs_rated_flow = number(scs_pump, "flow_kg_s", default=11.6, strict=True)
        # 정격 SCS 운전에서 유체에 들어가는 펌프 발열 [W]이다.
        self.scs_rated_heat = number(scs_pump, "heat_W", default=0.0)
        # A prescribed primary flow and a post-trip momentum solve would both set the same flow.
        if "flow" in self.signals and self.trip >= 0:
            # 같은 유량에 두 운전 조건이 겹치면 계산을 중단한다.
            raise ValueError("Choose either a prescribed flow or momentum coastdown")
        # 설치하지 않은 SCS에 운전 신호·기동·고장이 걸렸는지 본다.
        if not scs_installed and ("scs" in self.signals or self.scs_start >= 0 or self.scs_fail >= 0):
            # An SCS command or failure requires an installed shutdown-cooling branch.
            raise ValueError("SCS operation requires an installed branch")
        # 정지 명령이 유효한 기동 명령 뒤에 오는지 확인한다.
        if self.scs_stop >= 0 and not 0 <= self.scs_start < self.scs_stop:
            # 기동보다 앞선 정지 시각을 거른다.
            raise ValueError("SCS stop must be after SCS start")
        # 공기 치환에 필요한 파단 신호와 공기 물성 모형이 있는지 본다.
        if self.air_threshold and ("break" not in self.signals or "air" not in self.gases):
            # 감압과 기체 변경을 함께 계산할 입력이 필요하다.
            raise ValueError("Air replacement requires a break signal and an air gas card")
        # 폐루프에서 계산할 압력을 시간표로도 강제하는지 확인한다.
        if ((self.closed and "pressure" in self.signals)
                # Check for circulator, SG or SCS events outside the open-core domain.
                or (not self.closed and (self.trip >= 0 or self.sg_isolation >= 0 or self.scs_start >= 0
                                         # 안전밸브나 파단처럼 계통 전체 재고를 쓰는 사건도 검사한다.
                                         or self.use_relief or {"break", "scs"} & self.signals.keys()))):
            # 해당 영역의 질량·압력 경계와 맞지 않는 사건 조합을 거른다.
            raise ValueError("An open core prescribes pressure and flow. Break, SG, SCS and relief require a loop")
        # 기본 설정에서는 대표압력만 보관한다.
        self.nodal_pressure = None
        # 추가로 면 압력강하를 이용해 셀 절대압을 복원할지 확인한다.
        if self.case.get("nodal_pressure", False):
            # Nodal pressure recovery assumes a closed loop with prescribed primary flow.
            if (not self.closed or self.trip >= 0 or self.check_valve or scs_installed
                    or (stagnant == "state" and self.geometry.stagnant)):
                # 정체 셀이나 가변 펌프·밸브가 포함된 구성은 이 복원 모형의 범위 밖이다.
                raise ValueError("Nodal pressure requires a prescribed loop flow and comparison-only stagnant volumes")
            # 세분된 병렬 경로에 기준이 될 정격 노심 차압이 주어졌는지 확인한다.
            if (self.case.get("fuel_rings") or self.geometry.bypass_paths or self.case.get("parallel_core")) and loop.rated_plenum_drop is None:
                # 정격 공통 차압이 없으면 유로별 차압 복원을 시작할 수 없다.
                raise ValueError("Nodal pressure on resolved parallel channels requires their rated plenum drop")
            # 기준 플레넘부터 압력을 복원할 면 연결과 손실계수를 준비한다.
            self.nodal_pressure = NodalPressure(deck, loop)
        # 한 번 발생한 명령과 밸브 개폐 시각을 보관한다.
        self.events = {}
        # 안전밸브의 초기 상태는 닫힘이다.
        self.relief_active = False

        # 고체 셀의 이름·질량·재료·고정 열용량을 같은 순서로 쌓는다.
        solid_names, solid_mass, materials, capacities = [], [], [], []

        # 각 기기 모형이 자기 고체 셀을 전체 열수지에 등록하는 함수다.
        def solid(names, mass, material, *, constant_capacity=0.0):
            # 전체 온도 배열에서 기체 셀 다음에 고체 셀들을 이어 붙인다.
            # 질량·재료로 축열을 계산하거나, 덱에 주어진 열용량 [J/K]을 직접 쓴다.
            start, count = len(loop.names) + len(solid_names), len(names)
            # 결과에서 개별 고체 온도를 찾을 이름을 등록한다.
            solid_names.extend(names)
            # 재료 비열로 축열을 계산할 셀 질량 [kg]을 추가한다.
            solid_mass.extend(mass)
            # 한 재료를 여러 셀에 쓰는 경우에도 셀마다 재료를 대응시킨다.
            materials.extend(np.broadcast_to(material, (count,)))
            # 질량×비열 대신 또는 별도로 지정한 열용량 [J/K]을 셀에 배정한다.
            capacities.extend(np.broadcast_to(constant_capacity, (count,)))
            # 방금 등록한 셀들이 전체 온도 배열에서 차지할 번호를 돌려준다.
            return np.arange(start, start + count)

        # 노심·반사체·배럴·압력용기·RCCS의 열전달 경로를 구성한다.
        self.core = Core(deck, self.geometry, loop, self.solid_properties, self.case, solid)
        # 폐루프의 증기발생기를 같은 수력 셀과 고체 셀 등록 함수에 연결한다.
        self.sg = SteamGenerator(deck.one("sg"), loop, self.solid_properties, solid,
                                 # 케이스 설정에 따라 고정 냉각원 또는 관벽·잔류수 모형을 쓴다.
                                 model=self.case.get("sg_model", "SG-R"),
                                 # SG-R 옵션이면 각 구간의 잔류수 열용량 분포도 반영한다.
                                 retained_profile=self.case.get("sg_retained_profile", False)) if self.closed else None
        # 덱에서 선택한 덕트·헤드·연장 측벽의 열저장 셀을 구성한다.
        self.structures = tuple(structures(deck, loop, self.core, self.case, solid))
        # 구조물이 공유하는 상부 플레넘 복사 모형이 있으면 출력용으로 보관한다.
        self.plenum_radiation = next((part.enclosure for part in self.structures if part.enclosure is not None), None)
        # 용기 최고온도는 HS-07과 라이저 위·아래의 연장 측벽 강재를 모두 포함해 찾는다.
        self.rpv_cells = np.concatenate([self.core.vessel, *(part.cells.ravel() for part in self.structures
                                                              if part.rpv)])
        # 주순환기가 기체에 전달하는 열을 더할 유체 셀이다.
        self.pump_cell = loop.cells[node_id(pump["to"])][0] if self.closed else loop.inlet
        # 결과에서 순환기의 양쪽 포트 압력을 표시할 장치 번호다.
        self.main_pump_id = node_id(pump["from"])
        # 폐루프에서만 주순환기로 돌아오는 유체 셀이 있다.
        if self.closed:
            # 순환기 직전 귀환 경로의 마지막 접합을 찾는다.
            pump_return = self.geometry.junction_groups["pump_return"][-1]
            # 그 접합의 상류 끝 셀을 펌프 입구 밀도 계산에 쓴다.
            self.main_return_cell = loop.cells[str(self.geometry.junctions[pump_return]["from"])][-1]
        # 파단과 안전밸브 방출의 기본 위치·압력·정격 유량을 읽는다.
        release = deck.one("release")
        # 사례가 지정한 파단 위치가 있으면 기본 방출 노드를 대체한다.
        release_node = self.case.get("break_node", release["node"])
        # 배관이 어디서 터져도 안전밸브는 원래 설치한 위치에 남아 그곳의 기체를 방출한다.
        self.release_cells = np.array([loop.cells[node_id(n)][0] if self.closed else loop.outlet
                                       for n in (release_node, release["node"])])
        # 파단 실제 면적에 곱할 무차원 유출계수다.
        self.release_cd = number(self.case, "break_cd", default=release["cd"], strict=True)
        # 파단 외부의 배압 [Pa]이며 계통 압력과의 비가 방출량을 결정한다.
        self.release_back = number(self.case, "break_back_Pa", default=release["back_Pa"], strict=True)
        # 안전밸브 출구의 배압 [Pa]은 파단 배압과 별도로 둔다.
        self.relief_back = number(release, "relief_back_Pa", strict=True)
        # 안전밸브가 다시 닫히는 절대압은 배압보다 높아야 한다.
        self.relief_close = number(release, "close_Pa", minimum=self.relief_back, strict=True)
        # The relief valve opens at a higher pressure than its reseat pressure.
        self.relief_open = number(release, "open_Pa", minimum=self.relief_close, strict=True)
        # 안전밸브의 유효 면적 [m²]은 정격 방출량 [kg/s]을 개방 압력에서의 질량유속 [kg/(m²·s)]으로 나눈 값이다.
        flux = self.gas.mass_flux(self.relief_open, number(release, "ref_K", strict=True), self.relief_back)
        # 정격 방출량을 질량유속으로 나눠 안전밸브의 유효 면적 [m²]을 얻는다.
        self.relief_area = number(release, "rated_kg_s", strict=True) / flux
        # 유출계수와 공기 치환 압력이 입력된 방출 조건에 맞는지 검사한다.
        if self.release_cd > 1 or (self.air_threshold and self.air_threshold <= self.release_back):
            # 치환 압력이 배압 이하이거나 유출계수가 1을 넘는 입력을 거른다.
            raise ValueError("Invalid discharge coefficient or air replacement pressure")
        # 정지냉각 열교환기의 물측 경계와 전열 자료를 읽는다.
        scs = deck.one("scs")
        # 설치된 냉각기에 UA가 주어지면 역류형 열교환기를 구성한다.
        self.scs_cooler = WaterCooler(scs, loop) if "UA_W_K" in scs and scs_installed else None
        # 정지냉각 열교환기의 물 입구 온도 [K]다.
        self.scs_sink = number(scs, "water_K", strict=True)
        # 물측 유량×비열은 열용량률 [W/K]이다.
        # 상세 냉각기 모델이 없을 때에는 열교환기 유효도(기본 0.8)로 제거열을 계산한다.
        self.scs_water_cp = number(scs, "water_kg_s") * number(scs, "water_cp", strict=True)
        # 상세 열교환기 대신 사용할 때의 정격 열교환 유효도다.
        self.scs_efficiency = number(scs, "effectiveness", default=0.8, strict=True)
        # 단순 유효도 모형이 허용하는 상한을 확인한다.
        if self.scs_efficiency >= 1:
            # 유효도가 1 이상이면 이 모형의 직렬 셀 열전달식을 쓸 수 없다.
            raise ValueError("SCS effectiveness must be below one")

        # 기체와 고체를 합한 온도 미지수의 개수다.
        self.size = len(loop.names) + len(solid_names)
        # 같은 배열 순서로 결과 열에 사용할 온도 이름을 만든다.
        self.state_names = tuple("T_K." + name for name in (*loop.names, *solid_names))
        # 저장에너지와 물성 출력에서 사용할 셀별 고체 재료다.
        self.solid_materials = tuple(materials)
        # 온도 배열 앞쪽 구간을 기체 셀에 배정한다.
        self.gas_cells = slice(0, len(loop.names))
        # 그 뒤 구간은 앞에서 등록한 고체 셀들이다.
        self.solid_cells = slice(len(loop.names), self.size)
        # 질량·재료·고정 용량으로 고체의 비열 적분표를 준비한다.
        self.solid_storage = SolidStorage(self.solid_properties, solid_mass, materials, capacities)
        # 시간 적분 때 각 셀의 축열항을 더할 행렬 대각 위치다.
        self.diagonal = np.arange(self.size)
        # 정상상태 반복은 모든 온도를 유체 입구 온도로 둔 상태에서 시작한다.
        self.temperature = np.full(self.size, loop.inlet_temperature)
        # 정체 체적의 벽이 유지하는 지정 온도 [K]다.
        self.stagnant_T = number(plant, "stagnant_K", strict=True)
        # 계산 영역에 실제 들어간 정체 공간의 셀 번호만 고른다.
        self.stagnant_cells = np.array([loop.cells[node][0] for node in self.geometry.stagnant
                                        if node in loop.cells], dtype=int)
        # Sum the stagnant volumes excluded from the state vector for the comparison inventory.
        self.stagnant_comparison_volume = sum(self.geometry.cells[node]["volume"].sum()
                                              for node in self.geometry.stagnant if node not in loop.cells)
        # 정체 셀로 들어가는 면을 찾아 이후 질량·엔탈피 교환을 추적한다.
        self.stagnant_edges = np.flatnonzero(np.isin(loop.right, self.stagnant_cells))
        # 정상상태를 풀기 전부터 정체 셀에는 지정 온도를 적용한다.
        self.temperature[self.stagnant_cells] = self.stagnant_T
        # 노심 입구 총유량을 집계할 상부 플레넘의 분기 면들이다.
        self.core_feeds = loop.core_feed_edges
        # 정격 초기 상태를 시간 0초로 둔다.
        self.t = 0.0
        # 주루프 유량을 정격 질량유량 [kg/s]에서 시작한다.
        self.flow = loop.rated_flow
        # 정상상태 물성을 평가할 초기 대표압력 [Pa]이다.
        self.pressure = self.initial_pressure
        # Use the primary inlet temperature for backflow until the rated outlet temperature is known.
        self.outlet_backflow_K = loop.inlet_temperature
        # 사고 직전에는 이미 정격 출력으로 운전 중이다. 열이 들어오는 만큼 빠져나가는 온도 분포부터 구한다.
        self._steady()
        # 이후 출구에서 유입될 때는 수렴한 정격 출구온도를 쓴다.
        self.outlet_backflow_K = float(self.temperature[loop.outlet])
        # 정격 온도장에서 헬륨의 밀도와 점도를 다시 평가한다.
        fluid = self._fluid()
        # 그 물성에서 목표 정격 압력손실을 맞추도록 국부손실을 보정한다.
        loop.calibrate_losses(fluid["rho"], fluid["mu"])
        # 완전 개방된 MLSV의 국부손실은 이미 덱의 구간 손실에 포함된다.
        # Reuse the open-valve loss section when calculating the pressure drop that sets the valve opening.
        section = devices["350"].get("open_loss_section") if self.mlsv else None
        # 밸브 차압 계산에 다시 참조할 완전 개방 구간의 국부손실 계수다.
        self.mlsv_open_form = loop.loss_sections[section][1] if section else 0.
        # 정격 온도장에서 V/T에 비례하는 셀별 기체 질량 몫을 구한다.
        self.mass_fraction = self._eos_fraction(self.temperature)
        # 정격 절대압을 압력/질량 비로 나누어 초기 총재고 [kg]를 구한다.
        self.mass = self.initial_pressure / self.pressure_factor()
        # 후속 질량수지의 기준점으로 정격 재고를 저장한다.
        self.initial_mass = self.mass
        # 후속 에너지수지의 기준은 정격 기체와 고체의 총 저장에너지 [J]다.
        self.initial_energy = self.energy()
        # 순환기 성능곡선의 밀도비에서 분모가 될 정격 입구 밀도다.
        self.circulator_rho = fluid["rho"][self.main_return_cell] if self.closed else None
        # 병렬 유로를 따로 풀지 않는 사례를 기본으로 둔다.
        self.parallel_core = None
        # 세부 우회유로 또는 병렬 노심 모형이 있으면 유로별 운동량식이 필요하다.
        if self.geometry.bypass_paths or self.case.get("parallel_core", False):
            # 정격 유량 분배에 맞는 채널별 관성과 국부손실을 준비한다.
            self.parallel_core = ParallelCore(loop, fluid["rho"], fluid["mu"], recover_pressure=bool(self.nodal_pressure))
        # 첫 과도 스텝에서 사용할 직전 유로 유량을 정격 해에서 가져온다.
        self.core_flow = self.last_step.core_flow if self.nodal_pressure else loop.rated_core_flow.copy()
        # With nodal pressures, obtain the rated pump pressure rise from the difference between its two port pressures.
        if self.nodal_pressure:
            # 정격 상태에서 복원한 펌프 입·출구 절대압을 구한다.
            _, pump_in, pump_out = self._nodal_pressures(fluid)
            # 펌프가 높인 압력은 출구 절대압에서 입구 절대압을 뺀 값이다.
            self.rated_head = pump_out - pump_in
        # 대표압력 모형에서는 전체 루프 운동량수지로 정격 펌프 차압을 구한다.
        else:
            # 정격에서는 유량이 일정하므로 순환기 차압 [Pa]과 부력의 합이 분포마찰·국부손실의 합과 균형을 이룬다.
            self.rated_head = sum(loop.loss(self.flow, fluid["rho"], fluid["mu"])) - loop.buoyancy(fluid["rho"])
        # 경계로 오간 순질량·순에너지와 누적 방출질량을 0에서 적분한다.
        self.net_mass = self.net_energy = self.vented = 0.0
        # 공기 치환에 따른 재고·에너지 변화는 경계 방출과 별도로 기록한다.
        self.replacement_mass = self.replacement_energy = 0.0
        # 질량·에너지 수지의 가장 큰 스텝 오차를 추적할 초깃값이다.
        self.max_cell_mass_error = self.max_step_energy_error = 0.0
        # 시간 적분 통계에 사용할 재시도 횟수를 초기화한다.
        self.step_retries = 0
        # 첫 실제 dt가 곧바로 최소값이 되도록 무한대에서 시작한다.
        self.min_dt = np.inf
        # 최대 간격은 첫 양의 dt가 들어오면 갱신된다.
        self.max_dt = 0.
        # 아직 진행한 시간 스텝이 없음을 표시한다.
        self.last_dt = None
        # 연료 컴팩트는 먼저 풀기 때문에 나머지 셀만 냉각재 열수지에 남긴다.
        self.energy_cells = np.setdiff1d(self.diagonal, self.core.fuel_cells)
        self.energy_system = EnergySystem(self.size, self.energy_cells, linear_solver)
        # 완료한 과도 스텝의 수는 정격 초기점에서 0이다.
        self.steps = 0
        # 각 관측량의 극값과 발생 시각을 보관할 표다.
        self.peaks = {}
        # 기체 종류별로 온도·압력 범위와 물성 범위 이탈을 집계한다.
        self.fluid_ranges = {}
        # 시간 0초에 예정된 트립·스크램·격리도 사건으로 처리한다.
        self._handle_events()
        # 시각 0의 관측값과 극값을 시간 이력의 첫 점으로 기록한다.
        self._record()

    def pressure_factor(self):
        """Circuit pressure per kg of a uniform-pressure ideal gas, p = M R / sum(V_i / T_i)."""
        return self._pressure_factor(self.temperature)

    def _pressure_factor(self, temperature):
        # p가 같은 모든 셀의 질량 pV/(RT)를 합해 풀면 p/M = R/Σ(V/T)이다.
        # 여기에 계통 전체 기체 질량 [kg]을 곱하면 압력 [Pa]이 된다.
        return self.gas.r / float(np.sum(self.loop.volume / temperature[self.gas_cells]))

    def _eos_fraction(self, temperature):
        """Cell shares of the gas inventory at one pressure, m_i proportional to V_i / T_i."""
        # 압력이 같으면 같은 부피에도 차가운 쪽에 기체가 더 많이 들어간다. 각 셀의 몫을 더하면 1이다.
        shares = self.loop.volume / temperature[self.gas_cells]
        return shares / shares.sum()

    def energy(self):
        gas_temperature = self.temperature[self.gas_cells]
        # 셀이 저장하는 기체 에너지는 내부에너지 u = h − RT로 센다.
        # 각 셀의 m·u [J]에 고체의 저장에너지를 더한다.
        u = self.gas.enthalpy(self.pressure, gas_temperature) - self.gas.r * gas_temperature
        return float(self.mass * (self.mass_fraction @ u) + self.solid_storage.energy(
            self.temperature[self.solid_cells]).sum())

    def _fluid(self):
        return self.gas.state(self._gas_pressures(), self.temperature[self.gas_cells])

    def _gas_pressures(self):
        # 물성에는 계통 대표압력을 쓴다.
        # nodal_pressure 옵션에서 복원한 셀별 압력은 별도 관측값으로 기록한다.
        return self.pressure

    def _assemble(self, step, storage, state, *, block_heat=None):
        # 이번 스텝의 셀 번호와 수송면 연결은 기존 루프의 것을 쓴다.
        loop = self.loop
        # 모든 기체·고체 셀에 대해 비어 있는 열수지 행렬과 우변을 만든다.
        heat = Heat(self.size)
        # After a trip, hold the pump-face flow at the momentum solution if the main-loop valve is modeled.
        fixed_pump = self.mlsv is not None and 0 <= self.trip <= self.t
        # 셀의 질량 축적률과 외부 방출량까지 만족하는 면 유량을 먼저 정한다.
        # 이 면 유량이 엔탈피 수송과 벽면 대류 계산의 출발점이다.
        faces, boundary_out = loop.faces(step.flow, step.scs, storage, self.release_cells, step.releases,
                                         step.core_flow, fixed_pump=fixed_pump)
        # 열전달 물성에 사용할 현재 계통 절대압 [Pa]이다.
        pressure = self.pressure
        # 각 셀로 들어오고 나가는 면 유량에서 대류에 쓸 대표 유량을 구한다.
        cell_flow = loop.cell_flow(faces, step.flow, boundary_out)
        # 출구가 정압 저장소와 연결된 경우의 질량 교환을 계산한다.
        if self.fixed_outlet_pressure:
            # 용기 출구의 정압 경계가 공급하거나 받아야 할 유량은 전체 질량수지의 잔차다.
            # 양수는 계통 밖으로 나가는 방향이다.
            boundary_out = -float(storage.sum()) - step.release
            # Add half the boundary flow magnitude because the cell throughflow is the mean of its inflow and outflow.
            cell_flow[loop.outlet] += abs(boundary_out) / 2
        # 주순환기와 SG는 폐루프 영역에 포함된다.
        if self.closed:
            # 주순환기 발열 [W]을 펌프 출구 기체 셀의 열원에 더한다.
            heat.rhs[self.pump_cell] += step.pump
            # 주유량비와 격리 상태에 맞는 SG 열교환을 행렬에 넣는다.
            self.sg.add_heat(heat, abs(step.flow) / loop.rated_flow, step.isolated, self.fixed_sg)
        # Evaluate film coefficients and conductivities at the current cell temperatures.
        old = self.temperature
        # 상세 물측 냉각기를 쓰는 경우만 셀별 컨덕턴스를 넘긴다.
        water_ua = None
        # 이 회로에 정지냉각 열교환기 셀이 설치됐는지 찾는다.
        if self.geometry.scs_node in loop.cells:
            # 정지냉각 열교환기를 따라 놓인 1차측 기체 셀들이다.
            cells = loop.cells[self.geometry.scs_node]
            # 모든 관의 전열면적 합 [m²]을 셀들에 배분한다.
            area = self.geometry.scs_area
            # The shutdown cooler inlet connects to the core outlet plenum.
            parent = loop.outlet
            # 정지냉각 분기는 순환이 멈춘 동안에도 기체를 통해 열이 전도된다.
            # kA/L [W/K]로 인접한 기체 셀을 잇는다.
            ua = state["k"][parent] * loop.area[cells[0]] / loop.length[cells[0]]
            # 플레넘과 열교환기 첫 셀 사이의 기체 전도를 연결한다.
            heat.link(parent, cells[0], ua)
            # 열교환기 안의 이웃 기체 셀들도 같은 축방향 전도 경로로 잇는다.
            heat.link(cells[:-1], cells[1:], ua)
            # 정지냉각 펌프 발열은 용기 입구로 돌아온 기체에 더한다.
            heat.rhs[loop.inlet] += step.scs_pump_heat
            # 물측 온도를 구간별로 계산할 수 있는 냉각기인지 본다.
            if self.scs_cooler:
                # 기체와 반대 방향으로 흐르는 물의 열교환을 조립하고 셀별 계수를 받는다.
                water_ua = self.scs_cooler.add_heat(heat, step.scs)
            # 단순 유효도 모형에서는 SCS 유량이 있을 때 냉각을 계산한다.
            elif step.scs > 0:
                # 기체 질량유량에 구간 평균 정압비열을 곱해 1차측 열용량률 [W/K]을 구한다.
                gas_capacity = step.scs * float(state["cp"][cells].mean())
                # Gas-side effectiveness is ε C_min/C_gas, with C_min the smaller of the two heat capacity rates.
                effective = self.scs_efficiency * min(1.0, self.scs_water_cp / gas_capacity)
                # 물측으로 보낼 수 있는 열이 있을 때에만 냉각원과 연결한다.
                if effective > 0:
                    # Choose a per-cell conductance that reproduces the effectiveness of the whole cooler.
                    # The remaining temperature-difference fractions across all cells must multiply to 1 − effective.
                    ua = gas_capacity * ((1 - effective) ** (-1 / len(cells)) - 1)
                    # 각 구간의 기체 유량과 지정 냉각원 온도로 대류 막계수를 구한다.
                    h = self.core.convection.coefficient(state, cell_flow, cells,
                                                         np.full(len(cells), self.scs_sink))
                    # 전체 관 면적을 구간 길이 비로 나눈 뒤 h를 곱해 막의 UA를 구한다.
                    film = h * area * loop.length[cells] / loop.length[cells].sum()
                    # 유효도에서 얻은 저항과 막 저항을 직렬로 더해 물측 냉각원에 연결한다.
                    heat.sink(cells, 1 / (1 / ua + 1 / film), self.scs_sink, "scs")
        # 과도계산이면 앞 스텝의 RCCS 공기유량을 자연순환 보정의 기준으로 쓴다.
        air_flow = self.rates["rccs_air_kg_s"] if block_heat is not None else None
        # 노심 전도·대류·복사와 용기에서 RCCS로 가는 열전달을 추가한다.
        exchanged = self.core.add_heat(heat, old, step.power, state, cell_flow, self.gas, pressure,
                                       block_heat=block_heat, air_flow=air_flow)
        # 덕트·헤드·용기 측벽마다 벽 내부 전도와 주변 유체·패널 사이의 열교환을 같은 열수지 행렬에 더한다.
        for structure in self.structures:
            # 각 구조물의 층간 전도와 경계 열교환을 같은 행렬에 누적한다.
            structure.add_heat(heat, old, state, cell_flow, self.gas, pressure)
        # 열수지와 함께 엔탈피 수송·제거열 진단에 필요한 유량과 계수를 돌려준다.
        return heat, faces, boundary_out, cell_flow, exchanged, water_ua

    def _transport(self, heat, step, faces, bound_out, slope, intercept):
        h_in = self.gas.enthalpy(self.pressure, self.loop.inlet_temperature)
        self.loop.transport(heat, faces, step.flow, bound_out, slope, intercept, h_in,
                            self.release_cells, step.releases)
        if self.fixed_outlet_pressure:
            outlet = self.loop.outlet
            # 정압 출구에서 나가면 출구 셀의 엔탈피를, 역유입되면 정격 출구 온도로 정해 둔 경계 엔탈피를 쓴다.
            if bound_out >= 0:
                heat.matrix[outlet, outlet] += bound_out * slope[outlet]
                heat.rhs[outlet] -= bound_out * intercept[outlet]
            else:
                heat.rhs[outlet] -= bound_out * self.gas.enthalpy(self.pressure, self.outlet_backflow_K)

    def _solve_heat(self, heat, *, transient=False):
        # 온도가 고정된 정체 셀의 기여분은 우변으로 옮긴 뒤 그 행에 T = stagnant_T를 둔다.
        # 각 행을 대각항으로 나눠 계수의 크기 차이를 줄인다.
        cells = self.stagnant_cells
        heat.rhs -= heat.matrix[:, cells].sum(axis=1) * self.stagnant_T
        heat.matrix[:, cells] = 0.0
        heat.matrix[cells, :] = 0.0
        heat.matrix[cells, cells] = 1.0
        heat.rhs[cells] = self.stagnant_T
        # 정격 초기화에는 항상 연료를 포함한 기존 전체 행렬을 사용한다.
        if transient:
            return self.energy_system.solve(heat.matrix, heat.rhs)
        diagonal = heat.matrix.diagonal()
        if np.any(diagonal <= 0) or not np.all(np.isfinite(diagonal)):
            raise FloatingPointError("Invalid diagonal in the heat balance")
        return np.linalg.solve(heat.matrix / diagonal[:, None], heat.rhs / diagonal)

    def _rates(self, step, assembled):
        # 방금 푼 열수지와 그때 사용한 유량·열교환 자료를 꺼낸다.
        heat, faces, bound_out, cell_flow, exchanged, water_ua = assembled
        # 면 유량은 접합부 관측값과 셀 질량수지에 쓴다.
        self.face_flow = faces
        # 기기 개도·회전수·유량 등 다음 스텝의 초기 상태를 보관한다.
        self.last_step = step
        # 셀 대표 유량은 대류·레이놀즈수 진단에 쓴다.
        self.cell_flow = cell_flow
        # Sum UA × ΔT to obtain the heat removal rate at each cooling boundary [W].
        removed = heat.removals(self.temperature)
        # 우선 단순 냉각 경계에서 집계한 SCS 값을 가져온다.
        scs_removed = removed.get("scs", 0.0)
        # 물측 구간 모델이 없는 사례에는 물 출구온도 항목이 없다.
        self.scs_water_out = ()
        # 물을 별도 계산하는 상세 냉각기이면 물측 엔탈피 증가를 사용한다.
        if self.scs_cooler:
            # 1차측 기체 온도와 셀별 계수로 물이 각 구간을 떠나는 온도를 복원한다.
            self.scs_water_out = self.scs_cooler.outlets(self.temperature, water_ua)
            # 물측 출구는 헬륨 첫 셀 쪽에 있다.
            # 정지냉각 제거열 [W]은 물의 열용량률 [W/K]에 물의 출구−입구 온도차를 곱한 값이다.
            scs_removed = self.scs_cooler.capacity * (self.scs_water_out[0] - self.scs_cooler.inlet)
        # 개방 출구에서 나가면 출구 셀 온도, 역유입이면 지정 유입 온도를 쓴다.
        t_out = self.temperature[self.loop.outlet] if bound_out >= 0 else self.loop.inlet_temperature
        # For the open-core domain, calculate net enthalpy flow through the inlet and outlet.
        boundary_heat = 0.0 if self.closed else (
            # 용기 입구로 들어오는 ṁh [W]를 더한다.
            step.flow * self.gas.enthalpy(self.pressure, self.loop.inlet_temperature)
            # 출구의 부호 있는 ṁh를 빼서 역유입도 같은 수지에 포함한다.
            - bound_out * self.gas.enthalpy(self.pressure, t_out))
        # A closed loop with a fixed-pressure outlet can exchange enthalpy with the external reservoir.
        if self.fixed_outlet_pressure:
            # Use the upwind temperature to evaluate enthalpy at the boundary.
            donor = self.temperature[self.loop.outlet] if bound_out >= 0 else self.outlet_backflow_K
            # Boundary mass flow is positive outward. Multiply by −h so energy entering the system is positive.
            boundary_heat = -bound_out * self.gas.enthalpy(self.pressure, donor)
        # 정체 셀에 질량이 드나들면 내부에너지와 운반되는 엔탈피가 달라진다.
        # 지정 온도를 유지하려고 벽이 주고받는 열을 그 차이로 계산한다.
        breathing = faces[self.stagnant_edges]
        # 각 정체 공간에 연결된 이웃 유체 셀의 온도다.
        t_neighbour = self.temperature[self.loop.left[self.stagnant_edges]]
        # 정체 공간으로 들어오면 이웃 온도, 나가면 정체 온도의 엔탈피를 운반한다.
        h_up = self.gas.enthalpy(self.pressure, np.where(breathing >= 0, t_neighbour, self.stagnant_T))
        # 정체 셀에 저장되는 단위질량당 에너지는 h − RT다.
        u_stagnant = self.gas.enthalpy(self.pressure, self.stagnant_T) - self.gas.r * self.stagnant_T
        # Sum the wall heat transfer rates needed to hold all stagnant volumes at their prescribed temperature.
        wall_heat = float(np.sum(breathing * (u_stagnant - h_up)))
        # RCCS 공기 열용량률 [W/K]을 출구온도 계산을 위해 꺼낸다.
        air_capacity = exchanged["rccs_air_capacity"]
        # 내부 계산에만 쓴 열용량률을 다른 출력 항목에서 제외한다.
        exchanged = {k: v for k, v in exchanged.items() if k != "rccs_air_capacity"}
        # 공기 자연순환 모형이면 방열량으로 출구 공기온도를 구한다.
        if self.core.rccs_air:
            # 입구 외기 온도에 제거열/(ṁcp)를 더한다. 무유량이면 온도 상승은 0으로 둔다.
            exchanged["rccs_air_out_K"] = self.core.ambient + (removed["rccs"] / air_capacity if air_capacity else 0.0)
        # 계통 열수지에 더할 노심·주순환기·정지냉각 펌프의 발열률을 모은다.
        self.rates = dict(power_W=step.power, pump_W=step.pump, scs_pump_W=step.scs_pump_heat,
                          # 증기발생기·RCCS·정지냉각기의 제거열을 각각 W로 기록한다.
                          sg_W=removed.get("sg", 0.0), rccs_W=removed["rccs"], scs_W=scs_removed,
                          # 파단과 안전밸브 각각의 방출량에 그 위치의 엔탈피를 곱해 합한다.
                          vent_W=float(np.dot(step.releases, self.gas.enthalpy(self.pressure, self.temperature[self.release_cells]))),
                          # Record boundary energy flow, stagnant-wall heat transfer and total discharge mass flow.
                          boundary_W=boundary_heat, stagnant_wall_W=wall_heat, vent_kg_s=step.release,
                          # 파단과 안전밸브의 방출유량은 별도 항목으로도 남긴다.
                          break_kg_s=step.releases[0], relief_kg_s=step.releases[1],
                          # 주유량과 실제 노심 입구 면 유량 합을 각각 기록한다.
                          primary_flow_kg_s=step.flow, core_flow_kg_s=float(faces[self.core_feeds].sum()),
                          # 정지냉각 분기 유량과 노심에서 구한 열교환 진단값을 덧붙인다.
                          scs_flow_kg_s=step.scs, **exchanged)
        # If plenum radiation is enabled, record the net radiative heat transfer rates for the enclosure surfaces.
        if self.plenum_radiation is not None:
            # 현재 온도에서 노심 상면·천장·측벽 사이의 교환량을 받는다.
            self.rates.update(self.plenum_radiation.rates(self.temperature))
        # 정압 저장소가 연결된 사례에서만 경계 교환량이 있다.
        if self.fixed_outlet_pressure:
            # 출구 경계에서 오간 질량유량 [kg/s]을 부호와 함께 남긴다.
            self.rates["outlet_exchange_kg_s"] = bound_out

    def _steady(self):
        """Balance heat at the rated point and match the SG outlet temperature."""
        # 정격에서는 기체 질량의 시간 변화를 풀지 않아 Step의 mass에 0을 둔다.
        # 실제 초기 재고는 수렴한 온도와 정격 압력으로 구한다.
        step = Step(self.flow, 0.0, self.rated_power, self.rated_pump_heat, 0.0)
        # 정상상태의 각 유체 셀은 질량 축적률 [kg/s]이 0이다.
        storage = np.zeros(len(self.loop.names))
        # 정격 반복 전체에서 대표압력을 지정값으로 유지한다.
        pressure = self.pressure
        # 정격 온도를 가정해 물성·유로별 유량·열수지를 다시 풀고 SG 출구 조건을 맞춘다.
        # 140은 이 정상상태 반복의 최대 횟수다.
        for _ in range(140):
            # 이번 추정 온도장에서 기체 셀 온도만 가져온다.
            temperature = self.temperature[self.gas_cells]
            # 그 온도와 정격 압력에서 셀별 헬륨 물성을 다시 계산한다.
            state = self.gas.state(pressure, temperature)
            # When a core pressure drop is prescribed, recompute bypass flow with gas properties at the current temperatures.
            if self.loop.rated_plenum_drop is not None:
                # 계산한 우회유량을 빼고 남은 정격 유량을 연료 유로에 배분한다.
                step = replace(step, core_flow=self.loop.heated_rated_flows(state))
            # 평균·고온 유로 압력 복원 모형에 해당하는 경우다.
            elif self.nodal_pressure:
                # 두 유로의 플레넘 차압이 같아지는 정격 유량 분배를 구한다.
                step = replace(step, core_flow=self.nodal_pressure.channel_flow(self.flow, state["rho"], state["mu"]))
            # 갱신한 물성·유량을 사용해 고체와 유체의 열교환을 조립한다.
            assembled = self._assemble(step, storage, state)
            # 그 결과에서 열수지, 면 유량, 외부 출구 유량을 꺼낸다.
            heat, faces, out = assembled[:3]
            # 정격 헬륨의 h = cp·T를 사용해 면을 지나는 엔탈피를 더한다.
            self._transport(heat, step, faces, out, state["cp"], np.zeros(len(storage)))
            # 이번 계수로 모든 셀의 정격 온도를 한 번 푼다.
            updated = self._solve_heat(heat)
            # 직전 추정값과의 최대 온도차 [K]를 수렴 지표로 삼는다.
            change = np.max(abs(updated - self.temperature))
            # Apply under-relaxation with a factor of 0.5 to the temperature update to damp oscillations.
            # Apply the same relaxation factor to the SG overall heat transfer coefficient U.
            self.temperature = (self.temperature + updated) / 2
            # SG가 있는 경우 정격 출구온도 조건까지 만족해야 한다.
            if self.sg:
                # SG 입구 온도와 헬륨 열용량률로 목표 출구를 재현할 U를 역산한다.
                calibrated = self.sg.calibrated_u(self.flow * state["cp"][self.sg.inlet], updated[self.sg.inlet])
                # U의 상대 변화 10⁻¹⁰와 최대 온도 변화 10⁻⁷ K는 정상상태 수렴 판정값이다.
                if abs(calibrated / self.sg.overall_u - 1) > 1e-10:
                    # U를 한 번에 바꾸지 않고 이전 값과 새 값의 중간까지 갱신한다.
                    self.sg.overall_u = (self.sg.overall_u + calibrated) / 2
                    # 새 U가 바꾼 열수지를 다시 풀기 위해 다음 반복으로 간다.
                    continue
            # 모든 셀의 최대 온도 변화가 허용치 안인지 확인한다.
            if change < 1e-7:
                # 수렴하면 이번에 푼 온도장을 정격 초기값으로 채택한다.
                self.temperature = updated
                # 차압 기준으로 재계산한 유로 분배도 함께 확정해야 한다.
                if self.loop.rated_plenum_drop is not None:
                    # Update the rated primary and shared SCS flow fractions from the converged channel flows.
                    self.loop.set_vessel_rated_flows(step.core_flow)
                # 정격 초기점에서 면 유량과 각 열제거율을 계산해 보관한다.
                self._rates(step, assembled)
                # 정격 온도와 유량이 확정되어 과도계산으로 넘어갈 수 있다.
                return
        # Report failure if the rated thermal balance or the SG outlet condition is still outside tolerance.
        raise ValueError("Rated thermal balance failed to converge")

    def _input(self, name, end, default, *, origin=0.0):
        signal = self.signals.get(name)
        return default if signal is None else signal.at(end - origin, start=self.t - origin)

    def _vent(self, end, factor, dt):
        # s3-air는 헬륨 방출 뒤 건조공기로 치환하는 검산이다. 치환 뒤 파단을 통한 기체 교환은 끝난다.
        break_area = self._input("break", end, 0.0) * self.release_cd if self.gas.name == "helium" else 0.0
        relief_area = self.relief_area if self.relief_active else 0.0
        if not (break_area or relief_area):
            return self.mass, (0.0, 0.0)
        return outlet_discharge(self.mass, factor, self.gas, self.temperature[self.release_cells],
                                (break_area, relief_area), (self.release_back, self.relief_back), dt)

    def _power_step(self, end):
        # 정지 명령 뒤에도 연료는 열을 낸다. 정지 후 출력표의 0초는 원자로 정지 신호가 발생한 시각이다.
        power_fraction = self._input("power", end, 1.0)
        if 0 <= self.scram <= self.t:
            power_fraction = self._input("shutdown", end, 1.0, origin=self.scram)
        return self.rated_power * power_fraction

    def _flow_step(self, end, dt, power, pressure_factor, state):
        # Scale the scheduled flow fraction by the rated primary mass flow [kg/s].
        flow = self._input("flow", end, 1.0) * self.loop.rated_flow
        # 트립이나 감속 조건이 없을 때 회전수의 정격 비는 1이다.
        speed = 1.0
        # 펌프 차압은 아래에서 선택한 유동 모형이 결정한다.
        head = None
        # 동작 명령 이전의 밸브 개도에서 다음 상태를 계산한다.
        mlsv_opening = self.last_step.mlsv_opening
        # 유로 압력손실과 부력 계산에 필요한 밀도·점도를 꺼낸다.
        density, mu = state["rho"], state["mu"]
        # 유동 방향과 무관한 주유량 크기를 정격 대비 비율로 환산한다.
        ratio = abs(flow) / self.loop.rated_flow
        # 지정 유량 운전에서 주순환기 발열을 추정하는 모델식이다.
        # SG-0은 정격 유량비의 세제곱, 그 외에는 유량비에 비례시킨다.
        pump = self.rated_pump_heat * (ratio**3 if self.sg and self.sg.model == "SG-0" else ratio)
        # 정지냉각이 고장 나면 기동 명령이 있어도 강제로 돌릴 유량은 0이다. 분기 안의 헬륨과 금속은 그대로 열을 저장한다.
        scs_open = (0 <= self.scs_start <= self.t and not 0 <= self.scs_stop <= self.t
                    and not 0 <= self.scs_fail <= self.t)
        # 정지냉각을 운전할 때는 시간표의 절대 질량유량 [kg/s]을 읽는다.
        scs = self._input("scs", end, 0.0) if scs_open else 0.0
        # 스텝 시작 시점에 이미 주순환기가 트립했는지 확인한다.
        if 0 <= self.trip <= self.t:
            # After the circulator trips, use the coastdown model to calculate the remaining flow.
            # A case such as S1 with a prescribed flow history takes its flow directly from the signal.
            flow, speed, head, pump, mlsv_opening = self._coastdown(end, dt, density, mu, scs)
        # 트립 이전 유량 지정형 폐루프에서는 필요한 펌프 차압을 산출한다.
        elif self.closed and not self.nodal_pressure:
            # 지정 유량을 유지하는 데 필요한 차압은 손실에서 부력 구동압을 뺀 값이다.
            # Add the inertial pressure drop required to accelerate or decelerate the gas.
            head = (sum(self.loop.loss(flow, density, mu)) - self.loop.buoyancy(density)
                    + self.loop.inertia * (flow - self.flow) / dt)
        # SCS 운전 명령과 직전 개도에서 작동 시간에 맞춰 분기 밸브를 이동시킨다.
        slsv_opening = self.slsv.advance(self.last_step.slsv_opening, float(scs_open), dt) if self.slsv else 0.0
        # 정지냉각 펌프 발열은 정격 유량비의 세제곱에 비례한다고 둔다.
        # 노심을 지나는 총유량에는 주루프와 정지냉각 유량이 모두 들어간다.
        scs_heat = self.scs_rated_heat * (scs / self.scs_rated_flow)**3
        # 유로별 운동량을 풀지 않으면 이후 루프가 기본 분배 비율을 쓴다.
        core_flow = None
        # 노심을 독립적인 병렬 유로들로 푸는지 확인한다.
        if self.parallel_core:
            # Advance the parallel-path momentum balances with the combined primary and SCS flow as their total.
            core_flow = self.parallel_core.advance(self.core_flow, flow + scs, dt, density, mu)
        # 두 연료 유로 차압으로 분배하는 사례는 해당 모형을 사용한다.
        elif self.nodal_pressure:
            # 직전 유로별 유량에서 손실 기울기를 평가해 새 분배를 구한다.
            core_flow = self.nodal_pressure.channel_flow(flow, density, mu, previous=self.core_flow)
        # When circuit pressure follows the gas inventory, subtract discharged gas from the mass balance.
        if self.closed and not self.fixed_outlet_pressure:
            # 파단·안전밸브를 함께 고려한 잔류 질량과 두 방출유량을 얻는다.
            mass, releases = self._vent(end, pressure_factor, dt)
        # For prescribed pressure, calculate the gas mass that gives that pressure at the current temperatures.
        else:
            # 지정 압력을 단위질량당 압력 [Pa/kg]으로 나누어 계통 질량을 얻는다.
            mass = self._input("pressure", end, self.initial_pressure) / pressure_factor
            # 이 경계 모형에서는 파단·안전밸브의 방출유량을 0으로 둔다.
            releases = (0.0, 0.0)
        # Pass the updated flow, heat input and gas mass to the coolant energy balance.
        return Step(flow, scs, power, pump, mass, releases=releases,
                    isolated=0 <= self.sg_isolation <= self.t, core_flow=core_flow, speed=speed,
                    mlsv_opening=mlsv_opening, slsv_opening=slsv_opening, pump_head=head, scs_pump_heat=scs_heat)

    def _coastdown(self, end, dt, density, viscosity, scs):
        # 주유로의 관성·마찰·부력 자료는 현재 루프에서 읽는다.
        loop = self.loop
        # 각 셀과 접합부의 밀도·고도차로 자연순환 구동압 [Pa]을 구한다.
        buoyancy = loop.buoyancy(density)
        # 회전자 모형이 없거나 감속 시간상수를 지정하면 시간상수식을 쓴다.
        if self.circulator is None or self.case.get("coastdown_s") is not None:
            # 시간상수로 감속을 지정한 경우의 모델식이다.
            # 트립 후 시간상수 하나가 지나면 속도비는 1/2, 순환기 차압은 정격의 1/4이다.
            speed = 1 / (1 + (end - self.trip) / self.coastdown)
            # 시간상수식으로 얻은 속도비의 제곱에 정격 펌프 차압을 곱한다.
            head = self.rated_head * speed**2
            # 펌프 차압과 부력의 합에 대해 루프 운동량식을 풀어 새 유량을 얻는다.
            flow = loop.momentum(self.flow, dt, head + buoyancy, density, viscosity, self.check_valve)
            # Scale rated heating by head ratio × forward flow ratio. The valve stays fully open in this model.
            return flow, speed, head, self.rated_pump_heat * speed**2 * max(0.0, flow / loop.rated_flow), 1.0
        # 성능곡선과 회전자 관성을 가진 주순환기를 사용한다.
        pump = self.circulator
        # 펌프로 들어가는 귀환 기체의 현재 밀도다.
        inlet_density = density[self.main_return_cell]
        # 성능곡선에 적용할 현재 입구 밀도/정격 입구 밀도 비다.
        rho_ratio = inlet_density / self.circulator_rho
        # Use the previous speed ratio as the starting point for the rotor momentum update.
        old_speed = self.last_step.speed
        # 밸브 이동도 직전 스텝의 개도에서 시작한다.
        old = self.last_step.mlsv_opening
        # 밸브에 걸리는 압력차와 개폐 시간으로 이번 스텝의 개도를 구한다.
        opening = self.mlsv.opening_at_flow(old, dt, self.flow, inlet_density, self.mlsv_open_form) if self.mlsv else old
        # 유체 저항 토크로 한 스텝 감속한 회전속도 비를 구한다.
        speed = pump.coastdown(old_speed, self.flow, rho_ratio, dt)
        # Include the falling part of the pump head curve as an implicit flow resistance.
        # Freezing the entire head at the previous flow can make the computed flow alternate in sign.
        q_ratio = self.flow / (pump.flow * rho_ratio)
        # Keep only the nonpositive slope of the linearized pump head curve.
        slope = min(0., self.rated_head / pump.flow * (pump.c1 * speed - pump.c2 * abs(q_ratio)))
        # 이전 유량에서 같은 차압을 재현하도록 직선식의 절편을 정한다.
        intercept = pump.head(self.flow, speed, rho_ratio, self.rated_head) - slope * self.flow
        # SCS 유량이 바뀌면 공용 유로의 기체도 가속된다.
        # 그 관성 압력만큼 주루프를 구동하는 데 쓸 수 있는 차압이 달라진다.
        buoyancy -= loop.shared_inertia * (scs - self.last_step.scs) / dt
        # Evaluate valve resistance at the new opening and the local gas density.
        drag = self.mlsv.resistance(opening, inlet_density) if self.mlsv else 0.
        # 펌프 곡선의 기울기와 밸브 저항을 포함한 운동량식으로 새 주유량을 푼다.
        flow = loop.momentum(self.flow, dt, buoyancy + intercept, density, viscosity, self.check_valve and self.mlsv is None,
                             valve_drag=drag, pump_slope=slope, scs=scs)
        # 새 유량에서의 펌프 차압, 회전 에너지 감소에 따른 평균 축동력, 개도를 넘긴다.
        return flow, speed, intercept + slope * flow, pump.coastdown_power(old_speed, speed, dt), opening

    def _coolant_step(self, step, dt, state, capacity):
        # 기존 순차 해법은 스텝 시작 온도로 기체 질량 몫을 한 번만 평가한다.
        return self._coolant_at_fraction(step, dt, state, capacity, self._eos_fraction(self.temperature))

    def _coolant_at_fraction(self, step, dt, state, capacity, fraction):
        """Solve one heat balance for a trial gas distribution, without committing a step."""
        # 스텝 시작 온도장을 물성과 축열의 기준으로 삼는다.
        old = self.temperature
        # 그중 기체 부분만 골라 엔탈피·내부에너지를 계산한다.
        old_gas = old[self.gas_cells]
        # 직전에 저장한 질량 몫과 총질량으로 스텝 시작 셀 질량을 복원한다.
        old_mass = self.mass_fraction * self.mass
        # Multiply each cell's mass fraction by the updated total gas mass.
        new_mass = fraction * step.mass
        # 각 셀이 이 스텝에 받아야 하는 순질량 유입률 [kg/s]이다.
        storage = (new_mass - old_mass) / dt
        # 연료가 흑연에 넘긴 열과 셀 질량 축적률을 사용해 열수지를 조립한다.
        assembled = self._assemble(step, storage, state, block_heat=step.fuel.to_block)
        # Read the assembled energy balance and the face flows that carry enthalpy between cells.
        # 열제거율 진단은 heat.sinks만 읽으므로 행렬과 우변은 그대로 이어서 조립한다.
        heat, faces, bound_out = assembled[:3]
        # 스텝 시작점의 정압비열이 엔탈피 선형식의 기울기다.
        cp = state["cp"]
        # 각 셀의 실제 시작 엔탈피 [J/kg]로 선형식의 기준점을 잡는다.
        old_h = self.gas.enthalpy(self.pressure, old_gas)
        # 흐르는 기체가 운반하는 엔탈피는 h ≈ cp·T + intercept로 선형화한다.
        # 셀에 저장되는 에너지에는 정적비열 cv = cp − R를 쓴다.
        intercept = old_h - cp * old_gas
        # 면마다 상류 엔탈피를 운반하도록 열수지 행렬과 우변에 반영한다.
        self._transport(heat, step, faces, bound_out, cp, intercept)
        # 기체 축열에는 새 질량과 정적비열의 곱 m(cp−R) [J/K]을 쓴다.
        capacity[self.gas_cells] = new_mass * (cp - self.gas.r)
        # 같은 열이 들어와도 질량이나 비열이 클수록 덜 뜨거워진다.
        # 이전 온도에서 다음 온도로 바뀌며 각 셀에 축적되는 열을 열수지에 더한다.
        heat.matrix[self.diagonal, self.diagonal] += capacity / dt
        # 이전 온도에 해당하는 축열 항 C·T_old/dt를 우변에 놓는다.
        heat.rhs += capacity * old / dt
        # 셀 질량 자체가 바뀌며 생긴 내부에너지 변화율 u_old·Δm/dt도 수지에 넣는다.
        heat.rhs[self.gas_cells] -= storage * (old_h - self.gas.r * old_gas)

        # 연료 컴팩트 온도와 흑연으로 넘긴 열은 이미 step_fuel에서 구했다.
        # 여기서는 그 열을 받은 고체와 기체 셀의 온도를 함께 푼다.
        cells = self.energy_cells
        # 두 번에 나눠 구한 온도를 합칠 전체 크기 배열을 준비한다.
        updated = np.empty_like(old)
        # 앞서 계산한 연료 컴팩트 온도를 원래 위치에 채운다.
        updated[self.core.fuel_cells] = step.fuel.temperature
        # 나머지 기체와 고체의 새 온도를 연립 열수지에서 구한다.
        updated[cells] = self._solve_heat(heat, transient=True)
        # 선형 해의 온도 변화가 뜻하는 열량은 C_old·ΔT다.
        # 저장에너지 표에서 같은 열량에 해당하는 온도를 찾아 다음 스텝의 상태로 쓴다.
        stored = updated.copy()
        # 전체 온도장 중 고체의 저장에너지를 보정할 구간이다.
        solid = self.solid_cells
        # 고체가 받은 C_old·ΔT에 해당하는 실제 온도를 비열 적분표에서 읽는다.
        stored[solid] = self.solid_storage.stored_temperature(old[solid], updated[solid])
        # 공기는 온도에 따라 비열이 변하므로 기체에도 같은 종류의 보정이 필요하다.
        if self.gas.name == "air":
            # 공기의 내부에너지 증가에 맞는 온도를 u(T)의 역함수로 찾는다.
            stored[self.gas_cells] = self.gas.stored_temperature(self.pressure, old_gas, updated[self.gas_cells])
        # 보정한 절대온도가 모든 셀에서 유한한 양수인지 확인한다.
        if not np.isfinite(stored).all() or stored.min() <= 0:
            # 다음 물성 계산에 넣을 수 없는 온도가 나왔다면 해당 스텝을 중단한다.
            raise FloatingPointError("Invalid temperature after coolant energy update")
        # Return the linear temperatures for heat flows, corrected temperatures for the next step and mass-balance data.
        return step, updated, stored, assembled, storage, fraction

    def _step_solution(self, end, pressure_factor):
        # 한 번에 dt초를 진행한다. 이번 출력에서 연료가 흑연에 넘길 열을 구하고, 유량을 갱신한 뒤
        # 그 열과 유량을 사용해 기체와 나머지 구조물의 새 온도를 구한다.
        dt = end - self.t
        # 새 스텝의 끝 시각과 출력 신호를 사용해 연료에 배분할 열출력 [W]을 구한다.
        power = self._power_step(end)
        # 스텝을 시작하는 온도와 압력에서 기체 물성을 계산한다.
        state = self._fluid()
        # 기체와 고체를 포함한 전체 셀 수만큼 열용량 배열을 준비한다.
        capacity = np.zeros(self.size)
        # 고체 셀은 시작 온도의 질량×비열과 별도로 지정한 고정 열용량을 반영한다.
        capacity[self.solid_cells] = self.solid_storage.capacity(self.temperature[self.solid_cells])
        # Advance compact temperature first and calculate the heat transfer rate from fuel to graphite.
        fuel = self.core.step_fuel(dt, power, self.temperature, capacity, self.gas, self.pressure)
        # 같은 스텝의 주회로·정지냉각 유량, 방출량, 기체 재고를 계산한다.
        step = self._flow_step(end, dt, power, pressure_factor, state)
        # 유량 계산 결과에 연료 해를 결합해 냉각재와 나머지 고체의 온도를 푼다.
        return self._coolant_step(replace(step, fuel=fuel), dt, state, capacity)

    def step(self, end):
        """Advance to a requested time using the case's integration grid."""
        if not isfinite(end - self.t) or end <= self.t:
            raise ValueError("Step end must be after current time")
        # run을 끝까지 진행하면서 내부 스텝과 사건 처리를 모두 수행한다.
        # step 호출자는 끝 시각의 상태를 사용한다.
        for _ in self.run_times(end):
            pass

    def _advance(self, end):
        # 이 구간을 하나의 적분 스텝으로 시도한다.
        try:
            # Use p/M at the starting temperatures, then update power, fuel, flow and coolant in that order.
            solution = self._step_solution(end, self.pressure_factor())
        # 물성 또는 열수지 선형 해가 실패하면 실패 시각을 함께 남긴다.
        except (FloatingPointError, np.linalg.LinAlgError) as error:
            # 어느 시간 구간을 풀지 못했는지 원래 오류와 함께 전달한다.
            raise FloatingPointError(f"Fixed step {self.t:g} -> {end:g} s failed: {error}") from error
        # 실제 진행한 스텝 길이를 초 단위로 구한다.
        dt = end - self.t
        # 방금 사용한 dt를 실행 이력에 남긴다.
        self.last_dt = dt
        # 지금까지 수용한 간격 중 가장 짧은 값을 갱신한다.
        self.min_dt = min(self.min_dt, dt)
        # 가장 긴 간격도 함께 기록해 시간 격자를 검산한다.
        self.max_dt = max(self.max_dt, dt)
        # 에너지 변화량을 계산하기 전에 스텝 시작의 총 저장에너지를 보관한다.
        original_energy = self.energy()
        # Unpack the temperatures used for heat flows and for energy storage, along with the mass distribution.
        step, linear, stored, assembled, storage, fraction = solution
        # 질량수지 검산에는 실제로 사용한 면 유량과 출구 유량을 쓴다.
        _, faces, boundary_out, *_ = assembled
        # 열전달률은 열수지를 풀 때의 선형 해로 평가한다.
        # 이어서 저장에너지에 맞게 환산한 온도를 다음 스텝의 상태로 채택한다.
        self.temperature = linear
        # 셀 질량 몫도 이번 해에 사용한 값으로 맞춘다.
        self.mass_fraction = fraction
        # Use the linear solution to evaluate heat input, heat removal and enthalpy carried by discharged gas.
        self._rates(step, assembled)
        # Collect the rates in watts for this step's energy balance.
        r = self.rates
        # 모두 초당 열에너지(W)다. 노심과 순환기가 넣은 열, 경계를 오간 열, 냉각기·파단으로 빠진 열을
        # 합산한다. 여기에 dt(초)를 곱한 에너지(J)를 실제 셀들의 에너지 변화와 대조한다.
        power_balance = (r["power_W"] + r["pump_W"] + r["scs_pump_W"] + r["boundary_W"] + r["stagnant_wall_W"]
                         # Subtract heat rejected by the coolers and the enthalpy carried out by the discharged gas.
                         - r["sg_W"] - r["rccs_W"] - r["scs_W"] - r["vent_W"])
        # Use the temperatures consistent with the integrated heat capacities as the next state.
        self.temperature = stored
        # 밀폐된 1차계통의 대표압력은 남은 기체 질량과 셀들의 온도로 결정한다.
        # 출구 압력이나 감압 이력이 지정된 사례에서는 그 입력값을 사용한다.
        prescribed = self._input("pressure", end, self.initial_pressure)
        # 스텝 말의 시각·주유량·기체 재고를 함께 갱신한다.
        self.t, self.flow, self.mass = float(end), step.flow, step.mass
        # 각 병렬 경로의 운동량을 따로 풀었는지 확인한다.
        if step.core_flow is not None:
            # 다음 유량 계산의 시작값으로 이번에 구한 유로별 해를 저장한다.
            self.core_flow = step.core_flow
        # 재고로 압력을 푸는 경우 새 질량과 새 온도장의 p/M를 곱한다.
        self.pressure = (self.mass * self.pressure_factor() if self.closed and not self.fixed_outlet_pressure
                         else prescribed)
        # 두 출구의 질량유량에 dt를 곱해 누적 방출질량 [kg]에 더한다.
        self.vented += step.release * dt
        # Integrate net power over dt and add it to the cumulative energy balance [J].
        self.net_energy += power_balance * dt
        # Only the open-core domain receives primary flow through an external inlet.
        inlet_flow = 0.0 if self.closed else step.flow
        # 외부 유입에서 출구와 방출을 뺀 양을 dt 동안 적분한다.
        self.net_mass += (inlet_flow - boundary_out - step.release) * dt
        # 셀마다 순유입 − 축적 − 방출에 입·출구 경계 유량을 반영한다.
        # 절댓값이 가장 큰 잔차 [kg/s]를 계산 전 구간에 걸쳐 기록한다.
        cell_mass_error = self.loop.balance(faces) - storage
        # 실제 방출 위치의 셀 수지에서 파단·안전밸브 유량을 각각 뺀다.
        np.subtract.at(cell_mass_error, self.release_cells, step.releases)
        # 외부 입구로 들어온 유량은 입구 셀에 더한다.
        cell_mass_error[self.loop.inlet] += inlet_flow
        # 외부로 나간 유량은 출구 셀에서 뺀다.
        cell_mass_error[self.loop.outlet] -= boundary_out
        # 모든 셀의 순간 질량수지 잔차 [kg/s] 중 최대 절댓값을 추적한다.
        self.max_cell_mass_error = max(self.max_cell_mass_error, float(np.max(abs(cell_mass_error))))
        # 실제 에너지 증가량에서 외부 열수지로 예상한 증가량을 빼 잔차 [J]를 구한다.
        defect = self.energy() - original_energy - power_balance * dt
        # 한 스텝의 에너지 오차 [J]를 정격출력×dt [J]로 나눈 무차원 값이다.
        self.max_step_energy_error = max(self.max_step_energy_error, abs(defect) / (self.rated_power * dt))
        # 수용된 과도 스텝 수를 하나 늘린다.
        self.steps += 1
        # 갱신된 압력·유량·시각으로 밸브와 보호계통의 상태를 갱신한다.
        self._handle_events()
        # 사건 처리 후의 관측값과 최고·최저값을 이 시각에 기록한다.
        self._record()

    def _handle_events(self):
        # 트립 이후 주루프 밸브가 완전히 닫힌 첫 순간인지 본다.
        if self.mlsv and 0 <= self.trip <= self.t and self.last_step.mlsv_opening == 0.:
            # 이미 닫힘을 기록했다면 처음의 시각을 유지한다.
            self.events.setdefault("mlsv_closed", self.t)
        # Record a blocked start if SCS failure occurred at or before the start command.
        start_label = "scs_start_blocked" if 0 <= self.scs_fail <= self.scs_start else "scs_enabled"
        # 트립·격리·기동처럼 시각이 지정된 사건은 그 시각에 도달한 첫 스텝에서 한 번만 기록한다.
        for label, time in (("trip", self.trip), ("scram", self.scram), ("scs_failed", self.scs_fail),
                            ("sg_isolated", self.sg_isolation), (start_label, self.scs_start),
                            ("scs_disabled", self.scs_stop)):
            # 지정 시각이 음수가 아니고 현재 계산 시각까지 도달한 사건만 고른다.
            if 0 <= time <= self.t:
                # 시간 격자에서 확인한 시점과 구분해 원래 지정된 사건 시각을 기록한다.
                self.events.setdefault(label, time)
        # 스크램이 예약되기 전 처음으로 주유량이 저유량 기준 아래에 내려갔는지 본다.
        if (self.scram_flow and self.scram < 0 and "low_flow" not in self.events
                and self.flow < self.scram_flow):
            # 저유량을 처음 감지한 시각을 기록하고 보호계통의 지연시간을 더해야 실제 정지 시각이 된다.
            self.events["low_flow"] = self.t
            # 감지 시각에 지연시간을 더해 실제 스크램 시각을 예약한다.
            self.scram = self.t + self.scram_delay
            # 보호 지연이 0이면 지금 스텝에서 바로 정지한 것으로 처리한다.
            if self.scram_delay == 0:
                # 같은 시각을 스크램 발생 기록에 남긴다.
                self.events["scram"] = self.scram
        # 안전밸브가 설치된 사례만 개폐 압력을 검사한다.
        if self.use_relief:
            # 안전밸브는 높은 설정압에서 열고 낮은 설정압에서 닫는다.
            # 두 압력 사이에서는 직전 개폐 상태를 유지한다.
            pressure = self.pressure
            # Test whether pressure has fallen to the reseat threshold while the relief valve is open.
            if self.relief_active and pressure <= self.relief_close:
                # 다음 스텝 방출 계산에서 안전밸브 면적을 0으로 둔다.
                self.relief_active = False
                # 재개방이 가능하므로 모든 닫힘 시각을 목록에 누적한다.
                self.events.setdefault("relief_closed", []).append(self.t)
            # 닫힌 밸브에서 절대압이 개방 설정값 이상으로 올랐는지 본다.
            elif not self.relief_active and pressure >= self.relief_open:
                # 다음 스텝부터 안전밸브 유효 면적으로 방출할 수 있게 한다.
                self.relief_active = True
                # 밸브가 열린 시각도 매번 목록에 추가한다.
                self.events.setdefault("relief_opened", []).append(self.t)
        # Check whether helium pressure has reached the threshold for replacement with air.
        if self.gas.name == "helium" and self.air_threshold and self.pressure <= self.air_threshold:
            # S3-air에서는 이 압력에 도달한 순간 모든 1차계통 기체 셀을 건조공기로 바꾼다.
            # 셀 온도와 압력을 유지하며 질량을 다시 구한다. 그 차이는 파단을 통해 측정한 유입량과 구분해 기록한다.
            before_energy, before_mass = self.energy(), self.mass
            # 이후의 물성과 상태방정식에는 건조공기 모형을 쓴다.
            self.gas = self.gases["air"]
            # 같은 압력과 셀 온도를 유지할 공기의 총질량 [kg]을 다시 구한다.
            self.mass = self.pressure / self.pressure_factor()
            # 치환 순간의 질량 차이를 별도 항으로 잡아 누적 질량수지에 쓴다.
            self.replacement_mass = self.mass - before_mass
            # 기체 종류가 바뀌며 달라진 총 저장에너지를 같은 방식으로 기록한다.
            self.replacement_energy = self.energy() - before_energy
            # 기체 물성 모형이 바뀐 시각을 결과에 남긴다.
            self.events["air_replacement"] = self.t

    def _sample(self):
        """Quantities needed even when this step is not written to disk."""
        gas = self.temperature[self.gas_cells]
        low, high = float(gas.min()), float(gas.max())
        pressure = self._gas_pressures()
        valid = (self.gas.valid_p_Pa[0] <= pressure <= self.gas.valid_p_Pa[1]
                 and self.gas.valid_T_K[0] <= low and high <= self.gas.valid_T_K[1])
        return dict(pressure_Pa=self.pressure, gas=self.gas.name, gas_min_K=low, gas_max_K=high,
                    gas_in_range=bool(valid), core_outlet_K=self.temperature[self.loop.outlet],
                    vessel_K=float(self.temperature[self.rpv_cells].max()),
                    fuel_center_K=self.core.peak_fuel(self.temperature, self.gas, pressure),
                    rccs_W=self.rates["rccs_W"], scs_W=self.rates["scs_W"], vent_kg_s=self.rates["vent_kg_s"])

    @property
    def record(self):
        # 저장하지 않는 시각에는 접합부·기기별 출력 계산을 생략한다.
        if self._record_cache is None:
            self._record_cache = self.observation(self._last_sample)
        return self._record_cache

    def observation(self, sample=None):
        sample = self._sample() if sample is None else sample
        loop = self.loop
        # 현재 기체의 셀별 온도·밀도·점도·열전도도·비열을 읽는다.
        fluid = self._fluid()
        # 현재 주회로·정지냉각 유량을 사용해 주회로의 벽마찰과 국부 압력손실 [Pa]을 구한다.
        friction, form = loop.loss(self.flow, fluid["rho"], fluid["mu"], self.last_step.scs)
        # 셀별 질량유량과 점도에서 각 유로 셀의 레이놀즈수를 구한다.
        re = loop.reynolds(self.cell_flow, fluid["mu"])
        # 노심 입구 기체의 물성은 상부 플레넘 셀에서 읽는다.
        inlet = loop.upper
        # 한 시각의 관측 기록에 시각 [s], 기준 절대압 [Pa], 기체 종류를 먼저 담는다.
        return dict(time_s=self.t, pressure_Pa=self.pressure, gas=self.gas.name,
                    # 현재 계통에 남은 기체 질량과 지금까지 외부로 방출된 질량을 각각 kg으로 기록한다.
                    inventory_kg=self.mass, vented_kg=self.vented,
                    # 비교용 정체 체적의 질량은 그 체적과 지정 온도에서의 이상기체 밀도 p/(RT)를 곱해 구한다.
                    comparison_stagnant_kg=self.stagnant_comparison_volume * self.pressure / (self.gas.r * self.stagnant_T),
                    # 노심 입구 플레넘과 출구 셀의 기체 온도 [K]를 기록한다.
                    core_inlet_K=self.temperature[loop.upper], core_outlet_K=sample["core_outlet_K"],
                    # 증기발생기가 있으면 1차측 마지막 셀의 온도를 출구 온도로 기록한다.
                    sg_outlet_K=self.temperature[self.sg.cells[-1]] if self.sg else None,
                    # 압력용기 셀들 중 가장 높은 온도 [K]를 뽑는다.
                    vessel_K=sample["vessel_K"],
                    # 노심 모델에서 복원한 연료 중심 최고 온도 [K]를 읽는다.
                    fuel_center_K=sample["fuel_center_K"],
                    # 모든 기체 셀에서 가장 높은 벌크 온도와 가장 낮은 벌크 온도를 각각 기록한다.
                    gas_max_K=sample["gas_max_K"], gas_min_K=sample["gas_min_K"],
                    # 위에서 확인한 압력·온도 범위 판정을 이 시각의 기체 상태와 함께 저장한다.
                    gas_in_range=sample["gas_in_range"],
                    # 노심 입구의 밀도 [kg/m³]와 정압비열 [J/(kg·K)]을 기록한다.
                    rho_core_inlet_kg_m3=fluid["rho"][inlet], cp_core_inlet_J_kgK=fluid["cp"][inlet],
                    # 같은 입구의 점도 [Pa·s]와 열전도도 [W/(m·K)]를 기록한다.
                    mu_core_inlet_Pa_s=fluid["mu"][inlet], k_core_inlet_W_mK=fluid["k"][inlet],
                    # 보고 대상 연료 유로마다 가장 높은 레이놀즈수를 관측값에 더한다.
                    **self._fuel_reynolds(re),
                    # 벽마찰 손실과 형상에 의한 국부손실을 별개 압력강하 [Pa]로 기록한다.
                    primary_friction_Pa=friction, primary_form_loss_Pa=form,
                    # 셀들의 밀도와 높이차에서 얻은 주회로의 부력 구동 차압 [Pa]을 기록한다.
                    primary_buoyancy_Pa=loop.buoyancy(fluid["rho"]),
                    # 증기발생기 격리가 설정돼 있고 그 시각에 도달했으면 격리 상태로 표시한다.
                    sg_isolated=0 <= self.sg_isolation <= self.t,
                    # 안전밸브 상태, 직전 열·유량 계산값과 접합부·기기의 수력 관측값을 합친다.
                    relief_open=self.relief_active, **self.rates, **self.hydraulic_observation(fluid))

    def _fuel_reynolds(self, reynolds):
        channels = self.geometry.fuel_channels
        labels = ("average",) if "average" in channels else channels
        return {f"max_core_{label}_Re": float(np.max(reynolds[self.loop.cells[channels[label]]])) for label in labels}

    def _nodal_pressures(self, fluid):
        drop = self.parallel_core.cell_drop if self.parallel_core else None
        return self.nodal_pressure.pressures(self.pressure, self.face_flow, fluid["rho"], fluid["mu"], drop)

    def hydraulic_observation(self, fluid):
        """Report signed junction fluxes and the solved zero-volume device port drops."""
        # 직전 스텝의 기기 상태와 그 유량이 흐른 루프를 함께 참조한다.
        step, loop = self.last_step, self.loop
        # Report the signed mass flow [kg/s] at each face under its original junction name.
        out = {f"junction.{name}.kg_s": float(self.face_flow[edge])
               for name, _, _, _, edge in loop.active_connections}
        # 각 노심 유로 양 끝의 면 유량을 따로 기록한다.
        # 셀의 헬륨 질량이 변하는 동안에는 입구와 출구의 순간 유량이 다를 수 있다.
        for kind, mask in (("inlet", loop.core_feed_edges), ("outlet", loop.core_exit_edges)):
            # 입구 또는 출구 마스크에 포함된 면만 찾아간다.
            for edge in np.flatnonzero(mask):
                # 그 면이 어느 병렬 연료·우회유로에 속하는지 이름을 찾는다.
                name = self.geometry.core_channels[loop.core_edge_channel[edge]]
                # 경로와 입·출구가 구별되는 항목에 부호 있는 면 유량을 넣는다.
                out[f"core_flow.{name}.{kind}_kg_s"] = float(self.face_flow[edge])
        # 셀별 압력 복원 모형이 있으면 그 해를 직접 기록한다.
        if self.nodal_pressure:
            # 기준 플레넘 절대압에서 각 셀 및 펌프 두 포트의 압력을 복원한다.
            pressure, inlet, outlet = self._nodal_pressures(fluid)
            # 실제 셀 이름과 그 셀의 복원 압력 [Pa]을 짝지어 저장한다.
            out.update({f"pressure.{name}.Pa": float(value)
                        for name, value in zip(loop.names, pressure, strict=True)})
            # 덱에 정의된 주순환기 번호로 포트 출력을 묶는다.
            pump_id = self.main_pump_id
            # 복원된 펌프 입·출구 압력과 정격 대비 회전속도를 함께 저장한다.
            out.update({f"device.{pump_id}.inlet_Pa": inlet, f"device.{pump_id}.outlet_Pa": outlet,
                        f"device.{pump_id}.speed_ratio": step.speed})
        # 대표압력만 푸는 폐루프에서는 밸브와 펌프 차압으로 포트 압력을 추산한다.
        elif self.closed:
            # 주순환기 입구 유체의 밀도를 밸브 손실식에 쓴다.
            rho = fluid["rho"][self.main_return_cell]
            # 펌프를 통과한 실제 접합면 유량을 가져온다.
            flow = out[f"junction.{self.geometry.pump_junction}.kg_s"]
            # Add the fully open loss and opening-dependent resistance to get the signed valve pressure drop.
            drop = ((self.mlsv_open_form / rho + self.mlsv.resistance(step.mlsv_opening, rho)) * flow * abs(flow)
                    if self.mlsv else 0.0)
            # 이번 펌프 차압이 없으면 정격 초기점의 차압을 사용한다.
            head = step.pump_head if step.pump_head is not None else self.rated_head
            # 대표압력에서 밸브 손실을 빼면 바로 하류의 펌프 입구 압력이다.
            inlet = self.pressure - drop
            # Use the pump's deck ID in the port pressure output names.
            pump_id = self.main_pump_id
            # 입구압에 펌프 차압을 더해 출구압을 기록한다.
            out.update({f"device.{pump_id}.inlet_Pa": inlet, f"device.{pump_id}.outlet_Pa": inlet + head,
                        f"device.{pump_id}.speed_ratio": step.speed})
            # 주루프 밸브가 설치됐으면 밸브 포트도 따로 보고한다.
            if self.mlsv:
                # 밸브 개도와 밸브를 사이에 둔 두 압력을 남긴다.
                out.update({"device.350.opening": step.mlsv_opening,
                            "device.350.inlet_Pa": self.pressure, "device.350.outlet_Pa": inlet})
        # SCS 밸브가 있으면 정지냉각 분기의 포트 압력도 구한다.
        if self.slsv:
            # 냉각기를 통과하는 1차측 기체 셀들을 선택한다.
            cells = self.scs_cooler.cells if self.scs_cooler else loop.cells[self.geometry.scs_node]
            # 냉각기 각 구간의 밀도·점도로 마찰과 정수압을 계산한다.
            density, viscosity = fluid["rho"][cells], fluid["mu"][cells]
            # J22는 정지냉각 분기를 흐르는 유량을 읽는 접합부다.
            flow = out["junction.J22.kg_s"]
            # 냉각기 축 셀들의 부호 있는 마찰 손실과 고도차에 따른 압력을 합한다.
            pipe_drop = friction_dp(flow, density, viscosity, loop.length[cells], loop.diameter[cells],
                                    loop.area[cells]).sum() + GRAVITY * (density * loop.dz[cells]).sum()
            # 정지냉각 분기의 귀환 압력을 추산할 때 병렬 유로들은 양끝 압력을 공유한다.
            # 대표 유로로 가운데 링을 쓰고 없으면 첫 연료 유로를 쓴다.
            ref_path = self.geometry.channels.get("middle") or next(iter(self.geometry.fuel_channels.values()))
            # 공통 귀환 경로를 라이저와 대표 연료 유로 순서로 잇는다.
            path = np.r_[self.core.riser, loop.cells[ref_path]]
            # 이 공용 경로를 지나는 총유량은 주유량과 SCS 유량의 합이다.
            path_flow = step.flow + step.scs
            # 공용 경로 셀들의 실제 물성을 모은다.
            rho_path, mu_path = fluid["rho"][path], fluid["mu"][path]
            # Give each cell flow the sign of the combined path flow before summing the friction drops.
            friction = friction_dp(self.cell_flow[path] * np.sign(path_flow), rho_path, mu_path,
                                   loop.length[path], loop.diameter[path], loop.area[path]).sum()
            # 대표압력에 경로 마찰과 정수압차를 더해 귀환측 압력을 역산한다.
            return_pressure = self.pressure + friction + GRAVITY * (rho_path * loop.dz[path]).sum()
            # 라이저와 노심에서 정격 기준으로 보정한 국부손실까지 더해 정지냉각 분기가 만나는 귀환측 압력을 구한다.
            for section in ("riser", "core"):
                # 정격 국부손실이 정의된 구간만 추가한다.
                if section in loop.loss_sections:
                    # 이 구간의 기준 밀도를 읽을 셀과 정격 보정계수를 꺼낸다.
                    cell, coefficient = loop.loss_sections[section]
                    # 계수·ṁ|ṁ|/ρ로 구한 구간 국부손실을 압력에 더한다.
                    return_pressure += coefficient / fluid["rho"][cell] * path_flow * abs(path_flow)
            # 냉각기 하류압과 귀환측 압력으로 SCS 펌프·밸브 포트 압력을 복원한다.
            out.update(self._scs_ports(self.pressure - pipe_drop, return_pressure, density[-1], flow))
        # 물측 구간별 출구 온도 [K]도 같은 관측 시각에 기록한다.
        out.update({f"sche.920.outlet.{i + 1}_K": float(value) for i, value in enumerate(self.scs_water_out)})
        # 이 스텝의 유량·압력·기기 개도 진단을 함께 반환한다.
        return out

    def _scs_ports(self, pump_inlet, valve_outlet, density, flow):
        opening = self.last_step.slsv_opening
        if opening == 0 and flow == 0:
            # 분기 유량과 개도가 모두 0이면 닫힌 밸브 양쪽에 정압차가 걸릴 수 있다.
            # 이때 펌프 입·출구 압력은 같게 둔다.
            valve_inlet = pump_inlet
        else:
            valve_inlet = valve_outlet + self.slsv.resistance(opening, density) * flow * abs(flow)
        return {"device.410.inlet_Pa": pump_inlet, "device.410.outlet_Pa": valve_inlet,
                "device.420.inlet_Pa": valve_inlet, "device.420.outlet_Pa": valve_outlet,
                "device.420.opening": opening}

    def _record(self):
        # 파일에 쓸 시각을 고르기 전에 매 계산 스텝에서 최고값과 그 시각을 갱신한다.
        # 물성 범위 이탈 횟수는 한 셀이라도 범위를 벗어난 시각의 개수다.
        row = self._last_sample = self._sample()
        self._record_cache = None
        # 기체 종류별로 이력 범위를 찾고, 처음 등장한 기체라면 현재 값으로 시작한다.
        ranges = self.fluid_ranges.setdefault(row["gas"], {
            # 첫 온도 범위는 현재 셀들의 최저·최고 온도로, 압력 하한의 시작값은 기준압으로 둔다.
            "min_K": row["gas_min_K"], "max_K": row["gas_max_K"], "min_Pa": row["pressure_Pa"],
            # 압력 상한의 시작값도 기준압으로 두고 범위 이탈 횟수는 0에서 시작한다.
            "max_Pa": row["pressure_Pa"], "outside_range_samples": 0})
        # 현재 최저 기체 온도와 지금까지의 최저값 중 더 낮은 값을 남긴다.
        ranges["min_K"] = min(ranges["min_K"], row["gas_min_K"])
        # 현재 최고 기체 온도와 지금까지의 최고값 중 더 높은 값을 남긴다.
        ranges["max_K"] = max(ranges["max_K"], row["gas_max_K"])
        # 물성 계산은 노달 압력 복원 여부와 무관하게 대표압력을 사용한다.
        ranges["min_Pa"] = min(ranges["min_Pa"], row["pressure_Pa"])
        ranges["max_Pa"] = max(ranges["max_Pa"], row["pressure_Pa"])
        # 하나 이상의 셀이 압력 또는 온도 범위를 벗어난 시각이면 횟수를 1 올린다.
        ranges["outside_range_samples"] += int(not row["gas_in_range"])
        # Track peak temperatures, RCCS and SCS heat removal, discharge mass flow and circuit pressure.
        for name in ("fuel_center_K", "vessel_K", "core_outlet_K", "rccs_W", "scs_W", "vent_kg_s", "pressure_Pa"):
            # 해당 항목의 첫 관측이거나 이전 최고값보다 큰지 비교한다.
            if name not in self.peaks or row[name] > self.peaks[name]["value"]:
                # 새 최고값과 그 값이 발생한 시각 [s]을 함께 보관한다.
                self.peaks[name] = {"value": row[name], "time_s": self.t}
        # 최저 압력은 별도 항목으로 관리하므로 첫 기록인지 확인한다.
        if ("minimum_pressure_Pa" not in self.peaks
                # 이미 기록이 있으면 현재 기준압이 이전 최저압보다 낮은지 비교한다.
                or row["pressure_Pa"] < self.peaks["minimum_pressure_Pa"]["value"]):
            # 새 최저압 [Pa]과 그 시각을 함께 저장한다.
            self.peaks["minimum_pressure_Pa"] = {"value": row["pressure_Pa"], "time_s": self.t}

    def balances(self):
        # Compare the change in mass or energy with the integrated balance and the gas-replacement adjustment.
        # 질량은 kg, 에너지는 J로 대조한다.
        out = dict(mass_error_kg=self.mass - self.initial_mass - self.replacement_mass - self.net_mass,
                   energy_error_J=self.energy() - self.initial_energy - self.replacement_energy - self.net_energy,
                   cell_mass_error_kg_s=self.max_cell_mass_error,
                   step_energy_error_fraction=self.max_step_energy_error,
                   replacement_mass_kg=self.replacement_mass, replacement_energy_J=self.replacement_energy,
                   step_retries=self.step_retries, min_accepted_dt_s=self.min_dt if self.steps else 0.,
                   max_accepted_dt_s=self.max_dt)
        return out

    def run(self, end, dt=None):
        """Yield observations at every accepted step, starting with the current state."""
        for _ in self.run_times(end, dt):
            yield self.record

    def run_times(self, end, dt=None):
        """Advance all steps and yield times. Access record only when a full row is needed."""
        # 종료 시각과 외부 지정 간격이 시간 적분에 쓸 수 있는 값인지 검사한다.
        if not isfinite(end) or (dt is not None and (not isfinite(dt) or dt <= 0)):
            # 유한한 종료 시각과 양의 시간 간격을 요구한다.
            raise ValueError("End time must be finite and dt must be positive and finite")
        # 덱의 각 구간 시작 시각 [s]과 그 구간의 적분 간격 [s]을 가져온다.
        starts, steps = self.grid
        # A grid with a single interval uses integer step indices and a fixed dt.
        if self.fixed_step:
            # 명시적 dt를 우선하고 없으면 이미 사용한 간격 또는 덱의 기본 간격을 택한다.
            interval = dt if dt is not None else (self.fixed_dt or steps[0])
            # 같은 고정 간격 실행을 이어갈 때 dt가 바뀌었는지 본다.
            if self.fixed_dt is not None and interval != self.fixed_dt:
                # 이어지는 실행도 같은 시간 격자를 사용해야 한다.
                raise ValueError("The time step must stay constant throughout a fixed-step run")
            # 현재 시각을 고정 격자의 정수 스텝 번호로 바꾼다.
            start_tick = grid_index(self.t, interval)
            # 종료 시각도 같은 격자 위의 정수 번호로 바꾼다.
            end_tick = grid_index(end, interval)
            # 요청한 종료점이 현재 상태보다 앞서는지 본다.
            if end_tick < start_tick:
                # 이미 지나간 상태로 거꾸로 적분하는 요청을 거른다.
                raise ValueError("End time precedes the current simulation state")
            yield self.t
            # 고정 간격에서는 정수 스텝 번호에 dt를 곱해 시각을 만든다.
            # 각 스텝을 마칠 때 온도·유량과 그 시각의 관측값을 함께 갱신한다.
            for tick in range(start_tick + 1, end_tick + 1):
                # 정수 스텝 번호로 계산한 절대 시각까지 상태를 한 번 전진시킨다.
                self._advance(tick * interval)
                # 이후 이 실행을 이어갈 때 사용할 고정 간격을 확정한다.
                self.fixed_dt = interval
                yield self.t
            # 목표 스텝까지 완료했으므로 고정 간격 실행을 마친다.
            return
        # 구간별 적분에서도 종료점이 현재 시각 이후인지 확인한다.
        if end < self.t:
            # 과거 상태로의 역방향 적분을 막는다.
            raise ValueError("End time precedes the current simulation state")
        yield self.t
        # Collect scheduled pump, SG and SCS events that can limit the next time step.
        knots = [self.trip, self.sg_isolation, self.scs_start, self.scs_stop, self.scs_fail]
        # SCS 밸브가 있으면 개폐 동작 완료 예정 시각도 고려한다.
        if self.slsv:
            # 기동 명령이 예약돼 있는지 본다.
            if self.scs_start >= 0:
                # Add the expected end of the opening stroke, start time plus opening time.
                knots.append(self.scs_start + self.slsv.open_time)
            # 정지 명령이 예약돼 있는지 본다.
            if self.scs_stop >= 0:
                # Add the expected end of the closing stroke, stop time plus closing time.
                knots.append(self.scs_stop + self.slsv.close_time)
            # 운전 개시 후 고장이 예약된 경우에도 닫힘 완료 시점을 고려한다.
            if self.scs_start >= 0 and self.scs_fail > self.scs_start:
                # Add another time-step boundary at the end of the closing stroke after failure.
                knots.append(self.scs_fail + self.slsv.close_time)
        # 구간별 시간 간격에서는 신호 절점도 스텝 경계가 된다.
        # 정지 후 출력표의 절점은 아래에서 실제 스크램 시각을 더해 따로 배치한다.
        for name, signal in self.signals.items():
            # 정지 후 출력표는 스크램을 원점으로 하므로 여기서는 제외한다.
            if name != "shutdown":
                # Add the tabulated times from the remaining signals as candidate step boundaries.
                knots.extend(signal.times)
        # 중복을 없애고, 덱 간격을 쓸 때는 dt가 달라지는 시각까지 포함해 정렬한다.
        knots = sorted(set(knots) | (set(starts) if dt is None else set()))
        # 시간 간격을 늘리는 장기 계산에서도 명령이 바뀌는 시각을 건너뛰지 않도록 그 지점에서 스텝을 끝낸다.
        while self.t < end:
            # 현재 시각이 속한 구간을 찾아 그 구간의 dt를 선택할 수 있게 한다.
            i = bisect_right(starts, self.t) - 1
            # 이미 지난 사건·신호는 버리고 현재 이후의 절점만 후보로 둔다.
            boundary = knots[bisect_right(knots, self.t):]
            # 스크램 시각이 정해진 뒤에는 실제 정지 후 출력 변화도 고려한다.
            if self.scram >= 0:
                # 정지 시각 기준으로 정의된 출력표를 가져온다.
                history = self.signals.get("shutdown")
                # 상대 시각에 스크램 시각을 더해 절대 시각으로 바꾼다.
                boundary.extend(self.scram + x for x in (history.times if history else (0.0,))
                                # 변환한 절점 중 현재보다 미래인 것만 후보에 넣는다.
                                if self.scram + x > self.t)
            # 계산 종료와 모든 미래 절점 중 가장 이른 시각이 이 스텝의 상한이다.
            limit = min([end, *boundary])
            # 구간 간격 또는 명시된 dt로 다음 시각을 먼저 예상한다.
            next_time = self.t + (steps[i] if dt is None else dt)
            # 수치 정밀도 때문에 dt를 더해도 시각이 증가하지 않는지 본다.
            if next_time <= self.t:
                # 같은 시각에서 반복하는 상태를 피하도록 오류를 낸다.
                raise ValueError("Time step is too small to advance time")
            # 예정된 다음 시각이 경계까지 10⁻¹⁰ s 이내로 접근하거나 경계를 넘으면 정확히 그 경계 시각까지 적분한다.
            self._advance(limit if next_time >= limit - 1e-10 else next_time)
            # 이 스텝이 경계에서 끝났든 구간 중간에서 끝났든 도달한 시각을 넘긴다.
            yield self.t

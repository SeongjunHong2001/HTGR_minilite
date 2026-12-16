"""헬륨 유로 카드, 냉각재 물성, 루프 운동량과 엔탈피 수송."""

from collections import deque
from math import pi, sqrt

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq

from .deck import node_id, number


# 표준 중력가속도 [m/s²]. 밀도차와 높이차가 만드는 구동 압력, 각 유로의 정수압 항에 쓴다.
GRAVITY = 9.80665
# 층류의 Darcy 마찰계수는 f·Re = 64/φ_s로 계산한다.
# 원관은 φ_s = 1, 폭이 넓은 평행판 틈은 2/3이어서 각각 64, 96이다.
PHI_S_PARALLEL_PLATES = 2 / 3
R_HE, CP_HE = 2077.46, 5195.0        # 헬륨의 비기체상수 R과 정압비열 cp [J/(kg·K)]. R1 Table AIV.13.
# 건조공기의 비기체상수 [J/(kg·K)]. 헬륨과 공기 모두 이상기체식 ρ = p/(RT)를 쓴다.
R_AIR = 287.0491268


def reynolds(m_dot, diameter, area, viscosity):
    # 평균속도 v = ṁ/(ρA)를 Re = ρ|v|D/μ에 대입한 식이다.
    # 유동 방향이 바뀌어도 Re에는 유량의 크기만 들어간다.
    return abs(m_dot) * diameter / (area * viscosity)


def friction_dp(m_dot, rho, mu, length, diameter, area, *, roughness=0.0, phi_s=1.0):
    """Churchill의 Darcy 마찰손실. f·Re를 써서 영유량에서도 유한하다."""
    re = np.asarray(reynolds(m_dot, diameter, area, mu))
    # 2.457, 7, 0.27, 37530과 지수들은 Churchill 상관식의 계수다.
    # roughness/diameter는 관 지름에 대한 벽 거칠기의 비다.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        a = (2.457 * np.log(1 / ((7 / re)**0.9 + 0.27 * roughness / diameter)))**16
        b = (37530 / re)**16
        turbulent = np.where(re == 0, 0.0, re**12 * (a + b)**-1.5)
    f_re = 8 * ((8 / phi_s)**12 + turbulent)**(1 / 12)
    # f·Re를 사용한 Darcy–Weisbach 압력강하 [Pa].
    # 마지막 ṁ의 부호를 살려 역류하면 압력강하의 부호도 바뀐다.
    return f_re * mu * length * m_dot / (2 * rho * diameter**2 * area)


# 건조공기 표: T [K], h [J/kg], cp [J/(kg K)], mu [Pa s], k [W/(m K)].
AIR_TABLE = np.array([
    (100, 100220.98718, 1002.2098718, 7.09559498e-06, 0.009359025),
    (125, 125276.3397, 1002.2205952, 8.7688421e-06, 0.011768237),
    (150, 150332.12556, 1002.244897, 1.03587701e-05, 0.014082977),
    (175, 175388.7897, 1002.2946272, 1.18721463e-05, 0.01630886),
    (200, 200447.35455, 1002.404877, 1.33161353e-05, 0.018453138),
    (250, 250580.63896, 1003.0543325, 1.60222521e-05, 0.022525745),
    (300, 300770.69845, 1004.7760913, 1.85229992e-05, 0.026352904),
    (350, 351085.09084, 1008.1003539, 2.08541963e-05, 0.029976674),
    (400, 401612.65679, 1013.3304049, 2.3043665e-05, 0.033430249),
    (450, 452450.47759, 1020.4932765, 2.51132369e-05, 0.036739912),
    (500, 503690.84119, 1029.3827473, 2.70802801e-05, 0.039926689),
    (600, 607671.82504, 1050.8842961, 3.0760267e-05, 0.045996588),
    (700, 713945.57527, 1074.7490131, 3.41683278e-05, 0.051743089),
    (800, 822617.54361, 1098.5272712, 3.73634395e-05, 0.057238142),
    (900, 933599.55728, 1120.7883059, 4.03882511e-05, 0.062533777),
    (1000, 1046703.18571, 1140.9048406, 4.32745729e-05, 0.067668769),
    (1100, 1161704.30489, 1158.7429544, 4.60467451e-05, 0.072672738),
    (1200, 1278379.81869, 1174.4257575, 4.87237969e-05, 0.077568797),
    (1300, 1396525.37303, 1188.1868935, 5.13208794e-05, 0.082375304),
    (1400, 1515961.93397, 1200.2896864, 5.38502475e-05, 0.08710707),
    (1500, 1636536.48875, 1210.9868568, 5.63219504e-05, 0.091776209),
    (1600, 1758119.98234, 1220.5032145, 5.87443288e-05, 0.096392745),
    (1700, 1880604.19983, 1229.0305364, 6.11243797e-05, 0.100965059),
    (1800, 2003898.4744, 1236.7284433, 6.34680295e-05, 0.105500232),
    (1900, 2127926.6333, 1243.7278829, 6.57803408e-05, 0.110004291),
    (2000, 2252624.34387, 1250.135441, 6.80656726e-05, 0.114482408),
])

class Helium:
    """R1 이상기체 헬륨의 비열·점도·열전도도."""

    name = "helium"
    r = R_HE
    # 헬륨 물성식의 적용 압력 [Pa]과 온도 [K] 범위다.
    # sim에서 계산 상태가 범위 안인지 기록할 때 쓴다.
    valid_p_Pa = (5e4, 8e6)
    valid_T_K = (300., 1900.)

    def cp(self, p, T):
        return np.full_like(T, CP_HE, dtype=float)

    def enthalpy(self, p, T):
        return CP_HE * np.asarray(T)

    def viscosity(self, p, T):
        # 헬륨 점도 상관식. 절대온도 T [K]를 넣으면 μ [Pa·s]가 된다.
        return 3.674e-7 * np.asarray(T)**0.7

    def conductivity(self, p, T):
        # 헬륨 열전도도 k [W/(m·K)]의 상관식이다.
        # 절대압 p [Pa]에 따라 계수와 온도 지수가 함께 변한다.
        return 2.682e-3 * (1 + 1.123e-8 * p) * np.asarray(T)**(0.71 * (1 - 2e-9 * p))

    def state(self, p, T):
        return dict(T_bulk=T, rho=p / (self.r * T), mu=self.viscosity(p, T),
                    k=self.conductivity(p, T), cp=self.cp(p, T))

    def mass_flux(self, pressure, temperature, back_pressure):
        """등엔트로피 노즐의 임계·비임계 방출 질량유속."""
        # 파단 안팎의 압력비로 구멍 1 m²당 초당 방출량을 구한다. 외부 압력이 더 높으면 이 방출식은 0을 준다.
        cp = self.cp(pressure, temperature)
        # 이상기체의 정적비열 cv = cp − R을 써서 비열비 γ를 구한다.
        gamma = cp / (cp - self.r)
        # 하류 배압을 상류 절대압으로 나눠 무차원 압력비를 만든다.
        ratio = back_pressure / pressure
        # γ = cp/cv인 이상기체의 임계 배압비다.
        # 이보다 배압비가 낮으면 목에서 음속에 도달하여 질량유속은 배압에 무관해진다.
        critical = (2 / (gamma + 1))**(gamma / (gamma - 1))
        # The factor p/√(RT) sets the mass-flux scale [kg/(m²·s)] from the upstream state.
        scale = pressure / sqrt(self.r * temperature)
        # 배압비가 임계값 이하이면 목에서 유속이 음속에 도달한 경우다.
        if ratio <= critical:
            # 임계 유동의 질량유속을 상류 상태와 비열비로 계산한다.
            return scale * sqrt(gamma) * (2 / (gamma + 1))**((gamma + 1) / (2 * (gamma - 1)))
        # 배압이 상류 압력과 같거나 더 높으면 바깥으로 미는 차압이 없다.
        if ratio >= 1:
            # 이 방향으로의 방출 질량유속을 0으로 둔다.
            return 0.
        # Taper the discharge mass flux linearly to zero as the back-to-upstream pressure ratio rises from 0.999 to 1.
        # This smooths the transition to zero discharge when the two pressures nearly match.
        smooth_limit = 0.999
        # 비임계 노즐식을 평가할 때는 압력비를 완화 구간의 시작점까지만 쓴다.
        x = min(ratio, smooth_limit)
        # 이 압력비로 등엔트로피 질량유속을 구하고 반올림 오차로 음수가 되면 제곱근 안을 0으로 둔다.
        flux = scale * sqrt(max(2 * gamma / (gamma - 1) * (x**(2 / gamma) - x**((gamma + 1) / gamma)), 0.))
        # 완화 구간에서는 남은 압력비 차이에 비례해 질량유속을 0까지 줄인다.
        return flux if ratio <= smooth_limit else flux * (1 - ratio) / (1 - smooth_limit)


class Air(Helium):
    """감압 뒤 치환된 건조공기. h와 cp는 같은 보간곡선으로 계산한다."""

    name = "air"
    r = R_AIR
    valid_p_Pa = (5e4, 1.5e5)
    valid_T_K = (AIR_TABLE[0, 0], AIR_TABLE[-1, 0])

    def __init__(self):
        t, h, cp, mu, k = AIR_TABLE.T
        # 표의 h(T)를 잇되 각 절점에서 곡선의 기울기가 표의 cp가 되게 한다.
        # 그래서 h와 cp = dh/dT가 서로 일치한다.
        self.h = CubicHermiteSpline(t, h, cp)
        self.h_prime = self.h.derivative()
        # u = h − RT에서 T를 되찾기 위한 표를 0.125 K 간격으로 만든다.
        # 역함수의 기울기는 dT/du = 1/(cp − R)이다.
        fine = np.arange(t[0], t[-1] + .125, .125)
        self.u_grid = self.h(fine) - self.r * fine
        self.temperature_from_u = CubicHermiteSpline(self.u_grid, fine, 1 / (self.h_prime(fine) - self.r))
        self.mu = PchipInterpolator(t, mu)
        self.k = PchipInterpolator(t, k)

    def cp(self, p, T):
        return self.h_prime(np.clip(T, *self.valid_T_K))

    def enthalpy(self, p, T):
        tc = np.clip(T, *self.valid_T_K)
        return self.h(tc) + (T - tc) * self.h_prime(tc)

    def stored_temperature(self, p, old, linear):
        cv = self.cp(p, old) - self.r
        energy = self.enthalpy(p, old) - self.r * old + cv * (linear - old)
        # 새 내부에너지 [J/kg]에 해당하는 온도를 읽고, 표를 벗어난 양은 끝점의 정적비열 cv로 환산한다.
        bounded = np.clip(energy, self.u_grid[0], self.u_grid[-1])
        t = self.temperature_from_u(bounded)
        return t + (energy - bounded) / (self.cp(p, t) - self.r)

    def viscosity(self, p, T):
        return self.mu(np.clip(T, *self.valid_T_K))

    def conductivity(self, p, T):
        return self.k(np.clip(T, *self.valid_T_K))


class Geometry:
    """체적 카드와 배관 카드의 치수를 루프에서 사용하는 셀 배열로 펼친다."""

    def __init__(self, deck, *, split_bypass=False, resistance_split=False):
        # 각 셀의 형상을 가져온 입력 덱의 경로를 보관한다.
        self.path = deck.path
        # 정격 우회유량을 유동 저항에 따라 분배할지 기록한다.
        self.resistance_split = resistance_split
        # 노심의 축 격자와 유로 목록을 담은 카드를 읽는다.
        core = deck.one("core")
        # Read the equipment IDs for the open-core flow path in deck order.
        self.core_path = tuple(node_id(x) for x in core["open_nodes"])
        # 노심 채널들이 공유하는 셀 경계 고도 [m]다.
        self.core_faces = np.asarray(core["z"], dtype=float)
        # 역할 이름으로 실제 채널 번호를 찾는 표다.
        self.channels = {}
        # 따로 계산할 우회유로의 형상과 접촉 벽을 담는다.
        self.bypass_paths = {}
        # 장치별로 나눈 셀의 체적과 유로 치수를 담는다.
        self.cells = {}
        # Record the primary component that exchanges gas with each stagnant volume.
        self.stagnant = {}
        # 접합부와 펌프의 양 끝점을 원래 덱 이름으로 찾을 수 있게 한다.
        self.junctions = {
            name: {side: int(node_id(deck.cards[kind][name][side])) for side in ("from", "to")}
            for kind, name in deck.order if kind in ("junction", "pump")
        }
        # Identify the main circulator junction that closes the primary loop.
        self.pump_junction, = deck.cards["pump"]
        # Group junctions by route (primary, pump return, SCS supply and return, and secondary).
        self.junction_groups = {"primary": [], "pump_return": [], "scs_in": [], "scs_back": [], "secondary": []}
        # 각 접합부가 속한 회로를 하나씩 읽는다.
        for name, card in deck.cards["junction"].items():
            # route를 생략한 접합부는 주계통에 속한다.
            self.junction_groups[card.get("route", "primary")].append(name)
        # 정지냉각 열교환기 입력에서 관과 물측 치수를 읽는다.
        scs = deck.one("scs")
        # 정지냉각 분기에서 헬륨이 흐르는 장치 번호다.
        self.scs_node = node_id(scs["node"])
        # 관 수·관 길이와 물 입구 온도·유량을 형상 출력용으로 보관한다.
        self.scs_tube_data = dict(tubes=scs["tubes"], length_m=scs["tube_length"],
                                  water_inlet_K=scs.get("water_K"), water_kg_s=scs.get("water_kg_s"))
        # RCCS 패널 반지름은 용기 바깥 복사 공간의 외측 경계다.
        self.panel_radius = deck.one("rccs")["radius"]
        # 정지냉각 열교환기(SCHE)의 전열면적은 관 하나의 옆면적 πDL에 관 수를 곱한 값 [m²]이다.
        self.scs_area = pi * scs["tubes"] * scs["tube_D"] * scs["tube_length"]
        # 덱 순서대로 장치별 셀을 만든다.
        # 모든 노심 채널은 같은 축방향 경계를 쓰므로 같은 높이의 연료·유체 셀을 대응시킬 수 있다.
        for kind, name in deck.order:
            # 지금 펼칠 장치의 형상과 운전 입력을 꺼낸다.
            card = deck.cards[kind][name]
            # 플레넘과 배관은 각자 지정된 고도와 셀 수를 사용한다.
            if kind in ("volume", "pipe"):
                # 이 장치의 길이·체적을 개별 유체 셀로 나눈다.
                self.add_equipment(kind, name, card)
            # 노심 채널은 모든 유로가 노심의 공통 높이 경계를 쓴다.
            elif kind == "channel":
                # 연료 링인지 우회유로인지 구분할 역할을 읽는다.
                role = card["role"]
                # 나중에 같은 역할의 고체와 연결할 수 있도록 번호를 저장한다.
                self.channels[role] = name
                # 각 높이의 단면적·수력직경으로 채널 셀을 만든다.
                self.add_cells(name, role, self.core_faces, card["A"], card["D"],
                               # 경계 고도의 차는 흐름 방향과 무관한 양의 셀 길이로 넣는다.
                               abs(np.diff(self.core_faces)), shape=card.get("shape", "circular"))
            # Build stagnant volumes after their connected components have been placed.
            elif kind == "stagnant":
                # 어느 유체 체적에 연결되는 정체 공간인지 기록한다.
                self.stagnant[name] = node_id(card["vol"])
        # A stagnant volume can exchange gas with the component it connects to.
        # 유로 길이와 통과 단면적은 0이지만 헬륨을 저장하는 체적은 있다.
        for name, parent in self.stagnant.items():
            # Place the stagnant volume at the mean elevation of its connected component's faces.
            z = float(np.mean(self.cells[parent]["faces"]))
            # 통과 유로의 길이·단면은 0이지만 입력 체적만큼 기체 질량을 저장한다.
            self.add_cells(name, name, [z, z], 0., 0., [0.], volume=deck.cards["stagnant"][name]["V"])
        # 총 우회유로 대신 개별 간극과 구멍을 해석할지 확인한다.
        if split_bypass:
            # 각 우회유로에 고유한 형상과 셀을 만든다.
            self.split_bypass(deck)
        # 발열 블록을 냉각하는 채널만 따로 묶는다.
        self.fuel_channels = {role: node for role, node in self.channels.items() if role != "bypass"}
        # 병렬 운동량 계산에 사용할 순서는 연료 유로 다음 우회유로다.
        self.core_channels = (*self.fuel_channels.values(),
                              # 세부 경로가 없으면 합쳐진 우회 채널 하나를 사용한다.
                              *(self.bypass_paths or {self.channels["bypass"]: None}))

    def split_bypass(self, deck):
        # Find the aggregate bypass channel whose flow will be divided among individual paths.
        aggregate = self.channels["bypass"]
        # 제어봉공 형상이 달라지는 기준 고도 [m]를 읽는다.
        block_boundary = number(deck.cards["channel"][aggregate], "rod_boundary_z")
        # 셀 중심이 제어봉공 단면 전환 높이보다 위면 카드의 첫째 값(상부), 그 높이 이하면 둘째 값(하부)을 쓴다.
        region = (self.cells[aggregate]["z"] <= block_boundary).astype(int)
        # 블록 사이 틈, 제어봉공, 냉각공을 각각 독립 유로로 펼친다.
        for name, card in deck.cards["bypass_path"].items():
            # 상위 채널 번호와 간극 이름을 합쳐 유로를 구별한다.
            path = f"{aggregate}.{name}"
            # 구멍 수와 지름으로 형상을 정의한 카드인지 본다.
            if "holes" in card:
                # 병렬로 연결된 같은 크기의 구멍 수를 읽는다.
                count = number(card, "holes", strict=True)
                # 구멍 하나의 내경 [m]을 읽는다.
                diameter = number(card, "diameter_m", strict=True)
                # 구멍 수가 정수이고 면적·둘레가 별도로 중복 지정되지 않았는지 본다.
                if int(count) != count or "A" in card or "P" in card:
                    # 두 방식으로 입력된 유로 형상을 동시에 적용하는 일을 막는다.
                    raise ValueError(f"{path}: specify an integer hole count and diameter")
                # 같은 지름의 원형 구멍들을 병렬 유로 하나로 묶는다.
                # A는 구멍 단면적의 합, P는 젖은 원둘레의 합이다.
                card = dict(card, A=(count*pi*diameter**2/4,)*2, P=(count*pi*diameter,)*2)
            # 카드에서 상부·하부의 면적 [m²]과 젖은 둘레 [m]를 꺼낸다.
            area, perimeter = np.asarray([card["A"], card["P"]], dtype=float)
            # 상하 두 구간의 면적과 젖은 둘레가 양수인지 확인한다.
            if area.shape != (2,) or np.any(area <= 0) or np.any(perimeter <= 0):
                # 수력직경을 정의할 수 없는 유로를 여기서 거른다.
                raise ValueError(f"{path}: expected positive upper and lower area and wetted perimeter")
            # D_h = 4A/P로 높이별 수력직경을 만든다.
            # 젖은 둘레가 큰 좁은 틈은 같은 단면적에서도 수력직경이 작다.
            self.add_cells(path, name, self.core_faces, area[region], 4 * area[region] / perimeter[region],
                           abs(np.diff(self.core_faces)), shape=card.get("shape", "circular"))
            # 유로 형상을 보관해 열전달 계산에서도 같은 벽과 연결한다.
            self.bypass_paths[path] = card
        # 분할 후 실제로 흐를 경로가 있는지 확인한다.
        if not self.bypass_paths:
            # 세부 경로가 정의되지 않은 분할 요청을 거른다.
            raise ValueError("split_bypass requires bypass_path cards")
        # If any path is specified by hole count, recalculate the aggregate bypass geometry from the individual paths.
        if any("holes" in card for card in self.bypass_paths.values()):
            # The aggregate channel records the combined geometry of the bypass paths.
            # The flow solver uses the individual paths.
            group = self.cells[aggregate]
            # 같은 높이에서 병렬인 모든 우회유로 단면적을 더한다.
            group["area"] = sum(self.cells[p]["area"] for p in self.bypass_paths)
            # 각 유로의 4A/D로 젖은 둘레를 복원해 더한다.
            perimeter = sum(4*self.cells[p]["area"]/self.cells[p]["diameter"] for p in self.bypass_paths)
            # Recover the equivalent hydraulic diameter from the total flow area and wetted perimeter.
            group["diameter"] = 4*group["area"]/perimeter
            # 각 높이의 총 우회 체적은 합산 단면적×셀 길이다.
            group["volume"] = group["area"]*group["length"]

    def rated_bypass_shares(self, plant, share):
        """Distribute the rated total at equal distributed friction head."""
        # 면적 비례 분배를 사용하는 사례인지 확인한다.
        if not self.resistance_split:
            # 각 우회유로의 입구 단면적을 읽는다.
            areas = {p: self.cells[p]["area"][0] for p in self.bypass_paths}
            # 전체 우회 몫에 각 경로의 입구 면적 비를 곱한다.
            return {p: share * area / sum(areas.values()) for p, area in areas.items()}
        # 정격 입구 물성으로 각 경로의 마찰 압력강하를 구한다.
        # 과도계산에서는 셀마다 현재 온도에 해당하는 물성과 부력을 쓴다.
        gas = Helium().state(plant["pressure_Pa"], plant["inlet_K"])
        # 정격 주유량에 우회 몫을 곱해 분배할 총유량 [kg/s]을 정한다.
        total = plant["flow_kg_s"] * share
        # 한 경로에 특정 유량을 흘렸을 때의 마찰 차압을 계산한다.
        def drop(path, mass_flow):
            # 이 경로의 높이별 길이·직경·단면적을 꺼낸다.
            c = self.cells[path]
            # 좁은 평행판 틈과 원관에 각각 맞는 형상 보정계수를 택한다.
            shape = PHI_S_PARALLEL_PLATES if c["shape"] == "parallel_plates" else 1.
            # 각 축 셀의 마찰 압력강하를 더해 경로 전체의 손실 [Pa]을 구한다.
            return friction_dp(mass_flow, gas["rho"], gas["mu"], c["length"], c["diameter"],
                               c["area"], roughness=plant.get("roughness_m", 0.), phi_s=shape).sum()
        # The inner root solve finds each path's mass flow for a trial pressure drop.
        # Vary the common pressure drop until the path flows sum to the prescribed total bypass flow.
        def flows(head):
            # 주어진 차압에서 각 경로의 마찰손실이 그 차압과 같아지는 유량을 찾는다.
            return {p: brentq(lambda m: drop(p, m) - head, 0., total)
                    for p in self.bypass_paths}
        # 한 경로만으로 총유량을 흘릴 수 있는 가장 작은 차압을 탐색 상한으로 쓴다.
        upper = min(drop(p, total) for p in self.bypass_paths)
        # 경로별 유량의 합에서 총유량을 뺀 잔차가 0이 되는 차압을 구한다.
        head = brentq(lambda dp: sum(flows(dp).values()) - total, 0., upper)
        # Divide each path flow by the rated primary mass flow to obtain its flow fraction.
        return {p: m / plant["flow_kg_s"] for p, m in flows(head).items()}

    def add_equipment(self, kind, name, card):
        # 장치를 나눌 셀 수 n을 읽는다. 생략하면 한 셀로 취급한다.
        count = number(card, "n", default=1, minimum=1)
        # 셀 수를 정수로 바꿨을 때 원래 값과 달라지는지 확인한다.
        if int(count) != count:
            # 셀을 소수 개로 나눌 수 없으므로 해당 장치 이름을 알려 준다.
            raise ValueError(f"{name}: n must be an integer")
        # 검증한 셀 수를 격자 생성에 쓸 정수로 바꾼다.
        count = int(count)
        # 셀 경계의 높이 z가 직접 지정됐는지 확인한다.
        if "z" in card:
            # 지정한 높이들 [m]을 입력 순서대로 읽는다.
            z = np.asarray(card["z"], dtype=float)
        # 높이 배열이 없으면 시작 높이와 높이차로 두 끝점을 만든다.
        else:
            # 입구 z0와 출구 z0 + dz를 써서 하향 장치의 높이차 부호도 보존한다.
            z = np.array([card["z0"], card["z0"] + card["dz"]])
        # 입·출구 높이만 주어진 장치는 n개 셀의 경계 n+1개를 등간격으로 만든다.
        if len(z) == 2:
            # 두 끝점 사이를 n등분해 각 셀의 입구와 출구 높이를 정한다.
            z = np.linspace(z[0], z[-1], count + 1)
        # 경계가 셀 수보다 정확히 하나 많은지 검사한다.
        if len(z) != count + 1:
            # 경계 수가 맞지 않으면 장치 이름과 필요한 경계 수를 알려 준다.
            raise ValueError(f"{name}: expected n+1 cell elevations")
        # 체적형 장치는 주어진 체적 V를 쓰고 배관의 체적 계산은 add_cells에 맡긴다.
        volume = card["V"] if kind == "volume" else None
        # 길이 L이 없는 배관은 이웃 경계의 높이차 절댓값을 셀 길이 [m]로 사용한다.
        length = (abs(np.diff(z)) if "L" not in card and kind == "pipe"
                  # 명시한 전체 길이는 셀 수로 나눠 같은 길이를 부여하고, 길이 입력의 기본값은 0이다.
                  else np.full(count, card.get("L", 0.) / count))
        # 경계 높이, 단면적 A, 수력직경 D, 길이로 해당 장치의 셀들을 만든다.
        self.add_cells(name, card.get("label", name), z, card.get("A", 0.), card.get("D", 0.), length,
                       # 주어진 체적과 중심 높이도 함께 넘겨 해당 셀의 형상을 정한다.
                       volume=volume, center=card.get("center"))
        # 덱에 비교용 체적 V_ref가 있으면 기록하고, 없으면 앞에서 읽은 체적을 기록한다.
        self.cells[name]["declared_volume_m3"] = card.get("V_ref", volume)

    def add_cells(self, name, label, faces, area, diameter, length, *, volume=None, center=None,
                  shape="circular"):
        if name in self.cells:
            raise ValueError(f"Duplicate hydraulic node {name}")
        faces = np.asarray(faces, dtype=float)
        count = len(faces) - 1
        area = np.broadcast_to(np.asarray(area, dtype=float), (count,)).copy()
        diameter = np.broadcast_to(np.asarray(diameter, dtype=float), (count,)).copy()
        length = np.asarray(length, dtype=float)
        # 배관 체적은 셀마다 A×L이다. 체적 V가 주어진 장치는 전체 V를 n등분하여 셀 질량 계산에 쓴다.
        cell_volume = area * length if volume is None else np.full(count, volume / count)
        z = (faces[1:] + faces[:-1]) / 2 if center is None else np.full(count, center)
        if (not all(np.all(np.isfinite(values)) for values in (faces, area, diameter, length, cell_volume, z))
                or np.any(cell_volume <= 0) or np.any(area < 0) or np.any(diameter < 0) or np.any(length < 0)):
            raise ValueError(f"Invalid geometry for node {name}")
        self.cells[name] = dict(label=label, faces=faces, z=z, area=area, diameter=diameter,
                                length=length, volume=cell_volume, shape=shape)

    def collapse(self, *names):
        chain = [self.junctions[name] for name in names]
        if any(a["to"] != b["from"] for a, b in zip(chain, chain[1:])):
            raise ValueError(f"Noncontiguous junctions {names}")
        return "+".join(names), str(chain[0]["from"]), str(chain[-1]["to"])

    def routes(self, closed, include_scs, include_stagnant):
        """Build transport edges through the zero-volume devices."""
        # 체적이 없는 펌프·밸브는 양옆 유체 셀을 직접 연결한다.
        # The open-core domain contains the in-vessel route. The closed loop also includes the pump return.
        groups = self.junction_groups
        # 주계통의 접합을 덱 순서로 하나씩 조사한다.
        for name in groups["primary"]:
            # 양 끝에 위치한 유체 장치 번호를 얻는다.
            _, left, right = self.collapse(name)
            # 폐루프면 전체를, 열린 노심이면 두 끝이 모두 노심 영역인 접합만 포함한다.
            if closed or (left in self.core_path and right in self.core_path):
                # 대체할 수 있는 상위 우회 채널의 번호를 읽는다.
                bypass = self.channels["bypass"]
                # 접합 끝점에 분할 전 우회 채널이 있는지 검사한다.
                if self.bypass_paths and bypass in (left, right):
                    # 각 세부 유로가 같은 플레넘에 개별적으로 연결돼야 한다.
                    for path in self.bypass_paths:
                        # 원래 접합의 우회 채널 쪽 끝점만 개별 경로 이름으로 바꿔 넘긴다.
                        yield f"{name}.{path}", path if left == bypass else left, path if right == bypass else right, "primary"
                # 우회유로 분할이 필요 없는 접합을 처리한다.
                else:
                    # 원래의 두 유체 셀 사이를 주계통 경로로 등록한다.
                    yield name, left, right, "primary"
        # 폐루프에는 순환기 출구에서 주계통으로 돌아가는 연결이 필요하다.
        if closed:
            # Collapse the pump and its return junctions into one connection between the adjacent fluid cells.
            yield (*self.collapse(*groups["pump_return"], self.pump_junction), "primary")
        # 정지냉각 분기가 설치된 경우에 그 경로를 더한다.
        if include_scs:
            # 냉각기로 향하는 경로와 계통으로 복귀하는 경로를 각각 만든다.
            for route in ("scs_in", "scs_back"):
                # Check that the current leg of the SCS loop has at least one junction.
                if not groups[route]:
                    # 끊긴 정지냉각 경로의 이름을 표시한다.
                    raise ValueError(f"Missing SCS junctions for {route}")
                # Represent each chain of zero-volume devices by a single face between the fluid cells at its ends.
                yield (*self.collapse(*groups[route]), route)
        # 정체 체적을 질량수지에 포함하는 사례인지 본다.
        if include_stagnant:
            # Look up the component connected to each stagnant volume.
            for node, parent in self.stagnant.items():
                # Include the connection only if that component belongs to the modeled flow domain.
                if closed or parent in self.core_path:
                    # Orient the mass-exchange face from the connected component into the stagnant volume.
                    yield node, parent, node, "stagnant"


class Loop:
    def __init__(self, deck, geometry, closed, include_scs, *, include_stagnant=True):
        # 입·출구 외부 경계를 사용할지 결정할 회로 유형을 저장한다.
        self.closed = closed
        # 이후 셀 이름과 물리 치수를 찾을 형상 객체다.
        self.geometry = geometry
        # 정격 조건과 마찰 거칠기가 담긴 플랜트 카드를 읽는다.
        plant = deck.one("plant")
        # 분기 유량 몫의 기준이 되는 정격 주유량 [kg/s]이다.
        self.rated_flow = number(plant, "flow_kg_s", strict=True)
        # 개방 경계 유입과 정격 온도 초기 추정에 쓸 입구 온도 [K]다.
        self.inlet_temperature = number(plant, "inlet_K", strict=True)
        # 노심 채널마다 정격 주유량 중 차지하는 몫을 읽는다.
        self.shares = {name: number(card, "share", strict=True) for name, card in deck.cards["channel"].items()}
        # Check whether the total bypass flow is distributed over individually modeled paths.
        if geometry.bypass_paths:
            # Remove the aggregate channel's flow fraction before assigning it to the individual bypass paths.
            total = self.shares.pop(geometry.channels["bypass"])
            # 같은 총 우회 몫을 세부 유로별로 나눠 등록한다.
            self.shares.update(geometry.rated_bypass_shares(plant, total))
        # 정격 압력손실 보정에서 사용할 구간별 목표값이다.
        self.loss_cards = deck.cards["loss"]
        # 이 사례에 포함된 유체 장치 사이의 연결을 만든다.
        routes = list(geometry.routes(closed, include_scs, include_stagnant))
        # Map each deck junction to its computational face for reporting.
        self.active_connections = []
        # 연결의 양끝에 등장하는 장치만 계산 영역에 속한다.
        active = {node for _, a, b, _ in routes for node in (a, b)}
        # 장치별 셀 번호, 셀 이름, 면 연결을 같은 순서로 만들기 시작한다.
        self.cells, self.names, edges = {}, [], []
        # 질량·마찰·부력 계산에 공통으로 필요한 다섯 가지 셀 치수다.
        columns = ("volume", "area", "diameter", "length", "z")
        # 같은 종류의 치수가 전체 셀 번호 순으로 놓이게 모은다.
        data = {key: [] for key in columns}
        # Collect primary and SCS flow fractions, friction shape factors and face elevations for each cell.
        flow_share, scs_share, phi, inlets, outlets = [], [], [], [], []
        # 활성 장치에 연속 셀 번호를 매긴다.
        # 각 셀의 형상, 주루프·정지냉각 유량 몫과 장치 내부에서 이웃한 셀 쌍을 함께 저장한다.
        for name, card in geometry.cells.items():
            # 이 사례의 수송 경로에 포함되지 않은 장치인지 본다.
            if name not in active:
                # 제외된 장치에는 상태 변수나 운동량 항을 배정하지 않는다.
                continue
            # 이 장치가 몇 개의 유체 체적으로 나뉘었는지 센다.
            n = len(card["volume"])
            # 직전 장치의 마지막 셀 다음부터 연속 번호를 배정한다.
            cells = np.arange(len(self.names), len(self.names) + n)
            # 장치 이름으로 해당하는 모든 셀을 찾을 수 있게 한다.
            self.cells[name] = cells
            # 여러 셀이면 장치 이름에 1부터 시작하는 축 셀 번호를 붙인다.
            self.names.extend([name] if n == 1 else [f"{name}.{i + 1}" for i in range(n)])
            # 체적·면적·직경·길이·고도를 같은 셀 순서로 옮긴다.
            for key in columns:
                # 현재 장치의 축방향 치수를 앞 장치의 값 뒤에 잇는다.
                data[key].extend(card[key])
            # 정체 공간과 SCS 전용 장치는 주유량 몫이 0이고, 분기 없는 주배관은 1이다.
            main = 0.0 if name in geometry.stagnant or name == geometry.scs_node else self.shares.get(name, 1.0)
            # 정지냉각 순환도 이 장치를 통과한다면 그 유량 몫을 구한다.
            scs = self._scs_share(name) if include_scs else 0.0
            # 이 장치의 모든 축 셀에 같은 주유량 몫을 배정한다.
            flow_share.extend([main] * n)
            # 같은 축 셀들에 정지냉각 유량 몫도 배정한다.
            scs_share.extend([scs] * n)
            # 셀 단면이 평행판인지 원관인지에 맞춰 층류 마찰 보정을 저장한다.
            phi.extend([PHI_S_PARALLEL_PLATES if card["shape"] == "parallel_plates" else 1.0] * n)
            # 각 셀의 기준 흐름 방향 입구 고도를 모은다.
            inlets.extend(card["faces"][:-1])
            # 출구 고도를 같은 순서로 모아 부력항에 쓴다.
            outlets.extend(card["faces"][1:])
            # 장치 내부의 이웃 셀마다 수송면과 회로별 유량 몫을 기록한다.
            edges.extend((a, b, main, scs, bool(main or name == geometry.scs_node))
                         # 마지막 셀에는 이 장치 안의 다음 셀이 없으므로 쌍에서 빠진다.
                         for a, b in zip(cells[:-1], cells[1:]))
        # 서로 다른 장치 사이에서는 앞 장치의 마지막 셀과 뒤 장치의 첫 셀이 한 면을 공유한다.
        # 분기점에는 해당 유로의 유량 몫을 적용한다.
        for name, left, right, kind in routes:
            # 주계통의 장치 사이 접합인지 본다.
            if kind == "primary":
                # 분기 유로 쪽에 지정된 유량 몫을 쓰고 주배관 사이면 1을 쓴다.
                fraction = self.shares.get(left, self.shares.get(right, 1.0))
                # 양끝이 모두 SCS 경로에 속할 때에만 이 면에도 SCS 유량이 흐른다.
                scs = fraction if include_scs and self._scs_share(left) and self._scs_share(right) else 0.0
            # SCS 전용 접합과 정체 체적 접합의 몫을 정한다.
            else:
                # 둘 다 주유량 몫은 0이며 SCS 전용 접합에만 분기 유량 전체가 흐른다.
                fraction, scs = 0.0, float(kind != "stagnant")
            # 외부 접합에 대응할 새 수송면 번호를 정한다.
            edge = len(edges)
            # Connect the two end cells. Exclude the SCS return face from the spanning tree used for mass balance.
            edges.append((self.cells[left][-1], self.cells[right][0], fraction, scs, kind != "scs_back"))
            # 여러 접합을 거치는 체적 없는 장치 경로인지 이름으로 구분한다.
            if "+" in name:
                # 체적 없는 기기의 양쪽 포트는 같은 면 유량을 쓰며, 결과에는 원래의 접합부 이름별로 표시한다.
                for junction in name.split("+"):
                    # 원래 접합 하나의 두 포트 번호를 읽는다.
                    link = geometry.junctions[junction]
                    # 그 접합에서도 같은 수송면의 질량유량을 보고하도록 연결한다.
                    self.active_connections.append((junction, str(link["from"]), str(link["to"]), kind, edge))
            # 단일 접합은 계산면 하나와 직접 대응한다.
            else:
                # 접합 이름과 양끝 장치, 면 번호를 함께 저장한다.
                self.active_connections.append((name, left, right, kind, edge))
        # Assemble each geometric quantity into one array in global cell order.
        for key, values in data.items():
            # 이후 물성 배열과 같은 셀 번호로 바로 계산할 수 있도록 배열로 바꾼다.
            setattr(self, key, np.asarray(values))
        # 주루프 유량에 곱할 셀별 비율이다.
        self.main_share = np.asarray(flow_share)
        # 정지냉각 유량에 곱할 셀별 비율이다.
        self.scs_share = np.asarray(scs_share)
        # 압력손실식에서 쓸 셀별 단면 형상 보정계수다.
        self.phi = np.asarray(phi)
        # 입·출구 고도를 짝지어 높이차 계산에 쓴다.
        self.z_in, self.z_out = np.asarray(inlets), np.asarray(outlets)
        # 고도차에 부호를 남겨 상승·하강 유로에서 중력항의 방향을 구분한다.
        self.dz = self.z_out - self.z_in
        # 마찰 상관식에 입력할 배관 절대 거칠기 [m]다.
        self.roughness = number(plant, "roughness_m")
        # 주유량이 흐르고 길이와 직경이 양수인 셀만 분포마찰 계산에 넣는다.
        self.friction_cells = np.flatnonzero((self.main_share > 0) & (self.diameter > 0) & (self.length > 0))
        # 아래 관성 합산에도 같은 주유로 셀 번호를 쓴다.
        path = self.friction_cells
        # The inertial pressure drop [Pa] is dṁ/dt times the sum of (L/A) × flow_fraction² over the primary path.
        # In a shared section, the cross term uses the product of the primary and SCS flow fractions.
        self.inertia = float(np.sum(self.length[path] * self.main_share[path]**2 / self.area[path]))
        # 공용 구간에서는 SCS 유량 변화도 주루프 운동량 수지에 반영한다.
        self.shared_inertia = float(np.sum(self.length[path] * self.main_share[path] * self.scs_share[path]
                                           / self.area[path]))
        # In the open-core domain, primary flow enters the first fluid cell through the inlet boundary.
        self.inlet = self.cells[geometry.core_path[0]][0]
        # 병렬 노심 유로들로 분배되기 직전의 상부 플레넘 셀이다.
        self.upper = self.cells[node_id(plant["core_inlet_node"])][0]
        # 병렬 유로가 합쳐지는 출구의 마지막 셀이다.
        self.outlet = self.cells[geometry.core_path[-1]][-1]
        # Unpack the face endpoints, primary and SCS flow fractions, and the mask used to build the spanning tree.
        left, right, self.main_route, self.scs_route, tree_edges = np.asarray(edges).T
        # 면 양끝의 번호를 셀 배열의 정수 인덱스로 사용한다.
        self.left, self.right = left.astype(int), right.astype(int)
        # 행은 병렬 유로, 열은 각 유로의 축방향 셀이 되도록 배열을 만든다.
        self.core_cells = np.array([self.cells[node] for node in geometry.core_channels])
        # 모든 셀을 우선 노심 유로 밖이라는 표시 −1로 채운다.
        channel_of = np.full(len(self.names), -1)
        # 노심 셀 위치에만 해당 유로의 행 번호를 기록한다.
        channel_of[self.core_cells] = np.arange(len(self.core_cells))[:, None]
        # 면의 어느 한 끝이 노심 셀이면 그 유로 번호를 가져온다.
        self.core_edge_channel = np.maximum(channel_of[self.left], channel_of[self.right])
        # 유로 번호가 배정된 면만 병렬 노심 유량 해를 적용한다.
        self.core_edges = self.core_edge_channel >= 0
        # 상부 플레넘에서 각 노심 유로로 들어가는 면을 고른다.
        self.core_feed_edges = (self.left == self.upper) & self.core_edges
        # 각 노심 유로에서 출구 플레넘으로 나오는 면을 고른다.
        self.core_exit_edges = (self.right == self.outlet) & self.core_edges
        # 유로별 정격 유량 몫을 질량유량 [kg/s]으로 환산한다.
        self.rated_core_flow = self.rated_flow * np.array([self.shares[node] for node in geometry.core_channels])
        # 덱에서 공통 플레넘 차압을 지정할 때 여기에 값을 채운다.
        self.rated_plenum_drop = None
        # Build the spanning tree used to balance face flows against storage and discharge in each cell.
        self._build_tree(tree_edges)

    def bypass_flow_at_head(self, head, density, viscosity):
        """Friction-only forward capacities at the local temperatures and static plenum drop."""
        # 공통 플레넘 차압을 만족하는 유로별 해를 모은다.
        flows = {}
        # Subtract the path's hydrostatic pressure difference gΣρΔz from the common plenum pressure drop.
        # Solve for the flow [kg/s] at which total wall friction accounts for the remaining pressure drop.
        for name in self.geometry.bypass_paths:
            # 현재 유로의 축 셀 번호만 고른다.
            i = self.cells[name]
            # 각 높이의 온도에 해당하는 밀도와 점도를 가져온다.
            rho, mu = density[i], viscosity[i]
            # 공통 차압에서 정수압차를 빼서 마찰에 쓸 수 있는 차압을 구한다.
            drive = head - GRAVITY * (rho @ self.dz[i])
            # 시험 유량에서 마찰손실과 구동 차압이 얼마나 어긋나는지 계산한다.
            def residual(flow):
                # 셀별 마찰손실의 합에서 이 경로의 구동 차압을 뺀다.
                return friction_dp(flow, rho, mu, self.length[i], self.diameter[i], self.area[i],
                                   roughness=self.roughness, phi_s=self.phi[i]).sum() - drive

            # 잔차가 0인 순방향 질량유량을 전체 정격유량 이내에서 찾는다.
            flows[name] = brentq(residual, 0., self.rated_flow)
        # 각 우회유로 이름에 대응하는 유량 [kg/s]을 반환한다.
        return flows

    def heated_rated_flows(self, state):
        # 노심 위·아래 공간 사이의 같은 압력차에서 틈새마다 흐를 양을 먼저 구한다.
        # 정격 유량 중 나머지를 연료 유로에 나누므로 틈새 유량을 연료 냉각 유량에 중복해서 더하지 않는다.
        bypass = self.bypass_flow_at_head(self.rated_plenum_drop, state["rho"], state["mu"])
        fuel_total = self.rated_flow - sum(bypass.values())
        if fuel_total <= 0:
            raise ValueError("Calculated rated bypass exceeds the vessel inlet flow")
        fuel_nodes = self.geometry.fuel_channels.values()
        fuel_share = sum(self.shares[n] for n in fuel_nodes)
        fuel = {n: fuel_total * self.shares[n] / fuel_share for n in fuel_nodes}
        return np.array([*fuel.values(), *bypass.values()])

    def set_vessel_rated_flows(self, flows):
        """Commit the converged vessel split to both circuits sharing the core."""
        fractions = flows / self.rated_flow
        self.rated_core_flow = flows.copy()
        self.shares.update(zip(self.geometry.core_channels, fractions, strict=True))
        # 정상상태에서 구한 새 유량 몫을 셀·접합면 모두에 반영한다.
        # 이어서 같은 몫으로 주루프와 공용 구간의 관성도 다시 합산한다.
        self.main_share[self.core_cells] = fractions[:, None]
        self.main_route[self.core_edges] = fractions[self.core_edge_channel[self.core_edges]]
        if np.any(self.scs_share[self.core_cells]):
            self.scs_share[self.core_cells] = fractions[:, None]
            self.scs_route[self.core_edges] = fractions[self.core_edge_channel[self.core_edges]]
        cells = self.friction_cells
        self.inertia = float(np.sum(self.length[cells] * self.main_share[cells]**2 / self.area[cells]))
        self.shared_inertia = float(np.sum(self.length[cells] * self.main_share[cells]
                                           * self.scs_share[cells] / self.area[cells]))

    def _scs_share(self, node):
        return self.shares.get(node, float(node in self.geometry.core_path or node == self.geometry.scs_node))

    def balance(self, flow):
        # 면의 양의 방향은 left → right다.
        # 셀별로 들어오는 유량에서 나가는 유량을 빼면 순질량 유입률 [kg/s]이다.
        size = len(self.names)
        return (np.bincount(self.right, weights=flow, minlength=size)
                - np.bincount(self.left, weights=flow, minlength=size))

    def _build_tree(self, tree_edges):
        main = self.balance(self.main_route)
        # Check mass conservation for a unit primary flow through the network.
        # In the open-core case, a unit inflow and an equal outflow close the balance at the boundary cells.
        if not self.closed:
            main[self.inlet] += 1
            main[self.outlet] -= 1
        if not np.allclose(main, 0, atol=1e-12) or not np.allclose(self.balance(self.scs_route), 0, atol=1e-12):
            raise ValueError("Junction flow shares do not balance at all cells")
        self.tree = tuple(reversed(self.spanning_tree(self.outlet, tree_edges)))
        if self.closed:
            pump, = [edge for name, _, _, _, edge in self.active_connections if name == self.geometry.pump_junction]
            fixed = tree_edges.copy()
            fixed[pump] = False
            self.pump_flow_tree = tuple(reversed(self.spanning_tree(self.outlet, fixed)))

    def spanning_tree(self, root, tree_edges):
        # 각 셀에서 이동할 수 있는 이웃과 면 번호를 모은다.
        links = [[] for _ in self.names]
        # 한 면의 양쪽 셀을 한 쌍으로 읽는다.
        for edge, (left, right) in enumerate(zip(self.left, self.right)):
            # 질량 보정이나 압력 복원에 허용된 면만 사용한다.
            if tree_edges[edge]:
                # 왼쪽에서 오른쪽으로 따라가면 면의 기준 방향과 같아 부호가 +1이다.
                links[left].append((right, edge, 1))
                # 같은 면을 반대로 따라갈 때는 부호가 −1이다.
                links[right].append((left, edge, -1))
        # Start the breadth-first search at the reference cell.
        seen, queue, tree = {root}, deque([root]), []
        # 기준 셀에서 너비 우선으로 이웃을 방문해 각 셀까지 경로를 하나씩 정한다.
        # sign은 그 경로를 지날 때 접합면의 기준 방향과 일치하면 +1이다.
        while queue:
            # 대기 중인 셀 하나를 꺼내 이웃 탐색의 출발점으로 둔다.
            parent = queue.popleft()
            # 이 셀에서 닿을 수 있는 이웃·면 번호·방향을 차례로 본다.
            for child, edge, sign in links[parent]:
                # 이미 방문한 셀을 다시 연결하면 폐회로가 생긴다.
                if child not in seen:
                    # 이웃에 이르는 경로가 결정됐음을 표시한다.
                    seen.add(child)
                    # 이 이웃의 다음 연결도 찾도록 대기열 끝에 넣는다.
                    queue.append(child)
                    # Store the face and its orientation for each parent–child link in the spanning tree.
                    tree.append((parent, child, edge, sign))
        # 활성 셀이 모두 기준 셀에서 도달 가능한지 검사한다.
        if len(seen) != len(self.names):
            # 연결이 끊기면 전 셀의 보정 유량이나 압력을 복원할 수 없다.
            raise ValueError("Disconnected HAMSTER equipment in the minilite domain")
        # 기준 셀에서 바깥으로 방문한 순서의 연결 목록을 돌려준다.
        return tree

    def faces(self, main, scs, storage, release_node, released, core_flow=None, *, fixed_pump=False):
        # 주회로와 정지냉각계통의 유량에 각 경로의 분배율을 곱해 면별 기본 유량을 만든다.
        flow = self.main_route * main + self.scs_route * scs
        # 노심 병렬유로의 유량을 별도로 계산했는지 확인한다.
        if core_flow is not None:
            # 노심에 속한 면은 각 면이 속한 채널의 계산 유량으로 바꾼다.
            flow[self.core_edges] = core_flow[self.core_edge_channel[self.core_edges]]
        # Start with the change in stored mass per second in each cell [kg/s].
        demand = storage.copy()
        # Add all discharges to the cell's flow requirement, including break and relief flow at the same node.
        np.add.at(demand, release_node, released)
        # Work from the tree leaves toward the outlet, carrying each branch's storage and discharge at its face.
        # For prescribed pump flow, use the tree that leaves the pump face out of the correction.
        for parent, child, edge, sign in (self.pump_flow_tree if fixed_pump else self.tree):
            # Add the branch requirement [kg/s] with the sign of the connecting face.
            flow[edge] += sign * demand[child]
            # Pass the subtree's mass-flow requirement to the parent cell.
            demand[parent] += demand[child]
        # A closed loop has no external outflow. Open-loop outflow equals inflow minus total storage and discharge.
        return flow, 0.0 if self.closed else main - demand[self.outlet]

    def cell_flow(self, faces, main, boundary_out):
        """Throughflow for heat transfer, from adjacent face mass-flux magnitudes."""
        # 셀로 들어오는 양과 나가는 양을 방향별로 모은다.
        # 두 크기의 평균을 벽면 대류와 Re에 쓸 대표 질량유량으로 삼는다.
        upstream = np.bincount(self.right, weights=np.maximum(faces, 0), minlength=len(self.names))
        # 음의 면 유량은 오른쪽에서 왼쪽으로 흐르므로 왼쪽 셀의 유입량에 더한다.
        upstream += np.bincount(self.left, weights=np.maximum(-faces, 0), minlength=len(self.names))
        # 양의 면 유량은 왼쪽 셀을 떠나므로 그 셀의 유출량으로 센다.
        downstream = np.bincount(self.left, weights=np.maximum(faces, 0), minlength=len(self.names))
        # 음의 면 유량의 크기는 오른쪽 셀의 유출량에 더한다.
        downstream += np.bincount(self.right, weights=np.maximum(-faces, 0), minlength=len(self.names))
        # 외부 경계가 있는 회로에서는 경계를 통과하는 유량도 포함한다.
        if not self.closed:
            # 지정된 주회로 입구 유량을 입구 셀의 유입량에 더한다.
            upstream[self.inlet] += main
            # 출구에서 역류하는 경우 그 크기를 출구 셀의 유입량에 더한다.
            upstream[self.outlet] += max(0.0, -boundary_out)
            # 출구를 통해 빠져나가는 양은 출구 셀의 유출량에 더한다.
            downstream[self.outlet] += max(0.0, boundary_out)
        # 셀별 유입량과 유출량을 평균해 열전달 계산의 대표 질량유량 [kg/s]을 반환한다.
        return (upstream + downstream) / 2

    def transport(self, heat, faces, main, outlet, slope, intercept, h_in, release_node, released):
        # Use the upwind cell's enthalpy on each face. The donor cell changes when flow reverses.
        upstream = np.where(faces >= 0, self.left, self.right)
        # 각 면의 유량 부호에 따라 기체를 받는 하류 셀을 정한다.
        downstream = np.where(faces >= 0, self.right, self.left)
        # 흐름 방향은 셀 선택에 반영했으므로 전달량에는 질량유량의 크기 [kg/s]를 쓴다.
        flow = abs(faces)
        # 상류 엔탈피를 h ≈ slope·T + intercept로 쪼개 미지 온도의 계수는 행렬에, 상수항은 우변에 넣는다.
        # ṁh의 단위는 W다.
        np.add.at(heat.matrix, (upstream, upstream), flow * slope[upstream])
        # 같은 상류 온도에 비례해 들어오는 에너지를 하류 셀 방정식에 반대 부호로 넣는다.
        np.add.at(heat.matrix, (downstream, upstream), -flow * slope[upstream])
        # 상류 셀이 내보내는 엔탈피의 상수항을 그 셀의 열수지 우변에서 뺀다.
        np.add.at(heat.rhs, upstream, -flow * intercept[upstream])
        # 같은 상수항을 하류 셀의 우변에 더해 두 셀 사이의 에너지 이동을 맞춘다.
        np.add.at(heat.rhs, downstream, flow * intercept[upstream])
        # 방출 기체가 가져가는 엔탈피의 온도 계수를 방출 셀의 대각항에 더한다.
        np.add.at(heat.matrix, (release_node, release_node), released * slope[release_node])
        # 같은 방출 엔탈피의 상수항은 그 셀의 우변에서 뺀다.
        np.add.at(heat.rhs, release_node, -intercept[release_node] * released)
        # 개방 회로에는 내부 면 외에 외부 입구와 출구를 통한 에너지 이동도 있다.
        if not self.closed:
            # Add the incoming enthalpy flow ṁh_in [W] to the inlet cell's energy balance.
            heat.rhs[self.inlet] += main * h_in
            # 출구로 나가는 유량이 양수이면 출구 셀 온도에 곱할 유출 계수를 더한다.
            heat.matrix[self.outlet, self.outlet] += max(0.0, outlet) * slope[self.outlet]
            # 출구로 역류하면 유입 엔탈피를 더하고, 밖으로 흐르면 출구 엔탈피의 상수항을 뺀다.
            heat.rhs[self.outlet] += max(0.0, -outlet) * h_in - max(0.0, outlet) * intercept[self.outlet]

    def friction_cells_Pa(self, flow, density, viscosity, scs=0.0):
        i = self.friction_cells
        flows = flow * self.main_share[i] + scs * self.scs_share[i]
        drop = friction_dp(flows, density[i], viscosity[i], self.length[i],
                           self.diameter[i], self.area[i], roughness=self.roughness, phi_s=self.phi[i])
        return i, drop * self.main_share[i]

    def calibrate_losses(self, density, viscosity):
        """Fit residual local losses to the source's PSID segment targets at rated flow."""
        # Store the distributed friction drop [Pa] for each cell at rated flow. Non-pipe entries start at zero.
        friction = np.zeros(len(self.names))
        # 정격 유량과 정격 물성으로 마찰 셀들의 압력강하를 계산한다.
        i, rated_loss = self.friction_cells_Pa(self.rated_flow, density, viscosity)
        # 구한 압력강하를 전체 셀 배열의 해당 위치에 놓는다.
        friction[i] = rated_loss
        # 자체 기준 단면이 없는 플레넘·출구의 국부손실은 이웃 배관을 기준으로 잡는다.
        # 각 셀의 체적과 질량은 별도로 계산한다.
        self.loss_calibration = {}
        # 구간 이름으로 기준 셀과 국부손실 계수를 찾을 표다.
        self.loss_sections = {}
        # 아래 세 목록에는 같은 순서로 기준 셀·계수·SCS 공용 여부를 쌓는다.
        nodes, coeffs, shared = [], [], []
        # 정격 유량에서 구간 목표 손실 [Pa] 중 벽마찰로 이미 설명되는 몫을 뺀다.
        # 양의 잔차만 국부손실 계수로 환산한다.
        for name, segment in self.loss_cards.items():
            # 이 손실 구간의 기준 장치에 해당하는 셀 번호를 찾는다.
            j = self.cells.get(node_id(segment["ref"]))
            # 기준 장치가 이번 모형의 유체 영역에 들어 있는지 확인한다.
            if j is None:
                # 영역 밖의 장치에는 이 구간 손실을 적용하지 않는다.
                continue
            # 덱에서 이 구간의 분포마찰에 포함할 장치 번호를 읽는다.
            keys = [node_id(n) for n in np.atleast_1d(segment.get("cells", ())).tolist()]
            # If the loss card names the aggregate bypass, use the individual flow paths in its place.
            nodes_for_loss = [path for key in keys for path in (
                self.geometry.bypass_paths if key == self.geometry.channels["bypass"] and self.geometry.bypass_paths
                else (key,))]
            # 활성 장치에 속하는 축 셀 번호를 모두 모은다.
            indices = [idx for key in nodes_for_loss if key in self.cells for idx in self.cells[key]]
            # 이 구간에서 관 벽마찰로 생기는 정격 압력강하를 합산한다.
            wall_loss = float(friction[indices].sum())
            # 덱에 주어진 해당 구간의 전체 정격 압력손실 [Pa]이다.
            target = number(segment, "dp")
            # 목표에서 분포마찰을 뺀 양의 차이만 국부손실에 배정한다.
            remainder = max(0.0, target - wall_loss)
            # 기준 장치의 마지막 셀 밀도를 국부손실 환산에 사용한다.
            ref = j[-1]
            # Choose the coefficient in Δp = Cṁ|ṁ|/ρ to reproduce the remaining rated pressure loss.
            coefficient = remainder * density[ref] / self.rated_flow**2
            # 과도계산에서 밀도를 읽을 기준 셀 번호를 보관한다.
            nodes.append(ref)
            # 이 구간의 보정 계수를 같은 순서로 보관한다.
            coeffs.append(coefficient)
            # SCS 유량도 이 구간의 국부손실을 일으키는지 표시한다.
            shared.append(bool(segment.get("shared_scs", False)))
            # 밸브 등에서 이름으로 이 구간 손실을 다시 찾을 수 있게 한다.
            self.loss_sections[name] = (ref, coefficient)
            # 목표·분포마찰·잔여 국부손실을 Pa 단위로 기록해 보정값을 대조한다.
            self.loss_calibration[name] = dict(target_Pa=target, friction_Pa=wall_loss, form_Pa=remainder)
        # 기준 셀 번호들을 한 번에 밀도 배열에 적용할 수 있게 한다.
        self.loss_nodes = np.array(nodes, dtype=int)
        # 구간들의 국부손실 계수를 같은 순서의 배열로 둔다.
        self.loss_coeff = np.asarray(coeffs)
        # 공용 구간에서만 SCS 유량을 합산하도록 마스크를 만든다.
        self.loss_shared = np.asarray(shared, dtype=bool)

    def loss(self, flow, density, viscosity, scs=0.0):
        _, pipe_loss = self.friction_cells_Pa(flow, density, viscosity, scs)
        section_flow = flow + scs * self.loss_shared
        # 국부손실은 ṁ|ṁ|/ρ에 비례한다. SCS와 공유하는 구간에는 두 회로를 합한 유량을 사용한다.
        form = np.sum(section_flow * abs(section_flow) * self.loss_coeff / density[self.loss_nodes])
        return float(pipe_loss.sum()), float(form)

    def buoyancy(self, density):
        # 셀 내부와 접합부의 높이차에 대해 −gρΔz를 합한다.
        # 폐루프에서 뜨거운 쪽과 차가운 쪽의 밀도차가 자연순환을 구동한다.
        local = self.main_share * density * self.dz
        z_ends = self.z_in[self.right] - self.z_out[self.left]
        junction = self.main_route * z_ends * (density[self.left] + density[self.right]) / 2
        return float(-GRAVITY * (local.sum() + junction.sum()))

    def momentum(self, old, dt, driving_head, density, viscosity, check_valve, *, valve_drag=0., pump_slope=0., scs=0.):
        # 기체를 밀어 주는 압력과 관·밸브의 저항을 함께 본다. 흐르던 기체에는 관성이 있어 유량이 서서히 바뀐다.
        """Freeze each path resistance at its previous flow, as in MiniLite."""
        # 관 마찰을 계산할 셀의 인덱스를 가져온다.
        i = self.friction_cells
        # 각 셀이 주회로 총 유량에서 담당하는 분율을 읽는다.
        share = self.main_share[i]
        # 정지냉각계통 유량 중 각 셀을 지나는 몫 [kg/s]을 구한다.
        branch = scs * self.scs_share[i]
        # 이전 유량에서 압력손실을 유량으로 나누어 이번 스텝의 저항으로 쓴다.
        # Use 10⁻¹² kg/s as the minimum reference flow to avoid division by zero.
        reference = np.maximum(abs(old * share + branch), 1e-12)
        # 기준 유량에서 각 셀의 벽마찰 압력강하 [Pa]를 계산한다.
        resistance = friction_dp(reference, density[i], viscosity[i], self.length[i],
                                 # 마찰 계산에는 셀별 수력직경·단면적과 배관 거칠기를 쓴다.
                                 self.diameter[i], self.area[i], roughness=self.roughness,
                                 # 단면 형상 보정까지 적용한 압력강하를 기준 유량으로 나눠 선형화한 저항을 얻는다.
                                 phi_s=self.phi[i]) / reference
        # 각 국부손실 위치에서도 이전 유량의 크기와 밀도를 써서 저항을 구한다.
        local = self.loss_coeff * abs(old + scs * self.loss_shared) / density[self.loss_nodes]
        # 셀 마찰, 국부손실, 밸브 항을 주회로 유량에 곱해질 총 저항으로 합친다.
        drag = (resistance * share**2).sum() + local.sum() + valve_drag * abs(old)
        # 정지냉각계통 유량이 공유 구간에서 만드는 압력강하를 따로 모은다.
        offset = (resistance * share * branch).sum() + (local * scs * self.loss_shared).sum()
        # 유체 관성 계수를 시간 간격으로 나눠 이번 스텝의 관성항을 만든다.
        inertia = self.inertia / dt
        # Solve for flow using inertia, the driving pressure, shared-branch losses, resistance and pump-curve slope.
        flow = (inertia * old + driving_head - offset) / (inertia + drag - pump_slope)
        # 체크밸브가 있으면 역류를 0으로 제한하고 그 외에는 계산한 유량의 부호를 유지한다.
        return max(0., flow) if check_valve else flow

    def reynolds(self, cell_flow, viscosity):
        result = np.zeros(len(self.names))
        i = np.flatnonzero(self.diameter > 0)
        result[i] = reynolds(cell_flow[i], self.diameter[i], self.area[i], viscosity[i])
        return result


class NodalPressure:
    """Recover the prescribed-flow primary loop's local pressures from face momentum."""

    def __init__(self, deck, loop):
        # 압력을 복원할 셀·면 연결은 이미 구성한 유체 루프를 따른다.
        self.loop = loop
        # 절대압이 주어지는 기준 플레넘의 장치 번호를 읽는다.
        self.reference = node_id(deck.one("plant")["pressure_ref_node"])
        # 기준 플레넘이 단일 유체 셀인지 확인하며 번호를 꺼낸다.
        reference_cell, = loop.cells[self.reference]
        # 기준점에 관의 수력직경이 정의됐는지 확인한다.
        if loop.diameter[reference_cell] > 0:
            # 압력 복원은 입력에서 정한 플레넘을 기준으로 시작한다.
            raise ValueError("The nodal pressure reference must be a plenum")
        # 뒤에서 절대압을 고정할 전체 셀 번호를 보관한다.
        self.reference_cell = reference_cell
        # 한 면마다 왼쪽·오른쪽 셀 번호를 두 행으로 쌓는다.
        self.ends = ends = np.stack((loop.left, loop.right))
        # 각 끝점에 실제 관 단면이 있는지 표시한다.
        self.pipe = loop.diameter[ends] > 0
        # 관이 없는 쪽은 수식 분모가 0이 되지 않게 계산용 면적 1을 둔다.
        self.area = np.where(self.pipe, loop.area[ends], 1.0)
        # 같은 이유로 비배관 끝점에 계산용 직경 1을 둔다.
        self.diameter = np.where(self.pipe, loop.diameter[ends], 1.0)
        # Each face connects two cell centers. Split the center-to-center pressure drop at the face.
        # 양쪽 관 길이의 절반씩이 마찰에 들어간다.
        self.length = np.where(self.pipe, loop.length[ends] / 2, 0.0)
        # 양 끝의 마찰 계산에 각 셀의 단면 형상계수를 적용한다.
        self.phi = loop.phi[ends]
        # 각 셀 중심과 공통면 사이의 부호 있는 높이차를 구한다.
        self.dz = np.stack((loop.z_out[loop.left] - loop.z[loop.left],
                            loop.z[loop.right] - loop.z_in[loop.right]))
        # Smooth flow reversal over a small mass-flow interval [kg/s] when evaluating the loss coefficient.
        # Use 10⁻⁴ of the rated face flow, with a minimum smoothing width of 10⁻⁶ kg/s.
        self.epsilon = np.maximum(loop.rated_flow * loop.main_route * 1e-4, 1e-6)

        # 플레넘에서 관으로 들어가는 면을 고른다.
        self.inlet_face = ~self.pipe[0] & self.pipe[1]
        # 관에서 플레넘으로 나오는 면을 고른다.
        self.outlet_face = self.pipe[0] & ~self.pipe[1]
        # 양쪽 모두 관인 내부 접합면을 고른다.
        self.internal_face = self.pipe[0] & self.pipe[1]
        # 기본 국부손실계수 K는 플레넘에서 관으로 들어갈 때 0.5, 관에서 플레넘으로 나올 때 1이다.
        # 역류하면 입·출구 역할도 바뀐다.
        self.k_forward = 0.5 * self.inlet_face + self.outlet_face
        # 반대 방향 유동에서는 입구·출구의 손실계수를 맞바꾼다.
        self.k_reverse = self.inlet_face + 0.5 * self.outlet_face
        # 접합 이름을 해당 운동량 계산면 번호와 연결한다.
        connections = {name: edge for name, _, _, _, edge in loop.active_connections}
        # 덱에 지정된 접합부의 추가 손실 K_form은 해당 면의 정방향·역방향 계수에 모두 더한다.
        for name, card in deck.cards["junction"].items():
            # 현재 루프에서 실제로 사용하는 접합만 고른다.
            if name in connections:
                # 그 접합의 손실을 적용할 면 번호를 찾는다.
                edge = connections[name]
                # 덱에 추가 손실이 없으면 K_form은 0이다.
                extra = float(card.get("K_form", 0.0))
                # 정방향 기본 K에 입력된 추가 손실계수를 더한다.
                self.k_forward[edge] += extra
                # 역방향 기본 K에도 같은 추가 계수를 더한다.
                self.k_reverse[edge] += extra
        # 손실계수가 유한하고 두 방향 모두 음수가 아닌지 검사한다.
        if not np.all(np.isfinite(self.k_forward)) or np.any(self.k_forward < 0) or np.any(self.k_reverse < 0):
            # A negative loss coefficient would make a passive junction add pressure along the flow.
            raise ValueError("Nodal junction loss coefficients must be finite and nonnegative")

        # 펌프에서 생기는 압력 상승을 별도로 읽을 면이다.
        self.pump_edge = connections[loop.geometry.pump_junction]
        # 각 병렬 노심 유로를 따라 압력강하를 합산할 면들을 모은다.
        self.core_paths = tuple(np.flatnonzero(loop.core_edge_channel == i) for i in range(len(loop.core_cells)))
        # 평균·고온 두 경로 모형에서 고정할 우회유량 몫이다.
        self.bypass_fraction = loop.shares.get(loop.geometry.channels["bypass"])
        # 주루프 유량이 지나는 면들로 압력 복원 경로를 만들기 시작한다.
        tree_edges = loop.main_route > 0
        # Omit the pump face and recover pressure on each side by following the rest of the loop.
        tree_edges[self.pump_edge] = False
        # Keep one core outlet face in the tree to avoid cycles between the two plenums.
        tree_edges[loop.core_exit_edges & (loop.core_edge_channel != 0)] = False
        # 기준압을 연결된 모든 셀로 전달할 경로를 정한다.
        self.tree = loop.spanning_tree(reference_cell, tree_edges)

    def terms(self, edges, flow, density, viscosity):
        # 선택한 면 양 끝의 기체 밀도 [kg/m³]를 읽는다.
        rho = density[self.ends[:, edges]]
        # 마찰 계산에는 각 끝 셀의 점도 [Pa·s]를 쓴다.
        mu = viscosity[self.ends[:, edges]]
        # 가속 압력차에 쓰는 상·하류 단면적 [m²]이다.
        a = self.area[:, edges]
        # 정방향 또는 역방향을 나타내는 부호 있는 질량유량 [kg/s]이다.
        m = np.asarray(flow, dtype=float)
        # 동압 ρv²/2와 단면적·밀도 변화를 이용해 가속에 따른 정압차를 구한다.
        # 마찰·국부손실·중력과 함께 셀 중심 간 압력차 [Pa]를 이룬다.
        dynamic = 0.5 * m**2 / (rho * a**2)
        # 관 입구에서는 동압만큼 정압이 낮아지고 출구에서는 반대로 회복되는 항이다.
        acc = self.inlet_face[edges] * dynamic[1] - self.outlet_face[edges] * dynamic[0]
        # 내부 면의 밀도 변화 항에서 쓸 두 단면적의 평균이다.
        mean_area = (a[0] + a[1]) / 2
        # 단면 변화 항에서 쓸 두 끝점 밀도의 평균이다.
        mean_density = (rho[0] + rho[1]) / 2
        # 관 내부 접합에서 밀도와 단면 변화에 따른 가속 압력차를 추가한다.
        acc += self.internal_face[edges] * (
            # 같은 평균 단면에서도 밀도가 달라지면 유속이 달라진다.
            (m / mean_area)**2 * (1 / rho[1] - 1 / rho[0])
            # Add the change in dynamic pressure due to the change in cross-sectional area.
            + 0.5 * m**2 / mean_density * (1 / a[1]**2 - 1 / a[0]**2))
        # Read the mass-flow scale used to smooth flow reversal at this face.
        eps = self.epsilon[edges]
        # 순방향이면 1, 역방향이면 0에 가까운 가중치를 만든다.
        direction = (1 + np.tanh(m / eps)) / 2
        # Blend the forward and reverse junction loss coefficients using the direction weight.
        k = direction * self.k_forward[edges] + (1 - direction) * self.k_reverse[edges]
        # 관 쪽 동압에 K를 곱하고 유량의 부호를 살려 국부 압력강하를 얻는다.
        form = k * 0.5 * m * np.hypot(m, eps) / np.where(self.pipe[1, edges], rho[1] * a[1]**2, rho[0] * a[0]**2)
        # Sum the friction drops from each adjacent cell center to their shared face.
        friction = friction_dp(m, rho, mu, self.length[:, edges], self.diameter[:, edges], a,
                               roughness=self.loop.roughness, phi_s=self.phi[:, edges]).sum(axis=0)
        # 두 끝의 밀도와 높이차로 정수압차를 계산한다.
        gravity = GRAVITY * (rho * self.dz[:, edges]).sum(axis=0)
        # 셀 압력 복원에서 합할 네 압력항을 각각 Pa 단위로 반환한다.
        return friction, form, gravity, acc

    def channel_flow(self, flow, density, viscosity, previous=None):
        """Solve the two heated paths at equal plenum drop while fixing the Type-I bypass share."""
        # 총유량 중 지정된 비율을 우회유로로 분리한다.
        bypass = flow * self.bypass_fraction
        # 나머지가 실제로 연료를 냉각하는 두 유로의 유량 합이다.
        heated = flow - bypass
        # 같은 두 플레넘 사이에서 비교할 평균·고온 유로 면들을 고른다.
        average_edges, hot_edges, _ = self.core_paths

        # 이전 스텝 유량이 있으면 그 지점에서 차압 곡선을 선형화한다.
        if previous is not None:
            # 평균·고온 유로 각각에서 유량을 조금 바꿔 차압의 기울기 d(Δp)/dṁ를 근사한다.
            # Split flow between the heated channels so that both have the same pressure drop.
            drops, slopes = [], []
            # 평균 유로와 고온 유로 각각의 직전 유량에서 기울기를 구한다.
            for edges, old in zip((average_edges, hot_edges), previous[:2], strict=True):
                # 수치 미분을 위해 시험 유량을 10⁻⁵×max(1, |이전 유량|) kg/s만큼 바꾼다.
                delta = 1e-5 * max(1., abs(old))
                # 원래 유량에서 모든 면의 압력항을 더해 유로 차압을 얻는다.
                drop = np.sum(self.terms(edges, old, density, viscosity))
                # 조금 바꾼 유량에서도 같은 유로 차압을 구한다.
                shifted = np.sum(self.terms(edges, old + delta, density, viscosity))
                # 선형식의 기준이 될 원래 차압을 보관한다.
                drops.append(drop)
                # 두 차압의 차를 시험 유량 차로 나눠 dΔp/dṁ를 근사한다.
                slopes.append((shifted - drop) / delta)
            # Solve for hot-channel flow at equal pressure drop, keeping the sum of both flows fixed at heated.
            hot = (drops[0] - drops[1] + slopes[0] * (heated - previous[0])
                   + slopes[1] * previous[1]) / sum(slopes)
            # 나머지를 평균 유로에 주어 전체 질량유량을 맞춘다.
            return np.array([heated - hot, hot, bypass])

        # 초기화에서는 시험 고온 유량에 대한 두 유로 차압 차이를 직접 계산한다.
        def difference(hot_flow):
            # Evaluate the average-channel pressure drop at heated minus the trial hot-channel flow.
            mean_drop = np.sum(self.terms(average_edges, heated - hot_flow, density, viscosity))
            # 같은 물성에서 시험 고온 유로 차압을 구한다.
            hot_drop = np.sum(self.terms(hot_edges, hot_flow, density, viscosity))
            # 두 압력강하의 차이가 0인 점이 병렬 유로의 해다.
            return mean_drop - hot_drop

        # 한 경로의 역류도 탐색할 수 있게 전체·정격 유량 중 큰 값을 이용한다.
        extent = max(abs(flow), self.loop.rated_flow)
        # 차압 잔차의 근을 찾아 고온 유량을 정한다. xtol의 단위는 kg/s다.
        hot = brentq(difference, min(0.0, heated) - extent, max(0.0, heated) + extent, xtol=1e-10)
        # 평균·고온·우회 순서로 각 유로의 질량유량을 반환한다.
        return np.array([heated - hot, hot, bypass])

    def pressures(self, p_ref, faces, density, viscosity, core_cell_drop=None):
        # 셀과 접합면의 연결 관계를 가진 회로를 가져온다.
        loop = self.loop
        # 각 면의 마찰·국부손실·중력·가속 항을 합해 부호 있는 전체 압력차 [Pa]를 구한다.
        drop = np.sum(self.terms(np.arange(len(loop.left)), faces, density, viscosity), axis=0)
        # 병렬 노심 해에서 셀별 압력차가 주어지면 그 값을 노심 면들에 적용한다.
        if core_cell_drop is not None:
            # 병렬 운동량식이 구한 셀 압력차의 절반씩을 입구·출구 면에 배분해 인접 셀 중심 간 압력차로 바꾼다.
            half = np.zeros(len(loop.names))
            # 각 노심 셀의 압력차를 반으로 나눠 양쪽 면에 나눠 줄 값을 준비한다.
            half[loop.core_cells] = core_cell_drop / 2
            # Add half the pressure drop from each adjacent cell to get the center-to-center pressure difference.
            drop[loop.core_edges] = (half[loop.left] + half[loop.right])[loop.core_edges]
        # 모든 셀의 중심 절대압을 담을 배열을 만든다.
        pressure = np.empty(len(loop.names))
        # 기준 셀에 알려진 절대압을 먼저 넣어 압력 분포의 출발점으로 삼는다.
        pressure[self.reference_cell] = p_ref
        # 기준 플레넘의 절대압에서 시작해 연결된 면의 압력강하를 방향에 맞게 누적하면 각 셀의 절대압 [Pa]이 된다.
        for parent, child, edge, sign in self.tree:
            # Apply the signed face pressure drop to the parent pressure to obtain the child's pressure.
            pressure[child] = pressure[parent] - sign * drop[edge]
        # 펌프 접합면의 입구 쪽 셀과 출구 쪽 셀을 찾는다.
        a, b = self.ends[:, self.pump_edge]
        # 입구 쪽 셀 중심에서 그 셀의 출구면 높이까지 정수압을 보정해 펌프 입구압을 얻는다.
        inlet = pressure[a] + density[a] * GRAVITY * (loop.z[a] - loop.z_out[a])
        # 출구 쪽 셀 중심에서 그 셀의 입구면 높이까지 정수압을 보정해 펌프 출구압을 얻는다.
        outlet = pressure[b] + density[b] * GRAVITY * (loop.z[b] - loop.z_in[b])
        # 전체 셀 중심압 배열과 펌프 입·출구의 절대압 [Pa]을 반환한다.
        return pressure, float(inlet), float(outlet)


class ParallelCore:
    """One momentum balance per path and a common plenum pressure difference."""

    def __init__(self, loop, density, viscosity, *, recover_pressure=False):
        # 병렬 노심 유로마다 축방향으로 정렬된 셀 인덱스를 꺼낸다.
        cells = loop.core_cells
        # 해당 셀의 유동 단면적 [m²], 수력직경 [m], 길이 [m]를 가져온다.
        self.area, self.diameter, self.length = loop.area[cells], loop.diameter[cells], loop.length[cells]
        # 각 셀의 부호 있는 높이차와 단면 형상에 따른 마찰 보정계수를 읽는다.
        self.dz, self.phi = loop.dz[cells], loop.phi[cells]
        # 유로를 따라 L/A를 합해 질량유량 변화율에 곱할 관성 계수를 구한다.
        self.inertance = (self.length / self.area).sum(axis=1)
        # 마찰 계산에 사용할 벽면 거칠기 [m]를 저장한다.
        self.roughness = loop.roughness
        # 손실계수를 맞출 기준인 유로별 정격 질량유량 [kg/s]을 읽는다.
        self.rated = loop.rated_core_flow
        # 이후 밀도와 점도를 같은 순서로 뽑을 수 있도록 유로별 셀 인덱스를 보관한다.
        self.cells = cells
        # 주어진 기체 밀도와 점도를 유로·축방향 셀 순서로 꺼낸다.
        rho, mu = density[cells], viscosity[cells]
        # 각 유로를 따라 ρgΔz를 합해 정격 상태의 중력 압력차 [Pa]를 구한다.
        gravity = GRAVITY * (rho * self.dz).sum(axis=1)
        # 유로별 정격 벽마찰 압력강하에 중력 압력차를 더한다.
        base = self.friction(self.rated, rho, mu) + gravity
        # 각 유로의 정격 마찰·중력항으로 설명하고 남은 공통 차압은 출구의 국부손실로 둔다.
        # 이후에는 같은 계수를 사용한다.
        target = number(loop.loss_cards["core"], "dp") + np.average(gravity, weights=self.rated)
        # The common rated pressure drop must cover the largest friction-plus-gravity drop among the paths.
        self.rated_head = max(target, float(base.max()))
        # 다른 계산에서 정격 플레넘 간 차압을 지정했는지 확인한다.
        if loop.rated_plenum_drop is not None:
            # 지정값이 있으면 그 차압을 모든 병렬유로의 공통 정격 차압으로 쓴다.
            self.rated_head = loop.rated_plenum_drop
            # 기본 압력강하가 지정값을 10⁻⁴ Pa보다 더 넘으면 음의 국부손실이 필요해진다.
            if max(base) > self.rated_head + 1e-4:
                # Reject a rated flow split that would require a negative local loss.
                raise ValueError("Rated vessel split requires a negative local pressure loss")
        # 남은 차압을 출구 밀도와 정격 유량 제곱으로 환산해 각 유로의 국부손실 계수를 만든다.
        self.loss_coeff = np.maximum(0., self.rated_head - base) * rho[:, -1] / self.rated**2
        # 셀별 압력 복원이 필요할 때 채울 압력강하 배열을 비워 둔다.
        self.cell_drop = None
        # 각 셀의 압력 분포까지 복원하는 경우에만 그 초기값을 만든다.
        if recover_pressure:
            # 정격 상태에서 각 셀의 마찰 압력강하와 중력 압력차를 합한다.
            self.cell_drop = self.cell_friction(self.rated, rho, mu) + GRAVITY * rho * self.dz
            # 앞에서 맞춘 국부손실은 유로 마지막 셀의 압력강하에 더한다.
            self.cell_drop[:, -1] += self.loss_coeff * self.rated**2 / rho[:, -1]

    def friction(self, flow, rho, mu):
        return self.cell_friction(flow, rho, mu).sum(axis=1)

    def cell_friction(self, flow, rho, mu):
        return friction_dp(flow[:, None], rho, mu, self.length, self.diameter, self.area,
                           roughness=self.roughness, phi_s=self.phi)

    def advance(self, old, total, dt, density, viscosity):
        # 병렬 유로는 입구와 출구를 공유한다. 부력과 마찰은 유로별로 다르지만 유량의 합은 total이어야 한다.
        # 따라서 주유량이 0일 때도 어떤 유로로 올라간 기체가 다른 유로로 내려올 수 있다.
        rho, mu = density[self.cells], viscosity[self.cells]
        # 유량 관성 계수를 스텝 길이로 나눠 새 유량의 계수로 바꾼다.
        inertia = self.inertance / dt
        # 각 유로의 축 셀에 대해 gρΔz를 합해 플레넘 사이 정수압차를 얻는다.
        gravity = GRAVITY * (rho * self.dz).sum(axis=1)
        # 저항을 환산할 때 0으로 나누지 않도록 기준 유량 크기에 하한을 둔다.
        reference = np.maximum(abs(old), 1e-12)
        # 그 기준 유량에서 축 셀마다의 벽마찰을 계산한다.
        wall = self.cell_friction(reference, rho, mu)
        # 유로 전체의 분포마찰과 출구 국부손실을 유량에 곱할 저항으로 환산한다.
        resistance = wall.sum(axis=1) / reference + self.loss_coeff * abs(old) / rho[:, -1]
        # Here mobility is the change in path mass flow per pascal of common plenum pressure difference.
        # Choose one pressure difference for all paths so their mass flows sum to total.
        mobility = 1 / (inertia + resistance)
        # free_flow is the flow predicted for each path at zero plenum pressure difference.
        free_flow = mobility * (inertia * old - gravity)
        # Solve for the common plenum pressure difference [Pa] that brings the sum of the path flows to total.
        head = (total - free_flow.sum()) / mobility.sum()
        # Add mobility times the common pressure difference to each path's free_flow.
        flow = free_flow + mobility * head
        # 셀별 압력 출력이 필요하면 방금 구한 차압을 축 방향으로 분해한다.
        if self.cell_drop is not None:
            # 각 셀의 분포마찰과 중력항을 새 유량에 맞춰 평가한다.
            self.cell_drop = (wall * (flow / reference)[:, None] + GRAVITY * rho * self.dz
                              # 한 스텝 동안 유량이 변한 데 따른 셀의 관성 압력차도 더한다.
                              + self.length / self.area * ((flow - old) / dt)[:, None])
            # 유로에 보정한 국부손실은 마지막 셀의 차압에 포함한다.
            self.cell_drop[:, -1] += self.loss_coeff * abs(old) * flow / rho[:, -1]
        # 합이 total인 부호 있는 유로별 유량 [kg/s]을 반환한다.
        return flow


class Valve:
    def __init__(self, card):
        self.area = number(card, "A", strict=True)
        self.open_loss = number(card, "K_open")
        self.throttle_loss = number(card, "K_throttle", strict=True)
        self.leakage = number(card, "leak", strict=True)
        self.open_time = number(card, "open_s", strict=True)
        self.close_time = number(card, "close_s", strict=True)
        self.crack = number(card, "crack_Pa", default=0.0)
        # full_Pa를 생략하면 차압 500 Pa에서 목표 개도가 1이 된다.
        # crack_Pa는 밸브가 열리기 시작하는 차압이다.
        self.full_open = number(card, "full_Pa", default=500.0, minimum=self.crack, strict=True)
        if self.leakage > 1.0:
            raise ValueError("Valve leakage area fraction must be no greater than one")

    def target(self, head):
        # 차압을 개방 시작~완전 개방 사이의 비율 x로 바꾼다.
        # x²(3−2x)는 양끝에서 기울기가 0인 목표 개도 곡선이다.
        x = np.clip((head - self.crack) / (self.full_open - self.crack), 0.0, 1.0)
        return float(x * x * (3 - 2 * x))

    def advance(self, old, target, dt):
        # 개도는 0~1이다.
        # 한 스텝의 개도 변화 폭을 dt/작동시간으로 제한해 밸브 이동에 걸리는 시간을 반영한다.
        return float(old + np.clip(target - old, -dt / self.close_time, dt / self.open_time))

    def resistance(self, opening, density):
        # A closed valve retains its specified leakage area, allowing a small reverse flow across a large resistance.
        area_fraction = self.leakage + (1 - self.leakage) * opening
        k = self.open_loss + self.throttle_loss * (1 / area_fraction**2 - 1)
        return k / (2 * density * self.area**2)

    def opening_at_flow(self, old, dt, flow, density, open_form):
        drag = (open_form / density + self.resistance(old, density)) * flow * abs(flow)
        return self.advance(old, self.target(drag), dt)


class Circulator:
    """Homologous main pump head and rotor coastdown about the rated point."""

    def __init__(self, card, flow, power):
        self.omega = number(card, "omega_rad_s", strict=True)
        self.inertia = number(card, "rotor_J", strict=True)
        # head_curve는 차압, torque_curve는 저항 토크의 성능곡선 계수다.
        # 정격동력/정격각속도는 토크의 기준값 [N·m]이다.
        self.c0, self.c1, self.c2 = card["head_curve"]
        self.b0, self.b1, self.b2 = card["torque_curve"]
        if (not np.isfinite([self.c0, self.c1, self.c2, self.b0, self.b1, self.b2]).all()
                or self.c2 < 0 or self.c0 + self.c1 <= self.c2):
            raise ValueError("Invalid circulator head or torque curve")
        self.flow, self.power = flow, power

    def head(self, flow, speed, rho_ratio, rated_head):
        # 펌프 성능곡선의 q는 입구 체적유량의 정격 대비 비이고 speed는 회전속도 비다.
        # 질량유량을 밀도비로 나누어 q를 구한다.
        q = flow / (self.flow * rho_ratio)
        return rated_head * rho_ratio * (self.c0 * speed**2 + self.c1 * speed * q - self.c2 * q * abs(q))

    def torque(self, flow, speed, rho_ratio):
        q = max(flow / (self.flow * rho_ratio), 0.0)
        return max(0.0, rho_ratio * self.power / self.omega *
                   (self.b0 * speed**2 + self.b1 * speed * q + self.b2 * q**2))

    def coastdown(self, old, flow, rho_ratio, dt):
        # 구동을 끊어도 회전체에 저장된 에너지 때문에 순환기는 계속 돈다. 저항 토크가 회전수를 점차 낮춘다.
        if old <= 0.:
            return 0.
        drag = self.torque(flow, old, rho_ratio) / old
        return old / (1 + dt * drag / (self.inertia * self.omega))

    def coastdown_power(self, old, speed, dt):
        """Step-average shaft power from the decrease in rotor kinetic energy."""
        # ½Jω²는 회전자의 운동에너지 [J]다. 한 스텝의 감소량을 dt로 나누어 평균 축동력 [W]을 구한다.
        return 0.5 * self.inertia * self.omega**2 * (old - speed) * (old + speed) / dt


def blowdown(mass, pressure_per_kg, gas, temperature, area, back_pressure, dt):
    """Implicit scalar inventory update with frozen gas temperature."""
    # 이번 스텝의 온도 분포에서 계통 압력이 외부 배압과 같아질 때 남을 질량이 lower다.
    # 방출만으로 그 질량 밑으로 내려가지 않게 한 뒤, 새 온도에 따른 압력은 sim.py에서 계산한다.
    lower = back_pressure / pressure_per_kg
    if area == 0 or lower >= mass:
        return mass
    rate = area * gas.mass_flux(mass * pressure_per_kg, temperature, back_pressure)
    # 배압에 도달할 때까지 더 방출할 수 있는 질량(excess)에 대한 유출 비율을 이 스텝 동안 고정한다.
    excess = mass - lower
    return lower + excess / (1 + dt * rate / excess)


def outlet_discharge(mass, pressure_per_kg, gas, temperatures, areas, back_pressures, dt):
    """Return the remaining gas mass and the flow through each outward opening."""
    # 파단과 안전밸브 등 출구별 방출량을 우선 0 kg/s로 둔다.
    rates = np.zeros(len(areas))
    # 현재 총질량으로 이번 스텝 시작 시점의 대표 절대압을 구한다.
    pressure = mass * pressure_per_kg
    # 유효 면적이 있고 계통 압력이 배압보다 높은 출구만 연다.
    active = [i for i, area in enumerate(areas) if area > 0 and pressure > back_pressures[i]]
    # 바깥으로 흐를 수 있는 출구가 하나도 없는 경우다.
    if not active:
        # Return the current gas mass and a zero discharge rate at every outlet.
        return mass, tuple(rates)
    # With just one active outlet, its back pressure sets the limit on discharge.
    if len(active) == 1:
        # 열린 출구가 어느 배압과 온도를 쓰는지 번호를 가져온다.
        i, = active
        # 이 출구의 조건으로 한 스텝 뒤 남을 질량 [kg]을 구한다.
        remaining = blowdown(mass, pressure_per_kg, gas, temperatures[i], areas[i], back_pressures[i], dt)
        # 스텝에서 줄어든 질량을 dt로 나눠 평균 방출량 [kg/s]을 얻는다.
        rates[i] = (mass - remaining) / dt
        # 그 출구만 방출한 뒤의 재고와 유량을 반환한다.
        return remaining, tuple(rates)
    # Both outlets draw from the same primary gas mass. Each uses its own temperature and back pressure.
    # 스텝 끝의 압력이 어느 출구의 외부 압력보다 낮아지면 그 출구의 바깥 방향 유량은 0이 된다.
    lower = np.asarray(back_pressures) / pressure_per_kg
    # Store the discharge rate per unit mass above each outlet's back-pressure limit [1/s].
    coefficient = np.zeros(len(areas))
    # Divide each outlet's initial mass flow by the mass available for discharge down to its back pressure [1/s].
    for i in active:
        # 유효 면적에 해당 출구 초기 질량유속을 곱해 초기 방출량 [kg/s]을 구한다.
        initial_flow = areas[i] * gas.mass_flux(pressure, temperatures[i], back_pressures[i])
        # Normalize the discharge rate by the gas mass that can still escape through this outlet.
        coefficient[i] = initial_flow / (mass - lower[i])

    # 배압이 낮은 출구부터 질량수지에 넣는다. 다음 출구의 배압에도 못 미치면 그 출구는 방출하지 않는다.
    # 온도와 방출계수는 이번 스텝 동안 고정하므로 압력이나 온도를 반복해서 풀 필요가 없다.
    remaining, weight = mass, 1.0
    # 배압과 평형이 되는 질량이 작은 출구부터 차례로 수지에 넣는다.
    for i in sorted(active, key=lower.__getitem__):
        # 앞의 출구들만으로도 새 출구의 배압까지 내려갔는지 본다.
        if remaining <= lower[i]:
            # 이후 출구들은 배압이 더 높으므로 함께 닫힌 상태로 둔다.
            break
        # 이번 스텝 길이와 새 출구 방출계수의 곱은 무차원 가중치다.
        added = dt * coefficient[i]
        # Update the gas mass remaining at the end of the step using this outlet's back-pressure limit.
        remaining = (weight * remaining + added * lower[i]) / (weight + added)
        # 다음 출구도 같은 질량수지에 들어가도록 가중치를 누적한다.
        weight += added
    # Each outlet discharges only while the remaining gas mass exceeds its own back-pressure limit.
    return remaining, tuple(coefficient * np.maximum(remaining - lower, 0.))

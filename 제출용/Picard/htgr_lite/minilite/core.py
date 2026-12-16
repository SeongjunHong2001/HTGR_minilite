"""연료·흑연 물성과 열전달식. 셀과 벽의 열수지를 한 행렬로 조립한다."""

from dataclasses import dataclass
from math import acosh, log, pi, sqrt

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq

from .deck import node_id, number
from .loop import Air, GRAVITY, friction_dp, reynolds


STEFAN_BOLTZMANN = 5.670374419e-8    # 슈테판–볼츠만 상수 σ [W/(m²·K⁴)]. 복사 열유속은 절대온도의 4제곱에 비례한다.
EMISSIVITY = 0.85                    # 압력용기(RPV) 등 복사에 참여하는 고체 표면의 방사율(무차원). ANL-GenIV-079.
CAVITY_AIR_K = 0.068                  # Air conductivity in the RPV–RCCS cavity [W/(m·K)]. ANL-GenIV-079.

# R1 AIV.1~12. 각 행은 밀도 [kg/m³], 열전도도 [W/(m·K)], 질량비열 [J/(kg·K)] 순서다.
# H451_K와 GRAPHITE_2020_K에는 조사량별 열전도도 상관식의 계수가 들어 있다.
# 두 조사량 사이의 값은 아래에서 보간한다.

SOLID_DATA = {
    "fuel_compact": (None, 20., None),
    "fuel_block": (1850., 37., None),
    "graphite_H451": (1850., 66., None),
    "graphite_2020": (1780., 35., None),
    "alloy_800H": (7800., 17.8, 515.),
    "ceramic_tile": (1310., 0.91, 1100.),
    "thermal_insulation": (128., 0.175, 1130.),
    "pressure_vessel": (7500., 40., 580.),
}

# TRISO 커널·피복층과 기지 흑연은 부피분율로 컴팩트 밀도를, 질량분율로 컴팩트 비열을 구한다.
# 연료 블록 안에서는 컴팩트와 이를 둘러싼 흑연을 별도 셀로 두고 각각의 질량과 온도를 계산한다.
# 단열재는 hot leg과 cold leg 사이의 열전달을 줄인다.
# 상부 플레넘의 금속 슈라우드 뒤에도 같은 재료를 쓴다.

H451_K = np.array([
    (0.0, 169.2145, -0.12489, 3.28248e-5, 0.),
    (0.2, 131.991, -0.0803309, 1.34998e-5, 2.63319e-9),
    (0.5, 117.459, -0.0638157, 6.45202e-6, 3.60774e-9),
    (1.0, 95.5394, -0.041454, -1.86131e-6, 4.47613e-9),
    (3.0, 54.1993, -0.0213523, 4.19346e-6, 0.),
    (8.0, 50.4684, -0.0189383, 3.63529e-6, 0.),
])
# 각 행의 첫 값은 10²⁵ n/m² 단위로 표시한 중성자 조사량, 나머지는 k(T) = a + bT + cT² + dT³의 계수다.


# 2020 흑연 표의 첫 값은 10²² n/m² 단위 조사량이다.
# 구간별 다항식을 쓰다가 1000 K부터 마지막 (a, b)의 지수식 a·exp(bT)를 쓴다.
GRAPHITE_2020_K = (
    (0.0, ((300., (26.5411, 0.218725, -0.000373458, 1.71039e-7)),), (58.8, -0.0003365)),
    (0.4, ((300., (69.71052632, -0.0263158, 0., 0.)), (673., (111.808, -0.128522, 5.89227e-5, 0.))),
     (70.56, -0.0005188)),
    (1.0, ((300., (69.8153, -0.0346161, 7.53255e-6, 0.)),), (73.087, -0.0005781)),
    (4.0, ((300., (43.215, 0.010845, -1.26995e-5, 0.)),), (74.219, -0.0006057)),
    (10.0, ((300., (39.55224, 0., 0., 0.)), (650., (20.2541, 0.0483551, -2.87164e-5, 0.))),
     (72.429, -0.000619)),
    (20.0, ((300., (34.34069, 0., 0., 0.)), (650., (-0.713659, 0.0818658, -4.29785e-5, 0.))),
     (69.758, -0.0006075)),
)
# 세라믹 타일과 단열재의 k(T) 다항식 계수다. 온도 T [K]의 상수항부터 3차항까지 차례로 들어 있다.
INSULATION_K = {
    "ceramic_tile": (0.3454, 0.0001318, 1.681e-7, 1e-10),
    "thermal_insulation": (-0.0249, 0.0001, 1e-7, 0.),
}


def graphite_cp(temperature):
    # 비열 상관식에는 300~2000 K 범위의 온도를 넣는다.
    # 4184는 cal/(g·K)로 계산된 값을 J/(kg·K)로 바꾸는 계수다.
    t = np.clip(temperature, 300., 2000.)
    return 4184 * (0.54212 - 2.42667e-6*t - 90.2725/t - 43449.3/t**2
                   + 15930900/t**3 - 1436880000/t**4)
#Graphite의 heat capacity를 구하는 함수. 온도를 넣으면 계산식에 따른 값이 반환됨.

class SolidProperties:
    """컴팩트·흑연·금속 물성. 조사량에 따라 흑연 전도도 표를 보간한다."""

    def __init__(self, case):       #C++의 생성자같은거. 클래스 SolidProperties의 인스턴스를 만들 때 호출됨. 값 부여해주는 것.
        self.mode = case.get("solid_mode", "ex2b_fixed") #모드를 case에서 가져오고 없으면 "ex2b_fixed"로 설정.
        if self.mode not in ("ex2b_fixed", "temperature_fluence"): #ex2b_fixed와 temperature_fluence 둘 중 하나가 아니면 ValueError 발생.
            raise ValueError(f"Unknown solid property mode {self.mode}") #예외처리인데 큰 의미는 없음.
        self.fluence = {}   #빈 딕셔너리 생성. fluence는 조사량을 의미.
        # 온도·조사량 의존 모드에서만 흑연 종류별 조사량을 읽는다.
        if self.mode == "temperature_fluence":
            # 같은 흑연도 온도와 그동안 받은 중성자 양에 따라 열을 전달하는 능력이 달라진다.
            self.fluence = {"graphite_H451": number(case, "h451_fluence"),
                            "graphite_2020": number(case, "g2020_fluence")}
            #h451_fluence와 g2020_fluence를 case에서 가져와서 딕셔너리에 저장.
            phi = self.fluence["graphite_H451"] / 1e25  # 입력 조사량 [n/m²]을 H451_K 첫 열의 단위로 환산한다.
            # 주어진 조사량에서 상수항부터 3차항까지 각각 보간해 이 사례의 H-451 전도도 곡선을 만든다.
            self.h451 = [np.interp(phi, H451_K[:, 0], coeff) for coeff in H451_K[:, 1:].T]
        # Calculate mass weights for the TRISO kernel, its four coatings and the graphite matrix in the compact.
        radii = np.array([0.02125, 0.03125, 0.03475, 0.03825, 0.04225])
        # radii는 중심부터 각 층 바깥면까지 같은 단위로 잰 반지름이다.
        # 구의 부피는 r³에 비례하므로 두 r³의 차를 전체 r³으로 나누면 층의 부피분율이다.
        volume_fraction = np.diff(np.r_[0., radii]**3) / radii[-1]**3
        # 컴팩트 부피의 35%가 TRISO 입자, 65%가 기지 흑연이다.
        # 배열은 커널부터 바깥 피복까지의 밀도 [kg/m³]이고 기지 흑연은 1740 kg/m³이다.
        layer_mass = 0.35 * volume_fraction * np.array([10500., 1000., 1900., 3200., 1900.])
        # 모든 입자층의 질량과 기지 흑연의 질량을 더해 컴팩트의 단위부피당 질량 [kg/m³]을 구한다.
        self.compact_density = float(layer_mass.sum() + 0.65 * 1740.)
        # 커널과 SiC는 비열식이 서로 달라 각각의 질량을 따로 보관한다.
        self.compact_weights = (layer_mass[0], layer_mass[3],
                                # 버퍼·안팎 열분해탄소층은 기지 흑연과 묶어 흑연 비열을 적용한다.
                                layer_mass[[1, 2, 4]].sum() + 0.65 * 1740.)

    def density(self, name):
        return self.compact_density if name == "fuel_compact" else SOLID_DATA[name][0]

    def cp(self, name, temperature):
        if name == "fuel_compact":
            # 커널과 SiC 비열 상관식에는 298.15~3000 K를 사용한다.
            # 548.68 K와 18531.7 K는 커널 식에서 T와의 비로 들어가는 특성온도다.
            t = np.clip(temperature, 298.15, 3000.)
            x = 548.68 / t
            kernel = (302.27 * x**2 * np.exp(x) / np.expm1(x)**2 + 2 * 0.008463 * t
                      + 87410000 * 18531.7 * np.exp(-18531.7 / t) / t**2)
            sic = 925.65 + 0.3772*t - 7.9259e-5*t**2 - 31946000/t**2
            # a, b, c는 컴팩트 단위부피당 커널, SiC, 나머지 탄소 성분의 질량이다.
            # 전체 밀도로 나누면 각 성분의 비열을 질량분율로 평균한 값이 된다.
            a, b, c = self.compact_weights
            return (a * kernel + b * sic + c * graphite_cp(t)) / self.compact_density
        cp = SOLID_DATA[name][2]
        return graphite_cp(temperature) if cp is None else np.full_like(temperature, cp, dtype=float)

    def conductivity(self, name, temperature=None):
        # 온도와 조사량에 따른 물성 모드에서 평가할 온도가 주어졌는지 확인한다.
        if self.mode == "temperature_fluence" and temperature is not None:
            # H-451에는 이 사례의 조사량으로 미리 보간한 전도도 계수를 쓴다.
            if name == "graphite_H451":
                # H-451의 전도도 다항식은 300~1800 K에서 평가한다.
                # 범위를 벗어나면 가장 가까운 끝 온도의 값을 쓴다.
                return np.polynomial.polynomial.polyval(np.clip(temperature, 300., 1800.), self.h451)
            # 2020 흑연은 조사량별로 온도 구간이 달라 두 행의 전도도를 각각 계산한다.
            if name == "graphite_2020":
                # 2020 흑연 상관식에 넣을 온도를 300~2000 K로 제한한다.
                t = np.clip(temperature, 300., 2000.)
                # The grade 2020 graphite table ends at a fluence of 20 × 10²² n/m².
                # Evaluate k at the same temperature in both bounding rows, then interpolate in fluence.
                phi = min(self.fluence[name] / 1e22, 20.)
                # 표에서 입력 조사량 이상인 첫 행의 위치를 찾는다.
                upper = np.searchsorted([row[0] for row in GRAPHITE_2020_K], phi)
                # 입력이 표의 첫 조사량 이하이면 첫 행의 곡선을 쓴다.
                if upper == 0:
                    # 첫 행의 온도별 전도도 [W/(m·K)]를 반환한다.
                    return self.graphite_2020(t, GRAPHITE_2020_K[0])
                # 입력을 사이에 둔 낮은 조사량 행과 높은 조사량 행을 가져온다.
                a, b = GRAPHITE_2020_K[upper - 1:upper + 1]
                # 두 조사량 사이에서 입력의 상대 위치를 0~1의 가중치로 환산한다.
                fraction = (phi - a[0]) / (b[0] - a[0])
                # 같은 온도에서 구한 두 전도도를 이 가중치로 보간한다.
                return (1 - fraction) * self.graphite_2020(t, a) + fraction * self.graphite_2020(t, b)
            # 타일과 단열재에는 각 재료의 온도 다항식이 있다.
            if name in INSULATION_K:
                # 해당 재료의 계수를 낮은 차수부터 적용해 주어진 온도에서의 전도도를 구한다.
                return np.polynomial.polynomial.polyval(temperature, INSULATION_K[name])
        # 이 경로에서는 재료표의 고정 전도도 [W/(m·K)]를 읽는다.
        k = SOLID_DATA[name][1]
        # 온도가 생략되면 상수 하나를, 온도 배열이 있으면 같은 모양의 전도도 배열을 돌려준다.
        return k if temperature is None else np.full_like(temperature, k, dtype=float)

    @staticmethod
    def graphite_2020(t, row):
        _, segments, (a, b) = row
        k = np.polynomial.polynomial.polyval(t, segments[0][1])
        # 한 조사량 행에 온도 구간이 여러 개면, 경계(예를 들어 673 K)를 넘은 온도에만 다음 다항식을 적용한다.
        for limit, coeff in segments[1:]:
            k = np.where(t >= limit, np.polynomial.polynomial.polyval(t, coeff), k)
        return np.where(t >= 1000., a * np.exp(b * t), k)

    def describe(self):
        return dict(mode=self.mode, fluence_n_m2=self.fluence,
                    fuel_compact_density_kg_m3=self.compact_density,
                    fuel_compact_cp_1000K_J_kgK=float(self.cp("fuel_compact", 1000.)))


def effective_emissivity(eps_a, eps_b, radius_ratio):
    # 동심 원통의 두 표면이 주고받는 복사를 안쪽 표면 기준으로 환산한다.
    # 길이가 같으므로 면적비 A안/A밖은 반지름비 ri/ro와 같다.
    return 1 / (1 / eps_a + radius_ratio * (1 / eps_b - 1))


def enclosure_gas_k(gas, p, hot, cold, width):
    """Equivalent gas conductivity for the benchmark's vertical-gap sensitivity.

    MacGregor–Emery turbulent enclosure law as discussed in ANL-GenIV-079.
    Molecular conduction is the lower bound. Local annular use for air and
    pressurized helium is a modeling sensitivity, not an INL input value.
    """
    film = (hot + cold) / 2
    state = gas.state(p, film)
    # Rayleigh 수(Ra)는 온도차에 의한 부력과 기체의 점성·열확산 효과의 상대 크기다.
    # 이 좁은 공간에서는 간극 폭을 특성길이로 쓴다.
    rayleigh = (GRAVITY * np.abs(hot - cold) * width**3 / film
                * state["rho"]**2 * state["cp"] / (state["mu"] * state["k"]))
    # 0.046·Ra^(1/3)은 밀폐 간극의 자연대류 상관식이다.
    # Nu의 하한 1은 기체의 분자 전도만으로 전달되는 열에 해당한다.
    return state["k"] * np.maximum(1., 0.046 * np.cbrt(rayleigh))


def gap_conductance(gas, ri, ro, dz, Ta, Tb, p, *, enclosure=False):
    """원통 간극의 기체 전도와 선형화한 복사 컨덕턴스."""
    # 두 고체가 떨어져 있어도 틈의 기체를 통해 열이 흐르고, 두 표면끼리 복사로도 열을 주고받는다.
    t = (Ta + Tb) / 2
    eps = effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
    k = enclosure_gas_k(gas, p, Ta, Tb, ro - ri) if enclosure else gas.conductivity(p, t)
    # 원통 전도에서는 반지름에 따라 면적이 변해 ln(ro/ri)가 생긴다.
    # 복사 항의 4T³은 T⁴을 평균온도에서 선형화한 기울기다.
    return 2 * pi * dz * (k / log(ro / ri) + 4 * STEFAN_BOLTZMANN * eps * ri * t**3)


def barrel_gap_terms(gas, pressure, ri, ro, hot, cold, enclosure, *, exact_radiation):
    """Parallel gap coefficients on the barrel outside area, in W/(m² K)."""
    film = (hot + cold) / 2
    k = gas.conductivity(pressure, film)
    conduction = k / (ri * log(ro / ri))
    enhanced = enclosure_gas_k(gas, pressure, hot, cold, ro - ri) if enclosure else k
    # Subtract k from the effective conductivity to isolate the increase due to natural convection.
    convection = (enhanced - k) / (ri * log(ro / ri))
    radiation = STEFAN_BOLTZMANN * effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
    # Factoring Th⁴ − Tc⁴ gives (Th − Tc)(Th + Tc)(Th² + Tc²).
    # Linearizing at the mean temperature gives the alternative factor 4T³.
    radiation *= (hot + cold) * (hot**2 + cold**2) if exact_radiation else 4 * film**3
    return radiation, conduction, convection


def barrel_gap_surfaces(gas, pressure, ri, ro, barrel, vessel, rb, rv, enclosure):
    """Eliminate both solid faces at equal heat flux, with resistances referred to barrel area."""
    # 배럴과 용기 셀 중심 사이의 전체 온도차 [K]가 열전달의 구동력이다.
    delta = barrel - vessel
    fraction = np.ones_like(delta)  # 배럴·용기 중심 사이 온도차 중 기체 간극에 걸리는 비율(0~1).
    # 각 높이에서 간극이 차지할 온도차 비율의 하한 0과 상한 1을 둔다.
    lower, upper = np.zeros_like(delta), np.ones_like(delta)
    # 간극 양쪽 고체에서 전도되는 열유속과 기체·복사를 통해 건너가는 열유속이 같아질 때까지 표면온도를 갱신한다.
    # 최대 80회 반복한다.
    for iteration in range(80):
        # 전체 온도차 중 고체에 걸리는 부분을 양쪽 고체 저항의 합으로 나눠 열유속 [W/m²]을 구한다.
        flux = delta * (1 - fraction) / (rb + rv)
        # 같은 열유속이 흐를 때의 배럴 외표면 온도와 용기 내표면 온도를 역산한다.
        hot, cold = barrel - rb * flux, vessel + rv * flux
        # 두 표면온도로 복사·기체 전도·자연대류 계수를 다시 계산한다.
        terms = barrel_gap_terms(gas, pressure, ri, ro, hot, cold, enclosure, exact_radiation=True)
        # 간극을 가로지르는 세 열경로는 병렬이므로 면적당 계수를 더한다.
        h = sum(terms)
        # The gap's share of the temperature drop is (1/h) divided by total resistance.
        target = 1 / (1 + h * (rb + rv))
        # 온도차 비율의 변화가 모든 셀에서 10⁻¹⁰ 미만이면 수렴한 것으로 본다.
        if np.all(np.abs(target - fraction) < 1e-10):
            # Return surface temperatures, gap coefficients and the overall center-to-center coefficient.
            return hot, cold, terms, h * target
        # Raise the lower bound in cells where the trial gap fraction falls below the target.
        lower = np.where(fraction < target, fraction, lower)
        # Lower the upper bound in cells where the trial gap fraction reaches or exceeds the target.
        upper = np.where(fraction >= target, fraction, upper)
        # Use the fixed-point update for the first 12 iterations, then bisect the bracket around the solution.
        if iteration < 12:
            # Clip the next fixed-point iterate to the current bracket.
            fraction = np.clip(target, lower, upper)
        # 직접 갱신으로 아직 수렴하지 않으면 이분법으로 이어 간다.
        else:
            # Use the midpoint of the remaining bracket in each axial cell.
            fraction = (lower + upper) / 2
    # 반복 한도까지 두 표면의 열유속이 맞지 않으면 계산을 중단한다.
    raise FloatingPointError("Barrel-to-vessel gap surface balance failed to converge")


def axial_overlap(z_a, z_b):
    lo_a, hi_a = np.minimum(z_a[:-1], z_a[1:]), np.maximum(z_a[:-1], z_a[1:])
    lo_b, hi_b = np.minimum(z_b[:-1], z_b[1:]), np.maximum(z_b[:-1], z_b[1:])
    # 노심과 용기의 축방향 격자 높이가 달라도 맞닿은 길이만큼만 열을 교환한다.
    # 각 원소는 A쪽 셀 높이 중 B쪽 셀과 겹치는 비율이다.
    overlap = np.maximum(np.minimum(hi_a[:, None], hi_b) - np.maximum(lo_a[:, None], lo_b), 0.)
    return overlap / (hi_a - lo_a)[:, None]


class Heat:
    def __init__(self, size):
        # 행 하나가 셀 하나의 열수지다.
        # matrix에는 온도에 곱할 계수 [W/K], rhs에는 주어진 발열이나 경계온도에서 오는 항 [W]을 모은다.
        self.matrix = np.zeros((size, size))
        self.rhs = np.zeros(size)
        self.sinks = []
        self.barrel_film_correction = None

    def link(self, left, right, ua):
        """Put one heat exchange on both sides with opposite signs."""
        # 두 셀의 온도 차가 1 K일 때 흐르는 열이 ua W다. 한쪽이 잃은 열을 반대쪽이 그대로 받는다.
        a = self.matrix
        np.add.at(a, (left, left), ua)
        np.add.at(a, (right, right), ua)
        np.add.at(a, (left, right), -ua)
        np.add.at(a, (right, left), -ua)

    def sink(self, cells, ua, temperature, name):
        self.matrix[cells, cells] += ua
        self.rhs[cells] += ua * temperature
        self.sinks.append((name, cells, ua, temperature))

    def removals(self, temperature):
        rates = {}
        # 같은 냉각 경계에 연결된 셀들의 UA·(T셀 − T경계)를 합산한다.
        # A positive value is the heat removal rate at this boundary [W].
        for name, cells, ua, boundary in self.sinks:
            rates[name] = rates.get(name, 0.0) + float(np.sum(ua * (temperature[cells] - boundary)))
        return rates


class Convection:
    def __init__(self, loop):
        self.loop = loop

    def coefficient(self, state, flow, cells, temperature, *, shape="circular", plate_nu=8.235):
        """McEligot 난류, 층류, Churchill–Chu 자연대류를 합성한다."""
        t, rho, mu, k, cp = (state[key][cells] for key in ("T_bulk", "rho", "mu", "k", "cp"))
        d, area = self.loop.diameter[cells], self.loop.area[cells]
        return convection(flow[cells], d, area, temperature, t, rho, mu, k, cp, shape, plate_nu)


def convection(flow, d, area, wall_t, t, rho, mu, k, cp, shape="circular", plate_nu=8.235):
    # Use √(Re² + 100²) to smooth the heat-transfer correlation near zero flow.
    # The smoothing widths are 0.01 for the wall-to-gas temperature ratio and 0.1 K for the temperature difference.
    re = np.hypot(reynolds(flow, d, area, mu), 100.)
    pr = mu * cp / k
    ratio = wall_t / t
    wall = (ratio + 1 + np.hypot(ratio - 1, 0.01)) / 2
    # 0.021과 Re·Pr의 지수는 McEligot 난류 상관식의 계수다.
    # 벽면이 기체보다 뜨거운 효과는 wall로 보정한다.
    nu_turb = 0.021 * re**0.8 * pr**0.4 / np.sqrt(wall)
    # Re = 3150을 중심으로 폭 매개변수 350을 써 층류·난류를 잇는다.
    # 층류의 균일 열유속 Nu는 원관 48/11, 양면이 같이 가열되는 평행판 약 8.235다.
    transition = (1 + np.tanh((re - 3150) / 350)) / 2
    nu_lam = plate_nu if shape == "parallel_plates" else 48 / 11
    forced = (1 - transition) * nu_lam + transition * nu_turb
    ra = GRAVITY * np.hypot(wall_t - t, 0.1) * d**3 * rho**2 * pr / (t * mu**2)
    # 0.825, 0.387, 0.492와 지수들은 Churchill–Chu 자연대류 Nu 상관식의 계수다.
    # Combine forced and natural Nu as (Nu_forced⁶ + Nu_natural⁶)^(1/6), then multiply by k/D for h [W/(m²·K)].
    natural = (0.825 + 0.387 * ra**(1 / 6) / (1 + (0.492 / pr)**(9 / 16))**(8 / 27))**2
    return (forced**6 + natural**6)**(1 / 6) * k / d


class RCCSAirLoop:
    """Panel-to-air heat balance and chimney draft at the current panel temperature."""

    def __init__(self, card, ambient):
        self.ambient = ambient
        self.air = Air()
        self.height = number(card, "chimney_H", strict=True)
        self.area = number(card, "air_A", strict=True)
        self.diameter = number(card, "air_D", strict=True)
        self.length = number(card, "air_L", strict=True)
        self.loss = number(card, "air_K", strict=True)
        self.panel_area = number(card, "panel_A", strict=True)
        # 101325 Pa는 외기 압력이 지정되지 않았을 때 적용하는 표준 대기압이다.
        self.pressure = number(card, "ambient_Pa", default=101325, strict=True)

    def solve(self, panel, previous_flow=None):
        # 용기 바깥 RCCS 패널이 공기를 데우면 밀도가 작아져 떠오른다.
        # 이 공기 흐름은 파단으로 1차계통에 들어온다고 가정하는 S3-air의 공기와 별개다.
        ambient, p, air = self.ambient, self.pressure, self.air
        # 패널과 외기 온도차가 10⁻¹⁰ K보다 작으면 부력 구동을 0으로 본다.
        if abs(panel - ambient) < 1e-10:
            # 이때 유효 컨덕턴스·공기 유량·열용량률을 모두 0으로 반환한다.
            return 0.0, 0.0, 0.0
        # 굴뚝 바깥 찬 공기의 기준 밀도 [kg/m³]를 구한다.
        rho_ambient = p / (air.r * ambient)
        # 패널과 입구 외기의 평균 온도에서 공기 물성을 평가한다.
        mean = (ambient + panel) / 2
        # 공기 유량을 열용량률로 바꿀 정압비열 [J/(kg·K)]이다.
        cp = float(air.cp(p, mean))
        # 점도는 유로 마찰, 열전도도는 패널 대류에 쓴다.
        mu, k = float(air.viscosity(p, mean)), float(air.conductivity(p, mean))
        # 패널 막계수 계산에 들어갈 대표 공기 밀도다.
        rho = p / (air.r * mean)

        # For a trial air mass flow, evaluate panel heat transfer, chimney draft and pressure losses.
        def evaluate(flow):
            # 패널 온도와 유로 형상으로 공기측 대류계수 h [W/(m²·K)]를 얻는다.
            film = convection(flow, self.diameter, self.area, panel, mean, rho, mu, k, cp)
            # 공기 질량유량×비열은 흐르는 공기의 열용량률 [W/K]이다.
            capacity = flow * cp
            # ṁcp [W/K]는 공기의 열용량률이다.
            # 1 − exp(−hA/ṁcp) gives the fraction of the panel-to-inlet temperature difference gained by the air.
            fraction = -np.expm1(-film * self.panel_area / max(capacity, 1e-20))
            # 입구 공기가 패널 온도에 접근하는 비율로 출구온도를 예측한다.
            outlet = ambient + fraction * (panel - ambient)
            # 출구온도에 해당하는 공기 밀도가 굴뚝의 구동 차압을 정한다.
            rho_out = p / (air.r * outlet)
            # 마찰 계산에는 입·출구 평균온도에서 구한 밀도를 쓴다.
            rho_mean = p / (air.r * ((ambient + outlet) / 2))
            # 외기와 가열된 출구 공기의 밀도차가 굴뚝 높이만큼의 통풍 차압 [Pa]을 만든다.
            # 이 차압을 벽마찰 및 국부손실과 대조한다.
            draft = GRAVITY * self.height * abs(rho_ambient - rho_out)
            # Calculate the frictional pressure drop along the air duct at this flow [Pa].
            drop = friction_dp(flow, rho_mean, mu, self.length, self.diameter, self.area)
            # 입·출구 등에서 생기는 국부손실 Kρv²/2도 더한다.
            drop += self.loss * flow**2 / (2 * rho_mean * self.area**2)
            # Return the draft, total pressure drop, effective panel-to-air conductance and air heat capacity rate.
            return draft, drop, capacity * fraction, capacity

        # 출구 공기가 패널 온도까지 도달했다고 보아 최대 구동압을 구한다.
        max_draft = GRAVITY * self.height * abs(rho_ambient - p / (air.r * panel))
        # 최대 구동압과 국부손실로 탐색할 유량 크기의 상한 [kg/s]을 정한다.
        upper = self.area * sqrt(2 * max(rho_ambient, p / (air.r * panel)) * max_draft / self.loss)
        # At rated initialization there is no previous air flow to update, so solve directly for the equilibrium flow.
        if previous_flow is None:
            # 정격 초기화에서는 통풍 차압과 유로 손실이 같은 공기 질량유량을 찾는다.
            def balance(flow):
                # 시험 유량이 만드는 굴뚝 구동압과 총 압력손실을 읽는다.
                draft, drop, _, _ = evaluate(flow)
                # 구동압에서 손실압을 뺀 값이 0일 때 자연순환이 균형을 이룬다.
                return draft - drop
            # 이 잔차가 0인 질량유량을 0과 상한 사이에서 찾는다.
            flow = brentq(balance, 0.0, upper, xtol=1e-9)
        # 과도 스텝에서는 직전 유량에서 시작해 한 번 보정한다.
        else:
            # 직전 유량 크기를 쓰고 0이면 위에서 구한 상한을 기준으로 둔다.
            reference = abs(previous_flow) or upper
            # 그 기준 유량에서의 구동압과 손실압을 구한다.
            draft, drop, _, _ = evaluate(reference)
            # 과도계산에서는 직전 유량에서 평가한 손실이 유량의 제곱에 비례한다고 두어 한 번 보정한다.
            flow = reference * sqrt(draft / drop)
        # 채택한 유량으로 패널과 공기의 유효 UA, 열용량률을 다시 구한다.
        _, _, ua, capacity = evaluate(flow)
        # 패널이 외기보다 뜨거울 때 유량 방향을 양으로 보고 세 값을 반환한다.
        return ua, float(np.copysign(flow, panel - ambient)), capacity


class FuelColumn:
    """한 연료 유로에 속한 연료공·냉각공과 축방향 블록 체적."""

    def __init__(self, channel, core, fuel, dz):
        # 이 기둥군이 어느 연료 링 또는 대표 유로와 연결되는지 기록한다.
        self.label = channel["role"]
        # Axial cell lengths [m] set the volume and conduction path length at each elevation.
        self.dz = dz
        # 상부 반사체부터 하부까지 재료 이름을 높이 순서로 펼친다.
        self.material = core["material"].split(":")
        # 축 셀마다 고체 단면에서 제외할 공극의 비율을 가져온다.
        void = np.asarray(core["void"], dtype=float)
        # 재료·공극률 개수가 높이 수와 맞고 각 공극률이 0 이상 1 미만인지 확인한다.
        if len(self.material) != len(dz) or void.shape != dz.shape or np.any((void < 0) | (void >= 1)):
            # 고체 체적을 정의할 수 없는 셀 입력을 거른다.
            raise ValueError("Each core cell requires one material and porosity")
        # 재료가 연료 블록인 높이만 컴팩트 발열과 축열에 포함한다.
        self.fuel = np.asarray(self.material) == "fuel_block"
        # 표준형과 RSC형 기둥 수를 블록 종류 순서로 읽는다.
        columns = np.array(channel["columns"])
        # 기둥 수가 음수·소수이거나 전체가 0인지 검사한다.
        if np.any(columns < 0) or not columns.sum() or np.any(columns != columns.astype(int)):
            # 실제 기둥 개수로 표현할 수 없는 유로 그룹은 제외한다.
            raise ValueError("Channel columns must be positive integer counts in total")
        # 형상 출력에서도 블록 종류별 기둥 수를 추적할 수 있게 한다.
        self.column_counts = columns.astype(int).tolist()
        # 입력에 주어진 링의 상대 출력밀도를 기록한다.
        self.relative_density = channel.get("relative_density")
        # 표준·RSC 기둥 수에 기둥 종류별 구멍 수를 곱해 합친다.
        # N_f는 연료공 수, N_c는 큰 냉각공과 작은 냉각공의 총수다.
        n_large = columns @ fuel["large"]
        # 이 유로가 대표하는 표준형·RSC형 기둥 총수다.
        self.count = columns.sum()
        # 종류별 기둥 수를 가중해 작은 냉각공의 총수를 얻는다.
        n_small = columns @ fuel["small"]
        # 같은 방식으로 컴팩트를 넣는 연료공의 총수를 구한다.
        self.N_f = columns @ fuel["holes"]
        # 큰 냉각공과 작은 냉각공을 합쳐 냉각공 수를 정한다.
        self.N_c = n_large + n_small
        # 각 지름의 냉각공 면적을 개수만큼 더한 헬륨 유동 단면 [m²]이다.
        coolant_area = pi * (n_large * fuel["r_large"]**2 + n_small * fuel["r_small"]**2)
        # 구멍을 빼기 전 육각 기둥군 전체의 단면적 [m²]이다.
        block_area = columns.sum() * core["hex_area"]
        # 비연료 층은 공극률로 고체 단면을 구한다.
        # 연료 층은 육각 블록의 전체 단면에서 냉각공과 연료공을 빼야 흑연만 남는다.
        graphite_area = block_area * (1 - void)
        # 연료가 있는 높이에서는 냉각공·연료공이 차지한 전체 면적을 제외한다.
        graphite_area[self.fuel] = block_area - coolant_area - self.N_f * pi * fuel["hole"]**2
        # 각 연료공 안에서 실제 컴팩트가 차지하는 단면만 합한다.
        compact_area = self.N_f * pi * fuel["rf"]**2
        # 전도도와 분율을 환산할 때 기준으로 쓸 총단면을 보관한다.
        self.block_area = block_area
        # 컴팩트 면적을 총단면으로 나눠 등가 열전도도에 쓸 분율을 얻는다.
        self.compact_fraction = compact_area / block_area
        # 냉각공과 연료공 중 컴팩트가 차지하지 않은 부분이 기체 공간이다.
        # 이 면적분율은 뒤의 등가 열전도도 계산에 쓰인다.
        self.pore_fraction = (coolant_area + self.N_f * pi * fuel["hole"]**2 - compact_area) / block_area
        # 블록 사이 간극 보정을 적용할 연료 블록·H-451 높이를 표시한다.
        self.exchangeable = np.isin(self.material, ("fuel_block", "graphite_H451"))
        # 각 높이의 고체 순단면에 셀 길이를 곱해 블록 체적 [m³]을 구한다.
        self.V_block = graphite_area * dz
        # Multiply compact area by cell length only in fueled layers to obtain the fuel volume.
        self.V_fuel = compact_area * dz[self.fuel]
        # 기본 축전도 모형의 면적은 기둥 총단면에서 냉각공을 뺀 값이다.
        self.A_axial = block_area - coolant_area


class CoreGrid:
    """노심의 축셀과 반경 링을 만들고 전도·복사 셀 쌍을 연결한다."""

    def __init__(self, deck, geometry, props, neighbors, case):
        # 노심 단면과 축방향 재료 배치를 읽는다.
        core = deck.one("core")
        # 컴팩트·연료공·냉각공의 반지름과 배열 피치를 읽는다.
        self.fuel = deck.one("fuel")
        # The material properties give cell masses from volume and thermal resistances from geometry.
        self.props = props
        # 인접 경계 고도의 차로 각 축 셀의 양의 길이를 구한다.
        self.dz = abs(np.diff(geometry.core_faces))
        # 각 원통 링에 공통으로 들어갈 축 셀의 개수다.
        self.n = len(self.dz)
        # 고온 기둥이 이웃 평균 기둥과 맞닿는 면 수다.
        self.neighbors = neighbors
        # 구멍·컴팩트·간극 효과를 포함한 방향별 전도도를 사용할지 정한다.
        self.effective_block_conduction = case.get("effective_block_conduction", False)
        # 우회 헬륨이 별도 상태로 열을 운반하는지 표시한다.
        self.open_bypass_gaps = bool(geometry.bypass_paths)
        # 블록 고체 폭의 기준인 피치와 블록 사이 간극 폭 [m]을 꺼낸다.
        self.pitch, self.gap = core["block_pitch"], core["block_gap"]
        # 연료 영역의 안쪽·바깥쪽 반지름 [m]이다.
        self.fuel_ri, self.fuel_ro = core["fuel_ri"], core["fuel_ro"]
        # 각 연료 유로에 대응하는 기둥군의 고체·컴팩트 체적을 계산한다.
        self.columns = [FuelColumn(deck.cards["channel"][node], core, self.fuel, self.dz)
                        for node in geometry.fuel_channels.values()]
        # Look up the fuel-column group by its channel role.
        self.by_label = {column.label: column for column in self.columns}
        # 반경별로 분리된 연료 링들의 경계를 담을 표다.
        self.fuel_bounds = {}
        # Represent each fuel ring as a separate cylindrical shell in the radial grid.
        if case.get("fuel_rings"):
            # 각 연료 링이 대표하는 기둥 수를 안쪽부터 모은다.
            counts = np.asarray([col.count for col in self.columns])
            # 기둥 수의 누적 비율만큼 환형 노심 단면을 나눈다.
            # 원환 면적은 반지름 제곱 차에 비례하므로 링 경계 반지름을 구할 때 제곱근을 취한다.
            area_fraction = np.r_[0., np.cumsum(counts) / counts.sum()]
            # 누적 면적 비를 반지름으로 환산해 원래 연료 영역의 양 끝을 보존한다.
            radii = np.sqrt(self.fuel_ri**2 + area_fraction * (self.fuel_ro**2 - self.fuel_ri**2))
            # 이웃한 두 경계값을 각 연료 링의 안·밖 반지름으로 저장한다.
            self.fuel_bounds = {col.label: (radii[i], radii[i+1]) for i, col in enumerate(self.columns)}
        # 덱의 반사체와 배럴 등 비연료 링을 가져온다.
        self.rings = deck.cards["ring"]
        # 각 링의 원래 안쪽·바깥쪽 반지름을 찾아볼 수 있게 한다.
        self.ring_bounds = {name: (r["ri"], r["ro"]) for name, r in self.rings.items()}
        # 반사체와 배럴 사이 간극 폭이 별도로 지정된 경우다.
        if "reflector_barrel_gap_m" in case:
            # 지정한 폭이 양수인지 확인하며 미터 단위로 읽는다.
            gap = number(case, "reflector_barrel_gap_m", strict=True)
            # 영구 반사체의 안쪽 반지름은 입력값을 사용한다.
            inner, _ = self.ring_bounds["permanent_reflector"]
            # 배럴 내면에서 간극 폭을 빼 영구 반사체 외면을 구한다.
            outer = self.ring_bounds["core_barrel"][0] - gap
            # 반사체에 양의 두께가 남는지 확인한다.
            if outer <= inner:
                # 지정한 간극이 반사체 두께를 모두 차지하는 형상을 거른다.
                raise ValueError("Reflector-to-barrel gap leaves no permanent reflector")
            # 계산에 사용할 영구 반사체의 실제 반경 범위를 기록한다.
            self.ring_bounds["permanent_reflector"] = (inner, outer)
        # 영구 반사체는 두께 방향으로 나눠 각 껍질에 열을 저장한다.
        # 우회유로에 닿는 면은 가장 바깥 껍질에 둔다.
        count = number(case, "permanent_radial_nodes", default=1, minimum=1)
        # 껍질 개수가 정수여야 각 셀 경계를 만들 수 있다.
        if int(count) != count:
            # The number of radial shells must be a whole number.
            raise ValueError("Permanent reflector radial node count must be integral")
        # 추가되는 안쪽 껍질에 반경 순서대로 이름을 붙인다.
        self.permanent_shells = [f"permanent_reflector_{i + 1}" for i in range(int(count) - 1)]
        # 가스와 만나는 가장 바깥 껍질은 기존 반사체 이름을 쓴다.
        self.permanent_shells.append("permanent_reflector")
        # 반경 셀이 여러 개일 때만 원래 링을 실제로 나눈다.
        if count > 1:
            # Check that the outermost shell has an explicit surface at the barrel gap.
            if not case.get("shared_barrel_faces"):
                # 반경 분할에 필요한 배럴 간극 표면이 없는 경우를 거른다.
                raise ValueError("Refined permanent reflector requires resolved barrel faces")
            # 새 껍질을 추가할 별도 링 표를 만든다.
            self.rings = self.rings.copy()
            # 안쪽부터 바깥쪽까지 등간격으로 count+1개의 반경 경계를 잡는다.
            edges = np.linspace(*self.ring_bounds["permanent_reflector"], int(count) + 1)
            # 반경 경계 두 개씩을 한 껍질로 묶는다.
            # 안쪽 껍질의 share를 0으로 두어 외부 기체와의 접촉면적이 중복되지 않게 한다.
            for name, lo, hi in zip(self.permanent_shells, edges[:-1], edges[1:], strict=True):
                # 재료 등 원래 카드 정보를 유지하고 현재 껍질의 두 반지름을 지정한다.
                self.rings[name] = dict(self.rings["permanent_reflector"], ri=lo, ro=hi)
                # 가스와 직접 접하지 않는 안쪽 껍질인지 확인한다.
                if name != "permanent_reflector":
                    # 안쪽 껍질에는 우회 헬륨의 접촉면적을 배분하지 않는다.
                    self.rings[name]["share"] = 0.
                # 후속 체적·열저항 계산이 같은 껍질 경계를 쓰게 한다.
                self.ring_bounds[name] = (lo, hi)
        # 고체 그룹별로 전체 고체 배열에서 차지하는 구간을 기록한다.
        self.slices = {}
        # 각 간극에서 서로 마주 보는 두 고체 표면을 저장한다.
        self.surface_gaps = {}
        # Store the fraction of the central gap's wetted perimeter assigned to each wall.
        self.central_gap_walls = {}
        # 중앙 반사체에서 빼야 할 기체 개구 면적을 구역별로 담는다.
        self.central_openings = {}
        # 중앙 반사체를 여러 반경 구역으로 풀지 확인한다.
        if case.get("split_central_reflector"):
            # 중앙 고체 영역과 그 사이의 우회 간극 치수를 구성한다.
            self._split_central_reflector(geometry)
        # 외측 반사체 두 번째 줄이 존재하는지 본다.
        if "outer_reflector_2" in self.rings:
            # 두 줄이 마주 보는 표면을 같은 간극의 양 벽으로 등록한다.
            self.surface_gaps["outer_interface"] = ("outer_reflector", "outer_reflector_2")
        # 영구 반사체와 배럴에 각각 표면온도를 둘지 확인한다.
        if case.get("shared_barrel_faces"):
            # An explicit helium flow path must exchange heat with both gap surfaces.
            if not self.open_bypass_gaps:
                # 가스 셀이 없이 양쪽 표면만 지정된 입력을 거른다.
                raise ValueError("Shared barrel surfaces require an explicit helium path")
            # 영구 반사체 외면과 배럴 내면을 한 쌍으로 지정한다.
            self.surface_gaps["barrel_gap"] = ("permanent_reflector", "core_barrel")
        # Use each ring's net solid cross section for axial conduction.
        self.ring_areas = {}
        # 모든 고체 셀의 이름·재료·질량이 서로 대응하도록 준비한다.
        self.names, self.materials, self.mass = [], [], []
        # 각 연료 유로에 대해 컴팩트는 활성 높이에만, 블록은 반사체를 포함한 전체 높이에 고체 셀을 만든다.
        for col in self.columns:
            # 연료가 든 높이에만 컴팩트 셀과 그 체적을 등록한다.
            self.add((col.label, "fuel"), col.V_fuel, ["fuel_compact"] * len(col.V_fuel))
            # 같은 기둥군의 전 높이에 블록 셀과 층별 재료를 등록한다.
            self.add((col.label, "block"), col.V_block, col.material)
        # 각 반사체의 원환 단면에서 해당 유로 구멍을 뺀 후 셀 높이 dz를 곱한다.
        # 이렇게 구한 고체 체적만 질량과 축열에 포함한다.
        for name, ring in self.rings.items():
            # 현재 반사체 또는 배럴의 안·밖 반지름을 꺼낸다.
            lo, hi = self.ring_bounds[name]
            # 유로 개구를 제외하기 전의 원환 단면적 [m²]이다.
            area = pi * (hi**2 - lo**2)
            # 중앙 반사체 분할 단계에서 이미 개구 면적을 배분한 구역인지 확인한다.
            if name in self.central_openings:
                # 이 구역에 속한 기체 공간만큼 고체 단면을 줄인다.
                area -= self.central_openings[name]
            # 세부 우회유로와 직접 접하는 내·외측 반사체인 경우다.
            elif ((case.get("resolved_bypass_geometry") and name in ("inner_reflector", "outer_reflector", "outer_reflector_2"))
                    or ("outer_reflector_2" in self.rings and name in ("outer_reflector", "outer_reflector_2"))):
                # 이 링에 속한 우회 경로들의 단면만 합해서 고체 단면에서 뺀다.
                area -= sum(geometry.cells[path]["area"] for path, card in geometry.bypass_paths.items()
                            if card["wall"] == name)
                # 높이마다 실제 고체가 차지하는 단면이 양수인지 확인한다.
                if np.any(area <= 0):
                    # 유로 면적이 고체 총단면을 초과한 링을 찾는다.
                    raise ValueError(f"{name}: bypass openings exceed the solid cross section")
            # 실제 남은 고체 단면을 이 링의 축방향 전도에도 사용한다.
            self.ring_areas[name] = area
            # 순단면적×셀 높이의 체적과 지정 재료로 링 셀을 등록한다.
            self.add((name,), area * self.dz, [ring["material"]] * self.n)
        # 간극을 마주 보는 양쪽 면에는 체적 0의 표면 셀을 둔다.
        # With no thermal mass, surface temperature follows from the conduction, radiation and convection balance.
        for a, b in self.surface_gaps.values():
            # 안쪽 고체의 외표면과 바깥 고체의 내표면을 하나씩 만든다.
            for name, face in ((a, "face_out"), (b, "face_in")):
                # 표면온도만 구하는 셀이라 모든 높이에서 질량에 쓰일 체적을 0으로 둔다.
                self.add((name, face), np.zeros(self.n), [self.rings[name]["material"]] * self.n)
        # 두 원형 구멍 사이 흑연 전도경로에 쓸 연료공·대형 냉각공 반지름이다.
        r1, r2 = self.fuel["hole"], self.fuel["r_large"]
        # 연료공과 큰 냉각공의 반지름, 두 중심 사이 피치로 두 구멍 사이 흑연의 전도 형상계수를 구한다.
        self.shape_factor = 2 * pi / acosh((self.fuel["pitch"]**2 - r1**2 - r2**2) / (2 * r1 * r2))

    def _split_central_reflector(self, geometry):
        # 중앙 반사체 19기둥 중 안쪽 1+6기둥의 단면적 비율은 7/19다.
        # 원판 면적이 r²에 비례하므로 그 경계 반지름은 전체 반지름의 √(7/19)배다.
        names = ("central_ring_1", "central_ring_2_solid", "inner_reflector")
        # 분할하기 전 중앙 반사체의 바깥 반지름을 기준으로 한다.
        radius = self.ring_bounds["inner_reflector"][1]
        # The first interface encloses 7 of the 19 columns, so it encloses 7/19 of the area.
        interface = radius * sqrt(7 / 19)
        # Place the two graphite faces half a gap width to either side of the interface.
        left, right = interface - self.gap / 2, interface + self.gap / 2
        # 남은 바깥 환형 구역을 같은 면적 둘로 나누는 반지름이다.
        middle = sqrt((right**2 + radius**2) / 2)
        # 원래 덱 링과 별도로 세 구역의 정보를 구성한다.
        self.rings = self.rings.copy()
        # 각 이름에 실제 고체가 차지하는 안·밖 반지름을 짝짓는다.
        for name, lo, hi in zip(names, (0., right, middle), (left, middle, radius)):
            # 원래 반사체의 재료 정보를 각 구역에 물려준다.
            self.rings[name] = dict(self.rings["inner_reflector"], ri=lo, ro=hi)
            # 전도·축열에 동일한 경계 반지름을 쓰도록 저장한다.
            self.ring_bounds[name] = (lo, hi)
        # 안쪽 두 구역 사이에는 흑연 대신 헬륨 간극이 있다.
        self.surface_gaps["central_interface"] = names[:2]
        # Find the bypass channel that contains the central reflector's individual flow paths.
        channel = geometry.channels["bypass"]
        # 이 가운데 중앙 블록 사이 헬륨 틈의 형상을 꺼낸다.
        gap = geometry.cells[channel + ".inner_gap"]
        # 유로 단면과 수력직경으로 전체 젖은 둘레 P = 4A/D를 복원한다.
        perimeter = 4 * gap["area"] / gap["diameter"]
        # 새 원통 접면 양쪽 둘레를 빼고 블록 틈에 남은 둘레를 얻는다.
        free_perimeter = perimeter - 2 * pi * (left + right)
        # 같은 원통 간극 단면을 총 헬륨 단면에서 제외한다.
        free_area = gap["area"] - pi * (right**2 - left**2)
        # 나머지 블록 틈에도 양의 면적과 둘레가 남아야 한다.
        if np.any(free_area <= 0) or np.any(free_perimeter <= 0):
            # 새 접면이 기존 간극 치수를 넘는 배치를 거른다.
            raise ValueError("Central interface exceeds the block-gap inventory")
        # 바깥 12기둥은 같은 면적의 두 구역(각 6기둥 몫)으로 나눈다.
        # 별도로 계산한 원통 접면을 빼고 남은 간극 면적과 둘레를 7:6:6으로 분배한다.
        for name, weight in zip(names, (7/19, 6/19, 6/19)):
            # 남은 기체 단면을 기둥 수 비율로 나눠 각 구역의 고체에서 뺀다.
            self.central_openings[name] = free_area * weight
            # Express each wall's share of the remaining wetted perimeter as a fraction of the original total.
            self.central_gap_walls[name,] = free_perimeter / perimeter * weight
        # 새 간극 안쪽 벽은 반지름 left의 원둘레만큼 기체와 접한다.
        self.central_gap_walls[names[0], "face_out"] = 2 * pi * left / perimeter
        # Assign the outer gap wall the circumference at radius right.
        self.central_gap_walls[names[1], "face_in"] = 2 * pi * right / perimeter
        # 나머지 중앙 반사체 유로(제어봉공·냉각공)의 단면적은 구멍을 포함하는 가장 바깥 구역에서 제외한다.
        for path, card in geometry.bypass_paths.items():
            # 이미 나눈 블록 간극을 제외하고 중앙 반사체의 다른 구멍을 찾는다.
            if card["wall"] == "inner_reflector" and path != channel + ".inner_gap":
                # 해당 구멍 단면은 구멍이 모인 세 번째 구역의 기체 면적에 더한다.
                self.central_openings[names[2]] += geometry.cells[path]["area"]

    def add(self, group, volume, material):
        start, count = len(self.names), len(volume)
        self.slices[group] = slice(start, start + count)
        label = ".".join(group) if len(group) == 2 else group[0] + ".ring"
        self.names.extend(f"core.{label}.{i + 1}" for i in range(count))
        self.materials.extend(material)
        self.mass.extend(v * self.props.density(m) for v, m in zip(volume, material))

    def web_resistance(self, temperature):
        k = self.props.conductivity("graphite_H451", temperature)
        # 냉각공 주위 흑연의 전도 경로 여섯 개를 병렬로 본다.
        # 단위길이당 컨덕턴스 6kS의 역수가 아래에서 쓰는 흑연 열저항이다.
        return 1 / (6 * k * self.shape_factor)

    def fuel_block_conductance(self, col, tf, tb, gas, p):
        rf = self.fuel["rf"]
        eps = effective_emissivity(EMISSIVITY, EMISSIVITY, rf / self.fuel["hole"])
        tm = (tf + tb) / 2
        h = gas.conductivity(p, tm) / self.fuel["gap"] + 4 * STEFAN_BOLTZMANN * eps * tm**3
        k = self.props.conductivity("fuel_compact", tf)
        ratio = col.N_c / col.N_f
        # 균일 발열 원통의 평균온도에서 표면까지의 전도(1/8πk), 기체 간극, 흑연 경로 절반의 저항을 직렬로 더한다.
        # N_c/N_f로 저항의 기준을 연료공에서 냉각공으로 바꾼다.
        # 합성 저항의 역수에 냉각공 수와 셀 높이를 곱하면 셀의 UA [W/K]가 된다.
        resistance = ratio / (8 * pi * k) + ratio / (2 * pi * rf * h) + self.web_resistance(tb) / 2
        return col.N_c * col.dz[col.fuel] / resistance

    def wall_conductance(self, col, temperature):
        return 2 * col.N_c * self.dz / self.web_resistance(temperature)

    def unit_cell_conductivities(self, column, temperature, gas, pressure):
        """R1 App. IV-4 conductivities of the fuel block before inter-block gaps."""
        graphite = self.props.conductivity("graphite_H451", temperature)
        compact = self.props.conductivity("fuel_compact", temperature)
        pore_gas = gas.conductivity(pressure, temperature)
        pores, compacts = column.pore_fraction, column.compact_fraction
        contrast = (pores * (graphite - pore_gas) / (graphite + pore_gas)
                    + compacts * (graphite - compact) / (graphite + compact))
        radial = graphite * (1 - contrast) / (1 + contrast)
        # 축방향은 흑연·컴팩트·기체가 나란히 열을 전달하므로 면적분율로 k를 평균한다.
        # 반경 방향은 구멍이 흑연의 전도 경로를 가로막는 효과를 위에서 반영한다.
        axial = (1 - pores - compacts) * graphite + pores * pore_gas + compacts * compact
        return radial, axial

    def radial_gap_conductivity(self, block_k, temperature, gas, pressure):
        """Series resistance of one graphite block and one gas-filled gap."""
        emissivity = effective_emissivity(EMISSIVITY, EMISSIVITY, 1.)
        gap_h = gas.conductivity(pressure, temperature) / self.gap + 4 * STEFAN_BOLTZMANN * emissivity * temperature**3
        # 블록과 간극을 차례로 지나는 열은 두 저항을 직렬로 거친다.
        # 한 피치와 한 간극의 총길이를 그 저항으로 나누면 등가 k [W/(m·K)]가 된다.
        return (self.pitch + self.gap) / (self.pitch / block_k + 1 / gap_h)

    def add_conduction(self, heat, cells, t, gas, p, column_pressure=None, *, include_fuel=True):
        # 기둥군별 블록 셀 번호와 반경 전도도를 모아 다음 링 연결에서도 사용한다.
        blocks, block_k = {}, {}
        # 각 연료 유로에서 같은 높이의 컴팩트와 블록을 짝짓고, 위·아래 블록도 연결한다.
        # 연료를 별도로 시간 적분할 때에는 컴팩트 연결을 건너뛴다.
        for col in self.columns:
            # Select the global indices of the heat-generating compacts in this column group.
            fs = cells[self.slices[(col.label, "fuel")]]
            # 같은 기둥군에서 전 높이의 블록 셀 번호를 꺼낸다.
            bs = cells[self.slices[(col.label, "block")]]
            # 열저항에 사용할 블록·컴팩트의 현재 온도 [K]를 읽는다.
            tb, tf = t[bs], t[fs]
            # 각 연료 높이의 간극 물성에 적용할 기체 압력을 고른다.
            fuel_p = p if column_pressure is None else column_pressure[col.label][col.fuel]
            # 연료를 이번 연립 열수지에서 블록과 함께 푸는지 확인한다.
            if include_fuel:
                # Couple each compact to its graphite block at the same elevation. Heat leaving one enters the other.
                heat.link(fs, bs[col.fuel], self.fuel_block_conductance(col, tf, tb[col.fuel], gas, fuel_p))
            # 층마다 재료와 온도가 다르므로 해당 블록의 전도도 k를 개별 평가한다.
            k = np.array([self.props.conductivity(m, x) for m, x in zip(col.material, tb)])
            # 기본 축방향 전도 경로에 필요한 전도도×단면적 kA를 구한다.
            axial_k_area = k * col.A_axial
            # 기체 구멍과 컴팩트가 포함된 방향별 유효 전도도를 쓸지 본다.
            if self.effective_block_conduction:
                # 활성 높이에 대해 블록의 반경 방향 k와 축방향 k를 따로 계산한다.
                radial_k, axial_k = self.unit_cell_conductivities(col, tb[col.fuel], gas, fuel_p)
                # 같은 높이의 이웃 링으로 나가는 열에는 반경 방향 k를 쓴다.
                k[col.fuel] = radial_k
                # 높이 사이의 전도는 전체 블록 단면 기준의 축방향 kA로 대체한다.
                axial_k_area[col.fuel] = axial_k * col.block_area
            # 나중에 다른 기둥군과 반경 방향으로 연결할 셀과 k를 저장한다.
            blocks[col.label], block_k[col.label] = bs, k
            # 축방향 열은 두 셀의 중심에서 공통면까지 각각 절반 높이 dz/2를 지난다.
            # Add the two half-cell resistances in series and take the reciprocal to obtain UA.
            half = self.dz / (2 * axial_k_area)
            # Link adjacent blocks with UA = 1/(R₁ + R₂), where each R spans a cell center to the shared face.
            heat.link(bs[:-1], bs[1:], 1 / (half[:-1] + half[1:]))
        # 별도 연료 링이 없는 평균·고온 모형에서 두 기둥이 접하는 경우다.
        if not self.fuel_bounds and self.neighbors:
            # 접면 양쪽을 대표하는 평균 블록과 고온 블록 셀을 꺼낸다.
            avg, hot = blocks["average"], blocks["hot"]
            # 고온 기둥에서 발열층이 있는 높이만 고른다.
            f = self.by_label["hot"].fuel
            # 복사 계수 계산에는 양쪽 흑연의 해당 높이 온도가 필요하다.
            ta, th = t[avg[f]], t[hot[f]]
            # 평행한 양쪽 벽의 유효 방사율로 간극의 복사 열전달계수를 구한다.
            gap = STEFAN_BOLTZMANN * effective_emissivity(EMISSIVITY, EMISSIVITY, 1.) * (
                # Factoring out the temperature difference leaves (T_hot + T_cold)(T_hot² + T_cold²).
                (ta + th) * (ta**2 + th**2))
            # 고온·평균 기둥 사이의 복사는 양쪽 벽을 직접 잇는다.
            # 틈의 기체를 별도 유로로 풀지 않을 때에는 기체 전도 k/간극 폭도 여기에 더한다.
            if not self.open_bypass_gaps:
                # 두 유로의 국소압력이 있으면 그 평균을 간극 기체에 적용한다.
                gap_p = p if column_pressure is None else (column_pressure["average"][f] + column_pressure["hot"][f]) / 2
                # 간극 폭으로 나눈 기체 k를 복사 계수에 더해 병렬 열전달을 반영한다.
                gap += gas.conductivity(gap_p, (ta + th) / 2) / self.gap
            # 평균 블록의 반 피치, 간극, 고온 블록의 반 피치 순서로 면적당 저항을 더한다.
            resistance = self.pitch / 2 * (1 / block_k["average"][f] + 1 / block_k["hot"][f]) + 1 / gap
            # 육각 한 변의 길이×셀 높이×접촉면 수가 총 접면적 [m²]이다.
            area = self.neighbors * self.pitch * self.dz[f] / sqrt(3.)
            # 접면적/면적당 저항으로 두 블록을 잇는 UA [W/K]를 얻는다.
            heat.link(avg[f], hot[f], area / resistance)

        # 비연료 링의 이름을 해당 높이별 고체 셀 번호와 연결한다.
        ring = {name: cells[self.slices[(name,)]] for name in self.rings}
        # 각 링의 재료·온도로 구한 k는 축방향과 반경 방향 계산의 기준이 된다.
        k_ring = {name: self.props.conductivity(self.rings[name]["material"], t[cell])
                  for name, cell in ring.items()}
        # 축방향 k를 유지한 채 반경 방향에만 간극 보정을 적용할 사본을 둔다.
        k_radial_ring = k_ring.copy()
        # 평균·고온 모형에서는 평균 기둥이 연료 환형 영역 전체를 대표한다.
        # 링 모형에서는 각 기둥군이 서로 겹치지 않는 원통 껍질 하나를 차지한다.
        bounds = self.fuel_bounds or {"average": (self.fuel_ri, self.fuel_ro)}
        # 가장 안쪽과 바깥쪽 연료 그룹을 골라 인접 반사체와 연결한다.
        first, last = next(iter(bounds)), next(reversed(bounds))
        # 바깥 연료 링 쪽의 기체 압력을 외측 간극 물성에 사용한다.
        radial_p = p if column_pressure is None else column_pressure[last]
        # 블록 사이 틈까지 포함한 반경 방향 등가 전도도를 쓰는 경우다.
        if self.effective_block_conduction:
            # 유효 전도도 옵션에서는 서로 맞닿는 블록들과 인접 반사체의 반경 방향 k에 블록 사이 간극의 열저항을 포함한다.
            for label in bounds:
                # 연료 블록·H-451 등 간극 보정을 적용할 축 셀만 고른다.
                use = self.by_label[label].exchangeable
                # 그 높이에 해당하는 기체 압력으로 간극 열전도도를 구한다.
                local_p = p if column_pressure is None else column_pressure[label][use]
                # 선택한 층의 k를 블록 고체와 간극의 직렬 저항을 포함한 값으로 바꾼다.
                block_k[label][use] = self.radial_gap_conductivity(
                    block_k[label][use], t[blocks[label][use]], gas, local_p)
            # 중앙측 반사체는 첫 연료 그룹, 외측 반사체는 마지막 그룹과 짝짓는다.
            for name, label in (("inner_reflector", first), ("outer_reflector", last)):
                # 바로 옆 연료 유로의 압력을 해당 반사체 간극에 쓴다.
                local_p = p if column_pressure is None else column_pressure[label]
                # 반사체의 반경 방향 k에만 블록 사이 간극 저항을 반영한다.
                k_radial_ring[name] = self.radial_gap_conductivity(k_ring[name], t[ring[name]], gas, local_p)
        # 연료와 비연료 링의 반지름을 하나로 모아 접면을 찾는다.
        radial_bounds = {**self.ring_bounds, **bounds}
        # 각 원통 셀이 대표하는 중심 반지름을 두 경계의 평균으로 둔다.
        mid = {name: (lo + hi) / 2 for name, (lo, hi) in radial_bounds.items()}

        # 주어진 두 반지름 사이 원통 껍질의 전도저항을 높이별로 구한다.
        def shell(r1, r2, k):
            # 반지름 순서와 무관하게 양의 원통 저항 ln(r밖/r안)/(2πk·dz) [K/W]을 준다.
            return abs(log(r2 / r1)) / (2 * pi * self.dz * k)

        # 모든 링에서 셀 번호와 해당 반경 방향 k를 이름으로 찾게 한다.
        radial_cells, radial_k = {**ring, **blocks}, {**k_radial_ring, **block_k}
        # 중앙 반사체부터 외측 반사체까지 반경 순서로 전도 경로를 잡는다.
        sequence = ["inner_reflector", *bounds, "outer_reflector"]
        # 중앙 반사체 내부를 따로 나눈 구성이 있는지 본다.
        if self.central_gap_walls:
            # Start the conduction path on the solid side just outside the central gap.
            sequence.insert(0, "central_ring_2_solid")
        # 중앙 반사체에서 연료 링들을 거쳐 외측 반사체로 이어 간다.
        # For each neighboring pair, add the cylindrical resistances from the two cell centers to the interface.
        for a, b in zip(sequence, sequence[1:]):
            # 안쪽 링의 외경계가 두 고체가 맞닿는 공통 반지름이다.
            radius = radial_bounds[a][1]
            # Sum the inner and outer center-to-interface resistances.
            resistance = shell(mid[a], radius, radial_k[a]) + shell(mid[b], radius, radial_k[b])
            # Couple the cells at this elevation with conductance 1/R_total [W/K].
            heat.link(radial_cells[a], radial_cells[b], 1 / resistance)
        # 영구 반사체에 닿는 마지막 교체형 반사체 줄을 고른다.
        a = "outer_reflector_2" if "outer_reflector_2" in ring else "outer_reflector"
        # 외측 반사체에서 시작해 영구 반사체의 껍질을 안쪽부터 차례로 연결한다.
        # 방금 연결한 껍질이 다음 쌍의 안쪽 셀이 된다.
        for b in self.permanent_shells:
            # 이전 껍질의 바깥 경계에서 다음 껍질과 만난다.
            radius = self.ring_bounds[a][1]
            # Add the resistances on either side of the interface to couple the adjacent reflector shells.
            heat.link(ring[a], ring[b], 1 / (shell(mid[a], radius, k_radial_ring[a]) + shell(mid[b], radius, k_ring[b])))
            # 다음 반복에서는 방금 연결한 바깥 껍질이 안쪽 이웃이 된다.
            a = b
        # 간극에 표면 셀이 있으면 각 고체 중심과 표면은 전도로, 마주 보는 두 표면은 복사로 잇는다.
        # 기체와의 대류는 add_heat에서 같은 표면에 연결한다.
        for a, b in self.surface_gaps.values():
            # 간극을 둘러싼 안쪽 고체 외면과 바깥 고체 내면의 반지름이다.
            ri, ro = self.ring_bounds[a][1], self.ring_bounds[b][0]
            # 간극과 맞닿는 질량 없는 두 표면 셀 번호를 찾는다.
            sa, sb = cells[self.slices[a, "face_out"]], cells[self.slices[b, "face_in"]]
            # Connect the inner solid's center to its outer surface by conduction.
            heat.link(ring[a], sa, 1 / shell(mid[a], ri, k_ring[a]))
            # Connect the outer solid's center to its inner surface by conduction.
            heat.link(ring[b], sb, 1 / shell(mid[b], ro, k_ring[b]))
            # 면적비 ri/ro를 반영해 안쪽 표면 기준 유효 방사율을 구한다.
            eps = effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
            # Factor the temperature difference out of the radiative heat flux to obtain h_rad [W/(m²·K)].
            h = STEFAN_BOLTZMANN * eps * (t[sa] + t[sb]) * (t[sa]**2 + t[sb]**2)
            # 안쪽 원통 옆면적을 곱해 마주 보는 두 표면의 복사 UA를 얻는다.
            heat.link(sa, sb, 2 * pi * ri * self.dz * h)
        # 별도 표면 셀이 없는 배럴 간극은 중심 간 등가 저항으로 처리한다.
        if "barrel_gap" not in self.surface_gaps:
            # 간극 안쪽은 영구 반사체, 바깥쪽은 강재 배럴이다.
            a, b = "permanent_reflector", "core_barrel"
            # 이 두 링의 서로 마주 보는 반지름을 읽는다.
            ri, ro = self.ring_bounds[a][1], self.ring_bounds[b][0]
            # 중심 온도의 산술평균을 간극 대표온도로 사용한다.
            tm = (t[ring[a]] + t[ring[b]]) / 2
            # 동심 원통의 두 방사율을 안쪽면 기준으로 환산한다.
            eps = effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
            # Linearize radiation at the mean temperature to obtain h_rad = 4σε_eff T_mean³.
            h = 4 * STEFAN_BOLTZMANN * eps * tm**3
            # 별도 헬륨 유로가 없을 때는 간극 기체 전도를 여기에 포함한다.
            if not self.open_bypass_gaps:
                # 기체 전도계수 k/간극 폭을 복사 계수에 병렬로 더한다.
                h += gas.conductivity(radial_p, tm) / (ro - ri)
            # Add the gap resistance 1/(hA) in series with the two center-to-surface resistances.
            resistance = shell(mid[a], ri, k_ring[a]) + 1 / (2 * pi * ri * self.dz * h) + shell(mid[b], ro, k_ring[b])
            # 그 합의 역수를 이용해 영구 반사체와 배럴 중심을 연결한다.
            heat.link(ring[a], ring[b], 1 / resistance)
        # 각 원통 링 안에서도 높이가 다른 흑연이나 금속 셀끼리 축방향으로 전도한다.
        # 이때 단면적은 그 링의 실제 고체 면적이다.
        for name, (lo, hi) in self.ring_bounds.items():
            # 각 링에서 한 축 셀 중심부터 위·아래 경계까지의 전도저항을 구한다.
            half = self.dz / (2 * k_ring[name] * self.ring_areas[name])
            # Add adjacent half-cell resistances in series to obtain the axial conductance of the ring.
            heat.link(ring[name][:-1], ring[name][1:], 1 / (half[:-1] + half[1:]))


@dataclass(frozen=True)
class FuelStep:
    # Per cell, store compact temperature [K], heat flow to graphite [W], compact-to-block UA [W/K] and generated power [W].
    temperature: np.ndarray
    to_block: np.ndarray
    conductance: np.ndarray
    generation: np.ndarray


class Core:
    def __init__(self, deck, geometry, loop, properties, case, add_solid):
        # 고체·기체 셀을 이어 붙일 공통 형상과 루프 및 재료 물성을 보관한다.
        self.geometry, self.loop, self.props = geometry, loop, properties
        # 각 유로의 실제 치수와 셀 물성을 사용하는 대류 모형을 준비한다.
        self.convection = Convection(loop)
        # 배럴 위치별 벽온도로 라이저측 막계수를 평가할지 정한다.
        self.local_barrel_film = case.get("local_barrel_film", False)
        # 배럴과 용기 사이 간극에서 양쪽 표면온도를 별도로 구할지 정한다.
        self.barrel_gap_faces = case.get("barrel_gap_faces", False)
        # 반사체·배럴 간극의 비대칭 벽 가열 보정을 켤지 정한다.
        self.asymmetric_barrel_film = case.get("asymmetric_barrel_film", False)
        # hot_neighbors는 대표 고온 기둥이 평균 기둥과 마주 보는 면 수다. 육각 블록이라 최대 6면이다.
        neighbors = number(case, "hot_neighbors", default=6)
        # 맞닿는 면 수는 육각 기둥의 여섯 면 이내인 정수여야 한다.
        if int(neighbors) != neighbors or neighbors > 6:
            # 불가능한 고온 기둥 접촉 패턴을 거른다.
            raise ValueError("hot_neighbors must be an integer from zero to six")
        # 축 셀·반경 링·간극 표면을 가진 고체 노심 격자를 생성한다.
        self.model = solid = CoreGrid(deck, geometry, properties, int(neighbors), case)
        # 만든 노심 셀을 열수지 전체의 연속 번호에 등록한다.
        self.cells = add_solid(solid.names, solid.mass, solid.materials)
        # 각 기둥군의 실제 연료 셀을 한 배열로 모아 시간 적분에 쓴다.
        self.fuel_cells = np.concatenate([self.cells[solid.slices[c.label, "fuel"]] for c in solid.columns])
        # 같은 순서로 연료의 열을 받을 해당 높이의 흑연 셀을 짝짓는다.
        self.fuel_receivers = np.concatenate([self.cells[solid.slices[c.label, "block"]][c.fuel] for c in solid.columns])
        # 덱에서 직접 지정한 기본 축방향 출력 몫을 읽는다.
        self.axial = np.asarray(deck.one("core")["axial"], dtype=float)
        # 축방향 최대/평균 비가 있으면 그 값으로 출력 분포를 다시 만든다.
        if "axial_peak_mean" in case:
            # 연료 높이를 따라 출력이 달라지므로 각 층의 위끝부터 아래끝까지 분포를 적분한다.
            # 연료가 있는 층들의 몫을 더하면 링 전체의 출력이 된다.
            peak = number(case, "axial_peak_mean", minimum=1.)
            # Select the axial mask that identifies fueled layers in every column group.
            fuel = solid.columns[0].fuel
            # 활성 높이가 연속이고 주어진 최대/평균 비로 코사인 분포를 만들 수 있는지 본다.
            if peak > pi / 2 or not fuel.any() or np.any(np.diff(np.flatnonzero(fuel)) != 1):
                # 허용되는 비를 벗어나거나 활성층이 끊긴 입력을 거른다.
                raise ValueError("Chopped cosine requires contiguous fuel and peak/mean between 1 and pi/2")
            # 연료층 두께만 뽑아 활성 높이 내의 적분 좌표를 만든다.
            layers = solid.dz[fuel]
            # 비연료층의 직접 발열 몫은 0에서 시작한다.
            self.axial = np.zeros(solid.n)
            # peak는 축방향 최대/평균 출력밀도 비다.
            # 1이면 균일 분포, π/2이면 활성부 양끝에서 출력밀도가 0인 코사인 분포다.
            if peak == 1:
                # 균일 출력밀도라면 한 층의 출력 몫은 활성 높이에서 그 층이 차지하는 비율이다.
                self.axial[fuel] = layers / layers.sum()
            # Solve for the cosine shape parameter that gives the specified axial peak-to-average power ratio.
            else:
                # cos(a·x)를 x = −1~1에서 평균하면 sin(a)/a다. 최고값 1과 평균값의 비가 지정값이 되는 a를 찾는다.
                angle = brentq(lambda a: 1 / np.sinc(a / pi) - peak, 0, pi / 2)
                # 활성 높이를 −1~1로 바꿔 각 층의 양 끝에서 사인 값의 차를 취한다.
                # 이는 그 층에 걸친 코사인 출력분포의 적분이다.
                edges = 2 * np.r_[0., np.cumsum(layers)] / layers.sum() - 1
                # 각 층 경계에서 구한 적분 차를 전체 활성 높이 적분으로 정규화한다.
                self.axial[fuel] = np.diff(np.sin(angle * edges)) / (2 * np.sin(angle))
        # 각 연료 유로가 전체 노심 출력 중 차지하는 비율을 역할별로 읽는다.
        self.channel_power = {c["role"]: number(c, "power") for c in deck.cards["channel"].values()}
        # Provide one nonnegative power fraction per axial layer. The fractions must sum to one.
        if (len(self.axial) != solid.n or np.any(self.axial < 0) or not np.isclose(self.axial.sum(), 1)
                # 우회 헬륨 유로에는 직접 연료 발열을 배분하지 않는다.
                or self.channel_power["bypass"] != 0
                # 전체 유로의 발열 몫도 합이 1이어야 한다.
                or not np.isclose(sum(self.channel_power.values()), 1)
                # 반사체 등 컴팩트가 없는 높이에는 축방향 발열이 0이어야 한다.
                or any(np.any(self.axial[~col.fuel]) for col in solid.columns)):
            # 한 조건이라도 어기면 덱의 출력 분포로 열원을 조립할 수 없다.
            raise ValueError("Invalid axial or channel power distribution")
        # 배럴과 압력용기 사이에서 위로 흐르는 라이저 번호를 찾는다.
        self.riser_node = node_id(deck.one("core")["riser"])
        # 라이저의 각 축방향 헬륨 셀을 가져온다.
        self.riser = loop.cells[self.riser_node]
        # 라이저와 열을 교환할 배럴 고체 셀 번호를 찾는다.
        self.barrel = self.cells[solid.slices[("core_barrel",)]]
        # 우회유로들이 속한 상위 채널의 번호다.
        bypass = geometry.channels["bypass"]
        # 합쳐진 우회유로의 열교환 면적을 블록과 반사체에 나눈다.
        # 대표 블록이 여러 링이면 블록 몫을 각 링의 기둥 수에 비례해 배분한다.
        counts = sum(col.count for col in solid.columns)
        # Weight each group's share of the block contact area by its fraction of the fuel columns.
        fuel_shares = {(col.label, "block"): col.count / counts for col in solid.columns}
        # 총 우회 접촉면 중 연료 블록에 배정할 몫을 덱에서 읽는다.
        block_share = number(deck.cards["channel"][bypass], "block_share")
        # Split the block contact fraction among the resolved rings in proportion to their column counts.
        shares = ({key: block_share * value for key, value in fuel_shares.items()}
                  # In the average/hot model, assign the entire block contact fraction to the average column.
                  if solid.fuel_bounds else {("average", "block"): block_share})
        # Include bypass contact with the reflector and other solid rings.
        shares.update({(name,): number(card, "share") for name, card in solid.rings.items()})
        # 벽별 접촉 비율을 정규화할 전체 합을 구한다.
        total = sum(shares.values())
        # Normalize the positive wall fractions so that the contact areas account for the entire path.
        self.bypass_targets = {bypass: {target: value / total for target, value in shares.items() if value > 0}}
        # 실제 간극마다 별도 헬륨 셀이 있으면 벽 배분도 경로별로 다시 구성한다.
        if geometry.bypass_paths:
            # Map each gap type to the solid walls in contact with the flowing gas.
            targets = {
                # 공통 연료 간극은 연료 그룹의 기둥 수 비로 벽을 배정한다.
                "fuel": fuel_shares,
                # 평균 블록 사이 간극은 그 접촉면 전체가 평균 블록에 속한다.
                "average_gap": {("average", "block"): 1.0},
                # The hot and average columns each supply half of the wetted area at their shared interface.
                "hot_interface": {("hot", "block"): 0.5, ("average", "block"): 0.5},
                # The inner reflector forms the wall of this bypass gap.
                "inner_reflector": {("inner_reflector",): 1.0},
                # The outer reflector forms the wall of this bypass gap.
                "outer_reflector": {("outer_reflector",): 1.0},
                # With lumped wall cells, split the barrel-gap contact area equally between reflector and barrel.
                "barrel_gap": {("permanent_reflector",): 0.5, ("core_barrel",): 0.5},
            }
            # 합쳐진 우회유로 대신 개별 유로별 접촉 목록을 시작한다.
            self.bypass_targets = {}
            # 둘째 외측 반사체 줄에만 닿는 간극이 있을 수 있다.
            if "outer_reflector_2" in solid.rings:
                # 해당 간극 면적 전체를 둘째 줄의 벽에 배정한다.
                targets["outer_reflector_2"] = {("outer_reflector_2",): 1.0}
            # 별도 표면 셀이 있는 원통 간극에서는 양쪽 젖은 면적이 반지름에 비례한다.
            # ri/(ri+ro), ro/(ri+ro)는 각 벽에 배정할 면적분율이다.
            for wall, (a, b) in solid.surface_gaps.items():
                # 실제 원통 간극을 마주 보는 두 면의 반지름을 가져온다.
                ri, ro = solid.ring_bounds[a][1], solid.ring_bounds[b][0]
                # Split contact area in proportion to each cylindrical wall's wetted perimeter.
                targets[wall] = {(a, "face_out"): ri / (ri + ro), (b, "face_in"): ro / (ri + ro)}
            # 분리한 우회유로마다 실제 접촉하는 고체 벽을 찾는다.
            # 카드에 fuel_ring을 지정한 틈은 그 링에만 열을 전달한다.
            for path, card in geometry.bypass_paths.items():
                # 우회유로 카드에 적힌 벽 종류로 접촉 후보들을 가져온다.
                walls = targets[card["wall"]]
                # 중앙 반사체가 세분된 경우 중앙 간극만 별도 배분이 필요하다.
                if solid.central_gap_walls and path == bypass + ".inner_gap":
                    # 고체 구역·표면별로 앞에서 계산한 실제 접촉 비율을 사용한다.
                    walls = solid.central_gap_walls
                # 덱에서 연료 간극을 특정 링 하나에 연결했는지 본다.
                if "fuel_ring" in card:
                    # Identify the graphite block group for the specified fuel ring.
                    target = (card["fuel_ring"], "block")
                    # 실제 존재하는 연료 링과 연료 벽을 짝지었는지 검사한다.
                    if card["wall"] != "fuel" or target not in fuel_shares:
                        # 입력한 유로가 닿을 연료 벽을 찾지 못하면 여기서 중단한다.
                        raise ValueError(f"{path}: fuel_ring must name a resolved adjacent fuel column")
                    # 이 간극의 열교환 면적은 지정 링 하나에 전부 배정한다.
                    walls = {target: 1.0}
                # 최종 벽 목록과 각 면의 몫을 해당 유로에 연결한다.
                self.bypass_targets[path] = walls
        # 유로별 젖은 면적은 덱의 형상에만 의존한다. 막계수는 매 스텝 다시 구한다.
        paths = [geometry.channels[col.label] for col in solid.columns] + list(self.bypass_targets)
        self.wetted_area = {}
        for path in paths:
            cells = loop.cells[path]
            self.wetted_area[path] = 4 * loop.area[cells] * loop.length[cells] / loop.diameter[cells]
        # 중앙 용기 측벽의 높이 경계는 라이저 축 격자를 따른다.
        self.vessel_faces = geometry.cells[self.riser_node]["faces"]
        # 인접 경계 고도 차이로 각 용기 셀의 높이 [m]를 구한다.
        self.vessel_dz = abs(np.diff(self.vessel_faces))
        # 노심 배럴 셀과 용기 셀이 높이 방향으로 겹치는 비율을 구한다.
        self.vessel_overlap = axial_overlap(geometry.core_faces, self.vessel_faces)
        self.vessel_pairs = np.nonzero(self.vessel_overlap)
        # 압력용기 강재와 내부 간극의 치수를 읽는다.
        vessel = deck.one("vessel")
        # 강재 안·바깥 반지름 [m]으로 반경 격자의 양 끝을 정한다.
        self.ri, self.ro = vessel["ri"], vessel["ro"]
        # 강재 두께를 몇 셀로 나눌지 읽고 생략하면 기본 카드 값을 쓴다.
        radial = number(case, "rpv_radial_nodes", default=vessel.get("n", 1), minimum=1.0)
        # 반경 방향 셀 수가 정수인지 확인한다.
        if int(radial) != radial:
            # 소수 개의 셀로 용기 강재를 나눌 수 없다.
            raise ValueError("RPV radial cell count must be an integer")
        # 용기 강재를 반경 방향으로 등폭 분할한다.
        # 각 높이·반경 셀의 질량은 강재 밀도×환형 단면적×셀 높이다.
        self.vessel_radial_faces = np.linspace(self.ri, self.ro, int(radial) + 1)
        # 강재 반경 셀의 온도를 대표할 중심 반지름을 잡는다.
        self.vessel_radial_centers = (self.vessel_radial_faces[:-1] + self.vessel_radial_faces[1:]) / 2
        # 경계 반지름 제곱 차로 강재 각 층의 환형 단면적을 구한다.
        self.vessel_area = pi * np.diff(self.vessel_radial_faces**2)
        # 재료 밀도×셀 높이×환형 단면적으로 강재 셀 질량 [kg]을 구한다.
        vessel_mass = self.props.density("pressure_vessel") * self.vessel_dz[:, None] * self.vessel_area
        # 용기 열구조물의 덱 이름을 읽어 셀 이름에 사용한다.
        wall_name, = deck.cards["vessel"]
        # 출력에서 축방향 셀과 필요한 경우 반경 층까지 구분하도록 이름을 붙인다.
        names = [f"{wall_name}.{i + 1}" + (f".{j + 1}" if radial > 1 else "")
                 for i in range(len(self.vessel_dz)) for j in range(int(radial))]
        # 전체 열수지에 위치별 용기 강재 셀과 질량을 등록한다.
        self.vessel = add_solid(names, vessel_mass.ravel(), "pressure_vessel")
        # 축방향 행과 반경 방향 열로 재배열해 이웃 셀을 찾기 쉽게 한다.
        self.vessel_grid = self.vessel.reshape(len(self.vessel_dz), int(radial))
        # 라이저·간극과 접촉하는 배럴 바깥면의 반지름이다.
        barrel_outer = solid.ring_bounds["core_barrel"][1]
        # 원둘레×셀 높이로 각 배럴 셀의 바깥 전열면적을 얻는다.
        self.barrel_area = 2 * pi * barrel_outer * solid.dz
        # 라이저와 용기 사이 간극의 안쪽 반지름 [m]을 읽는다.
        self.gap_radius = vessel["gap_ri"]
        # 배럴 둘레 중 라이저 덕트가 덮는 부분을 계산할 배관 치수다.
        riser = deck.cards["pipe"].get(self.riser_node, {})
        # 상승 덕트 치수가 없으면 배럴 전체 둘레를 덮는 환형 유로로 본다.
        # 치수가 있으면 덕트 수×폭을 배럴 둘레로 나눠 덮는 비율을 구한다.
        self.duct_fraction = 1.0
        # 덕트 치수와 간극 모형이 주어지면 실제 덮인 비율을 구한다.
        if case.get("barrel_gap", True) and ("ducts" in riser or "width" in riser):
            # 배럴 둘레에 배치된 상승 덕트 수를 읽는다.
            ducts = number(riser, "ducts", strict=True)
            # 한 덕트가 차지하는 폭 [m]을 읽는다.
            width = number(riser, "width", strict=True)
            # 덕트 개수가 정수인지 검사한다.
            if int(ducts) != ducts:
                # 실제 덕트 개수로 표현할 수 없는 입력을 거른다.
                raise ValueError("Riser duct count must be an integer")
            # Divide the combined duct width by the barrel circumference and cap the covered fraction at one.
            self.duct_fraction = min(1.0, ducts * width / (2 * pi * barrel_outer))
        # 덕트 밖에서 배럴과 용기 사이를 잇는 간극의 두 반지름이다.
        self.gap_b = (barrel_outer, vessel["gap_ro"])
        # 패널과 외기를 포함한 RCCS 경계 조건을 읽는다.
        rccs = deck.one("rccs")
        # 결과 형상에서 RCCS 경계를 식별할 덱 노드 번호다.
        self.rccs_boundary_node = node_id(rccs["node"]) if "node" in rccs else None
        # 패널이 열을 내보낼 외기 온도 [K]다.
        self.ambient = number(rccs, "ambient_K", strict=True)
        # 고정 온도 패널을 선택할 경우 쓸 냉각원 온도 [K]다.
        self.fixed_sink = number(rccs, "fixed_K", strict=True)
        # 패널을 고정 온도로 둘지 자체 축열을 계산할지 정한다.
        self.fixed = case.get("fixed_rccs", False)
        # 고정 온도 모형에는 별도 패널 온도 셀이 필요하지 않다.
        self.panel = None
        # 공기 자연순환을 풀 때에만 굴뚝 유량 모형을 생성한다.
        self.rccs_air = None
        # 패널 온도를 직접 풀면 패널의 에너지수지가 필요하다.
        if not self.fixed:
            # A modeled RCCS panel stores energy according to its heat capacity [J/K] and rejects heat to ambient air.
            panel_capacity = number(rccs, "panel_J_K", strict=True)
            # 질량과 비열 대신 덱의 고정 열용량을 가진 패널 셀 하나를 만든다.
            self.panel = add_solid(["RCCS.panel"], [0.0], "", constant_capacity=panel_capacity)[0]
            # 굴뚝 높이가 있으면 자연통풍과 대류를 함께 계산한다.
            self.rccs_air = RCCSAirLoop(rccs, self.ambient) if "chimney_H" in rccs else None
            # 굴뚝 모형이 없을 때는 단순 패널–외기 경계를 사용한다.
            if self.rccs_air is None:
                # 이 경우 패널과 외기 사이 컨덕턴스 [W/K]를 덱에서 직접 읽는다.
                self.panel_ua = number(rccs, "ambient_W_K", strict=True)
        # 용기 외반지름의 원둘레×셀 높이로 복사면적을 계산한다.
        self.radiative_area = 2 * pi * self.ro * self.vessel_dz
        # 맞은편 RCCS 패널 표면의 방사율을 읽는다.
        self.panel_emissivity = rccs["emissivity"]
        # 두 표면 방사율과 반지름비로 용기 외면 기준 유효 방사율을 구한다.
        self.rccs_eps = effective_emissivity(EMISSIVITY, self.panel_emissivity, self.ro / rccs["radius"])
        # 압력용기 외면에서 RCCS 패널까지 원통형 공기층을 가로지르는 전도다.
        # 단위 높이당 값에 각 측벽 셀 높이를 곱해 UA [W/K]를 얻는다.
        self.cavity_per_length = 2 * pi * CAVITY_AIR_K / log(rccs["radius"] / self.ro)
        # Multiply conductance per unit height by each cell's height to obtain the cavity-air conductance [W/K].
        self.cavity_conduction = self.cavity_per_length * self.vessel_dz
        # 헬륨 간극에 밀폐공간 자연대류 보정을 적용할지 정한다.
        self.he_enclosure = case.get("he_enclosure_convection", False)
        # 용기 밖 공동에도 자연대류를 적용하면 해당 공기 물성을 준비한다.
        self.cavity_air = Air() if case.get("cavity_enclosure_convection", False) else None
        # 공동 바깥쪽 경계인 패널의 반지름을 보관한다.
        self.cavity_radius = rccs["radius"]
        # 공동 공기 물성에 쓸 압력이며 기본값은 1기압(101325 Pa)이다.
        self.cavity_pressure = rccs.get("ambient_Pa", 101325.)

    def cavity_gas_conductance(self, vessel_T, panel_T, length, default):
        if self.cavity_air is None:
            return default
        k = enclosure_gas_k(self.cavity_air, self.cavity_pressure, vessel_T, panel_T, self.cavity_radius - self.ro)
        return 2 * pi * length * k / log(self.cavity_radius / self.ro)

    def step_fuel(self, dt, power, old, capacity, gas, pressure):
        """Advance each compact against the previous graphite-block temperature."""
        # 한 연료 셀에서 발생한 열과 주변 흑연으로 빠지는 열의 차이가 연료에 쌓인다.
        # 원자로 정지 뒤에도 이 차이가 양수인 동안에는 연료가 더 뜨거워질 수 있다.
        temperature, block_heat, conductance, generation = [], [], [], []
        # 연료 기둥군마다 그 안의 모든 활성 높이를 한꺼번에 갱신한다.
        for col in self.model.columns:
            # 이번 유로에 속한 컴팩트 온도 셀 번호를 꺼낸다.
            fuel = self.cells[self.model.slices[col.label, "fuel"]]
            # 각 컴팩트와 같은 높이에 있는 흑연 셀만 고른다.
            block = self.cells[self.model.slices[col.label, "block"]][col.fuel]
            # 이전 연료·블록 온도에서 두 셀 사이의 간극과 고체 저항을 UA로 환산한다.
            ua = self.model.fuel_block_conductance(col, old[fuel], old[block], gas, pressure)
            # 전체 출력 중 해당 링과 높이의 몫이 source [W]다.
            # 직전 블록 온도를 고정하고 새 연료 온도로 방열률을 구해 연료 축열과 균형을 맞춘다.
            source = power * self.channel_power[col.label] * self.axial[col.fuel]
            # Solve C(T_new − T_old)/dt = source − UA(T_new − T_block,old) for the new compact temperature.
            new = old[fuel] + (source - ua * (old[fuel] - old[block])) / (capacity[fuel] / dt + ua)
            # 이번 스텝에서 사용한 셀별 연료–블록 컨덕턴스 [W/K]를 기록한다.
            conductance.append(ua)
            # 각 컴팩트 셀에 실제로 배분한 발열률 [W]을 기록한다.
            generation.append(source)
            # 방금 계산한 이 유로의 새 연료 온도 [K]를 보관한다.
            temperature.append(new)
            # Use the new compact and previous block temperatures to get heat flow to graphite [W].
            block_heat.append(ua * (new - old[block]))
        # 각 기둥군의 결과를 셀 등록 순서로 이어 붙여 냉각재 계산에 넘긴다.
        return FuelStep(np.concatenate(temperature), np.concatenate(block_heat),
                        np.concatenate(conductance), np.concatenate(generation))

    def add_heat(self, heat, old, power, state, flow, gas, pressure, *, block_heat=None, air_flow=None):
        # 고체 그룹과 전도 경로가 담긴 노심 격자를 참조한다.
        solid = self.model
        # 압력이 셀별로 주어지면 각 연료 유로에 해당하는 압력 배열만 뽑는다.
        column_pressure = ({col.label: pressure[self.loop.cells[self.geometry.channels[col.label]]]
                            for col in solid.columns} if np.ndim(pressure) else None)
        # 고체 전도를 조립한다. 연료가 넘긴 열을 이미 구한 스텝이면 연료 연결을 생략한다.
        solid.add_conduction(heat, self.cells, old, gas, pressure, column_pressure, include_fuel=block_heat is None)
        # 경로별 UA와 RCCS 공기유량 등 진단값을 모을 표다.
        diagnostics = {}
        # 각 기둥군에서 흑연 블록과 자기 냉각유로 사이의 열교환을 만든다.
        for column in solid.columns:
            # Use the channel role to find the corresponding fuel, graphite and coolant cells.
            label = column.label
            # 이 유로의 발열을 넣을 연료 셀들을 고른다.
            fuel = self.cells[solid.slices[(label, "fuel")]]
            # 활성부와 상·하부 비발열층을 포함한 블록 셀들이다.
            block = self.cells[solid.slices[(label, "block")]]
            # 정격 열평형에서는 컴팩트 발열까지 한 행렬에서 함께 푼다.
            if block_heat is None:
                # 노심 전체 출력에 유로 몫과 높이 몫을 곱해 해당 연료 셀에 넣는다.
                heat.rhs[fuel] += power * self.channel_power[label] * self.axial[column.fuel]
            # 같은 기둥군에서 냉각공을 흐르는 기체 셀을 가져온다.
            cells = self.loop.cells[self.geometry.channels[label]]
            # The hydraulic diameter gives the wetted perimeter, P = 4A/D.
            # Multiply P by cell length to get the block surface area in contact with the coolant [m²].
            area = self.wetted_area[self.geometry.channels[label]]
            # 전도 저항과 대류 저항의 양끝이 되는 흑연·냉각재 온도다.
            block_T, fluid_T = old[block], old[cells]
            # 흑연 내부에서 냉각공 벽까지 열이 전도되는 UA [W/K]를 구한다.
            wall_path = solid.wall_conductance(column, block_T)
            # 먼저 블록 온도를 벽온도로 사용해 냉각재측 대류 컨덕턴스 hA를 추정한다.
            outer_path = self.convection.coefficient(state, flow, cells, block_T) * area
            # Estimate the wall temperature by balancing conduction through graphite with convection to the gas.
            # Recalculate the film coefficient at that temperature, then combine the two resistances in series.
            wall_T = (wall_path * block_T + outer_path * fluid_T) / (wall_path + outer_path)
            # 추정한 실제 벽온도로 막계수와 면적의 곱을 다시 계산한다.
            outer_path = self.convection.coefficient(state, flow, cells, wall_T) * area
            # 흑연 전도 저항과 기체측 대류 저항을 합한 뒤 역수를 취한다.
            ua = 1 / (1 / wall_path + 1 / outer_path)
            # 같은 높이의 블록과 냉각재 사이에 이 UA를 연결한다.
            heat.link(block, cells, ua)
            # 모든 높이의 UA를 더해 유로 하나의 총 열전달 능력을 기록한다.
            diagnostics[f"core_{label}_UA_W_K"] = float(ua.sum())
        # Split each bypass path's wetted area among its walls and calculate hA for each wall separately.
        # This retains the heat flow from each side of a gap.
        for path, targets in self.bypass_targets.items():
            # 이번 우회유로를 따라 놓인 기체 셀들을 고른다.
            fluid = self.loop.cells[path]
            # 젖은 둘레 4A/D에 길이를 곱해 높이별 전체 벽 접촉면적을 얻는다.
            area = self.wetted_area[path]
            # 원관·평행판 중 해당 경로에 맞는 대류 상관식을 선택할 단면 형상이다.
            shape = self.geometry.cells[path]["shape"]
            # 비대칭 평행판 보정은 지정된 배럴 간극 경로에만 적용한다.
            paired = (self.asymmetric_barrel_film and path in self.geometry.bypass_paths
                      and self.geometry.bypass_paths[path]["wall"] == "barrel_gap")
            # Keep both film coefficients for each wall, one for common heating and one for differential heating.
            film = {}
            # Assign each wall its share of the gas cell's wetted area.
            for target, fraction in targets.items():
                # 현재 벽을 대표하는 고체 중심 또는 표면 셀 번호다.
                cells = self.cells[solid.slices[target]]
                # Evaluate h at the local wall temperature and multiply by the area assigned to this wall.
                ua = self.convection.coefficient(state, flow, fluid, old[cells], shape=shape) * fraction * area
                # 배럴 간극 벽이 별도 표면 대신 고체 중심 셀로 주어진 경우인지 확인한다.
                if (len(target) == 1 and path in self.geometry.bypass_paths
                        and self.geometry.bypass_paths[path]["wall"] == "barrel_gap"):
                    # 간극 안쪽 반사체인지 바깥쪽 배럴인지 링 이름을 읽는다.
                    name, = target
                    # 해당 고체 링의 안팎 반지름 [m]을 꺼낸다.
                    lo, hi = solid.ring_bounds[name]
                    # 반사체는 바깥면, 배럴은 안쪽 면이 간극 기체에 닿는다.
                    face = hi if name == "permanent_reflector" else lo
                    # 해당 링의 재료·온도로 고체 열전도도를 구한다.
                    wall_k = self.props.conductivity(solid.rings[name]["material"], old[cells])
                    # 링 중심에서 기체와 접한 면까지의 원통 전도저항 [K/W]이다.
                    resistance = abs(log(face / ((lo + hi) / 2))) / (2 * pi * solid.dz * wall_k)
                    # Add the solid's center-to-surface resistance in series with the gas film resistance.
                    ua = 1 / (1 / ua + resistance)
                # 고체와 해당 우회유로 기체 사이의 열교환을 행렬에 넣는다.
                heat.link(cells, fluid, ua)
                # 두 벽 온도차에 따른 보정이 필요한 경로인지 본다.
                if paired:
                    # 이 보정에는 실제 양쪽 표면과 평행판 형상이 있어야 한다.
                    if len(target) != 2 or shape != "parallel_plates":
                        # 두 벽을 구분할 수 없는 입력에서는 보정을 적용할 수 없다.
                        raise ValueError("The paired barrel film requires two resolved parallel-plate faces")
                    # Compute the film conductance for the difference in heating between the two walls.
                    difference_ua = self.convection.coefficient(
                        # This mode has a laminar parallel-plate Nu of 4. It uses the same wall area.
                        state, flow, fluid, old[cells], shape=shape, plate_nu=4.) * fraction * area
                    # 나중에 두 벽을 짝지을 수 있게 벽 셀과 두 종류의 UA를 저장한다.
                    film[target] = (cells, ua, difference_ua)
            # 양쪽 벽의 막계수가 모두 모인 뒤 벽 사이 보정을 만든다.
            if paired:
                # Read the reflector surface cells and the conductances for common and differential heating.
                ref, hr, dr = film["permanent_reflector", "face_out"]
                # Read the same quantities for the opposing barrel surface.
                barrel, hb, db = film["core_barrel", "face_in"]
                # Fully developed laminar parallel-plate flow gives Nu_i = 140/(26 − 9q_j/q_i) (IJHMT, PII S0017931004002893).
                # Equal wall heating gives Nu = 140/17 ≈ 8.235. The differential heating mode gives Nu = 4.
                # Equal and opposite wall corrections preserve the net heat flow to the gas.
                correction = 1 / (1 / hr + 1 / hb) - 1 / (1 / dr + 1 / db)
                # Subtract the excess coupling between the walls introduced by the common-mode coefficients.
                heat.link(ref, barrel, -correction)
                # 어느 벽 쌍에 얼마를 보정했는지 추적하도록 보관한다.
                heat.barrel_film_correction = (ref, barrel, correction)
        # 과도 스텝에서 연료 계산이 흑연에 넘긴 열이 있는지 본다.
        if block_heat is not None:
            # Add the heat leaving each compact [W] to the graphite block's energy balance at the same elevation.
            heat.rhs[self.fuel_receivers] += block_heat
        # 배럴·용기·RCCS 열전달을 추가하고 패널 쪽 진단값도 합친다.
        diagnostics.update(self._vessel_heat(heat, old, state, flow, gas, pressure, air_flow))
        # 조립이 끝난 노심의 UA와 RCCS 진단값을 반환한다.
        return diagnostics

    def _vessel_heat(self, heat, old, state, flow, gas, pressure, air_flow=None):
        # 라이저의 기체 셀과 높이·반경 방향으로 나눈 압력용기 강재 격자를 읽는다.
        riser, grid = self.riser, self.vessel_grid
        # 라이저와 열을 교환하는 용기 쪽은 가장 안쪽 강재 층이다.
        vessel = grid[:, 0]
        # 배럴 셀 번호와 배럴–용기 축 셀의 접촉 길이 비율을 가져온다.
        barrel, overlap = self.barrel, self.vessel_overlap
        # 배럴과 라이저의 축 셀 중 높이가 겹치는 쌍만 고른다.
        # Scale the area for each pair by its axial overlap and the fraction of barrel circumference under ducts.
        i, j = self.vessel_pairs
        # 라이저 기체와 용기측 벽 사이의 대류 열전달계수 h를 구한다.
        h = self.convection.coefficient(state, flow, riser, old[vessel])
        # 배럴 온도에 해당하는 Alloy 800H의 전도도를 읽는다.
        barrel_k = self.props.conductivity("alloy_800H", old[barrel])
        # 배럴 두께의 안팎 반지름을 꺼낸다.
        ri, ro = self.model.ring_bounds["core_barrel"]
        # 배럴 중심에서 바깥면까지의 원통 전도저항을 뒤집어 UA로 바꾼다.
        barrel_wall = 2 * pi * self.model.dz * barrel_k / log(ro / ((ri + ro) / 2))
        # 각 접촉 구간의 대류는 라이저 유량이 0이 된 뒤에도 계산한다.
        # local_barrel_film을 켜면 해당 배럴 셀의 벽온도로 막계수를 구한다.
        barrel_h = (self.convection.coefficient(state, flow, riser[j], old[barrel[i]])
                    if self.local_barrel_film else h[j])
        # Multiply the barrel-side film coefficient by the full lateral area of one barrel cell to obtain hA.
        barrel_convection = barrel_h * self.barrel_area[i]
        # Combine solid and film resistances, then scale conductance by axial overlap and duct coverage.
        ua = overlap[i, j] * self.duct_fraction / (1 / barrel_convection + 1 / barrel_wall[i])
        # 높이가 겹치는 배럴 고체 셀과 라이저 기체 셀을 연결한다.
        heat.link(barrel[i], riser[j], ua)

        # Gas-side film conductance for heat transfer from the riser toward the vessel [W/K].
        riser_path = h * (2 * pi * self.gap_radius * self.vessel_dz)
        # 기체 전도도 계산에 사용할 라이저 쪽 압력을 가져온다.
        riser_pressure = pressure[riser] if np.ndim(pressure) else pressure
        # Compute the combined conductance of gas conduction and radiation across the gap outside the riser.
        gap_path = gap_conductance(gas, self.gap_radius, self.gap_b[1], self.vessel_dz,
                                   old[riser], old[vessel], riser_pressure, enclosure=self.he_enclosure)
        # 용기 강재의 전도도를 반경·축방향 열저항에 공통으로 쓴다.
        wall_k = self.props.conductivity("pressure_vessel")
        # 원통 열저항식의 분모 2πk·dz를 용기 높이마다 준비한다.
        shell = 2 * pi * wall_k * self.vessel_dz
        # Check whether the vessel wall has more than one radial temperature node.
        radial = grid.shape[1] > 1
        # 반경을 세분했다면 용기 내면에서 첫 셀 중심까지의 저항을 포함한다.
        inner_resistance = log(self.vessel_radial_centers[0] / self.ri) / shell if radial else 0.0
        # Combine the riser film, gap and inner steel resistances along the heat path to the vessel.
        heat.link(riser, vessel, 1 / ((1 / riser_path + 1 / gap_path) / self.duct_fraction + inner_resistance))
        # 배럴 둘레 중 덕트가 덮지 않은 부분은 배럴에서 용기로 직접 방열한다.
        # 1 − duct_fraction이 이 간극에 배정되는 면적 비율이다.
        if self.duct_fraction < 1:
            # 각 겹침 구간에 해당하는 라이저 압력으로 직접 간극 물성을 계산한다.
            gap_pressure = riser_pressure[j] if np.ndim(riser_pressure) else riser_pressure
            # 두 고체 표면의 온도를 별도로 맞춰야 하는 설정인지 확인한다.
            if self.barrel_gap_faces:
                # 덕트로 덮이지 않은 배럴 면적 중 이 용기 셀과 겹치는 부분만 구한다.
                area = overlap[i, j] * (1 - self.duct_fraction) * self.barrel_area[i]
                # Refer the barrel center-to-surface resistance to its outer surface area [m²·K/W].
                rb = self.barrel_area[i] / barrel_wall[i]
                # 용기 내면에서 중심까지의 저항도 같은 배럴 외면적 기준으로 환산한다.
                rv = ro * log(self.vessel_radial_centers[0] / self.ri) / wall_k
                # Match the heat flux through both solids and the gap on the same outer-barrel area basis.
                _, _, _, coefficient = barrel_gap_surfaces(
                    gas, gap_pressure, *self.gap_b, old[barrel[i]], old[vessel[j]], rb, rv, self.he_enclosure)
                # Multiply the overall coefficient by the exposed overlap area to get this pair's UA [W/K].
                ua = area * coefficient
            # 표면온도 반복을 사용하지 않을 때에는 등가 간극 저항을 직접 조립한다.
            else:
                # 두 고체 중심 온도로 간극의 전도·복사 컨덕턴스를 평가한다.
                direct = gap_conductance(gas, *self.gap_b, self.model.dz[i], old[barrel[i]], old[vessel[j]], gap_pressure,
                                         enclosure=self.he_enclosure)
                # Combine barrel and gap resistances, then scale conductance by the exposed overlap fraction.
                ua = overlap[i, j] * (1 - self.duct_fraction) / (1 / direct + 1 / barrel_wall[i])
                # 용기 강재를 여러 층으로 나눈 경우인지 본다.
                if radial:
                    # 첫 강재 셀 중심까지의 저항도 같은 열경로에 직렬로 넣는다.
                    ua = 1 / (1 / ua + inner_resistance[j])
            # 덕트 바깥으로 직접 열을 주고받는 배럴·용기 셀을 잇는다.
            heat.link(barrel[i], vessel[j], ua)
        # 강재 내부의 축방향 전도는 위·아래 셀 사이에, 반경을 세분한 경우에는 원통 전도를 안·밖 셀 사이에도 연결한다.
        axial = 2 * wall_k * self.vessel_area / (self.vessel_dz[:-1] + self.vessel_dz[1:])[:, None]
        # 같은 반경 층에서 위아래로 인접한 용기 셀끼리 전도 경로를 만든다.
        heat.link(grid[:-1], grid[1:], axial)
        # 반경 셀이 여러 개면 두께를 가로지르는 전도도 푼다.
        if radial:
            # 이웃 강재 중심 반지름의 로그 차로 반경 방향 전도저항을 구한다.
            resistance = np.diff(np.log(self.vessel_radial_centers)) / shell[:, None]
            # 저항의 역수로 같은 높이의 안·밖 강재 셀을 연결한다.
            heat.link(grid[:, :-1], grid[:, 1:], 1 / resistance)
        # 이제 RCCS에 방열할 용기 최외측 층을 고른다.
        vessel = grid[:, -1]
        # 용기 외측 온도와 고정 또는 계산된 패널 온도를 짝짓는다.
        t, sink = old[vessel], self.fixed_sink if self.fixed else old[self.panel]
        # 용기 외면에서 패널로 가는 복사와 공동 공기를 통하는 열전달은 같은 온도차로 구동되므로 두 UA를 더한다.
        ua = STEFAN_BOLTZMANN * self.rccs_eps * self.radiative_area * (t + sink) * (t*t + sink*sink)
        # 용기 외벽의 복사 UA에 공동 공기를 통한 병렬 UA를 더한다.
        ua += self.cavity_gas_conductance(t, sink, self.vessel_dz, self.cavity_conduction)
        # 외측 표면과 마지막 강재 셀 중심이 구분되는지 본다.
        if radial:
            # 두 위치 사이의 강재 저항을 방금 구한 공동 저항에 직렬로 더한다.
            ua = 1 / (1 / ua + log(self.ro / self.vessel_radial_centers[-1]) / shell)
        # 공기 자연순환을 직접 풀 때만 유량과 열용량률 진단값을 채운다.
        flow = capacity = 0.0
        # 패널이 지정 온도를 유지하는 냉각 경계인지 확인한다.
        if self.fixed:
            # Count heat flowing from the vessel to the fixed-temperature boundary as RCCS heat removal [W].
            heat.sink(vessel, ua, sink, "rccs")
        # 열을 저장하는 패널이면 용기에서 받은 열을 먼저 패널 셀에 넣는다.
        else:
            # A panel with thermal mass can store some of the heat it receives from the vessel.
            # Here rccs_W is the heat transfer rate from the panel to ambient air [W].
            heat.link(vessel, np.full(len(vessel), self.panel), ua)
            # 패널을 식힐 공기 자연순환을 직접 푸는지 확인한다.
            if self.rccs_air:
                # 패널온도에서 공기 유량·유효 UA·열용량률을 함께 구한다.
                ua_air, flow, capacity = self.rccs_air.solve(sink, air_flow)
            # 공기 유동 모형이 없으면 입력된 패널–외기 열경로를 사용한다.
            else:
                # 덱에서 지정한 패널–외기 UA [W/K]를 적용한다.
                ua_air = self.panel_ua
            # Record the heat released by the panel to ambient air as RCCS heat removal [W].
            heat.sink(self.panel, ua_air, self.ambient, "rccs")
        # 패널 출구 공기온도와 방열 진단에 필요한 공기유량과 열용량률을 넘긴다.
        return {"rccs_air_kg_s": flow, "rccs_air_capacity": capacity}

    def peak_fuel(self, temperature, gas, pressure):
        # 연료 셀의 대표 온도에 중심부까지의 온도 차를 더하고, 모든 링과 높이 중 가장 큰 값을 고른다.
        # history.csv의 fuel_center_K는 이 값이다. 개별 연료 입자의 피복 온도는 따로 풀지 않는다.
        solid = self.model
        # 전체 온도장에서 노심 고체의 온도만 셀 등록 순서로 꺼낸다.
        t = temperature[self.cells]
        # 모든 연료군에서 찾을 최고 절대온도의 초깃값이다.
        peak = 0.0
        # 연료 기둥군별로 축방향의 중심온도 후보를 모두 비교한다.
        for col in solid.columns:
            # 해당 기둥군의 컴팩트 체적평균 온도 [K]다.
            f = t[solid.slices[(col.label, "fuel")]]
            # 컴팩트와 짝지은 같은 높이 흑연 블록의 대표온도다.
            b = t[solid.slices[(col.label, "block")]][col.fuel]
            # 간극 전도 계산에 사용할 연료 높이의 냉각재 압력을 고른다.
            local_p = pressure[self.loop.cells[self.geometry.channels[col.label]][col.fuel]] if np.ndim(pressure) else pressure
            # Calculate the compact-to-graphite heat flow as UA × (T_compact − T_block) [W].
            q = solid.fuel_block_conductance(col, f, b, gas, local_p) * (f - b)
            # 현재 컴팩트 온도에서 평균–중심 온도차 계산에 쓸 전도도를 읽는다.
            k = self.props.conductivity("fuel_compact", f)
            # 균일 발열 원통에서 중심과 체적평균의 온도차는 단위길이당 방열률/(8πk)이다.
            # q [W]를 연료공 수와 셀 높이로 나눠 한 컴팩트의 단위길이 값으로 바꾼다.
            peak = max(peak, float(np.max(f + q / (8 * pi * k * col.N_f * col.dz[col.fuel]))))
        # 모든 기둥군·높이를 비교한 최고 컴팩트 중심온도 [K]를 반환한다.
        return peak


class SteamGenerator:
    def __init__(self, card, loop, props, add_solid, *, model="SG-R", retained_profile=False):
        # 여러 SG 배관 구간의 헬륨 셀들을 1차측 흐름 순서로 모은다.
        self.cells = np.concatenate([loop.cells[node_id(node)] for node in card["nodes"]])
        # 정격 보정에 사용할 SG 입구 상태는 바로 앞 장치의 마지막 셀에서 읽는다.
        self.inlet = loop.cells[node_id(card["inlet"])][-1]
        # 각 헬륨 셀이 2차측과 열을 주고받는 전열면적 [m²]을 가져온다.
        self.area = np.asarray(card["area"], dtype=float)
        # 모든 헬륨 셀에 유한한 양의 면적이 하나씩 대응되는지 확인한다.
        if (self.area.shape != self.cells.shape or not np.all(np.isfinite(self.area))
                or np.any(self.area <= 0)):
            # 셀별 UA를 계산할 면적이 빠졌거나 잘못됐으면 초기화를 중단한다.
            raise ValueError("SG requires one positive heat-transfer area per helium cell")
        # 뒤의 열수지 조립에서도 같은 SG 모형을 쓰도록 저장한다.
        self.model = model
        # 최종적으로 열을 받는 2차측 경계의 지정 온도 [K]다.
        self.sink = number(card, "sink_K", strict=True)
        # 정격 운전 때 맞춰야 할 헬륨 출구온도이며 냉각원보다 높아야 한다.
        self.target = number(card, "outlet_K", minimum=self.sink, strict=True)
        # 정격 출구를 맞추는 반복을 시작할 총괄 열전달계수 U [W/(m²·K)]다.
        self.overall_u = number(card, "initial_U_W_m2K", strict=True)
        # 단순 SG-0은 헬륨을 고정 온도 2차측에 직접 연결한다.
        if self.model == "SG-0":
            # Check whether this SG-0 case requests a retained-water profile.
            if retained_profile:
                # 고정 경계에 잔류수 온도 분포를 동시에 지정한 입력을 거른다.
                raise ValueError("SG-0 uses a fixed-temperature secondary boundary")
            # 관벽·물의 온도 미지수가 없으므로 두 셀 번호 배열을 비운다.
            self.wall = self.water = np.empty(0, dtype=int)
            # 단순 모델은 나머지 관벽·잔류수 초기화가 필요 없다.
            return
        # 상세형으로 지원하는 SG-R인지 확인한다.
        if self.model != "SG-R":
            # 설정 오류를 추적할 수 있도록 입력된 모형 이름을 표시한다.
            raise ValueError(f"Unknown steam generator model {model!r}")
        # 입력 관 외경을 반으로 나눠 관 바깥 반지름 [m]을 구한다.
        outer = number(card, "tube_D", strict=True) / 2
        # Subtract wall thickness from the outer radius to get the inner radius of the tube [m].
        inner = outer - number(card, "tube_wall", strict=True)
        # 관 안쪽 유로가 남아 있는지 확인한다.
        if inner <= 0:
            # 두께가 외반지름 이상인 관 형상은 제외한다.
            raise ValueError("Invalid SG tube geometry")
        # The source gives no tube alloy for the EES sections, so use the substitute material specified in the deck.
        # 전열면적을 관 바깥둘레로 나누면 그 구간의 총 관 길이다.
        alloy = card["ees_material"]
        # 첫 구간은 Alloy 800H, 뒤의 EES 셀에는 덱이 지정한 재료를 쓴다.
        metals = ["alloy_800H", *([alloy] * (len(self.cells) - 1))]
        # 구간별 총 관 길이×관벽의 환형 단면적으로 실제 금속 체적을 구한다.
        metal_volume = self.area / (2 * pi * outer) * pi * (outer**2 - inner**2)
        # 금속 체적에 해당 합금 밀도를 곱해 구간별 관벽 질량을 얻는다.
        wall_mass = metal_volume * np.array([props.density(m) for m in metals])
        # 헬륨 셀 순서에 맞는 관벽 열구조물 이름을 붙인다.
        wall_names = [f"HS-12.{i + 1}" for i in range(len(self.cells))]
        # 기기별 등가 열용량 분포를 덱에서 직접 줄지 확인한다.
        if retained_profile:
            # 구간마다 지정된 관벽 열용량 [J/K]을 읽는다.
            wall_capacity = self.cell_values(card, "wall_J_K")
            # 이미 총 열용량을 주었으므로 질량에 의한 축열을 추가하지 않는다.
            self.wall = add_solid(wall_names, np.zeros(len(self.cells)), metals, constant_capacity=wall_capacity)
        # 형상과 재료로 관벽의 저장열을 계산하는 경우다.
        else:
            # 관벽 질량과 합금 비열로 축열을 계산할 고체 셀을 만든다.
            self.wall = add_solid(wall_names, wall_mass, metals)
        # 셀별 잔류수 질량과 정적비열이 제공된 구성을 확인한다.
        if retained_profile:
            # 잔류수의 셀별 열용량 [J/K]은 질량×정적비열이다.
            # 총 열용량만 주어지면 물측 순서에 맞게 각 셀의 관 길이 비율로 나눈다.
            mass = self.cell_values(card, "retained_mass_kg")
            # 물 질량×해당 정적비열로 구간당 유효 열용량 [J/K]을 얻는다.
            capacity = mass * self.cell_values(card, "retained_cv")
        # 총 잔류수 열용량 하나만 준 경우에는 길이 비율로 나눈다.
        else:
            # 2차측 물 전체의 입력 열용량 [J/K]이다.
            retained = number(card, "water_J_K", strict=True)
            # 물측의 구간 순서를 1차측 셀 번호에 대응시킨다.
            mapping = np.asarray(card["water_order"], dtype=int)
            # 각 헬륨 셀과 짝지을 물 구간 길이를 담을 배열이다.
            water_weights = np.empty_like(self.area)
            # 물 흐름 순서로 입력한 길이를 대응되는 헬륨 셀 위치에 놓는다.
            water_weights[mapping] = card["water_length"]
            # 모든 구간의 물 열용량을 더하면 덱의 총 열용량이 되도록 배분한다.
            capacity = retained * water_weights / water_weights.sum()
        # 각 구간의 잔류수를 고정 열용량을 가진 별도 온도 셀로 등록한다.
        self.water = add_solid([f"500.{i + 1}" for i in range(len(self.cells))], np.zeros(len(self.cells)), "",
                               constant_capacity=capacity)
        # This fraction of rated primary-side heat transfer remains when the main flow reaches zero.
        self.flow_floor = number(card, "flow_floor")
        # 헬륨 유량비가 변할 때 대류 열전달이 변하는 정도를 정할 지수다.
        self.flow_exponent = number(card, "flow_exponent", strict=True)
        # 정지 상태의 열전달 비율이 정격값을 넘는지 검사한다.
        if self.flow_floor > 1:
            # A zero-flow heat transfer fraction above one would exceed the rated value.
            raise ValueError("SG flow_floor must be between zero and one")

    def cell_values(self, card, key):
        values = np.asarray(card[key], dtype=float)
        if values.shape != self.area.shape or not np.all(np.isfinite(values)) or np.any(values <= 0):
            raise ValueError(f"SG {key} needs one positive value per cell")
        return values

    def calibrated_u(self, heat_capacity_rate, temperature):
        ratio = (temperature - self.sink) / (self.target - self.sink)
        if ratio <= 1:
            raise ValueError("SG calibration requires an inlet warmer than the target outlet")
        # 정격에서 각 직렬 셀을 지날 때 냉각원과의 온도차가 1/(1 + UA/ṁcp)배로 줄어든다.
        # 전체 출구가 목표 온도가 되는 공통 U [W/(m²·K)]를 역산한다.
        weights = self.area / heat_capacity_rate
        return brentq(lambda u: np.log1p(u * weights).sum() - log(ratio),
                      0.0, (ratio - 1) / min(weights))

    def add_heat(self, heat, flow_ratio, isolated, fixed_sg):
        # SG-0은 헬륨에서 온도가 고정된 냉각원으로 바로 열을 보낸다. SG-R은 관벽과 남은 물의 온도도 푼다.
        # S2에서 격리하면 외부로 나가는 sg_W는 0이지만, 장치 안의 헬륨·관벽·물 사이에는 열이 오간다.
        if self.model == "SG-0":
            if not isolated:
                heat.sink(self.cells, self.overall_u * self.area, self.sink, "sg")
            return
        # flow_floor는 주유량이 0일 때에도 남겨 두는 헬륨측 열전달 비율이다.
        # 정격 유량비 1에서는 factor가 1이 된다.
        factor = self.flow_floor + (1 - self.flow_floor) * flow_ratio ** self.flow_exponent
        # 헬륨→관벽→잔류수→냉각원의 세 구간에 같은 저항을 배분한다.
        # 정격에서 각 구간 UA를 3배로 두면 세 저항을 직렬로 합한 값이 1/(U·A)가 된다.
        ua = 3 * self.overall_u * self.area
        if not (isolated and fixed_sg):
            heat.link(self.cells, self.wall, ua * factor)
        heat.link(self.wall, self.water, ua)
        if not isolated:
            heat.sink(self.water, ua, self.sink, "sg")


class WaterCooler:
    """Counterflow SCHE with algebraic water outlet temperatures."""

    def __init__(self, card, loop):
        self.cells = loop.cells[loop.geometry.scs_node]
        self.inlet = number(card, "water_K", strict=True)
        self.capacity = number(card, "water_kg_s") * number(card, "water_cp", strict=True)
        self.ua = number(card, "UA_W_K", strict=True)
        self.rated_flow = number(card, "he_flow_kg_s", strict=True)
        self.exponent = number(card, "flow_exponent", strict=True)
        lengths = loop.length[self.cells]
        self.area_fraction = lengths / lengths.sum()

    def add_heat(self, heat, flow):
        # 양의 유량 지수에서 대기 중인 냉각기는 모든 구간의 UA가 0이다.
        if not self.capacity or (flow == 0 and self.exponent > 0):
            # 각 구간의 유효 컨덕턴스도 0으로 둔다.
            return np.zeros(len(self.cells))
        # 정격 UA를 구간 길이에 따라 나누고 현재 1차측 유량과 정격 유량의 비로 보정한다.
        ua = self.ua * self.area_fraction * (abs(flow) / self.rated_flow)**self.exponent
        # 셀의 대표 수온을 입·출구 평균으로 쓰면 1/(2ṁcp)의 저항이 생긴다.
        # 이를 1/UA에 더해 헬륨과 입구 물 사이의 컨덕턴스 [W/K]를 구한다.
        conductance = ua / (1 + ua / (2 * self.capacity))
        # Track how much each upstream gas-cell temperature contributes to the local water inlet temperature.
        upstream_weights = np.zeros(len(self.cells))
        # Start at the water inlet and visit the gas cells in reverse order for counterflow.
        # Carry the upstream water temperature rise into the gas-side energy balance for each successive cell.
        for i in reversed(range(len(self.cells))):
            # 물 흐름 순서에서 이번에 지나갈 구간의 1차측 기체 셀 번호다.
            cell = self.cells[i]
            # 이 구간의 기체와 입구 물 사이 유효 컨덕턴스 [W/K]를 읽는다.
            film = conductance[i]
            # Add the coefficient of the local gas temperature to the diagonal of its energy balance.
            heat.matrix[cell, cell] += film
            # 상류 구간에서 이미 데워진 물이 가져오는 효과를 다른 기체 셀들의 계수에 반영한다.
            heat.matrix[cell, self.cells] -= film * upstream_weights
            # Put the remaining contribution from the prescribed water inlet temperature on the right-hand side.
            heat.rhs[cell] += film * self.inlet * (1 - upstream_weights.sum())
            # 이번 구간을 지나며 물 온도가 1차측 기체 온도에 접근하는 비율이다.
            fraction = film / self.capacity
            # 앞 구간들이 정한 온도의 영향은 1−fraction만큼 남는다.
            upstream_weights *= 1 - fraction
            # 현재 기체 온도의 영향을 더해 다음 구간 입구 수온의 가중치를 완성한다.
            upstream_weights[i] += fraction
        # 물 출구온도를 나중에 복원할 때도 같은 구간별 계수를 돌려준다.
        return conductance

    def outlets(self, temperature, conductance):
        # 물은 헬륨과 반대 방향으로 흐른다. 물 입구에서 출발해 각 구간에서 받은 열만큼 수온을 올린다.
        if not self.capacity:
            # 물의 열용량률이 0인 경우 모든 구간의 수온을 지정 입구온도로 둔다.
            return np.full(len(self.cells), self.inlet)
        # 1차측 셀과 같은 순서로 물의 구간별 출구온도를 담을 배열을 만든다.
        outlet = np.empty(len(self.cells))
        # 첫 구간으로 들어가는 물은 지정된 입구온도에서 출발한다.
        inlet = self.inlet
        # 역류형 열교환기이므로 물 입구가 있는 마지막 1차측 셀부터 거슬러 간다.
        for i in reversed(range(len(self.cells))):
            # The water temperature rise equals the segment heat rate [W] divided by the water heat capacity rate [W/K].
            inlet += conductance[i] * (temperature[self.cells[i]] - inlet) / self.capacity
            # 갱신한 온도를 방금 통과한 구간의 물 출구온도로 기록한다.
            outlet[i] = inlet
        # 1차측의 각 셀과 짝을 이루는 물 출구온도 [K]를 반환한다.
        return outlet


class PlenumShield:
    """Lumped cylindrical side of the UPTPS, opposite the upper RPV extension."""

    def __init__(self, wall, loop, core, layers, add_solid):
        # 모든 차폐층이 양의 두께와 정수 개의 셀을 가지는지 확인한다.
        if not layers or any(layer["L"] <= 0 or int(layer["n"]) != layer["n"] or layer["n"] < 1 for layer in layers):
            # 실물 두께나 열용량을 계산할 수 없는 차폐층 입력을 거른다.
            raise ValueError("UPTPS layers require a positive thickness and integer cell count")
        # 차폐체 내면과 마주 보는 상부 플레넘의 단일 헬륨 셀이다.
        fluid, = wall.inner
        # 라이저가 덮는 중앙 용기 측벽의 맨 위 고도를 기준으로 잡는다.
        base = max(core.vessel_faces)
        # 상부 플레넘과 연장 용기벽이 실제로 겹치는 높이만 차폐체(UPTPS)가 덮는다.
        # 그 길이로 차폐체의 질량과 대류 면적을 정한다.
        lo = max(base, loop.z[fluid] - loop.length[fluid] / 2)
        # 연장 측벽 상단과 플레넘 상단 중 낮은 쪽이 실제 차폐 상단이다.
        hi = min(base + wall.axial_length, loop.z[fluid] + loop.length[fluid] / 2)
        # 구한 상단이 하단보다 높은지 확인한다.
        if hi <= lo:
            # 공통 높이 구간이 없으면 이 두 표면을 맞닿게 할 수 없다.
            raise ValueError("Upper plenum and protected vessel wall must overlap")
        # 차폐체의 실제 하·상단 고도 [m]를 저장한다.
        self.elevations = (lo, hi)
        # 겹침 구간의 높이를 원통 차폐체의 길이로 쓴다.
        self.length = hi - lo
        # 연장 측벽 전체 중 차폐체가 덮는 면적 몫을 높이 비로 구한다.
        self.fraction = self.length / wall.axial_length
        # PSID §4.4.4.1.2.3에 따라 뜨거운 플레넘 쪽에서 금속 슈라우드, 단열재 순으로 둔다.
        # 층 두께는 덱의 UPTPS 상부 등가값을 쓴다.
        self.material = [layer["material"] for layer in layers for _ in range(int(layer["n"]))]
        # 각 층 두께를 셀 수로 균분하여 안쪽에서 바깥쪽 순서로 쌓는다.
        width = np.array([layer["L"] / layer["n"] for layer in layers for _ in range(int(layer["n"]))])
        # 바깥면을 지정된 간극 반지름에 두고 누적 두께로 각 경계를 잡는다.
        self.faces = core.gap_radius - width.sum() + np.r_[0., np.cumsum(width)]
        # 첫 경계가 중심축 밖이고 마지막 경계가 용기 안쪽인지 확인한다.
        if self.faces[0] <= 0 or self.faces[-1] >= core.ri:
            # 차폐층과 헬륨 간극이 용기 안에 들어가지 않는 형상을 거른다.
            raise ValueError("UPTPS layers must fit inside the helium gap and vessel")
        # 각 차폐층 셀의 대표 온도 위치는 안팎 반지름의 중점이다.
        centers = (self.faces[:-1] + self.faces[1:]) / 2
        # 중심에서 안쪽 경계까지 원통 전도저항의 기하학적 인자를 구한다.
        self.half_in = np.log(centers / self.faces[:-1]) / (2 * pi * self.length)
        # 중심에서 바깥쪽 경계까지의 인자를 따로 구해 다음 층과 연결한다.
        self.half_out = np.log(self.faces[1:] / centers) / (2 * pi * self.length)
        # 각 원통층의 환형 체적에 재료 밀도를 곱해 셀 질량 [kg]을 얻는다.
        mass = pi * self.length * np.diff(self.faces**2) * [core.props.density(m) for m in self.material]
        # 차폐체의 층별 질량과 재료를 전체 열수지에 등록한다.
        self.cells = add_solid([f"UPTPS.side.{i + 1}" for i in range(len(width))], mass, self.material)
        # 플레넘 헬륨과 대류하는 최내측 슈라우드의 실제 옆면적 [m²]이다.
        self.film_area = 2 * pi * self.faces[0] * self.length

    def add_heat(self, heat, old, gas, pressure, wall, steel_resistance, h):
        t = old[self.cells]
        k = np.array([wall.core.props.conductivity(m, u) for m, u in zip(self.material, t, strict=True)])
        # 슈라우드에서 단열재를 지나 헬륨 간극과 용기 강재로 이어지는 경로다.
        # At a layer interface, add the two resistances from the adjacent cell centers to their shared surface.
        ri, ro = self.half_in / k, self.half_out / k
        if wall.enclosure is None:
            heat.link(wall.inner, self.cells[:1], 1 / (1 / (h * self.film_area) + ri[0]))
        heat.link(self.cells[:-1], self.cells[1:], 1 / (ro[:-1] + ri[1:]))
        steel = wall.cells[:, 0]
        p = pressure[wall.inner] if np.ndim(pressure) else pressure
        gap = gap_conductance(gas, self.faces[-1], wall.radial_faces[0], self.length, t[-1], old[steel], p,
                              enclosure=wall.core.he_enclosure)
        heat.link(self.cells[-1:], steel, 1 / (ro[-1] + 1 / gap + steel_resistance / self.fraction))


def disk_exchange_area(radius, receiver, height):
    """Area times view factor for two parallel coaxial discs, in m²."""
    # Use the disk radii and axial separation to calculate the radiative exchange area AᵢFᵢⱼ [m²].
    # Subtract the inner disk's exchange area from the outer disk's to obtain the exchange area of an annulus.
    total = radius**2 + receiver**2 + height**2
    root = np.sqrt(max(0., total**2 - 4 * radius**2 * receiver**2))
    return 2 * pi * radius**2 * receiver**2 / (total + root)


class PlenumRadiation:
    """Diffuse-grey exchange from the exposed core top to the UPTPS roof and side."""

    def __init__(self, roof, side, loop, *, floor_convection=False):
        # 복사 공간의 천장과 측벽 구조물을 같은 모형에 연결한다.
        self.roof, self.side = roof, side
        # 바닥에 해당하는 노심과 측벽 안쪽 슈라우드를 찾는다.
        core, shield = roof.core, side.shield
        # 노심 상면에 노출되는 링과 기둥군의 형상을 가져온다.
        grid = core.model
        # 각 표면에서 고체 셀 중심까지의 전도 계산에 쓸 물성이다.
        self.props = core.props
        # 플레넘 안쪽 슈라우드 반지름을 교환면적 계산의 바깥 반지름으로 쓴다.
        radius = shield.faces[0]
        # 노심 상면 고도를 복사 공간의 높이 원점으로 잡는다.
        top = max(core.geometry.core_faces)
        # 측벽 아래·위 끝을 노심 상면 기준 상대 높이로 환산한다.
        low, high = (z - top for z in shield.elevations)
        # Check that the roof and side wall face the same plenum above the core, allowing 10⁻⁸ m in elevation.
        if low < -1e-8 or high <= low or roof.inner[0] != side.inner[0]:
            # 서로 다른 공간에 있는 천장과 측벽으로 하나의 복사 공간을 만들 수 없다.
            raise ValueError("The roof and side must face the same plenum above the core")
        # 고체 노출면적에서 뺄 기체 개구 면적을 링마다 0으로 시작한다.
        openings = dict.fromkeys(grid.ring_bounds, 0.)
        # 플레넘에서 내려다보이는 노심 상면을 만든다.
        # 반사체 단면에서는 상단 우회공 면적을 빼고, 연료 기둥군은 최상단 블록의 고체 면적을 쓴다.
        for path, card in core.geometry.bypass_paths.items():
            # 현재 우회유로가 어느 반사체 링의 상면을 관통하는지 확인한다.
            if card["wall"] in openings:
                # 그 유로 최상단의 단면적을 해당 링의 개구 면적에 더한다.
                openings[card["wall"]] += loop.area[loop.cells[path][0]]
        # 세분한 중앙 반사체는 구역별로 앞서 배분한 개구 면적을 쓴다.
        for name, values in grid.central_openings.items():
            # Only the top axial cell is exposed to the plenum.
            openings[name] = values[0]
        # 플레넘 바닥을 이루는 고체 표면의 형상과 재료를 모은다.
        floor = []
        # 비연료 링별로 플레넘에 노출된 윗면을 하나씩 구성한다.
        for name, (ri, ro) in grid.ring_bounds.items():
            # Subtract the flow openings from the annular cross section to get the exposed solid area [m²].
            area = pi * (ro**2 - ri**2) - openings[name]
            # 면 이름·셀 그룹·재료·안팎 반지름·노출면적을 함께 보관한다.
            floor.append((name, (name,), grid.rings[name]["material"], ri, ro, area))
        # 연료 기둥군 상단 블록의 노출면도 바닥 목록에 추가한다.
        for col in grid.columns:
            # 링별 경계가 있으면 쓰고 평균 모형이면 전체 연료 환형 범위를 쓴다.
            radii = grid.fuel_bounds.get(col.label, (grid.fuel_ri, grid.fuel_ro))
            # 상단 블록의 순고체 체적을 층 높이로 나눠 실제 상면적을 얻는다.
            floor.append((col.label, (col.label, "block"), col.material[0], *radii, col.V_block[0] / grid.dz[0]))
        # 모든 상면이 슈라우드 안에 있고 노출면적이 양수인지 본다.
        if any(area <= 0 or ro > radius for _, _, _, ri, ro, area in floor):
            # Reject floor patches with no exposed solid area or with an outer radius beyond the shroud.
            raise ValueError("Core top faces must have positive solid area inside the UPTPS")
        # 표면 순서를 노심 상면들, 천장, 측벽 순으로 고정한다.
        self.labels = [row[0] for row in floor] + ["roof", "side"]
        # 같은 순서로 각 표면을 이루는 고체 재료를 연결한다.
        self.materials = [row[2] for row in floor] + [roof.material[0], shield.material[0]]
        # 각 바닥 면은 해당 고체 그룹의 최상단 셀과 전도로 연결된다.
        floor_cells = [core.cells[grid.slices[row[1]]][0] for row in floor]
        # 고체 셀들 뒤에 플레넘 기체 셀을 둬 대류와 복사를 함께 조립한다.
        self.cells = np.array([*floor_cells, roof.cells[0, 0], shield.cells[0], roof.inner[0]])
        # 노심의 순고체 면적, 원판 천장의 면적, 원통 측벽의 면적을 모은다.
        self.areas = np.array([*(row[-1] for row in floor), pi * radius**2, shield.film_area])
        # 수평면 자연대류의 특성길이는 노출 고체 면적/고리 둘레 [m]다.
        # 냉각공 내벽은 이미 각 채널의 대류에서 계산한다.
        self.floor_length = (self.areas[:-2] / np.array([2 * pi * (row[3] + row[4]) for row in floor])
                             if floor_convection else None)
        # 영구 반사체를 여러 계산 셀로만 나눈 경우 상면의 특성길이를 바로잡는다.
        if floor_convection and len(grid.permanent_shells) > 1:
            # 계산 편의상 나눈 껍질 사이 경계는 노출 둘레에 포함되지 않으므로 영구 반사체 전체의 특성길이를 공통으로 쓴다.
            lo = grid.ring_bounds[grid.permanent_shells[0]][0]
            # 플레넘 기체에 노출된 영구 반사체의 실제 바깥 경계 반지름을 찾는다.
            hi = grid.ring_bounds[grid.permanent_shells[-1]][1]
            # 상면 목록에서 같은 영구 반사체에 속한 계산 껍질들의 번호다.
            shell_rows = [i for i, row in enumerate(floor) if row[0] in grid.permanent_shells]
            # Use total exposed area divided by physical perimeter as the characteristic length for all these shells.
            self.floor_length[shell_rows] = self.areas[shell_rows].sum() / (2 * pi * (lo + hi))
        # 중앙 반사체도 계산용으로만 나눈 경계는 실제 노출 둘레에서 뺀다.
        if floor_convection and grid.central_gap_walls:
            # The boundary between the solid and bored halves is internal.
            rows = [self.labels.index(n) for n in ("central_ring_2_solid", "inner_reflector")]
            # 두 반쪽을 합쳤을 때 남는 안쪽·바깥쪽 원둘레만 구한다.
            perimeter = 2 * pi * (grid.ring_bounds["central_ring_2_solid"][0] + grid.ring_bounds["inner_reflector"][1])
            # 두 반쪽의 노출면적 합을 이 둘레로 나눈 값을 공통으로 쓴다.
            self.floor_length[rows] = self.areas[rows].sum() / perimeter
        # Multiply this factor by k for the conductance from each solid cell center to its massless surface.
        self.solid_factors = np.r_[2 * self.areas[:-2] / grid.dz[0], 1 / roof.half_in[0], 1 / shield.half_in[0]]
        # 천장과 측벽이 플레넘 기체와 대류하는 면적을 순서대로 둔다.
        self.films = np.array([roof.area_in, shield.film_area])
        # 복사를 주고받는 고체 표면 수에는 기체 셀이 포함되지 않는다.
        n = len(self.areas)
        # 각 표면 쌍의 교환면적 AᵢFᵢⱼ [m²]을 채울 행렬이다.
        area = np.zeros((n, n))
        # Calculate the radiative exchange area between each floor annulus and the roof disk.
        # Subtract the disk exchange area at the wall top from that at the wall bottom to get the side-wall contribution.
        for i, (_, _, _, ri, ro, solid_area) in enumerate(floor):
            # 전체 원환 단면 중 복사에 참여하는 순고체 면적의 비율이다.
            fraction = solid_area / (pi * (ro**2 - ri**2))
            # Find the exchange area between this floor annulus and a disk at the given elevation.
            def to_disk(height):
                # 바깥 원판과 안쪽 원판의 교환면적 차에 실제 고체 비율을 곱한다.
                return fraction * (disk_exchange_area(ro, radius, height) - disk_exchange_area(ri, radius, height))
            # 바닥 고리에서 천장까지 직접 도달하는 교환면적을 기록한다.
            area[i, -2] = to_disk(high)
            # Subtract the roof contribution from the disk exchange area at the bottom of the side wall.
            area[i, -1] = to_disk(max(0., low)) - area[i, -2]
        # Assign the portion of roof emission that misses the opposing disk to the side wall.
        area[-2, -1] = self.areas[-2] - disk_exchange_area(radius, radius, high - low)
        # 복사 형상계수의 상호성 AᵢFᵢⱼ = AⱼFⱼᵢ를 이용해 반대 방향의 교환면적도 채운다.
        area += area.T.copy()
        # 어느 면에서든 교환면적 합이 그 면 넓이를 넘는지 상대 오차 10⁻⁹ 이내에서 본다.
        if np.any(area.sum(axis=1) > self.areas * (1 + 1e-9)):
            # 넓이를 초과하면 한 면에서 나간 복사를 중복 배분하게 된다.
            raise ValueError("Plenum view factors exceed the available surface area")
        # 모형에서 따로 풀지 않는 개구부에는 외부 복사 손실을 주지 않는다.
        # Assign the remaining fraction to self-view so the view factors for each surface sum to one.
        view = area / self.areas[:, None]
        # Set each diagonal view factor to one minus the sum of the off-diagonal factors in its row.
        np.fill_diagonal(view, 1 - view.sum(axis=1))
        # 물리적 면끼리의 형상계수를 이후 계산과 형상 출력에 보관한다.
        self.view = view
        # Use one row and column per radiating surface in the radiosity equations.
        identity = np.eye(n)
        # Solve for radiosity, the radiation each surface emits or reflects.
        # The grey-surface exchange coefficients include repeated reflections within the enclosure.
        radiosity = np.linalg.solve(identity - (1 - EMISSIVITY) * view, EMISSIVITY * identity)
        # Multiply radiosity minus irradiation by surface area to get the coefficients for net radiative exchange.
        grey = self.areas[:, None] * ((identity - view) @ radiosity)
        # 두 방향 계수를 평균해 수치 반올림 뒤에도 교환의 대칭성을 유지한다.
        self.grey = (grey + grey.T) / 2
        # 기체를 포함한 셀 쌍의 상삼각만 취해 같은 열경로를 한 번씩 등록한다.
        self.pairs = np.triu_indices(n + 1, 1)
        # 첫 평가에서는 재사용할 이전 온도·막계수 조합이 없다.
        self.previous = None

    def evaluate(self, old, state, flow, gas=None):
        # 노심 상단 고체들, 천장·측벽, 플레넘 기체의 대표온도를 읽는다.
        bulk = old[self.cells]
        # 천장·측벽 안쪽의 지정 막계수가 있으면 그 값을 우선한다.
        h = [part.h_inner if part.h_inner is not None else
             # For an unspecified h, use the local flow, gas properties and solid temperature.
             float(part.core.convection.coefficient(state, flow, part.inner, temp)[0])
             for part, temp in zip((self.roof, self.side), bulk[-3:-1], strict=True)]
        # 온도와 두 막계수가 같은 상태인지 다음 호출에서 비교할 값이다.
        key = np.r_[bulk, h]
        # 바닥과 플레넘 사이 자연대류가 활성화됐으면 상면별 특성길이가 있다.
        floor_length = getattr(self, "floor_length", None)
        # 바닥 대류 물성이 필요한 경우에는 압력·기체 종류도 비교해야 한다.
        if floor_length is not None:
            # 표면 목록 뒤에 둔 플레넘 기체 셀의 번호다.
            i = self.cells[-1]
            # 이상기체식 p = ρRT로 플레넘의 현재 절대압을 복원한다.
            pressure = state["rho"][i] * gas.r * state["T_bulk"][i]
            # 기체 또는 압력이 달라지면 이전 대류 해를 다시 쓰지 않도록 구분한다.
            key = np.r_[key, pressure, gas.r]
        # 이전 계산과 모든 열전달 입력이 정확히 같은지 검사한다.
        if np.array_equal(key, self.previous):
            # 같으면 그 표면온도·복사열·컨덕턴스를 그대로 반환한다.
            return self.result
        # 각 고체 셀의 재료와 온도로 표면까지의 전도도를 구한다.
        solid_k = np.array([self.props.conductivity(mat, temp)
                            for mat, temp in zip(self.materials, bulk[:-1], strict=True)])
        # 열용량이 없는 표면에서는 고체 중심에서 온 전도열과 대류·복사열이 균형을 이룬다.
        # Evaluate all three heat transfer rates at the same surface temperature.
        paths = np.zeros((len(solid_k), len(bulk)))
        # Set each center-to-surface conductance to the material conductivity times the geometric factor.
        np.fill_diagonal(paths, solid_k * self.solid_factors)
        # 마지막 두 고체 표면은 천장·측벽이므로 플레넘 기체와 hA로 연결한다.
        paths[-2:, -1] = h * self.films
        # 현재 연결된 전도·대류 UA를 표면별로 합한다.
        diagonal = paths.sum(axis=1)
        # 이웃 셀 온도에 각 UA를 곱해 표면 열수지 우변을 만든다.
        rhs = paths @ bulk
        # 복사를 연결하기 전의 UA 가중평균으로 표면온도를 추정한다.
        surface = rhs / diagonal
        # 노심 상면이 기체와 직접 대류하는 경우 추가 막계수를 계산한다.
        if floor_length is not None:
            # 상면과 플레넘 기체의 온도차 부호가 가열·냉각 상관식을 정한다.
            delta = surface[:-2] - bulk[-1]
            # 표면과 기체의 평균인 막온도에서 물성을 평가한다.
            film = (surface[:-2] + bulk[-1]) / 2
            # 그 막온도에서 부력·열확산에 필요한 기체 물성을 구한다.
            fluid = gas.state(pressure, film)
            # 온도차와 특성길이로 각 수평 상면의 Rayleigh 수를 계산한다.
            ra = (GRAVITY * abs(delta) * floor_length**3 / film
                  * fluid["rho"]**2 * fluid["cp"] / (fluid["k"] * fluid["mu"]))
            # 수평판 자연대류식(ASHRAE Fundamentals, 표 9)이다.
            # 뜨거운 상면은 0.54·Ra^(1/4)와 0.15·Ra^(1/3) 중 큰 값, 차가운 상면은 0.27·Ra^(1/4)를 쓴다.
            # Nu의 하한 1은 기체 전도에 해당한다.
            nu_hot = np.maximum(0.54 * ra**0.25, 0.15 * np.cbrt(ra))
            # 가열 면과 냉각 면의 Nu를 구분하고 기체 전도 하한 1을 적용한다.
            nu = np.maximum(1., np.where(delta >= 0, nu_hot, 0.27 * ra**0.25))
            # h = kNu/L에 노출면적을 곱해 각 바닥 면과 기체를 연결한다.
            paths[:-2, -1] = self.areas[:-2] * fluid["k"] * nu / floor_length
            # 새 바닥 대류까지 포함하여 표면별 컨덕턴스 합계를 갱신한다.
            diagonal = paths.sum(axis=1)
        # 모든 면 쌍의 온도 조합을 행·열 방향으로 만든다.
        ti, tj = surface[:, None], surface[None, :]
        # Factor Tᵢ⁴ − Tⱼ⁴ to express radiative heat flow as a conductance times (Tᵢ − Tⱼ).
        conductance = -self.grey * STEFAN_BOLTZMANN * (ti + tj) * (ti**2 + tj**2)
        # 면이 자기 자신과 교환하는 순복사열은 0이다.
        np.fill_diagonal(conductance, 0.)
        # 각 표면에서 전도·대류·복사의 합이 0이 되도록 연립식을 조립한다.
        system = np.diag(diagonal + conductance.sum(axis=1)) - conductance
        # 표면 열수지를 먼저 풀어 벌크 온도에서 각 표면온도를 구하는 관계를 얻는다.
        # 이를 이용하면 표면을 별도 축열 셀로 추가하지 않고 셀 간 열교환을 계산할 수 있다.
        self.surface_response = np.linalg.solve(system, paths)
        # Multiply this matrix by surface temperatures to get the net radiation leaving each surface [W].
        self.radiation_operator = np.diag(conductance.sum(axis=1)) - conductance
        # 상면에서 기체로 가는 대류 성분만 따로 기록해 진단에 쓴다.
        self.floor_film = paths[:-2, -1]
        # 각 고체·기체 대표온도에서 균형을 이루는 실제 표면온도를 얻는다.
        surface = self.surface_response @ bulk
        # Evaluate the net radiative heat transfer rate [W] at each surface temperature.
        radiation = self.radiation_operator @ surface
        # 표면온도를 소거해 원래 고체·기체 셀 사이의 등가 열교환을 구한다.
        exchange = paths.T @ self.surface_response
        # 같은 입력이 다시 들어올 때 결과를 재사용할 수 있게 기록한다.
        self.previous = key
        # Calculate the floor-to-gas convective heat transfer rate only when floor convection is enabled.
        if floor_length is not None:
            # 상면이 기체보다 뜨거울 때 기체로 가는 대류열이 양수다.
            self.floor_convection_W = self.floor_film * (surface[:-2] - bulk[-1])
        # 중복 없는 셀 쌍의 UA, 면별 복사열과 표면온도를 함께 보관한다.
        self.result = exchange[self.pairs], radiation, surface
        # 주 열수지에 연결할 값과 진단용 결과를 반환한다.
        return self.result

    def rates(self, temperature):
        bulk = temperature[self.cells]
        surface = self.surface_response @ bulk
        radiation = self.radiation_operator @ surface
        # Positive radiation rates [W] mean net emission from the floor and net absorption by the roof or side wall.
        rates = dict(plenum_floor_radiation_W=float(sum(radiation[:-2])),
                     plenum_roof_radiation_in_W=float(-radiation[-2]), plenum_side_radiation_in_W=float(-radiation[-1]),
                     plenum_roof_hot_face_K=float(surface[-2]), plenum_side_hot_face_K=float(surface[-1]))
        if self.floor_length is not None:
            rates["plenum_floor_convection_to_gas_W"] = float(self.floor_film @ (surface[:-2] - bulk[-1]))
        return rates

    def add_heat(self, heat, old, state, flow, gas=None):
        ua, _, _ = self.evaluate(old, state, flow, gas)
        left, right = self.pairs
        heat.link(self.cells[left], self.cells[right], ua)


class Structure:
    def __init__(self, name, card, layers, loop, core, add_solid):
        # 열구조물 이름과 노심의 공통 물성·냉각 경계를 저장한다.
        self.name, self.core = name, core
        # 별도 차폐체·플레넘 복사·뒤쪽 간극은 해당 카드가 있을 때 연결한다.
        self.shield = self.enclosure = self.back_gap = None
        # 벽 안쪽에서 대류로 열을 주고받는 유체 셀들이다.
        self.inner = loop.cells[node_id(card["inner"])]
        # 바깥쪽도 유체에 닿는 벽이면 그 유로의 셀들을 가져온다.
        self.outer = loop.cells[node_id(card["outer"])] if "outer" in card else None
        # 벽 양쪽의 유로 번호가 반대 흐름 방향으로 매겨졌으면 한쪽을 뒤집는다.
        # 물리적으로 같은 높이에 있는 두 유체 셀이 한 벽을 사이에 두고 만난다.
        if self.outer is not None and card.get("reverse"):
            # 반대 방향으로 번호가 매겨진 바깥 유체 셀을 같은 높이 순서로 맞춘다.
            self.outer = self.outer[::-1]
        # 벽을 사이에 두고 축 셀을 일대일로 짝지을 수 있는지 확인한다.
        if self.outer is not None and len(self.inner) != len(self.outer):
            # 축 셀 수가 다르면 이 벽 모형으로 양쪽 유로를 직접 연결할 수 없다.
            raise ValueError(f"{name}: connected flow grids must have the same number of axial cells")
        # 벽을 높이 방향으로 몇 구간에 나눌지 안쪽 유체 격자로 정한다.
        n = len(self.inner)
        # 덱의 층 순서를 따라 각 재료를 그 층의 셀 수만큼 펼친다.
        self.material = [layer["material"] for layer in layers for _ in range(int(layer["n"]))]
        # 한 재료층의 총 두께를 셀 수로 균분해 개별 셀 두께를 정한다.
        width = [layer["L"] / layer["n"] for layer in layers
                 for _ in range(int(layer["n"]))]
        # 원통은 안쪽 반지름, 별도 ri가 없는 평판은 0에서 두께를 쌓는다.
        inside = card.get("ri", 0.0)
        # 두께를 누적한 위치가 인접한 재료 셀들의 경계다.
        faces = np.r_[inside, inside + np.cumsum(width)]
        # 각 셀 온도를 대표할 위치를 양쪽 경계의 중점으로 잡는다.
        center = (faces[:-1] + faces[1:]) / 2
        # 원통 형상일 때에만 축방향 전도 단면을 따로 채운다.
        self.axial_area = None
        # The area increases with radius, so cylindrical resistance from a cell center to a face depends on ln(r₂/r₁).
        # For a slab, the constant-area factor is Δx/(2A). Divide either geometric factor by k for resistance.
        if card["shape"] == "cylinder":
            # 원통의 재료 경계 반지름을 전도와 형상 출력에 보관한다.
            self.radial_faces = faces
            # 원통 전체 길이를 축 셀 수로 나눠 한 구간의 길이를 정한다.
            length = card["L"] / n
            # 중심에서 내면까지 반쪽 원통 열저항에 들어갈 ln(r중심/r안)/(2πL)이다.
            self.half_in = np.log(center / faces[:-1]) / (2 * pi * length)
            # 중심에서 외면까지는 바깥쪽 반지름으로 같은 기하 인자를 구한다.
            self.half_out = np.log(faces[1:] / center) / (2 * pi * length)
            # 한 축 구간의 안·밖 대류면적은 각각 해당 반지름의 원둘레×길이다.
            self.area_in, self.area_out = 2 * pi * length * faces[[0, -1]]
            # 각 재료층의 환형 단면적을 축방향 전도에 사용한다.
            self.axial_area = pi * np.diff(faces**2)
            # 인접 축 셀까지 거리와 측벽 겹침을 구할 때 쓸 구간 길이다.
            self.axial_length = length
            # 환형 단면적에 길이를 곱해 한 구간 내 층별 체적을 구한다.
            volume = self.axial_area * length
        # 평판에서는 두께 방향으로 열전달 단면적이 일정하다.
        else:
            # 전체 평판 면적을 축 구간에 균등 배분해 양쪽 면에 사용한다.
            self.area_in = self.area_out = card["A"] / n
            # 평판 두께 방향의 셀별 두께를 배열로 보관한다.
            self.thickness = np.asarray(width)
            # For a slab, the geometric factor is Δx/(2A) on each side. Dividing by k gives the resistance.
            self.half_in = self.half_out = self.thickness / (2 * self.area_in)
            # 평판 각 층의 체적은 구간 면적×층 두께다.
            volume = self.area_in * self.thickness
        # 층별 체적에 재료 밀도를 곱해 한 축 구간의 질량을 구한다.
        mass = volume * [core.props.density(m) for m in self.material]
        # 두께 방향의 전체 고체 셀 수다.
        k = len(width)
        # 이름에 축 구간·두께 층 번호를 붙여 개별 온도와 대응시킨다.
        names = [f"{name}.{i + 1}.{j + 1}" for i in range(n) for j in range(k)]
        # 같은 벽 단면을 높이마다 등록해 축 구간×재료층의 셀 번호표를 만든다.
        self.cells = add_solid(names, np.tile(mass, n), self.material * n).reshape(n, k)
        # 안쪽 대류 막계수를 덱에서 직접 지정했는지 읽는다.
        self.h_inner = card.get("h_inner")
        # 바깥쪽 유체와 열을 교환할 때 쓸 지정 막계수다.
        self.h_outer = card.get("h_outer")
        # 외면이 RCCS 패널로 복사하는 경계인지 구분한다.
        self.radiates = card.get("radiation") == "rccs"
        # 복사에 사용할 표면 방사율을 읽는다.
        self.emissivity = card.get("emissivity", 0.0)
        # Use the head-to-panel view factor if the deck specifies it.
        if "panel_view_factor" in card:
            # 헤드와 패널을 같은 면적의 회색면으로 근사한다.
            # 방사율 두 개와 형상계수(헤드에서 나온 복사가 패널에 직접 닿는 비율)로 복사 저항을 합친다.
            view = card["panel_view_factor"]
            # 형상계수와 두 방사율이 유효하고 같은 면적의 평판 모형인지 확인한다.
            if not (self.radiates and 0 < view <= 1 and 0 < self.emissivity <= 1
                    and 0 < core.panel_emissivity <= 1 and card["shape"] == "slab"):
                # 그 가정을 만족하지 않는 헤드–패널 복사 입력을 거른다.
                raise ValueError(f"{name}: invalid head-to-panel radiation inputs")
            # Combine both surface resistances and the view-factor term to get the effective emissivity.
            self.emissivity = 1 / (1 / self.emissivity - 1 + 1 / view + 1 / core.panel_emissivity - 1)
        # 라이저 위·아래로 연장된 용기 측벽도 HS-07과 같은 바깥 반지름·유효 방사율·공동 공기 조건으로 RCCS에 방열한다.
        self.rpv = bool(card.get("rpv", False))
        # 공동 기체를 통한 열전달 항은 해당 용기 측벽에서만 채운다.
        self.cavity = 0.0
        # 연장 측벽이 라이저 위·아래 어디에 놓이는지는 접합 탐색에서 정한다.
        self.vessel_elevations = None
        # 주 용기벽과 맞닿는 강재 셀 쌍도 접합 탐색에서 정한다.
        self.vessel_joint = None
        # RPV 연장 측벽이면 중앙 용기벽의 외측 경계 조건을 맞춘다.
        if self.rpv:
            # RCCS에 면한 원통 벽이어야 하며 외면에 다른 유체 유로가 없어야 한다.
            if (card["shape"] != "cylinder" or not self.radiates or self.outer is not None
                    # 바깥 반지름과 방사율 처리도 중앙 용기 측벽과 일치해야 한다.
                    or "emissivity" in card or not np.isclose(faces[-1], core.ro)):
                # 연장부에 같은 공동 경계를 적용할 수 없는 형상을 알린다.
                raise ValueError(f"{name}: an RPV section is a cylinder radiating to the RCCS "
                                 f"with the vessel outer radius {core.ro:g} m")
            # 중앙 용기 측벽과 같은 용기–패널 유효 방사율을 쓴다.
            self.emissivity = core.rccs_eps
            # Multiply the cavity-air conductance per unit length by the axial length of this wall segment.
            self.cavity = core.cavity_per_length * self.axial_length

    def locate_vessel_joint(self, loop, enabled):
        """Locate the shared steel face, including nonmatching radial subdivisions."""
        # 주 용기 강재 격자와 라이저의 높이 경계를 가져온다.
        core = self.core
        # 라이저 셀 번호가 증가할 때 고도가 오르는지 내려가는지 부호로 둔다.
        direction = np.sign(core.vessel_faces[-1] - core.vessel_faces[0])
        # 라이저의 입·출구 접합을 따라가며 연장 측벽이 주 용기벽의 어느 끝에 닿는지 찾는다.
        # 축 셀 번호가 고도와 반대 순서인 경우도 처리한다.
        for _, upstream, downstream, _, _ in loop.active_connections:
            # 이 연장 벽의 안쪽 유체가 라이저 입구에 연결됐는지 찾는다.
            if downstream == core.riser_node and upstream in loop.cells and self.inner[0] == loop.cells[upstream][0]:
                # 입구에서 만나면 첫 용기 셀과 맞닿고 연장은 라이저 반대 방향으로 뻗는다.
                end, base, outward = 0, core.vessel_faces[0], -direction
                # 맞닿을 단면을 정했으므로 다른 접합 탐색을 끝낸다.
                break
            # 이번에는 해당 플레넘이 라이저 출구에 연결됐는지 본다.
            if upstream == core.riser_node and downstream in loop.cells and self.inner[0] == loop.cells[downstream][0]:
                # 출구면은 마지막 용기 셀과 맞닿고 연장은 라이저 진행 방향으로 뻗는다.
                end, base, outward = -1, core.vessel_faces[-1], direction
                # 출구 접면도 하나만 찾으면 충분하다.
                break
        # 어느 접합에서도 해당 연장 벽을 찾지 못한 경우다.
        else:
            # 이 구조물에는 주 용기 측벽과의 축 전도 접합을 만들지 않는다.
            return
        # 공통면 고도에서 축 셀 길이만큼 옮겨 연장 벽의 경계 고도를 만든다.
        faces = np.sort(base + outward * self.axial_length * np.arange(len(self.inner) + 1))
        # 연결된 유체 셀이 고도가 내려가는 순서인지 확인한다.
        if loop.z[self.inner[-1]] < loop.z[self.inner[0]]:
            # 그렇다면 벽 경계 고도도 같은 번호 순서로 뒤집는다.
            faces = faces[::-1]
        # 실제 구조물 배치와 결과 형상 출력에 쓸 경계를 보관한다.
        self.vessel_elevations = faces
        # 축 전도 접합을 켰으면 맞닿은 강재의 교환면적과 UA도 구한다.
        if enabled:
            # 중앙 용기 측벽의 두께 방향 경계 반지름을 읽는다.
            main_radii = core.vessel_radial_faces
            # For each pair of layers, the overlap starts at the larger of their inner radii.
            lo = np.maximum(main_radii[:-1, None], self.radial_faces[:-1])
            # 바깥 경계 중 작은 값이 겹침의 끝 반지름이다.
            hi = np.minimum(main_radii[1:, None], self.radial_faces[1:])
            # 두 반지름 사이에 양의 폭이 있는 층 쌍만 남긴다.
            main_layer, extension_layer = np.nonzero(hi > lo)
            # 이 층 쌍으로 두 반경 배열에서 공통 구간을 찾는다.
            overlap = (main_layer, extension_layer)
            # 공통 구간에 실제로 존재하는 강재 환형 단면적 [m²]을 구한다.
            area = pi * (hi[overlap]**2 - lo[overlap]**2)
            # 연장 벽의 첫 셀과 마지막 셀 중 공통면 바로 옆의 축 셀을 고른다.
            near = 0 if faces[0] == base else -1
            # 양쪽 반경 격자가 달라도 겹친 고리 단면적으로만 전도한다.
            # Sum the conduction resistances from both cell centers to the shared annular cross section.
            steel_k = core.props.conductivity("pressure_vessel")
            # 각 접면에 닿는 연장부 재료의 전도도를 가져온다.
            extension_k = np.array([core.props.conductivity(self.material[k]) for k in extension_layer])
            # Sum the center-to-face distances divided by their respective k to get area-specific resistance [m²·K/W].
            resistance_area = core.vessel_dz[end] / (2 * steel_k) + self.axial_length / (2 * extension_k)
            # Store the two steel cell indices and their UA [W/K], shared area divided by area-specific resistance.
            self.vessel_joint = (core.vessel_grid[end, main_layer], self.cells[near, extension_layer],
                                 area / resistance_area)

    def add_heat(self, heat, old, state, flow, gas=None, pressure=None):
        # 현재 구조물의 고체 셀과 공통 재료 물성을 가져온다.
        cells, core = self.cells, self.core
        # 주 용기벽과 연장부 사이의 강재 접면이 구성됐는지 본다.
        if self.vessel_joint is not None:
            # 접면 셀 쌍과 UA를 열수지 행렬에 더한다.
            heat.link(*self.vessel_joint)
        # 각 높이·두께 위치의 이전 온도장에서 물성을 평가한다.
        t = old[cells]
        # 재료층별 전도도를 구해 고체 온도 격자와 같은 모양으로 정렬한다.
        conductivity = np.column_stack([core.props.conductivity(mat, t[:, j])
                                        for j, mat in enumerate(self.material)])
        # Divide each geometric factor by the local k to obtain the resistance from the cell center to each face.
        ri, ro = self.half_in / conductivity, self.half_out / conductivity
        # Add the resistances from adjacent cell centers to their shared layer boundary.
        resistance = ro[:, :-1] + ri[:, 1:]
        # 단열재와 헤드 강재 사이에 간극이 있으면 가스 전도와 표면 복사를 병렬로 합친다.
        # 그 간극 저항을 고체 두 층 사이의 직렬 저항에 더한다.
        if self.back_gap is not None:
            # 간극이 놓인 층 번호와 등가 두께 [m]를 읽는다.
            j, depth = self.back_gap
            # 간극을 사이에 둔 두 고체 셀의 온도를 가져온다.
            ta, tb = t[:, j], t[:, j + 1]
            # 그 간극 기체의 물성에 적용할 압력을 고른다.
            p = pressure[self.inner] if np.ndim(pressure) else pressure
            # 기체 k를 간극 깊이로 나눠 면적당 전도 계수를 얻는다.
            film = gas.conductivity(p, (ta + tb) / 2) / depth
            # 같은 두 벽 사이의 복사 계수도 병렬로 더한다.
            film += effective_emissivity(EMISSIVITY, EMISSIVITY, 1.) * STEFAN_BOLTZMANN * (ta + tb) * (ta**2 + tb**2)
            # 면적을 곱한 간극 UA의 역수를 그 위치의 층간 저항에 추가한다.
            resistance[:, j] += 1 / (self.area_in * film)
        # 최종 층간 저항의 역수로 두께 방향 이웃 셀들을 잇는다.
        heat.link(cells[:, :-1], cells[:, 1:], 1 / resistance)
        # 축방향 단면이 정의된 원통 구조물인지 확인한다.
        if self.axial_area is not None:
            # Calculate axial conduction resistance from each cell center to its end face.
            half = self.axial_length / (2 * conductivity * self.axial_area)
            # Add the two center-to-face resistances to couple axial neighbors in the same material layer.
            heat.link(cells[:-1], cells[1:], 1 / (half[:-1] + half[1:]))
        # 내면의 지정 h가 없으면 기체 물성·유량과 고체 온도에서 막계수를 구한다.
        h = self.h_inner if self.h_inner is not None else core.convection.coefficient(
            state, flow, self.inner, t[:, 0])
        # 플레넘 기체와 용기 사이에 슈라우드·단열재가 있는지 확인한다.
        if self.shield is not None:
            # 차폐체 뒤 간극의 열전달을 계산할 기체 물성과 압력이 있는지 확인한다.
            if gas is None or pressure is None:
                # 간극 열전도도를 평가할 자료가 없으면 계산을 중단한다.
                raise ValueError("The UPTPS helium-gap heat transfer requires gas properties and pressure")
            # 차폐층과 그 뒤 간극을 지나 강재까지 이어지는 열전달을 추가한다.
            self.shield.add_heat(heat, old, gas, pressure, self, ri[:, 0], h)
            # 차폐체 표면이 공통 플레넘 복사 공간에도 속하는지 확인한다.
            if self.enclosure is not None:
                # 같은 표면에서의 복사와 플레넘 대류를 함께 열수지에 반영한다.
                self.enclosure.add_heat(heat, old, state, flow, gas)
        # 차폐체나 공통 복사면 없이 내면이 바로 기체와 닿는 경우다.
        elif self.enclosure is None:
            # Add the gas film and solid center-to-surface resistances in series.
            heat.link(self.inner, cells[:, 0], 1 / (ri[:, 0] + 1 / (h * self.area_in)))
        # 바깥면에도 열을 주고받는 유체 유로가 있는지 본다.
        if self.outer is not None:
            # 외면의 지정 h가 없으면 바깥 유체 셀에서 대류계수를 구한다.
            h = self.h_outer if self.h_outer is not None else core.convection.coefficient(
                state, flow, self.outer, t[:, -1])
            # Link the outer fluid and last solid cell through the outer film and the center-to-surface resistance.
            heat.link(self.outer, cells[:, -1], 1 / (ro[:, -1] + 1 / (h * self.area_out)))
        # 바깥쪽에 냉각재 유로가 없고 방사 경계가 지정된 벽은 외표면에서 RCCS 패널로 열을 보낸다.
        # 패널 온도는 케이스에 따라 고정하거나 함께 계산한다.
        elif self.radiates:
            # 고정 패널이면 지정 온도, 축열 패널이면 그 패널 셀 온도를 쓴다.
            sink = core.fixed_sink if core.fixed else old[core.panel]
            # 외부로 열을 내보내는 최외측 고체층의 현재 온도다.
            ts = t[:, -1]
            # 용기 측벽이면 공동 기체에 의한 전도 또는 자연대류의 유효 UA를 구한다.
            cavity = core.cavity_gas_conductance(ts, sink, self.axial_length, self.cavity) if self.rpv else self.cavity
            # 패널과의 복사 UA와 공동 기체 경로 UA를 더한다.
            ua = STEFAN_BOLTZMANN * self.emissivity * self.area_out * (ts + sink) * (ts**2 + sink**2) + cavity
            # Include conduction from the last cell center to the outer wall surface in series.
            ua = 1 / (ro[:, -1] + 1 / ua)
            # 고정 냉각원인지 열용량이 있는 패널인지 구분한다.
            if core.fixed:
                # 지정 온도 경계로 제거되는 열을 RCCS 제거열로 집계한다.
                heat.sink(cells[:, -1], ua, sink, "rccs")
            # 패널 온도를 같이 푸는 경우에는 양쪽 셀에 같은 열교환을 반영한다.
            else:
                # 각 높이의 외측 벽 셀과 공통 패널 셀 사이에 열경로를 만든다.
                heat.link(cells[:, -1], np.full(len(ts), core.panel), ua)


def structures(deck, loop, core, case, add_solid):
    # 이 사례에서 열을 저장하거나 전달하는 구조물 이름을 모은다.
    names = []
    # HS 번호는 덱의 열구조물 이름이다.
    # 폐루프에서는 덕트 벽(HS-11)·SG 용기(HS-13)를, 헤드 설정에 따라 상부(HS-10)와 하부(HS-09) 구조물을 연결한다.
    if loop.closed:
        # 폐루프의 고온·저온 덕트 사이 벽을 포함하는 설정인지 확인한다.
        if case.get("duct_wall", True):
            # HS-11은 두 덕트 사이 열전달을 담당한다.
            names.append("HS-11")
        # 증기발생기 용기벽의 축열을 포함하는지 확인한다.
        if case.get("sg_vessel", True):
            # HS-13은 증기발생기 용기의 열구조물이다.
            names.append("HS-13")
    # 용기 헤드의 열경계 조건을 읽고 기본은 단열로 둔다.
    heads = case.get("heads", "adiabatic")
    # 헤드 모델이 단열·상부만·상하부 중 하나인지 확인한다.
    if heads not in ("adiabatic", "upper", "both"):
        # 이름을 해석할 수 없는 헤드 경계 조건을 알린다.
        raise ValueError(f"Unknown head treatment {heads!r}")
    # 상부 헤드를 포함하는 두 설정을 고른다.
    if heads in ("upper", "both"):
        # 상부 플레넘에 면한 HS-10을 열수지에 포함한다.
        names.append("HS-10")
    # 하부 헤드도 푸는 사례인지 본다.
    if heads == "both":
        # 하부 플레넘 바닥과 하부 헤드 구조물을 함께 추가한다.
        names.extend(("HS-09_floor", "HS-09_lower_head"))
    # The RPV side wall is part of every case, like HS-07.
    names.extend(name for name, card in deck.cards["wall"].items() if card.get("rpv"))

    # 실제로 구성한 벽 객체들을 모은다.
    parts = []
    # 천장과 측면을 공통 복사 공간으로 연결할 때 쓸 천장 위치다.
    roof = None
    # 선택된 벽마다 덱에 적힌 순서의 재료층으로 열저장 셀을 만든다.
    # 측벽·헤드에 차폐가 있으면 차폐와 그 뒤의 간극까지 같은 구조에 연결한다.
    for name in names:
        # 이번에 만들 벽의 형상·양쪽 유체와 복사 경계 설정을 읽는다.
        card = deck.cards["wall"][name]
        # 전체 재료층 중 이 벽에 속한 것만 덱 순서대로 모은다.
        layers = [layer for layer in deck.cards["layer"].values() if layer["wall"] == name]
        # 각 층에 양의 두께와 한 개 이상의 정수 셀이 있는지 검사한다.
        if not layers or any(int(layer["n"]) != layer["n"] or layer["n"] < 1 or layer["L"] <= 0
                             for layer in layers):
            # 열저항과 저장열을 정의할 수 없는 벽의 이름을 알린다.
            raise ValueError(f"{name}: expected wall layers with positive thickness and cell counts")
        # 상부 플레넘 차폐가 켜졌고 별도 천장 층 순서가 주어졌는지 본다.
        protected_roof = case.get("plenum_shield") and "plenum_layers" in card
        # 차폐 천장이면 실제 플레넘에서 보는 순서로 층을 재구성한다.
        if protected_roof:
            # 지정된 층 이름들을 읽어 금속·단열재·용기 강재의 배치를 맞춘다.
            layers = [deck.cards["layer"][key] for key in card["plenum_layers"].split(":")]
        # Register the wall cells, their masses and the conduction paths from each cell center to its faces.
        wall = Structure(name, card, layers, loop, core, add_solid)
        # 주 압력용기와 이어지는 연장 측벽인지 확인한다.
        if wall.rpv:
            # 중앙 용기와 만나는 고도를 찾고 옵션이 켜졌으면 강재 접면도 구성한다.
            wall.locate_vessel_joint(loop, case.get("rpv_axial_joints", False))
        # 차폐 천장에는 단열재와 용기 사이에 기체층이 있다.
        if protected_roof:
            # 이 벽을 다음 단계에서 측벽과 연결할 천장으로 보관한다.
            roof = wall
            # 용기 강재 바로 앞의 층 경계가 뒤쪽 간극 위치다.
            j = wall.material.index("pressure_vessel") - 1
            # 이 간극에 해당하는 입력 기체 공간의 체적 [m³]을 합산한다.
            gap_volume = loop.geometry.cells[card["backing_volume"]]["volume"].sum()
            # 강재 앞에 적어도 한 층과 양의 간극 체적이 있어야 한다.
            if j < 0 or gap_volume <= 0:
                # 차폐 뒤의 기체 공간이나 강재가 없는 배치를 거른다.
                raise ValueError("The protected roof needs a shield, a backing gap and vessel steel")
            # 상부 단열재 뒤 공간은 등가 평판 간극으로 본다.
            # 기체 체적 [m³]을 헤드 면적 [m²]으로 나눈 값이 등가 간극 깊이 [m]다.
            roof.back_gap = j, gap_volume / roof.area_in
        # 해당 벽이 측면 차폐층을 갖는지 확인한다.
        if case.get("plenum_shield") and "shield_layers" in card:
            # 측면 슈라우드와 단열재의 층 카드를 안쪽부터 읽는다.
            shield_layers = [deck.cards["layer"][key] for key in card["shield_layers"].split(":")]
            # 헬륨 간극을 사이에 둔 원통형 차폐체를 해당 측벽에 연결한다.
            wall.shield = PlenumShield(wall, loop, core, shield_layers, add_solid)
        # 구성을 끝낸 이 구조물을 이후 열수지 조립 목록에 넣는다.
        parts.append(wall)
    # 차폐 천장이 있으면 같은 플레넘의 측벽과 함께 복사를 푼다.
    if roof is not None:
        # Locate the shielded side wall that shares the roof's radiation enclosure.
        side, = (wall for wall in parts if wall.shield is not None)
        # 천장과 측벽이 같은 복사 모형을 공유하도록 연결한다.
        roof.enclosure = side.enclosure = PlenumRadiation(
            # 선택한 경우 바닥 고체 상면과 플레넘 기체 사이의 자연대류도 포함한다.
            roof, side, loop, floor_convection=case.get("plenum_floor_convection", False))
    # 완성한 구조물들을 시뮬레이션이 순서대로 등록할 수 있게 넘긴다.
    yield from parts


class SolidStorage:
    """Sensible energy per material, integrated once from the source cp functions."""

    def __init__(self, provider, mass, materials, constant_capacity):
        # Store the material mass assigned to each solid cell [kg].
        self.mass = np.asarray(mass)
        # 패널·잔류수처럼 셀 자체에 지정된 열용량 [J/K]을 별도 보관한다.
        self.constant_capacity = np.asarray(constant_capacity)
        # 같은 재료를 쓰는 셀들과 그 비열 적분 곡선을 묶을 목록이다.
        self.groups = []
        # 비열이 온도에 따라 달라 온도의 역산까지 필요한 셀을 모은다.
        self.variable_storage = []
        # 재료 이름을 셀 위치와 대응시켜 한꺼번에 찾을 수 있게 한다.
        materials = np.asarray(materials)
        # 재료별 cp(T)를 0~3000 K의 1 K 간격 표로 만들고 컴팩트 상관식의 하한 298.15 K도 포함한다.
        # 곡선을 적분한 값 [J/kg]이 단위질량당 저장에너지다.
        grid = np.unique(np.r_[np.arange(0., 3001.), 298.15])
        # 재료 이름이 있는 셀을 대상으로 각 재료의 물성표를 한 번씩만 만든다.
        for material in dict.fromkeys(x for x in materials if x):
            # 이 재료의 표를 공유할 모든 셀 번호를 찾는다.
            cells = np.flatnonzero(materials == material)
            # 온도 격자 전체에서 단위질량당 비열 [J/(kg·K)]을 구한다.
            cp = provider.cp(material, grid)
            # Use shape-preserving cubic interpolation (PCHIP) to obtain a continuous cp(T) curve.
            curve = PchipInterpolator(grid, cp)
            # cp(T)를 온도에 대해 적분해 단위질량당 저장에너지 곡선을 얻는다.
            integral = curve.antiderivative()
            # 같은 셀 그룹이 비열과 에너지를 같은 곡선에서 계산하도록 묶는다.
            self.groups.append((cells, curve, integral))
            # 표의 최대·최소 비열 차가 있으면 에너지에서 온도로 역산해야 한다.
            if np.ptp(cp):
                # 열용량이 없는 표면 셀을 빼고 실제 질량이 있는 셀만 고른다.
                massive = cells[self.mass[cells] > 0]
                # 온도에 따라 비열이 달라지는 재료는 0.125 K 간격으로 역함수 T(저장에너지)도 만든다.
                # dT/de = 1/cp가 이 역함수의 기울기다.
                fine = np.unique(np.r_[np.arange(0., 3000.01, .125), 298.15])
                # Set the slopes of the inverse energy-to-temperature interpolant to dT/de = 1/cp.
                inverse = CubicHermiteSpline(integral(fine), fine, 1 / curve(fine))
                # Keep each material's cp(T), specific energy e(T) and inverse T(e) with the cells that use them.
                self.variable_storage.append((massive, curve, integral, inverse))

    def stored_temperature(self, old, linear):
        # 흑연처럼 비열이 온도에 따라 변하는 재료는 1 °C 올리는 데 필요한 열도 달라진다.
        # 이번에 받은 에너지를 먼저 구한 뒤, 그 에너지에 해당하는 온도를 표에서 다시 읽는다.
        """Convert the one-step heat increment C(old) ΔT to stored temperature."""
        # 비열 보정이 필요한 셀만 덮어쓸 수 있게 선형 열수지의 온도를 복사한다.
        result = linear.copy()
        # 비열이 변하는 재료마다 해당 셀과 비열·에너지 적분·역함수를 함께 꺼낸다.
        for cells, cp, integral, inverse in self.variable_storage:
            # 이 재료에 해당하는 셀의 스텝 시작 온도 [K]를 읽는다.
            t = old[cells]
            # 시작 온도가 표 상한을 넘으면 에너지 적분의 기준점을 3000 K로 잡는다.
            limited = np.minimum(t, 3000.)
            # Target specific energy [J/kg] equals the reference energy plus cp times the linearized temperature increment.
            energy = integral(limited) + cp(limited) * (linear[cells] - limited)
            # 3000 K 위에서는 표 끝의 cp를 유지해 초과 에너지를 온도로 환산한다.
            # energy에서도 같은 끝점 비열을 써 수지를 맞춘다.
            top = integral(3000.)
            # 표 안의 에너지는 역함수로 온도로 바꾸고, 상한을 넘는 에너지는 끝점 비열로 나눠 더한다.
            result[cells] = inverse(np.minimum(energy, top)) + np.maximum(0., energy - top) / cp(3000.)
        # 비열을 보정한 셀까지 반영한 최종 온도 배열 [K]을 돌려준다.
        return result

    def energy(self, temperature):
        # 셀에 별도로 지정한 고정 열용량에 온도를 곱해 저장에너지의 첫 항 [J]을 만든다.
        energy = self.constant_capacity * temperature
        # 재료별로 질량×비열 적분값을 더해 셀별 저장에너지 [J]를 구한다.
        # 고정 열용량을 지정한 부분은 위의 C·T 항이 맡는다.
        for cells, cp, integral in self.groups:
            # 현재 재료에 속한 셀들의 온도를 꺼낸다.
            t = temperature[cells]
            # 비열 적분표는 각 셀의 온도와 3000 K 중 낮은 값까지 사용한다.
            limited = np.minimum(t, 3000.)
            # Multiply the integrated specific energy, including any extension above 3000 K, by cell mass to get energy [J].
            energy[cells] += self.mass[cells] * (integral(limited) + (t - limited) * cp(3000.))
        # 모든 재료를 반영한 셀별 저장에너지 [J]를 반환한다.
        return energy

    def capacity(self, temperature):
        capacity = self.constant_capacity.copy()
        # 각 셀의 현재 열용량은 지정된 고정 용량과 질량×현재 온도의 비열을 합한 값 [J/K]이다.
        for cells, cp, _ in self.groups:
            capacity[cells] += self.mass[cells] * cp(np.minimum(temperature[cells], 3000.))
        return capacity

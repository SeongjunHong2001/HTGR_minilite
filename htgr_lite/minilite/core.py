"""연료·흑연 물성과 열전달식. 셀과 벽의 열수지를 한 행렬로 조립한다."""

from copy import copy
from dataclasses import dataclass
from math import acosh, log, pi, sqrt

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq

from .deck import node_id, number
from .loop import Air, GRAVITY, friction_dp, reynolds


STEFAN_BOLTZMANN = 5.670374419e-8
EMISSIVITY = 0.85                    # R1 AIV.1 고체 표면
CAVITY_AIR_K = 0.068                  # R1 AIV.1 공동 공기 등가 열전도도

# R1 AIV.1~12. 재료별 (밀도, Ex2b 열전도도, 상수 비열).
# 흑연과 컴팩트 비열은 아래 온도식으로 계산한다.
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
H451_K = np.array([
    (0.0, 169.2145, -0.12489, 3.28248e-5, 0.),
    (0.2, 131.991, -0.0803309, 1.34998e-5, 2.63319e-9),
    (0.5, 117.459, -0.0638157, 6.45202e-6, 3.60774e-9),
    (1.0, 95.5394, -0.041454, -1.86131e-6, 4.47613e-9),
    (3.0, 54.1993, -0.0213523, 4.19346e-6, 0.),
    (8.0, 50.4684, -0.0189383, 3.63529e-6, 0.),
])
# 조사량, 1000 K 이하 다항식 구간, 1000 K 이상 지수식.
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
INSULATION_K = {
    "ceramic_tile": (0.3454, 0.0001318, 1.681e-7, 1e-10),
    "thermal_insulation": (-0.0249, 0.0001, 1e-7, 0.),
}


def graphite_cp(temperature):
    t = np.clip(temperature, 300., 2000.)
    return 4184 * (0.54212 - 2.42667e-6*t - 90.2725/t - 43449.3/t**2
                   + 15930900/t**3 - 1436880000/t**4)


class SolidProperties:
    """컴팩트·흑연·금속 물성. 조사량에 따라 흑연 전도도 표를 보간한다."""

    def __init__(self, case):
        self.mode = case.get("solid_mode", "ex2b_fixed")
        if self.mode not in ("ex2b_fixed", "temperature_fluence"):
            raise ValueError(f"Unknown solid property mode {self.mode}")
        self.fluence = {}
        if self.mode == "temperature_fluence":
            self.fluence = {"graphite_H451": number(case, "h451_fluence"),
                            "graphite_2020": number(case, "g2020_fluence")}
            phi = self.fluence["graphite_H451"] / 1e25
            self.h451 = [np.interp(phi, H451_K[:, 0], coeff) for coeff in H451_K[:, 1:].T]
        # TRISO의 커널·버퍼·IPyC·SiC·OPyC와 컴팩트 기지 흑연의 질량 가중.
        radii = np.array([0.02125, 0.03125, 0.03475, 0.03825, 0.04225])
        volume_fraction = np.diff(np.r_[0., radii]**3) / radii[-1]**3
        layer_mass = 0.35 * volume_fraction * np.array([10500., 1000., 1900., 3200., 1900.])
        self.compact_density = float(layer_mass.sum() + 0.65 * 1740.)
        self.compact_weights = (layer_mass[0], layer_mass[3],
                                layer_mass[[1, 2, 4]].sum() + 0.65 * 1740.)

    def density(self, name):
        return self.compact_density if name == "fuel_compact" else SOLID_DATA[name][0]

    def cp(self, name, temperature):
        if name == "fuel_compact":
            t = np.clip(temperature, 298.15, 3000.)
            x = 548.68 / t
            kernel = (302.27 * x**2 * np.exp(x) / np.expm1(x)**2 + 2 * 0.008463 * t
                      + 87410000 * 18531.7 * np.exp(-18531.7 / t) / t**2)
            sic = 925.65 + 0.3772*t - 7.9259e-5*t**2 - 31946000/t**2
            a, b, c = self.compact_weights
            return (a * kernel + b * sic + c * graphite_cp(t)) / self.compact_density
        cp = SOLID_DATA[name][2]
        return graphite_cp(temperature) if cp is None else np.full_like(temperature, cp, dtype=float)

    def conductivity(self, name, temperature=None):
        if self.mode == "temperature_fluence" and temperature is not None:
            if name == "graphite_H451":
                return np.polynomial.polynomial.polyval(np.clip(temperature, 300., 1800.), self.h451)
            if name == "graphite_2020":
                t = np.clip(temperature, 300., 2000.)
                phi = min(self.fluence[name] / 1e22, 20.)
                upper = np.searchsorted([row[0] for row in GRAPHITE_2020_K], phi)
                if upper == 0:
                    return self.graphite_2020(t, GRAPHITE_2020_K[0])
                a, b = GRAPHITE_2020_K[upper - 1:upper + 1]
                fraction = (phi - a[0]) / (b[0] - a[0])
                return (1 - fraction) * self.graphite_2020(t, a) + fraction * self.graphite_2020(t, b)
            if name in INSULATION_K:
                return np.polynomial.polynomial.polyval(temperature, INSULATION_K[name])
        k = SOLID_DATA[name][1]
        return k if temperature is None else np.full_like(temperature, k, dtype=float)

    @staticmethod
    def graphite_2020(t, row):
        _, segments, (a, b) = row
        k = np.polynomial.polynomial.polyval(t, segments[0][1])
        for limit, coeff in segments[1:]:
            k = np.where(t >= limit, np.polynomial.polynomial.polyval(t, coeff), k)
        return np.where(t >= 1000., a * np.exp(b * t), k)

    def describe(self):
        return dict(mode=self.mode, fluence_n_m2=self.fluence,
                    fuel_compact_density_kg_m3=self.compact_density,
                    fuel_compact_cp_1000K_J_kgK=float(self.cp("fuel_compact", 1000.)))


def effective_emissivity(eps_a, eps_b, radius_ratio):
    return 1 / (1 / eps_a + radius_ratio * (1 / eps_b - 1))


def enclosure_gas_k(gas, p, hot, cold, width):
    """Equivalent gas conductivity for the benchmark's vertical-gap sensitivity.

    MacGregor–Emery turbulent enclosure law as discussed in ANL-GenIV-079.
    Molecular conduction is the lower bound. Local annular use for air and
    pressurized helium is a modeling sensitivity, not an INL input value.
    """
    film = (hot + cold) / 2
    state = gas.state(p, film)
    rayleigh = (GRAVITY * np.abs(hot - cold) * width**3 / film
                * state["rho"]**2 * state["cp"] / (state["mu"] * state["k"]))
    return state["k"] * np.maximum(1., 0.046 * np.cbrt(rayleigh))


def gap_conductance(gas, ri, ro, dz, Ta, Tb, p, *, enclosure=False):
    """원통 간극의 기체 전도와 선형화한 복사 컨덕턴스."""
    t = (Ta + Tb) / 2
    eps = effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
    k = enclosure_gas_k(gas, p, Ta, Tb, ro - ri) if enclosure else gas.conductivity(p, t)
    return 2 * pi * dz * (k / log(ro / ri) + 4 * STEFAN_BOLTZMANN * eps * ri * t**3)


def barrel_gap_terms(gas, pressure, ri, ro, hot, cold, enclosure, *, exact_radiation):
    """Parallel gap coefficients on the barrel outside area, in W/(m² K)."""
    film = (hot + cold) / 2
    k = gas.conductivity(pressure, film)
    conduction = k / (ri * log(ro / ri))
    enhanced = enclosure_gas_k(gas, pressure, hot, cold, ro - ri) if enclosure else k
    convection = (enhanced - k) / (ri * log(ro / ri))
    radiation = STEFAN_BOLTZMANN * effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
    radiation *= (hot + cold) * (hot**2 + cold**2) if exact_radiation else 4 * film**3
    return radiation, conduction, convection


def barrel_gap_surfaces(gas, pressure, ri, ro, barrel, vessel, rb, rv, enclosure):
    """Eliminate both solid faces at equal heat flux, with resistances referred to barrel area."""
    delta = barrel - vessel
    fraction = np.ones_like(delta)  # Fraction of centre-to-centre ΔT across the gas.
    lower, upper = np.zeros_like(delta), np.ones_like(delta)
    for iteration in range(80):
        flux = delta * (1 - fraction) / (rb + rv)
        hot, cold = barrel - rb * flux, vessel + rv * flux
        terms = barrel_gap_terms(gas, pressure, ri, ro, hot, cold, enclosure, exact_radiation=True)
        h = sum(terms)
        target = 1 / (1 + h * (rb + rv))
        if np.all(np.abs(target - fraction) < 1e-10):
            return hot, cold, terms, h * target
        lower = np.where(fraction < target, fraction, lower)
        upper = np.where(fraction >= target, fraction, upper)
        if iteration < 12:
            fraction = np.clip(target, lower, upper)
        else:
            fraction = (lower + upper) / 2
    raise FloatingPointError("Barrel-to-vessel gap surface balance failed to converge")


def axial_overlap(z_a, z_b):
    lo_a, hi_a = np.minimum(z_a[:-1], z_a[1:]), np.maximum(z_a[:-1], z_a[1:])
    lo_b, hi_b = np.minimum(z_b[:-1], z_b[1:]), np.maximum(z_b[:-1], z_b[1:])
    overlap = np.maximum(np.minimum(hi_a[:, None], hi_b) - np.maximum(lo_a[:, None], lo_b), 0.)
    return overlap / (hi_a - lo_a)[:, None]


class Heat:
    def __init__(self, size):
        self.matrix = np.zeros((size, size))
        self.rhs = np.zeros(size)
        self.sinks = []
        self.barrel_film_correction = None

    def copy(self):
        heat = copy(self)
        heat.matrix = self.matrix.copy()
        heat.rhs = self.rhs.copy()
        return heat

    def link(self, left, right, ua):
        """Put one heat exchange on both sides with opposite signs."""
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
    re = np.hypot(reynolds(flow, d, area, mu), 100.)
    pr = mu * cp / k
    ratio = wall_t / t
    wall = (ratio + 1 + np.hypot(ratio - 1, 0.01)) / 2
    nu_turb = 0.021 * re**0.8 * pr**0.4 / np.sqrt(wall)
    transition = (1 + np.tanh((re - 3150) / 350)) / 2
    nu_lam = plate_nu if shape == "parallel_plates" else 48 / 11
    forced = (1 - transition) * nu_lam + transition * nu_turb
    ra = GRAVITY * np.hypot(wall_t - t, 0.1) * d**3 * rho**2 * pr / (t * mu**2)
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
        self.pressure = number(card, "ambient_Pa", default=101325, strict=True)

    def solve(self, panel, previous_flow=None):
        ambient, p, air = self.ambient, self.pressure, self.air
        if abs(panel - ambient) < 1e-10:
            return 0.0, 0.0, 0.0
        rho_ambient = p / (air.r * ambient)
        mean = (ambient + panel) / 2
        cp = float(air.cp(p, mean))
        mu, k = float(air.viscosity(p, mean)), float(air.conductivity(p, mean))
        rho = p / (air.r * mean)

        def evaluate(flow):
            film = convection(flow, self.diameter, self.area, panel, mean, rho, mu, k, cp)
            capacity = flow * cp
            fraction = -np.expm1(-film * self.panel_area / max(capacity, 1e-20))
            outlet = ambient + fraction * (panel - ambient)
            rho_out = p / (air.r * outlet)
            rho_mean = p / (air.r * ((ambient + outlet) / 2))
            draft = GRAVITY * self.height * abs(rho_ambient - rho_out)
            drop = friction_dp(flow, rho_mean, mu, self.length, self.diameter, self.area)
            drop += self.loss * flow**2 / (2 * rho_mean * self.area**2)
            return draft, drop, capacity * fraction, capacity

        max_draft = GRAVITY * self.height * abs(rho_ambient - p / (air.r * panel))
        upper = self.area * sqrt(2 * max(rho_ambient, p / (air.r * panel)) * max_draft / self.loss)
        if previous_flow is None:
            # Rated-state calibration only.
            def balance(flow):
                draft, drop, _, _ = evaluate(flow)
                return draft - drop
            flow = brentq(balance, 0.0, upper, xtol=1e-9)
        else:
            reference = abs(previous_flow) or upper
            draft, drop, _, _ = evaluate(reference)
            flow = reference * sqrt(draft / drop)
        _, _, ua, capacity = evaluate(flow)
        return ua, float(np.copysign(flow, panel - ambient)), capacity


class FuelColumn:
    """한 연료 유로에 속한 연료공·냉각공과 축방향 블록 체적."""

    def __init__(self, channel, core, fuel, dz):
        self.label = channel["role"]
        self.dz = dz
        self.material = core["material"].split(":")
        void = np.asarray(core["void"], dtype=float)
        if len(self.material) != len(dz) or void.shape != dz.shape or np.any((void < 0) | (void >= 1)):
            raise ValueError("Each core cell requires one material and porosity")
        self.fuel = np.asarray(self.material) == "fuel_block"
        columns = np.array(channel["columns"])
        if np.any(columns < 0) or not columns.sum() or np.any(columns != columns.astype(int)):
            raise ValueError("Channel columns must be positive integer counts in total")
        self.column_counts = columns.astype(int).tolist()
        self.relative_density = channel.get("relative_density")
        n_large = columns @ fuel["large"]
        self.count = columns.sum()
        n_small = columns @ fuel["small"]
        self.N_f = columns @ fuel["holes"]
        self.N_c = n_large + n_small
        coolant_area = pi * (n_large * fuel["r_large"]**2 + n_small * fuel["r_small"]**2)
        block_area = columns.sum() * core["hex_area"]
        graphite_area = block_area * (1 - void)
        graphite_area[self.fuel] = block_area - coolant_area - self.N_f * pi * fuel["hole"]**2
        compact_area = self.N_f * pi * fuel["rf"]**2
        self.block_area = block_area
        self.compact_fraction = compact_area / block_area
        self.pore_fraction = (coolant_area + self.N_f * pi * fuel["hole"]**2 - compact_area) / block_area
        self.exchangeable = np.isin(self.material, ("fuel_block", "graphite_H451"))
        self.V_block = graphite_area * dz
        self.V_fuel = compact_area * dz[self.fuel]
        self.A_axial = block_area - coolant_area


class CoreGrid:
    """노심의 축셀과 반경 링을 만들고 전도·복사 셀 쌍을 연결한다."""

    def __init__(self, deck, geometry, props, neighbors, case):
        core = deck.one("core")
        self.fuel = deck.one("fuel")
        self.props = props
        self.dz = abs(np.diff(geometry.core_faces))
        self.n = len(self.dz)
        self.neighbors = neighbors
        self.effective_block_conduction = case.get("effective_block_conduction", False)
        self.open_bypass_gaps = bool(geometry.bypass_paths)
        self.pitch, self.gap = core["block_pitch"], core["block_gap"]
        self.fuel_ri, self.fuel_ro = core["fuel_ri"], core["fuel_ro"]
        self.columns = [FuelColumn(deck.cards["channel"][node], core, self.fuel, self.dz)
                        for node in geometry.fuel_channels.values()]
        self.by_label = {column.label: column for column in self.columns}
        self.fuel_bounds = {}
        if case.get("fuel_rings"):
            counts = np.asarray([col.count for col in self.columns])
            area_fraction = np.r_[0., np.cumsum(counts) / counts.sum()]
            radii = np.sqrt(self.fuel_ri**2 + area_fraction * (self.fuel_ro**2 - self.fuel_ri**2))
            self.fuel_bounds = {col.label: (radii[i], radii[i+1]) for i, col in enumerate(self.columns)}
        self.rings = deck.cards["ring"]
        self.ring_bounds = {name: (r["ri"], r["ro"]) for name, r in self.rings.items()}
        if "reflector_barrel_gap_m" in case:
            gap = number(case, "reflector_barrel_gap_m", strict=True)
            inner, _ = self.ring_bounds["permanent_reflector"]
            outer = self.ring_bounds["core_barrel"][0] - gap
            if outer <= inner:
                raise ValueError("Reflector-to-barrel gap leaves no permanent reflector")
            self.ring_bounds["permanent_reflector"] = (inner, outer)
        # Resolve storage across the solid permanent reflector; keep its existing
        # gas-facing surface and barrel clearance on the outermost shell.
        count = number(case, "permanent_radial_nodes", default=1, minimum=1)
        if int(count) != count:
            raise ValueError("Permanent reflector radial node count must be integral")
        self.permanent_shells = [f"permanent_reflector_{i + 1}" for i in range(int(count) - 1)]
        self.permanent_shells.append("permanent_reflector")
        if count > 1:
            if not case.get("shared_barrel_faces"):
                raise ValueError("Refined permanent reflector requires resolved barrel faces")
            self.rings = self.rings.copy()
            edges = np.linspace(*self.ring_bounds["permanent_reflector"], int(count) + 1)
            for name, lo, hi in zip(self.permanent_shells, edges[:-1], edges[1:], strict=True):
                self.rings[name] = dict(self.rings["permanent_reflector"], ri=lo, ro=hi)
                if name != "permanent_reflector":
                    self.rings[name]["share"] = 0.
                self.ring_bounds[name] = (lo, hi)
        self.slices = {}
        self.surface_gaps = {}
        self.central_gap_walls = {}
        self.central_openings = {}
        if case.get("split_central_reflector"):
            self._split_central_reflector(geometry)
        if "outer_reflector_2" in self.rings:
            self.surface_gaps["outer_interface"] = ("outer_reflector", "outer_reflector_2")
        if case.get("shared_barrel_faces"):
            if not self.open_bypass_gaps:
                raise ValueError("Shared barrel surfaces require an explicit helium path")
            self.surface_gaps["barrel_gap"] = ("permanent_reflector", "core_barrel")
        self.ring_areas = {}
        self.names, self.materials, self.mass = [], [], []
        for col in self.columns:
            self.add((col.label, "fuel"), col.V_fuel, ["fuel_compact"] * len(col.V_fuel))
            self.add((col.label, "block"), col.V_block, col.material)
        for name, ring in self.rings.items():
            lo, hi = self.ring_bounds[name]
            area = pi * (hi**2 - lo**2)
            if name in self.central_openings:
                area -= self.central_openings[name]
            elif ((case.get("resolved_bypass_geometry") and name in ("inner_reflector", "outer_reflector", "outer_reflector_2"))
                    or ("outer_reflector_2" in self.rings and name in ("outer_reflector", "outer_reflector_2"))):
                area -= sum(geometry.cells[path]["area"] for path, card in geometry.bypass_paths.items()
                            if card["wall"] == name)
                if np.any(area <= 0):
                    raise ValueError(f"{name}: bypass openings exceed the solid cross section")
            self.ring_areas[name] = area
            self.add((name,), area * self.dz, [ring["material"]] * self.n)
        for a, b in self.surface_gaps.values():
            for name, face in ((a, "face_out"), (b, "face_in")):
                self.add((name, face), np.zeros(self.n), [self.rings[name]["material"]] * self.n)
        r1, r2 = self.fuel["hole"], self.fuel["r_large"]
        self.shape_factor = 2 * pi / acosh((self.fuel["pitch"]**2 - r1**2 - r2**2) / (2 * r1 * r2))

    def _split_central_reflector(self, geometry):
        # 1+6 central columns and 12 peripheral columns. Represent the two
        # halves of the latter by equal gross areas before removing their bores.
        names = ("central_ring_1", "central_ring_2_solid", "inner_reflector")
        radius = self.ring_bounds["inner_reflector"][1]
        interface = radius * sqrt(7 / 19)
        left, right = interface - self.gap / 2, interface + self.gap / 2
        middle = sqrt((right**2 + radius**2) / 2)
        self.rings = self.rings.copy()
        for name, lo, hi in zip(names, (0., right, middle), (left, middle, radius)):
            self.rings[name] = dict(self.rings["inner_reflector"], ri=lo, ro=hi)
            self.ring_bounds[name] = (lo, hi)
        self.surface_gaps["central_interface"] = names[:2]
        channel = geometry.channels["bypass"]
        gap = geometry.cells[channel + ".inner_gap"]
        perimeter = 4 * gap["area"] / gap["diameter"]
        free_perimeter = perimeter - 2 * pi * (left + right)
        free_area = gap["area"] - pi * (right**2 - left**2)
        if np.any(free_area <= 0) or np.any(free_perimeter <= 0):
            raise ValueError("Central interface exceeds the block-gap inventory")
        # The same hydraulic path wets the resolved interface and the remaining
        # inter-block gaps, distributed in proportion to represented columns.
        for name, weight in zip(names, (7/19, 6/19, 6/19)):
            self.central_openings[name] = free_area * weight
            self.central_gap_walls[name,] = free_perimeter / perimeter * weight
        self.central_gap_walls[names[0], "face_out"] = 2 * pi * left / perimeter
        self.central_gap_walls[names[1], "face_in"] = 2 * pi * right / perimeter
        for path, card in geometry.bypass_paths.items():
            if card["wall"] == "inner_reflector" and path != channel + ".inner_gap":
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
        return 1 / (6 * k * self.shape_factor)

    def fuel_block_conductance(self, col, tf, tb, gas, p):
        rf = self.fuel["rf"]
        eps = effective_emissivity(EMISSIVITY, EMISSIVITY, rf / self.fuel["hole"])
        tm = (tf + tb) / 2
        h = gas.conductivity(p, tm) / self.fuel["gap"] + 4 * STEFAN_BOLTZMANN * eps * tm**3
        k = self.props.conductivity("fuel_compact", tf)
        ratio = col.N_c / col.N_f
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
        axial = (1 - pores - compacts) * graphite + pores * pore_gas + compacts * compact
        return radial, axial

    def radial_gap_conductivity(self, block_k, temperature, gas, pressure):
        """Series resistance of one graphite block and one gas-filled gap."""
        emissivity = effective_emissivity(EMISSIVITY, EMISSIVITY, 1.)
        gap_h = gas.conductivity(pressure, temperature) / self.gap + 4 * STEFAN_BOLTZMANN * emissivity * temperature**3
        return (self.pitch + self.gap) / (self.pitch / block_k + 1 / gap_h)

    def add_conduction(self, heat, cells, t, gas, p, column_pressure=None, *, include_fuel=True):
        blocks, block_k = {}, {}
        for col in self.columns:
            fs = cells[self.slices[(col.label, "fuel")]]
            bs = cells[self.slices[(col.label, "block")]]
            tb, tf = t[bs], t[fs]
            fuel_p = p if column_pressure is None else column_pressure[col.label][col.fuel]
            if include_fuel:
                heat.link(fs, bs[col.fuel], self.fuel_block_conductance(col, tf, tb[col.fuel], gas, fuel_p))
            k = np.array([self.props.conductivity(m, x) for m, x in zip(col.material, tb)])
            axial_k_area = k * col.A_axial
            if self.effective_block_conduction:
                radial_k, axial_k = self.unit_cell_conductivities(col, tb[col.fuel], gas, fuel_p)
                k[col.fuel] = radial_k
                axial_k_area[col.fuel] = axial_k * col.block_area
            blocks[col.label], block_k[col.label] = bs, k
            half = self.dz / (2 * axial_k_area)
            heat.link(bs[:-1], bs[1:], 1 / (half[:-1] + half[1:]))
        if not self.fuel_bounds and self.neighbors:
            avg, hot = blocks["average"], blocks["hot"]
            f = self.by_label["hot"].fuel
            ta, th = t[avg[f]], t[hot[f]]
            gap = STEFAN_BOLTZMANN * effective_emissivity(EMISSIVITY, EMISSIVITY, 1.) * (
                (ta + th) * (ta**2 + th**2))
            if not self.open_bypass_gaps:
                gap_p = p if column_pressure is None else (column_pressure["average"][f] + column_pressure["hot"][f]) / 2
                gap += gas.conductivity(gap_p, (ta + th) / 2) / self.gap
            resistance = self.pitch / 2 * (1 / block_k["average"][f] + 1 / block_k["hot"][f]) + 1 / gap
            area = self.neighbors * self.pitch * self.dz[f] / sqrt(3.)
            heat.link(avg[f], hot[f], area / resistance)

        ring = {name: cells[self.slices[(name,)]] for name in self.rings}
        k_ring = {name: self.props.conductivity(self.rings[name]["material"], t[cell])
                  for name, cell in ring.items()}
        k_radial_ring = k_ring.copy()
        # The legacy average column spans the full fuel annulus. Radially
        # resolved columns each occupy their own disjoint cylindrical shell.
        bounds = self.fuel_bounds or {"average": (self.fuel_ri, self.fuel_ro)}
        first, last = next(iter(bounds)), next(reversed(bounds))
        radial_p = p if column_pressure is None else column_pressure[last]
        if self.effective_block_conduction:
            for label in bounds:
                use = self.by_label[label].exchangeable
                local_p = p if column_pressure is None else column_pressure[label][use]
                block_k[label][use] = self.radial_gap_conductivity(
                    block_k[label][use], t[blocks[label][use]], gas, local_p)
            for name, label in (("inner_reflector", first), ("outer_reflector", last)):
                local_p = p if column_pressure is None else column_pressure[label]
                k_radial_ring[name] = self.radial_gap_conductivity(k_ring[name], t[ring[name]], gas, local_p)
        radial_bounds = {**self.ring_bounds, **bounds}
        mid = {name: (lo + hi) / 2 for name, (lo, hi) in radial_bounds.items()}

        def shell(r1, r2, k):
            return abs(log(r2 / r1)) / (2 * pi * self.dz * k)

        radial_cells, radial_k = {**ring, **blocks}, {**k_radial_ring, **block_k}
        sequence = ["inner_reflector", *bounds, "outer_reflector"]
        if self.central_gap_walls:
            sequence.insert(0, "central_ring_2_solid")
        for a, b in zip(sequence, sequence[1:]):
            radius = radial_bounds[a][1]
            resistance = shell(mid[a], radius, radial_k[a]) + shell(mid[b], radius, radial_k[b])
            heat.link(radial_cells[a], radial_cells[b], 1 / resistance)
        a = "outer_reflector_2" if "outer_reflector_2" in ring else "outer_reflector"
        for b in self.permanent_shells:
            radius = self.ring_bounds[a][1]
            heat.link(ring[a], ring[b], 1 / (shell(mid[a], radius, k_radial_ring[a]) + shell(mid[b], radius, k_ring[b])))
            a = b
        for a, b in self.surface_gaps.values():
            ri, ro = self.ring_bounds[a][1], self.ring_bounds[b][0]
            sa, sb = cells[self.slices[a, "face_out"]], cells[self.slices[b, "face_in"]]
            heat.link(ring[a], sa, 1 / shell(mid[a], ri, k_ring[a]))
            heat.link(ring[b], sb, 1 / shell(mid[b], ro, k_ring[b]))
            eps = effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
            h = STEFAN_BOLTZMANN * eps * (t[sa] + t[sb]) * (t[sa]**2 + t[sb]**2)
            heat.link(sa, sb, 2 * pi * ri * self.dz * h)
        if "barrel_gap" not in self.surface_gaps:
            a, b = "permanent_reflector", "core_barrel"
            ri, ro = self.ring_bounds[a][1], self.ring_bounds[b][0]
            tm = (t[ring[a]] + t[ring[b]]) / 2
            eps = effective_emissivity(EMISSIVITY, EMISSIVITY, ri / ro)
            h = 4 * STEFAN_BOLTZMANN * eps * tm**3
            if not self.open_bypass_gaps:
                h += gas.conductivity(radial_p, tm) / (ro - ri)
            resistance = shell(mid[a], ri, k_ring[a]) + 1 / (2 * pi * ri * self.dz * h) + shell(mid[b], ro, k_ring[b])
            heat.link(ring[a], ring[b], 1 / resistance)
        for name, (lo, hi) in self.ring_bounds.items():
            half = self.dz / (2 * k_ring[name] * self.ring_areas[name])
            heat.link(ring[name][:-1], ring[name][1:], 1 / (half[:-1] + half[1:]))


@dataclass(frozen=True)
class FuelStep:
    temperature: np.ndarray
    to_block: np.ndarray
    conductance: np.ndarray
    generation: np.ndarray


class Core:
    def __init__(self, deck, geometry, loop, properties, case, add_solid):
        self.geometry, self.loop, self.props = geometry, loop, properties
        self.convection = Convection(loop)
        self.local_barrel_film = case.get("local_barrel_film", False)
        self.barrel_gap_faces = case.get("barrel_gap_faces", False)
        self.asymmetric_barrel_film = case.get("asymmetric_barrel_film", False)
        neighbors = number(case, "hot_neighbors", default=6)
        if int(neighbors) != neighbors or neighbors > 6:
            raise ValueError("hot_neighbors must be an integer from zero to six")
        self.model = solid = CoreGrid(deck, geometry, properties, int(neighbors), case)
        self.cells = add_solid(solid.names, solid.mass, solid.materials)
        self.fuel_cells = np.concatenate([self.cells[solid.slices[c.label, "fuel"]] for c in solid.columns])
        self.fuel_receivers = np.concatenate([self.cells[solid.slices[c.label, "block"]][c.fuel] for c in solid.columns])
        self.axial = np.asarray(deck.one("core")["axial"], dtype=float)
        if "axial_peak_mean" in case:
            peak = number(case, "axial_peak_mean", minimum=1.)
            fuel = solid.columns[0].fuel
            if peak > pi / 2 or not fuel.any() or np.any(np.diff(np.flatnonzero(fuel)) != 1):
                raise ValueError("Chopped cosine requires contiguous fuel and peak/mean between 1 and pi/2")
            layers = solid.dz[fuel]
            self.axial = np.zeros(solid.n)
            if peak == 1:
                self.axial[fuel] = layers / layers.sum()
            else:
                angle = brentq(lambda a: 1 / np.sinc(a / pi) - peak, 0, pi / 2)
                edges = 2 * np.r_[0., np.cumsum(layers)] / layers.sum() - 1
                self.axial[fuel] = np.diff(np.sin(angle * edges)) / (2 * np.sin(angle))
        self.channel_power = {c["role"]: number(c, "power") for c in deck.cards["channel"].values()}
        if (len(self.axial) != solid.n or np.any(self.axial < 0) or not np.isclose(self.axial.sum(), 1)
                or self.channel_power["bypass"] != 0
                or not np.isclose(sum(self.channel_power.values()), 1)
                or any(np.any(self.axial[~col.fuel]) for col in solid.columns)):
            raise ValueError("Invalid axial or channel power distribution")
        self.riser_node = node_id(deck.one("core")["riser"])
        self.riser = loop.cells[self.riser_node]
        self.barrel = self.cells[solid.slices[("core_barrel",)]]
        bypass = geometry.channels["bypass"]
        counts = sum(col.count for col in solid.columns)
        fuel_shares = {(col.label, "block"): col.count / counts for col in solid.columns}
        block_share = number(deck.cards["channel"][bypass], "block_share")
        shares = ({key: block_share * value for key, value in fuel_shares.items()}
                  if solid.fuel_bounds else {("average", "block"): block_share})
        shares.update({(name,): number(card, "share") for name, card in solid.rings.items()})
        total = sum(shares.values())
        self.bypass_targets = {bypass: {target: value / total for target, value in shares.items() if value > 0}}
        if geometry.bypass_paths:
            targets = {
                "fuel": fuel_shares,
                "average_gap": {("average", "block"): 1.0},
                "hot_interface": {("hot", "block"): 0.5, ("average", "block"): 0.5},
                "inner_reflector": {("inner_reflector",): 1.0},
                "outer_reflector": {("outer_reflector",): 1.0},
                "barrel_gap": {("permanent_reflector",): 0.5, ("core_barrel",): 0.5},
            }
            self.bypass_targets = {}
            if "outer_reflector_2" in solid.rings:
                targets["outer_reflector_2"] = {("outer_reflector_2",): 1.0}
            for wall, (a, b) in solid.surface_gaps.items():
                ri, ro = solid.ring_bounds[a][1], solid.ring_bounds[b][0]
                targets[wall] = {(a, "face_out"): ri / (ri + ro), (b, "face_in"): ro / (ri + ro)}
            for path, card in geometry.bypass_paths.items():
                walls = targets[card["wall"]]
                if solid.central_gap_walls and path == bypass + ".inner_gap":
                    walls = solid.central_gap_walls
                if "fuel_ring" in card:
                    target = (card["fuel_ring"], "block")
                    if card["wall"] != "fuel" or target not in fuel_shares:
                        raise ValueError(f"{path}: fuel_ring must name a resolved adjacent fuel column")
                    walls = {target: 1.0}
                self.bypass_targets[path] = walls
        self.vessel_faces = geometry.cells[self.riser_node]["faces"]
        self.vessel_dz = abs(np.diff(self.vessel_faces))
        self.vessel_overlap = axial_overlap(geometry.core_faces, self.vessel_faces)
        vessel = deck.one("vessel")
        self.ri, self.ro = vessel["ri"], vessel["ro"]
        radial = number(case, "rpv_radial_nodes", default=vessel.get("n", 1), minimum=1.0)
        if int(radial) != radial:
            raise ValueError("RPV radial cell count must be an integer")
        self.vessel_radial_faces = np.linspace(self.ri, self.ro, int(radial) + 1)
        self.vessel_radial_centers = (self.vessel_radial_faces[:-1] + self.vessel_radial_faces[1:]) / 2
        self.vessel_area = pi * np.diff(self.vessel_radial_faces**2)
        vessel_mass = self.props.density("pressure_vessel") * self.vessel_dz[:, None] * self.vessel_area
        wall_name, = deck.cards["vessel"]
        names = [f"{wall_name}.{i + 1}" + (f".{j + 1}" if radial > 1 else "")
                 for i in range(len(self.vessel_dz)) for j in range(int(radial))]
        self.vessel = add_solid(names, vessel_mass.ravel(), "pressure_vessel")
        self.vessel_grid = self.vessel.reshape(len(self.vessel_dz), int(radial))
        barrel_outer = solid.ring_bounds["core_barrel"][1]
        self.barrel_area = 2 * pi * barrel_outer * solid.dz
        self.gap_radius = vessel["gap_ri"]
        riser = deck.cards["pipe"].get(self.riser_node, {})
        # Decks without duct dimensions use an annular riser that covers the full barrel.
        self.duct_fraction = 1.0
        if case.get("barrel_gap", True) and ("ducts" in riser or "width" in riser):
            ducts = number(riser, "ducts", strict=True)
            width = number(riser, "width", strict=True)
            if int(ducts) != ducts:
                raise ValueError("Riser duct count must be an integer")
            self.duct_fraction = min(1.0, ducts * width / (2 * pi * barrel_outer))
        self.gap_b = (barrel_outer, vessel["gap_ro"])
        rccs = deck.one("rccs")
        self.rccs_boundary_node = node_id(rccs["node"]) if "node" in rccs else None
        self.ambient = number(rccs, "ambient_K", strict=True)
        self.fixed_sink = number(rccs, "fixed_K", strict=True)
        self.fixed = case.get("fixed_rccs", False)
        self.panel = None
        self.rccs_air = None
        if not self.fixed:
            panel_capacity = number(rccs, "panel_J_K", strict=True)
            self.panel = add_solid(["RCCS.panel"], [0.0], "", constant_capacity=panel_capacity)[0]
            self.rccs_air = RCCSAirLoop(rccs, self.ambient) if "chimney_H" in rccs else None
            if self.rccs_air is None:
                self.panel_ua = number(rccs, "ambient_W_K", strict=True)
        self.radiative_area = 2 * pi * self.ro * self.vessel_dz
        self.panel_emissivity = rccs["emissivity"]
        self.rccs_eps = effective_emissivity(EMISSIVITY, self.panel_emissivity, self.ro / rccs["radius"])
        # Stagnant cavity air across the RPV-RCCS gap, per metre of side wall.
        self.cavity_per_length = 2 * pi * CAVITY_AIR_K / log(rccs["radius"] / self.ro)
        self.cavity_conduction = self.cavity_per_length * self.vessel_dz
        self.he_enclosure = case.get("he_enclosure_convection", False)
        self.cavity_air = Air() if case.get("cavity_enclosure_convection", False) else None
        self.cavity_radius = rccs["radius"]
        self.cavity_pressure = rccs.get("ambient_Pa", 101325.)

    def cavity_gas_conductance(self, vessel_T, panel_T, length, default):
        if self.cavity_air is None:
            return default
        k = enclosure_gas_k(self.cavity_air, self.cavity_pressure, vessel_T, panel_T, self.cavity_radius - self.ro)
        return 2 * pi * length * k / log(self.cavity_radius / self.ro)

    def step_fuel(self, dt, power, old, capacity, gas, pressure):
        """Advance each compact against the previous graphite-block temperature."""
        temperature, block_heat, conductance, generation = [], [], [], []
        for col in self.model.columns:
            fuel = self.cells[self.model.slices[col.label, "fuel"]]
            block = self.cells[self.model.slices[col.label, "block"]][col.fuel]
            ua = self.model.fuel_block_conductance(col, old[fuel], old[block], gas, pressure)
            source = power * self.channel_power[col.label] * self.axial[col.fuel]
            new = old[fuel] + (source - ua * (old[fuel] - old[block])) / (capacity[fuel] / dt + ua)
            conductance.append(ua)
            generation.append(source)
            temperature.append(new)
            block_heat.append(ua * (new - old[block]))
        return FuelStep(np.concatenate(temperature), np.concatenate(block_heat),
                        np.concatenate(conductance), np.concatenate(generation))

    def add_heat(self, heat, old, power, state, flow, gas, pressure, *, block_heat=None, air_flow=None):
        solid = self.model
        column_pressure = ({col.label: pressure[self.loop.cells[self.geometry.channels[col.label]]]
                            for col in solid.columns} if np.ndim(pressure) else None)
        solid.add_conduction(heat, self.cells, old, gas, pressure, column_pressure, include_fuel=block_heat is None)
        diagnostics = {}
        for column in solid.columns:
            label = column.label
            fuel = self.cells[solid.slices[(label, "fuel")]]
            block = self.cells[solid.slices[(label, "block")]]
            if block_heat is None:
                heat.rhs[fuel] += power * self.channel_power[label] * self.axial[column.fuel]
            cells = self.loop.cells[self.geometry.channels[label]]
            area = 4 * self.loop.area[cells] * self.loop.length[cells] / self.loop.diameter[cells]
            block_T, fluid_T = old[block], old[cells]
            wall_path = solid.wall_conductance(column, block_T)
            outer_path = self.convection.coefficient(state, flow, cells, block_T) * area
            wall_T = (wall_path * block_T + outer_path * fluid_T) / (wall_path + outer_path)
            outer_path = self.convection.coefficient(state, flow, cells, wall_T) * area
            ua = 1 / (1 / wall_path + 1 / outer_path)
            heat.link(block, cells, ua)
            diagnostics[f"core_{label}_UA_W_K"] = float(ua.sum())
        for path, targets in self.bypass_targets.items():
            fluid = self.loop.cells[path]
            area = 4 * self.loop.area[fluid] * self.loop.length[fluid] / self.loop.diameter[fluid]
            shape = self.geometry.cells[path]["shape"]
            paired = (self.asymmetric_barrel_film and path in self.geometry.bypass_paths
                      and self.geometry.bypass_paths[path]["wall"] == "barrel_gap")
            film = {}
            for target, fraction in targets.items():
                cells = self.cells[solid.slices[target]]
                ua = self.convection.coefficient(state, flow, fluid, old[cells], shape=shape) * fraction * area
                if (len(target) == 1 and path in self.geometry.bypass_paths
                        and self.geometry.bypass_paths[path]["wall"] == "barrel_gap"):
                    name, = target
                    lo, hi = solid.ring_bounds[name]
                    face = hi if name == "permanent_reflector" else lo
                    wall_k = self.props.conductivity(solid.rings[name]["material"], old[cells])
                    resistance = abs(log(face / ((lo + hi) / 2))) / (2 * pi * solid.dz * wall_k)
                    ua = 1 / (1 / ua + resistance)
                heat.link(cells, fluid, ua)
                if paired:
                    if len(target) != 2 or shape != "parallel_plates":
                        raise ValueError("The paired barrel film requires two resolved parallel-plate faces")
                    difference_ua = self.convection.coefficient(
                        state, flow, fluid, old[cells], shape=shape, plate_nu=4.) * fraction * area
                    film[target] = (cells, ua, difference_ua)
            if paired:
                ref, hr, dr = film["permanent_reflector", "face_out"]
                barrel, hb, db = film["core_barrel", "face_in"]
                # Nu_i = 140/(26 - 9*q_j/q_i) for fully developed laminar
                # parallel plates (IJHMT, PII S0017931004002893). Common and
                # differential wall heating give Nu = 140/17 and 4. The
                # paired-film correction carries no net heat into the gas.
                correction = 1 / (1 / hr + 1 / hb) - 1 / (1 / dr + 1 / db)
                heat.link(ref, barrel, -correction)
                heat.barrel_film_correction = (ref, barrel, correction)
        if block_heat is not None:
            heat.rhs[self.fuel_receivers] += block_heat
        diagnostics.update(self._vessel_heat(heat, old, state, flow, gas, pressure, air_flow))
        return diagnostics

    def _vessel_heat(self, heat, old, state, flow, gas, pressure, air_flow=None):
        riser, grid = self.riser, self.vessel_grid
        vessel = grid[:, 0]
        barrel, overlap = self.barrel, self.vessel_overlap
        i, j = np.nonzero(overlap)
        h = self.convection.coefficient(state, flow, riser, old[vessel])
        barrel_k = self.props.conductivity("alloy_800H", old[barrel])
        ri, ro = self.model.ring_bounds["core_barrel"]
        barrel_wall = 2 * pi * self.model.dz * barrel_k / log(ro / ((ri + ro) / 2))
        # Each overlapping barrel segment has its own wall-to-bulk temperature
        # difference, including when the riser flow has coasted to zero.
        barrel_h = (self.convection.coefficient(state, flow, riser[j], old[barrel[i]])
                    if self.local_barrel_film else h[j])
        barrel_convection = barrel_h * self.barrel_area[i]
        ua = overlap[i, j] * self.duct_fraction / (1 / barrel_convection + 1 / barrel_wall[i])
        heat.link(barrel[i], riser[j], ua)

        riser_path = h * (2 * pi * self.gap_radius * self.vessel_dz)
        riser_pressure = pressure[riser] if np.ndim(pressure) else pressure
        gap_path = gap_conductance(gas, self.gap_radius, self.gap_b[1], self.vessel_dz,
                                   old[riser], old[vessel], riser_pressure, enclosure=self.he_enclosure)
        wall_k = self.props.conductivity("pressure_vessel")
        shell = 2 * pi * wall_k * self.vessel_dz
        radial = grid.shape[1] > 1
        inner_resistance = log(self.vessel_radial_centers[0] / self.ri) / shell if radial else 0.0
        heat.link(riser, vessel, 1 / ((1 / riser_path + 1 / gap_path) / self.duct_fraction + inner_resistance))
        if self.duct_fraction < 1:
            gap_pressure = riser_pressure[j] if np.ndim(riser_pressure) else riser_pressure
            if self.barrel_gap_faces:
                area = overlap[i, j] * (1 - self.duct_fraction) * self.barrel_area[i]
                rb = self.barrel_area[i] / barrel_wall[i]
                rv = ro * log(self.vessel_radial_centers[0] / self.ri) / wall_k
                _, _, _, coefficient = barrel_gap_surfaces(
                    gas, gap_pressure, *self.gap_b, old[barrel[i]], old[vessel[j]], rb, rv, self.he_enclosure)
                ua = area * coefficient
            else:
                direct = gap_conductance(gas, *self.gap_b, self.model.dz[i], old[barrel[i]], old[vessel[j]], gap_pressure,
                                         enclosure=self.he_enclosure)
                ua = overlap[i, j] * (1 - self.duct_fraction) / (1 / direct + 1 / barrel_wall[i])
                if radial:
                    ua = 1 / (1 / ua + inner_resistance[j])
            heat.link(barrel[i], vessel[j], ua)
        axial = 2 * wall_k * self.vessel_area / (self.vessel_dz[:-1] + self.vessel_dz[1:])[:, None]
        heat.link(grid[:-1], grid[1:], axial)
        if radial:
            resistance = np.diff(np.log(self.vessel_radial_centers)) / shell[:, None]
            heat.link(grid[:, :-1], grid[:, 1:], 1 / resistance)
        vessel = grid[:, -1]
        t, sink = old[vessel], self.fixed_sink if self.fixed else old[self.panel]
        ua = STEFAN_BOLTZMANN * self.rccs_eps * self.radiative_area * (t + sink) * (t*t + sink*sink)
        ua += self.cavity_gas_conductance(t, sink, self.vessel_dz, self.cavity_conduction)
        if radial:
            ua = 1 / (1 / ua + log(self.ro / self.vessel_radial_centers[-1]) / shell)
        flow = capacity = 0.0
        if self.fixed:
            heat.sink(vessel, ua, sink, "rccs")
        else:
            heat.link(vessel, np.full(len(vessel), self.panel), ua)
            if self.rccs_air:
                ua_air, flow, capacity = self.rccs_air.solve(sink, air_flow)
            else:
                ua_air = self.panel_ua
            heat.sink(self.panel, ua_air, self.ambient, "rccs")
        return {"rccs_air_kg_s": flow, "rccs_air_capacity": capacity}

    def peak_fuel(self, temperature, gas, pressure):
        solid = self.model
        t = temperature[self.cells]
        peak = 0.0
        for col in solid.columns:
            f = t[solid.slices[(col.label, "fuel")]]
            b = t[solid.slices[(col.label, "block")]][col.fuel]
            local_p = pressure[self.loop.cells[self.geometry.channels[col.label]][col.fuel]] if np.ndim(pressure) else pressure
            q = solid.fuel_block_conductance(col, f, b, gas, local_p) * (f - b)
            k = self.props.conductivity("fuel_compact", f)
            peak = max(peak, float(np.max(f + q / (8 * pi * k * col.N_f * col.dz[col.fuel]))))
        return peak


class SteamGenerator:
    def __init__(self, card, loop, props, add_solid, *, model="SG-R", retained_profile=False):
        self.cells = np.concatenate([loop.cells[node_id(node)] for node in card["nodes"]])
        self.inlet = loop.cells[node_id(card["inlet"])][-1]
        self.area = np.asarray(card["area"], dtype=float)
        if (self.area.shape != self.cells.shape or not np.all(np.isfinite(self.area))
                or np.any(self.area <= 0)):
            raise ValueError("SG requires one positive heat-transfer area per helium cell")
        self.model = model
        self.sink = number(card, "sink_K", strict=True)
        self.target = number(card, "outlet_K", minimum=self.sink, strict=True)
        self.overall_u = number(card, "initial_U_W_m2K", strict=True)
        if self.model == "SG-0":
            if retained_profile:
                raise ValueError("SG-0 uses a fixed-temperature secondary boundary")
            self.wall = self.water = np.empty(0, dtype=int)
            return
        if self.model != "SG-R":
            raise ValueError(f"Unknown steam generator model {model!r}")
        outer = number(card, "tube_D", strict=True) / 2
        inner = outer - number(card, "tube_wall", strict=True)
        if inner <= 0:
            raise ValueError("Invalid SG tube geometry")
        # The source has no EES alloy data. Apply the deck's indicated substitute.
        alloy = card["ees_material"]
        metals = ["alloy_800H", *([alloy] * (len(self.cells) - 1))]
        metal_volume = self.area / (2 * pi * outer) * pi * (outer**2 - inner**2)
        wall_mass = metal_volume * np.array([props.density(m) for m in metals])
        wall_names = [f"HS-12.{i + 1}" for i in range(len(self.cells))]
        if retained_profile:
            wall_capacity = self.cell_values(card, "wall_J_K")
            self.wall = add_solid(wall_names, np.zeros(len(self.cells)), metals, constant_capacity=wall_capacity)
        else:
            self.wall = add_solid(wall_names, wall_mass, metals)
        if retained_profile:
            mass = self.cell_values(card, "retained_mass_kg")
            capacity = mass * self.cell_values(card, "retained_cv")
        else:
            retained = number(card, "water_J_K", strict=True)
            mapping = np.asarray(card["water_order"], dtype=int)
            water_weights = np.empty_like(self.area)
            water_weights[mapping] = card["water_length"]
            capacity = retained * water_weights / water_weights.sum()
        self.water = add_solid([f"500.{i + 1}" for i in range(len(self.cells))], np.zeros(len(self.cells)), "",
                               constant_capacity=capacity)
        self.flow_floor = number(card, "flow_floor")
        self.flow_exponent = number(card, "flow_exponent", strict=True)
        if self.flow_floor > 1:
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
        weights = self.area / heat_capacity_rate
        return brentq(lambda u: np.log1p(u * weights).sum() - log(ratio),
                      0.0, (ratio - 1) / min(weights))

    def add_heat(self, heat, flow_ratio, isolated, fixed_sg):
        if self.model == "SG-0":
            if not isolated:
                heat.sink(self.cells, self.overall_u * self.area, self.sink, "sg")
            return
        factor = self.flow_floor + (1 - self.flow_floor) * flow_ratio ** self.flow_exponent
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
        if not self.capacity:
            return np.zeros(len(self.cells))
        ua = self.ua * self.area_fraction * (abs(flow) / self.rated_flow)**self.exponent
        conductance = ua / (1 + ua / (2 * self.capacity))
        upstream_weights = np.zeros(len(self.cells))
        for i in reversed(range(len(self.cells))):
            cell = self.cells[i]
            film = conductance[i]
            heat.matrix[cell, cell] += film
            heat.matrix[cell, self.cells] -= film * upstream_weights
            heat.rhs[cell] += film * self.inlet * (1 - upstream_weights.sum())
            fraction = film / self.capacity
            upstream_weights *= 1 - fraction
            upstream_weights[i] += fraction
        return conductance

    def outlets(self, temperature, conductance):
        if not self.capacity:
            return np.full(len(self.cells), self.inlet)
        outlet = np.empty(len(self.cells))
        inlet = self.inlet
        for i in reversed(range(len(self.cells))):
            inlet += conductance[i] * (temperature[self.cells[i]] - inlet) / self.capacity
            outlet[i] = inlet
        return outlet


class PlenumShield:
    """Lumped cylindrical side of the UPTPS, opposite the upper RPV extension."""

    def __init__(self, wall, loop, core, layers, add_solid):
        if not layers or any(layer["L"] <= 0 or int(layer["n"]) != layer["n"] or layer["n"] < 1 for layer in layers):
            raise ValueError("UPTPS layers require a positive thickness and integer cell count")
        fluid, = wall.inner
        base = max(core.vessel_faces)
        lo = max(base, loop.z[fluid] - loop.length[fluid] / 2)
        hi = min(base + wall.axial_length, loop.z[fluid] + loop.length[fluid] / 2)
        if hi <= lo:
            raise ValueError("Upper plenum and protected vessel wall must overlap")
        self.elevations = (lo, hi)
        self.length = hi - lo
        self.fraction = self.length / wall.axial_length
        # PSID §4.4.4.1.2.3 puts the hot metallic shroud inside its insulation.
        # Use the same equivalent layer thicknesses as the deck's UPTPS top.
        self.material = [layer["material"] for layer in layers for _ in range(int(layer["n"]))]
        width = np.array([layer["L"] / layer["n"] for layer in layers for _ in range(int(layer["n"]))])
        self.faces = core.gap_radius - width.sum() + np.r_[0., np.cumsum(width)]
        if self.faces[0] <= 0 or self.faces[-1] >= core.ri:
            raise ValueError("UPTPS layers must fit inside the helium gap and vessel")
        centers = (self.faces[:-1] + self.faces[1:]) / 2
        self.half_in = np.log(centers / self.faces[:-1]) / (2 * pi * self.length)
        self.half_out = np.log(self.faces[1:] / centers) / (2 * pi * self.length)
        mass = pi * self.length * np.diff(self.faces**2) * [core.props.density(m) for m in self.material]
        self.cells = add_solid([f"UPTPS.side.{i + 1}" for i in range(len(width))], mass, self.material)
        self.film_area = 2 * pi * self.faces[0] * self.length

    def add_heat(self, heat, old, gas, pressure, wall, steel_resistance, h):
        t = old[self.cells]
        k = np.array([wall.core.props.conductivity(m, u) for m, u in zip(self.material, t, strict=True)])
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
    total = radius**2 + receiver**2 + height**2
    root = np.sqrt(max(0., total**2 - 4 * radius**2 * receiver**2))
    return 2 * pi * radius**2 * receiver**2 / (total + root)


class PlenumRadiation:
    """Diffuse-grey exchange from the exposed core top to the UPTPS roof and side."""

    def __init__(self, roof, side, loop, *, floor_convection=False):
        self.roof, self.side = roof, side
        core, shield = roof.core, side.shield
        grid = core.model
        self.props = core.props
        radius = shield.faces[0]
        top = max(core.geometry.core_faces)
        low, high = (z - top for z in shield.elevations)
        if low < -1e-8 or high <= low or roof.inner[0] != side.inner[0]:
            raise ValueError("The roof and side must face the same plenum above the core")
        openings = dict.fromkeys(grid.ring_bounds, 0.)
        for path, card in core.geometry.bypass_paths.items():
            if card["wall"] in openings:
                openings[card["wall"]] += loop.area[loop.cells[path][0]]
        for name, values in grid.central_openings.items():
            openings[name] = values[0]
        floor = []
        for name, (ri, ro) in grid.ring_bounds.items():
            area = pi * (ro**2 - ri**2) - openings[name]
            floor.append((name, (name,), grid.rings[name]["material"], ri, ro, area))
        for col in grid.columns:
            radii = grid.fuel_bounds.get(col.label, (grid.fuel_ri, grid.fuel_ro))
            floor.append((col.label, (col.label, "block"), col.material[0], *radii, col.V_block[0] / grid.dz[0]))
        if any(area <= 0 or ro > radius for _, _, _, ri, ro, area in floor):
            raise ValueError("Core top faces must have positive solid area inside the UPTPS")
        self.labels = [row[0] for row in floor] + ["roof", "side"]
        self.materials = [row[2] for row in floor] + [roof.material[0], shield.material[0]]
        floor_cells = [core.cells[grid.slices[row[1]]][0] for row in floor]
        self.cells = np.array([*floor_cells, roof.cells[0, 0], shield.cells[0], roof.inner[0]])
        self.areas = np.array([*(row[-1] for row in floor), pi * radius**2, shield.film_area])
        # Equivalent annular patches (disk for the central ring). Coolant holes
        # remove exposed area; their internal walls already belong to the channels.
        self.floor_length = (self.areas[:-2] / np.array([2 * pi * (row[3] + row[4]) for row in floor])
                             if floor_convection else None)
        if floor_convection and len(grid.permanent_shells) > 1:
            # Numerical shell interfaces add no exposed perimeter to the top plate.
            lo = grid.ring_bounds[grid.permanent_shells[0]][0]
            hi = grid.ring_bounds[grid.permanent_shells[-1]][1]
            shell_rows = [i for i, row in enumerate(floor) if row[0] in grid.permanent_shells]
            self.floor_length[shell_rows] = self.areas[shell_rows].sum() / (2 * pi * (lo + hi))
        if floor_convection and grid.central_gap_walls:
            # The boundary between the solid and bored halves is internal.
            rows = [self.labels.index(n) for n in ("central_ring_2_solid", "inner_reflector")]
            perimeter = 2 * pi * (grid.ring_bounds["central_ring_2_solid"][0] + grid.ring_bounds["inner_reflector"][1])
            self.floor_length[rows] = self.areas[rows].sum() / perimeter
        self.solid_factors = np.r_[2 * self.areas[:-2] / grid.dz[0], 1 / roof.half_in[0], 1 / shield.half_in[0]]
        self.films = np.array([roof.area_in, shield.film_area])
        n = len(self.areas)
        area = np.zeros((n, n))
        for i, (_, _, _, ri, ro, solid_area) in enumerate(floor):
            fraction = solid_area / (pi * (ro**2 - ri**2))
            def to_disk(height):
                return fraction * (disk_exchange_area(ro, radius, height) - disk_exchange_area(ri, radius, height))
            area[i, -2] = to_disk(high)
            area[i, -1] = to_disk(max(0., low)) - area[i, -2]
        area[-2, -1] = self.areas[-2] - disk_exchange_area(radius, radius, high - low)
        area += area.T.copy()
        if np.any(area.sum(axis=1) > self.areas * (1 + 1e-9)):
            raise ValueError("Plenum view factors exceed the available surface area")
        # Unresolved openings carry no prescribed radiative loss. Close the
        # reciprocal view matrix locally, including the cylindrical self-view.
        view = area / self.areas[:, None]
        np.fill_diagonal(view, 1 - view.sum(axis=1))
        self.view = view
        identity = np.eye(n)
        radiosity = np.linalg.solve(identity - (1 - EMISSIVITY) * view, EMISSIVITY * identity)
        grey = self.areas[:, None] * ((identity - view) @ radiosity)
        self.grey = (grey + grey.T) / 2
        self.pairs = np.triu_indices(n + 1, 1)
        self.previous = None

    def evaluate(self, old, state, flow, gas=None):
        bulk = old[self.cells]
        h = [part.h_inner if part.h_inner is not None else
             float(part.core.convection.coefficient(state, flow, part.inner, temp)[0])
             for part, temp in zip((self.roof, self.side), bulk[-3:-1], strict=True)]
        key = np.r_[bulk, h]
        floor_length = getattr(self, "floor_length", None)
        if floor_length is not None:
            i = self.cells[-1]
            pressure = state["rho"][i] * gas.r * state["T_bulk"][i]
            key = np.r_[key, pressure, gas.r]
        if np.array_equal(key, self.previous):
            return self.result
        solid_k = np.array([self.props.conductivity(mat, temp)
                            for mat, temp in zip(self.materials, bulk[:-1], strict=True)])
        # Each massless surface has one conduction path to its finite-volume
        # centre. Gas convection and radiation share that same surface.
        paths = np.zeros((len(solid_k), len(bulk)))
        np.fill_diagonal(paths, solid_k * self.solid_factors)
        paths[-2:, -1] = h * self.films
        diagonal = paths.sum(axis=1)
        rhs = paths @ bulk
        surface = rhs / diagonal
        if floor_length is not None:
            delta = surface[:-2] - bulk[-1]
            film = (surface[:-2] + bulk[-1]) / 2
            fluid = gas.state(pressure, film)
            ra = (GRAVITY * abs(delta) * floor_length**3 / film
                  * fluid["rho"]**2 * fluid["cp"] / (fluid["k"] * fluid["mu"]))
            # Horizontal-plate natural convection (ASHRAE Fundamentals,
            # Table 9). Join the hot-face branches at their intersection.
            nu_hot = np.maximum(0.54 * ra**0.25, 0.15 * np.cbrt(ra))
            nu = np.maximum(1., np.where(delta >= 0, nu_hot, 0.27 * ra**0.25))
            paths[:-2, -1] = self.areas[:-2] * fluid["k"] * nu / floor_length
            diagonal = paths.sum(axis=1)
        ti, tj = surface[:, None], surface[None, :]
        conductance = -self.grey * STEFAN_BOLTZMANN * (ti + tj) * (ti**2 + tj**2)
        np.fill_diagonal(conductance, 0.)
        system = np.diag(diagonal + conductance.sum(axis=1)) - conductance
        self.surface_response = np.linalg.solve(system, paths)
        self.radiation_operator = np.diag(conductance.sum(axis=1)) - conductance
        self.floor_film = paths[:-2, -1]
        surface = self.surface_response @ bulk
        radiation = self.radiation_operator @ surface
        exchange = paths.T @ self.surface_response
        self.previous = key
        if floor_length is not None:
            self.floor_convection_W = self.floor_film * (surface[:-2] - bulk[-1])
        self.result = exchange[self.pairs], radiation, surface
        return self.result

    def rates(self, temperature):
        bulk = temperature[self.cells]
        surface = self.surface_response @ bulk
        radiation = self.radiation_operator @ surface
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
        self.name, self.core = name, core
        self.shield = self.enclosure = self.back_gap = None
        self.inner = loop.cells[node_id(card["inner"])]
        self.outer = loop.cells[node_id(card["outer"])] if "outer" in card else None
        if self.outer is not None and card.get("reverse"):
            self.outer = self.outer[::-1]
        if self.outer is not None and len(self.inner) != len(self.outer):
            raise ValueError(f"{name}: connected flow grids must have the same number of axial cells")
        n = len(self.inner)
        self.material = [layer["material"] for layer in layers for _ in range(int(layer["n"]))]
        width = [layer["L"] / layer["n"] for layer in layers
                 for _ in range(int(layer["n"]))]
        inside = card.get("ri", 0.0)
        faces = np.r_[inside, inside + np.cumsum(width)]
        center = (faces[:-1] + faces[1:]) / 2
        self.axial_area = None
        if card["shape"] == "cylinder":
            self.radial_faces = faces
            length = card["L"] / n
            self.half_in = np.log(center / faces[:-1]) / (2 * pi * length)
            self.half_out = np.log(faces[1:] / center) / (2 * pi * length)
            self.area_in, self.area_out = 2 * pi * length * faces[[0, -1]]
            self.axial_area = pi * np.diff(faces**2)
            self.axial_length = length
            volume = self.axial_area * length
        else:
            self.area_in = self.area_out = card["A"] / n
            self.thickness = np.asarray(width)
            self.half_in = self.half_out = self.thickness / (2 * self.area_in)
            volume = self.area_in * self.thickness
        mass = volume * [core.props.density(m) for m in self.material]
        k = len(width)
        names = [f"{name}.{i + 1}.{j + 1}" for i in range(n) for j in range(k)]
        self.cells = add_solid(names, np.tile(mass, n), self.material * n).reshape(n, k)
        self.h_inner = card.get("h_inner")
        self.h_outer = card.get("h_outer")
        self.radiates = card.get("radiation") == "rccs"
        self.emissivity = card.get("emissivity", 0.0)
        if "panel_view_factor" in card:
            # Equal-area diffuse grey surfaces in the lumped head/cavity model.
            view = card["panel_view_factor"]
            if not (self.radiates and 0 < view <= 1 and 0 < self.emissivity <= 1
                    and 0 < core.panel_emissivity <= 1 and card["shape"] == "slab"):
                raise ValueError(f"{name}: invalid head-to-panel radiation inputs")
            self.emissivity = 1 / (1 / self.emissivity - 1 + 1 / view + 1 / core.panel_emissivity - 1)
        # A section of the RPV side wall beyond the riser span faces the RCCS
        # like HS-07: same outer radius, effective emissivity and cavity air.
        self.rpv = bool(card.get("rpv", False))
        self.cavity = 0.0
        self.vessel_elevations = None
        self.vessel_joint = None
        if self.rpv:
            if (card["shape"] != "cylinder" or not self.radiates or self.outer is not None
                    or "emissivity" in card or not np.isclose(faces[-1], core.ro)):
                raise ValueError(f"{name}: an RPV section is a cylinder radiating to the RCCS "
                                 f"with the vessel outer radius {core.ro:g} m")
            self.emissivity = core.rccs_eps
            self.cavity = core.cavity_per_length * self.axial_length

    def locate_vessel_joint(self, loop, enabled):
        """Locate the shared steel face, including nonmatching radial subdivisions."""
        core = self.core
        direction = np.sign(core.vessel_faces[-1] - core.vessel_faces[0])
        for _, upstream, downstream, _, _ in loop.active_connections:
            if downstream == core.riser_node and upstream in loop.cells and self.inner[0] == loop.cells[upstream][0]:
                end, base, outward = 0, core.vessel_faces[0], -direction
                break
            if upstream == core.riser_node and downstream in loop.cells and self.inner[0] == loop.cells[downstream][0]:
                end, base, outward = -1, core.vessel_faces[-1], direction
                break
        else:
            return
        faces = np.sort(base + outward * self.axial_length * np.arange(len(self.inner) + 1))
        if loop.z[self.inner[-1]] < loop.z[self.inner[0]]:
            faces = faces[::-1]
        self.vessel_elevations = faces
        if enabled:
            main_radii = core.vessel_radial_faces
            lo = np.maximum(main_radii[:-1, None], self.radial_faces[:-1])
            hi = np.minimum(main_radii[1:, None], self.radial_faces[1:])
            main_layer, extension_layer = np.nonzero(hi > lo)
            overlap = (main_layer, extension_layer)
            area = pi * (hi[overlap]**2 - lo[overlap]**2)
            near = 0 if faces[0] == base else -1
            # Both half-cell lengths are in series across the common annulus.
            steel_k = core.props.conductivity("pressure_vessel")
            extension_k = np.array([core.props.conductivity(self.material[k]) for k in extension_layer])
            resistance_area = core.vessel_dz[end] / (2 * steel_k) + self.axial_length / (2 * extension_k)
            self.vessel_joint = (core.vessel_grid[end, main_layer], self.cells[near, extension_layer],
                                 area / resistance_area)

    def add_heat(self, heat, old, state, flow, gas=None, pressure=None):
        cells, core = self.cells, self.core
        if self.vessel_joint is not None:
            heat.link(*self.vessel_joint)
        t = old[cells]
        conductivity = np.column_stack([core.props.conductivity(mat, t[:, j])
                                        for j, mat in enumerate(self.material)])
        ri, ro = self.half_in / conductivity, self.half_out / conductivity
        resistance = ro[:, :-1] + ri[:, 1:]
        if self.back_gap is not None:
            j, depth = self.back_gap
            ta, tb = t[:, j], t[:, j + 1]
            p = pressure[self.inner] if np.ndim(pressure) else pressure
            film = gas.conductivity(p, (ta + tb) / 2) / depth
            film += effective_emissivity(EMISSIVITY, EMISSIVITY, 1.) * STEFAN_BOLTZMANN * (ta + tb) * (ta**2 + tb**2)
            resistance[:, j] += 1 / (self.area_in * film)
        heat.link(cells[:, :-1], cells[:, 1:], 1 / resistance)
        if self.axial_area is not None:
            half = self.axial_length / (2 * conductivity * self.axial_area)
            heat.link(cells[:-1], cells[1:], 1 / (half[:-1] + half[1:]))
        h = self.h_inner if self.h_inner is not None else core.convection.coefficient(
            state, flow, self.inner, t[:, 0])
        if self.shield is not None:
            if gas is None or pressure is None:
                raise ValueError("The UPTPS helium-gap heat transfer requires gas properties and pressure")
            self.shield.add_heat(heat, old, gas, pressure, self, ri[:, 0], h)
            if self.enclosure is not None:
                self.enclosure.add_heat(heat, old, state, flow, gas)
        elif self.enclosure is None:
            heat.link(self.inner, cells[:, 0], 1 / (ri[:, 0] + 1 / (h * self.area_in)))
        if self.outer is not None:
            h = self.h_outer if self.h_outer is not None else core.convection.coefficient(
                state, flow, self.outer, t[:, -1])
            heat.link(self.outer, cells[:, -1], 1 / (ro[:, -1] + 1 / (h * self.area_out)))
        elif self.radiates:
            sink = core.fixed_sink if core.fixed else old[core.panel]
            ts = t[:, -1]
            cavity = core.cavity_gas_conductance(ts, sink, self.axial_length, self.cavity) if self.rpv else self.cavity
            ua = STEFAN_BOLTZMANN * self.emissivity * self.area_out * (ts + sink) * (ts**2 + sink**2) + cavity
            ua = 1 / (ro[:, -1] + 1 / ua)
            if core.fixed:
                heat.sink(cells[:, -1], ua, sink, "rccs")
            else:
                heat.link(cells[:, -1], np.full(len(ts), core.panel), ua)


def structures(deck, loop, core, case, add_solid):
    names = []
    if loop.closed:
        if case.get("duct_wall", True):
            names.append("HS-11")
        if case.get("sg_vessel", True):
            names.append("HS-13")
    heads = case.get("heads", "adiabatic")
    if heads not in ("adiabatic", "upper", "both"):
        raise ValueError(f"Unknown head treatment {heads!r}")
    if heads in ("upper", "both"):
        names.append("HS-10")
    if heads == "both":
        names.extend(("HS-09_floor", "HS-09_lower_head"))
    # The RPV side wall is part of every case, like HS-07.
    names.extend(name for name, card in deck.cards["wall"].items() if card.get("rpv"))

    parts = []
    roof = None
    for name in names:
        card = deck.cards["wall"][name]
        layers = [layer for layer in deck.cards["layer"].values() if layer["wall"] == name]
        if not layers or any(int(layer["n"]) != layer["n"] or layer["n"] < 1 or layer["L"] <= 0
                             for layer in layers):
            raise ValueError(f"{name}: expected wall layers with positive thickness and cell counts")
        protected_roof = case.get("plenum_shield") and "plenum_layers" in card
        if protected_roof:
            layers = [deck.cards["layer"][key] for key in card["plenum_layers"].split(":")]
        wall = Structure(name, card, layers, loop, core, add_solid)
        if wall.rpv:
            wall.locate_vessel_joint(loop, case.get("rpv_axial_joints", False))
        if protected_roof:
            roof = wall
            j = wall.material.index("pressure_vessel") - 1
            gap_volume = loop.geometry.cells[card["backing_volume"]]["volume"].sum()
            if j < 0 or gap_volume <= 0:
                raise ValueError("The protected roof needs a shield, a backing gap and vessel steel")
            roof.back_gap = j, gap_volume / roof.area_in
        if case.get("plenum_shield") and "shield_layers" in card:
            shield_layers = [deck.cards["layer"][key] for key in card["shield_layers"].split(":")]
            wall.shield = PlenumShield(wall, loop, core, shield_layers, add_solid)
        parts.append(wall)
    if roof is not None:
        side, = (wall for wall in parts if wall.shield is not None)
        roof.enclosure = side.enclosure = PlenumRadiation(
            roof, side, loop, floor_convection=case.get("plenum_floor_convection", False))
    yield from parts


class SolidStorage:
    """Sensible energy per material, integrated once from the source cp functions."""

    def __init__(self, provider, mass, materials, constant_capacity):
        self.mass = np.asarray(mass)
        self.constant_capacity = np.asarray(constant_capacity)
        self.groups = []
        self.variable_storage = []
        materials = np.asarray(materials)
        grid = np.unique(np.r_[np.arange(0., 3001.), 298.15])
        for material in dict.fromkeys(x for x in materials if x):
            cells = np.flatnonzero(materials == material)
            cp = provider.cp(material, grid)
            curve = PchipInterpolator(grid, cp)
            integral = curve.antiderivative()
            self.groups.append((cells, curve, integral))
            if np.ptp(cp):
                massive = cells[self.mass[cells] > 0]
                # Invert the same specific-energy table once, at setup.
                fine = np.unique(np.r_[np.arange(0., 3000.01, .125), 298.15])
                inverse = CubicHermiteSpline(integral(fine), fine, 1 / curve(fine))
                self.variable_storage.append((massive, curve, integral, inverse))

    def stored_temperature(self, old, linear):
        """Convert the one-step heat increment C(old) ΔT to stored temperature."""
        result = linear.copy()
        for cells, cp, integral, inverse in self.variable_storage:
            t = old[cells]
            limited = np.minimum(t, 3000.)
            energy = integral(limited) + cp(limited) * (linear[cells] - limited)
            top = integral(3000.)
            result[cells] = inverse(np.minimum(energy, top)) + np.maximum(0., energy - top) / cp(3000.)
        return result

    def energy(self, temperature):
        energy = self.constant_capacity * temperature
        for cells, cp, integral in self.groups:
            t = temperature[cells]
            limited = np.minimum(t, 3000.)
            energy[cells] += self.mass[cells] * (integral(limited) + (t - limited) * cp(3000.))
        return energy

    def capacity(self, temperature):
        capacity = self.constant_capacity.copy()
        for cells, cp, _ in self.groups:
            capacity[cells] += self.mass[cells] * cp(np.minimum(temperature[cells], 3000.))
        return capacity

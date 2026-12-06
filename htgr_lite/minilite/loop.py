"""헬륨 유로 카드, 냉각재 물성, 루프 운동량과 엔탈피 수송."""

from collections import deque
from math import pi, sqrt

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.optimize import brentq

from .deck import node_id, number


GRAVITY = 9.80665
PHI_S_PARALLEL_PLATES = 2 / 3
R_HE, CP_HE = 2077.46, 5195.0        # R1 Table AIV.13, J/(kg K)
R_AIR = 287.0491268


def reynolds(m_dot, diameter, area, viscosity):
    return abs(m_dot) * diameter / (area * viscosity)


def friction_dp(m_dot, rho, mu, length, diameter, area, *, roughness=0.0, phi_s=1.0):
    """Churchill의 Darcy 마찰손실. f·Re를 써서 영유량에서도 유한하다."""
    re = np.asarray(reynolds(m_dot, diameter, area, mu))
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        a = (2.457 * np.log(1 / ((7 / re)**0.9 + 0.27 * roughness / diameter)))**16
        b = (37530 / re)**16
        turbulent = np.where(re == 0, 0.0, re**12 * (a + b)**-1.5)
    f_re = 8 * ((8 / phi_s)**12 + turbulent)**(1 / 12)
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
    valid_p_Pa = (5e4, 8e6)
    valid_T_K = (300., 1900.)

    def cp(self, p, T):
        return np.full_like(T, CP_HE, dtype=float)

    def enthalpy(self, p, T):
        return CP_HE * np.asarray(T)

    def viscosity(self, p, T):
        return 3.674e-7 * np.asarray(T)**0.7

    def conductivity(self, p, T):
        return 2.682e-3 * (1 + 1.123e-8 * p) * np.asarray(T)**(0.71 * (1 - 2e-9 * p))

    def state(self, p, T):
        return dict(T_bulk=T, rho=p / (self.r * T), mu=self.viscosity(p, T),
                    k=self.conductivity(p, T), cp=self.cp(p, T))

    def mass_flux(self, pressure, temperature, back_pressure):
        """등엔트로피 노즐의 임계·비임계 방출 질량유속."""
        cp = self.cp(pressure, temperature)
        gamma = cp / (cp - self.r)
        ratio = back_pressure / pressure
        critical = (2 / (gamma + 1))**(gamma / (gamma - 1))
        scale = pressure / sqrt(self.r * temperature)
        if ratio <= critical:
            return scale * sqrt(gamma) * (2 / (gamma + 1))**((gamma + 1) / (2 * (gamma - 1)))
        if ratio >= 1:
            return 0.
        smooth_limit = 0.999
        x = min(ratio, smooth_limit)
        flux = scale * sqrt(max(2 * gamma / (gamma - 1) * (x**(2 / gamma) - x**((gamma + 1) / gamma)), 0.))
        return flux if ratio <= smooth_limit else flux * (1 - ratio) / (1 - smooth_limit)


class Air(Helium):
    """감압 뒤 치환된 건조공기. h와 cp는 같은 보간곡선으로 계산한다."""

    name = "air"
    r = R_AIR
    valid_p_Pa = (5e4, 1.5e5)
    valid_T_K = (AIR_TABLE[0, 0], AIR_TABLE[-1, 0])

    def __init__(self):
        t, h, cp, mu, k = AIR_TABLE.T
        self.h = CubicHermiteSpline(t, h, cp)
        self.h_prime = self.h.derivative()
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
        self.path = deck.path
        self.resistance_split = resistance_split
        core = deck.one("core")
        self.core_path = tuple(node_id(x) for x in core["open_nodes"])
        self.core_faces = np.asarray(core["z"], dtype=float)
        self.channels = {}
        self.bypass_paths = {}
        self.cells = {}
        self.stagnant = {}
        self.junctions = {
            name: {side: int(node_id(deck.cards[kind][name][side])) for side in ("from", "to")}
            for kind, name in deck.order if kind in ("junction", "pump")
        }
        self.pump_junction, = deck.cards["pump"]
        self.junction_groups = {"primary": [], "pump_return": [], "scs_in": [], "scs_back": [], "secondary": []}
        for name, card in deck.cards["junction"].items():
            self.junction_groups[card.get("route", "primary")].append(name)
        scs = deck.one("scs")
        self.scs_node = node_id(scs["node"])
        self.scs_tube_data = dict(tubes=scs["tubes"], length_m=scs["tube_length"],
                                  water_inlet_K=scs.get("water_K"), water_kg_s=scs.get("water_kg_s"))
        self.panel_radius = deck.one("rccs")["radius"]
        self.scs_area = pi * scs["tubes"] * scs["tube_D"] * scs["tube_length"]
        for kind, name in deck.order:
            card = deck.cards[kind][name]
            if kind in ("volume", "pipe"):
                self.add_equipment(kind, name, card)
            elif kind == "channel":
                role = card["role"]
                self.channels[role] = name
                self.add_cells(name, role, self.core_faces, card["A"], card["D"],
                               abs(np.diff(self.core_faces)), shape=card.get("shape", "circular"))
            elif kind == "stagnant":
                self.stagnant[name] = node_id(card["vol"])
        for name, parent in self.stagnant.items():
            z = float(np.mean(self.cells[parent]["faces"]))
            self.add_cells(name, name, [z, z], 0., 0., [0.], volume=deck.cards["stagnant"][name]["V"])
        if split_bypass:
            self.split_bypass(deck)
        self.fuel_channels = {role: node for role, node in self.channels.items() if role != "bypass"}
        self.core_channels = (*self.fuel_channels.values(),
                              *(self.bypass_paths or {self.channels["bypass"]: None}))

    def split_bypass(self, deck):
        aggregate = self.channels["bypass"]
        block_boundary = number(deck.cards["channel"][aggregate], "rod_boundary_z")
        region = (self.cells[aggregate]["z"] <= block_boundary).astype(int)
        for name, card in deck.cards["bypass_path"].items():
            path = f"{aggregate}.{name}"
            if "holes" in card:
                count = number(card, "holes", strict=True)
                diameter = number(card, "diameter_m", strict=True)
                if int(count) != count or "A" in card or "P" in card:
                    raise ValueError(f"{path}: specify an integer hole count and diameter")
                card = dict(card, A=(count*pi*diameter**2/4,)*2, P=(count*pi*diameter,)*2)
            area, perimeter = np.asarray([card["A"], card["P"]], dtype=float)
            if area.shape != (2,) or np.any(area <= 0) or np.any(perimeter <= 0):
                raise ValueError(f"{path}: expected positive upper and lower area and wetted perimeter")
            self.add_cells(path, name, self.core_faces, area[region], 4 * area[region] / perimeter[region],
                           abs(np.diff(self.core_faces)), shape=card.get("shape", "circular"))
            self.bypass_paths[path] = card
        if not self.bypass_paths:
            raise ValueError("split_bypass requires bypass_path cards")
        if any("holes" in card for card in self.bypass_paths.values()):
            # The parent is reported as an inventory, not solved as another path.
            group = self.cells[aggregate]
            group["area"] = sum(self.cells[p]["area"] for p in self.bypass_paths)
            perimeter = sum(4*self.cells[p]["area"]/self.cells[p]["diameter"] for p in self.bypass_paths)
            group["diameter"] = 4*group["area"]/perimeter
            group["volume"] = group["area"]*group["length"]

    def rated_bypass_shares(self, plant, share):
        """Distribute the rated total at equal distributed friction head."""
        if not self.resistance_split:
            areas = {p: self.cells[p]["area"][0] for p in self.bypass_paths}
            return {p: share * area / sum(areas.values()) for p, area in areas.items()}
        # Reference inlet properties are common to all paths. The transient
        # momentum balance uses the actual temperatures and buoyancy per cell.
        gas = Helium().state(plant["pressure_Pa"], plant["inlet_K"])
        total = plant["flow_kg_s"] * share
        def drop(path, mass_flow):
            c = self.cells[path]
            shape = PHI_S_PARALLEL_PLATES if c["shape"] == "parallel_plates" else 1.
            return friction_dp(mass_flow, gas["rho"], gas["mu"], c["length"], c["diameter"],
                               c["area"], roughness=plant.get("roughness_m", 0.), phi_s=shape).sum()
        def flows(head):
            return {p: brentq(lambda m: drop(p, m) - head, 0., total)
                    for p in self.bypass_paths}
        upper = min(drop(p, total) for p in self.bypass_paths)
        head = brentq(lambda dp: sum(flows(dp).values()) - total, 0., upper)
        return {p: m / plant["flow_kg_s"] for p, m in flows(head).items()}

    def add_equipment(self, kind, name, card):
        count = number(card, "n", default=1, minimum=1)
        if int(count) != count:
            raise ValueError(f"{name}: n must be an integer")
        count = int(count)
        if "z" in card:
            z = np.asarray(card["z"], dtype=float)
        else:
            z = np.array([card["z0"], card["z0"] + card["dz"]])
        if len(z) == 2:
            z = np.linspace(z[0], z[-1], count + 1)
        if len(z) != count + 1:
            raise ValueError(f"{name}: expected n+1 cell elevations")
        volume = card["V"] if kind == "volume" else None
        length = (abs(np.diff(z)) if "L" not in card and kind == "pipe"
                  else np.full(count, card.get("L", 0.) / count))
        self.add_cells(name, card.get("label", name), z, card.get("A", 0.), card.get("D", 0.), length,
                       volume=volume, center=card.get("center"))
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
        groups = self.junction_groups
        for name in groups["primary"]:
            _, left, right = self.collapse(name)
            if closed or (left in self.core_path and right in self.core_path):
                bypass = self.channels["bypass"]
                if self.bypass_paths and bypass in (left, right):
                    for path in self.bypass_paths:
                        yield f"{name}.{path}", path if left == bypass else left, path if right == bypass else right, "primary"
                else:
                    yield name, left, right, "primary"
        if closed:
            yield (*self.collapse(*groups["pump_return"], self.pump_junction), "primary")
        if include_scs:
            for route in ("scs_in", "scs_back"):
                if not groups[route]:
                    raise ValueError(f"Missing SCS junctions for {route}")
                yield (*self.collapse(*groups[route]), route)
        if include_stagnant:
            for node, parent in self.stagnant.items():
                if closed or parent in self.core_path:
                    yield node, parent, node, "stagnant"


class Loop:
    def __init__(self, deck, geometry, closed, include_scs, *, include_stagnant=True):
        self.closed = closed
        self.geometry = geometry
        plant = deck.one("plant")
        self.rated_flow = number(plant, "flow_kg_s", strict=True)
        self.inlet_temperature = number(plant, "inlet_K", strict=True)
        self.shares = {name: number(card, "share", strict=True) for name, card in deck.cards["channel"].items()}
        if geometry.bypass_paths:
            total = self.shares.pop(geometry.channels["bypass"])
            self.shares.update(geometry.rated_bypass_shares(plant, total))
        self.loss_cards = deck.cards["loss"]
        routes = list(geometry.routes(closed, include_scs, include_stagnant))
        self.active_connections = []
        active = {node for _, a, b, _ in routes for node in (a, b)}
        self.cells, self.names, edges = {}, [], []
        columns = ("volume", "area", "diameter", "length", "z")
        data = {key: [] for key in columns}
        flow_share, scs_share, phi, inlets, outlets = [], [], [], [], []
        for name, card in geometry.cells.items():
            if name not in active:
                continue
            n = len(card["volume"])
            cells = np.arange(len(self.names), len(self.names) + n)
            self.cells[name] = cells
            self.names.extend([name] if n == 1 else [f"{name}.{i + 1}" for i in range(n)])
            for key in columns:
                data[key].extend(card[key])
            main = 0.0 if name in geometry.stagnant or name == geometry.scs_node else self.shares.get(name, 1.0)
            scs = self._scs_share(name) if include_scs else 0.0
            flow_share.extend([main] * n)
            scs_share.extend([scs] * n)
            phi.extend([PHI_S_PARALLEL_PLATES if card["shape"] == "parallel_plates" else 1.0] * n)
            inlets.extend(card["faces"][:-1])
            outlets.extend(card["faces"][1:])
            edges.extend((a, b, main, scs, bool(main or name == geometry.scs_node))
                         for a, b in zip(cells[:-1], cells[1:]))
        for name, left, right, kind in routes:
            if kind == "primary":
                fraction = self.shares.get(left, self.shares.get(right, 1.0))
                scs = fraction if include_scs and self._scs_share(left) and self._scs_share(right) else 0.0
            else:
                fraction, scs = 0.0, float(kind != "stagnant")
            edge = len(edges)
            edges.append((self.cells[left][-1], self.cells[right][0], fraction, scs, kind != "scs_back"))
            if "+" in name:
                # A zero-volume device passes the same mass flux through its two ports.
                for junction in name.split("+"):
                    link = geometry.junctions[junction]
                    self.active_connections.append((junction, str(link["from"]), str(link["to"]), kind, edge))
            else:
                self.active_connections.append((name, left, right, kind, edge))
        for key, values in data.items():
            setattr(self, key, np.asarray(values))
        self.main_share = np.asarray(flow_share)
        self.scs_share = np.asarray(scs_share)
        self.phi = np.asarray(phi)
        self.z_in, self.z_out = np.asarray(inlets), np.asarray(outlets)
        self.dz = self.z_out - self.z_in
        self.roughness = number(plant, "roughness_m")
        self.friction_cells = np.flatnonzero((self.main_share > 0) & (self.diameter > 0) & (self.length > 0))
        path = self.friction_cells
        self.inertia = float(np.sum(self.length[path] * self.main_share[path]**2 / self.area[path]))
        self.shared_inertia = float(np.sum(self.length[path] * self.main_share[path] * self.scs_share[path]
                                           / self.area[path]))
        self.inlet = self.cells[geometry.core_path[0]][0]
        self.upper = self.cells[node_id(plant["core_inlet_node"])][0]
        self.outlet = self.cells[geometry.core_path[-1]][-1]
        left, right, self.main_route, self.scs_route, tree_edges = np.asarray(edges).T
        self.left, self.right = left.astype(int), right.astype(int)
        self.core_cells = np.array([self.cells[node] for node in geometry.core_channels])
        channel_of = np.full(len(self.names), -1)
        channel_of[self.core_cells] = np.arange(len(self.core_cells))[:, None]
        self.core_edge_channel = np.maximum(channel_of[self.left], channel_of[self.right])
        self.core_edges = self.core_edge_channel >= 0
        self.core_feed_edges = (self.left == self.upper) & self.core_edges
        self.core_exit_edges = (self.right == self.outlet) & self.core_edges
        self.rated_core_flow = self.rated_flow * np.array([self.shares[node] for node in geometry.core_channels])
        self.rated_plenum_drop = None
        self._build_tree(tree_edges)

    def bypass_flow_at_head(self, head, density, viscosity):
        """Friction-only forward capacities at the local temperatures and static plenum drop."""
        flows = {}
        for name in self.geometry.bypass_paths:
            i = self.cells[name]
            rho, mu = density[i], viscosity[i]
            drive = head - GRAVITY * (rho @ self.dz[i])
            def residual(flow):
                return friction_dp(flow, rho, mu, self.length[i], self.diameter[i], self.area[i],
                                   roughness=self.roughness, phi_s=self.phi[i]).sum() - drive

            flows[name] = brentq(residual, 0., self.rated_flow)
        return flows

    def heated_rated_flows(self, state):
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
        size = len(self.names)
        return (np.bincount(self.right, weights=flow, minlength=size)
                - np.bincount(self.left, weights=flow, minlength=size))

    def _build_tree(self, tree_edges):
        main = self.balance(self.main_route)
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
        links = [[] for _ in self.names]
        for edge, (left, right) in enumerate(zip(self.left, self.right)):
            if tree_edges[edge]:
                links[left].append((right, edge, 1))
                links[right].append((left, edge, -1))
        seen, queue, tree = {root}, deque([root]), []
        while queue:
            parent = queue.popleft()
            for child, edge, sign in links[parent]:
                if child not in seen:
                    seen.add(child)
                    queue.append(child)
                    tree.append((parent, child, edge, sign))
        if len(seen) != len(self.names):
            raise ValueError("Disconnected HAMSTER equipment in the minilite domain")
        return tree

    def faces(self, main, scs, storage, release_node, released, core_flow=None, *, fixed_pump=False):
        flow = self.main_route * main + self.scs_route * scs
        if core_flow is not None:
            flow[self.core_edges] = core_flow[self.core_edge_channel[self.core_edges]]
        demand = storage.copy()
        demand[release_node] += released
        # When momentum sets the MLSV flow, inventory redistribution must
        # travel along the other faces of the loop, including the SG inlet.
        for parent, child, edge, sign in (self.pump_flow_tree if fixed_pump else self.tree):
            flow[edge] += sign * demand[child]
            demand[parent] += demand[child]
        return flow, 0.0 if self.closed else main - demand[self.outlet]

    def cell_flow(self, faces, main, boundary_out):
        """Throughflow for heat transfer, from adjacent face mass-flux magnitudes."""
        upstream = np.bincount(self.right, weights=np.maximum(faces, 0), minlength=len(self.names))
        upstream += np.bincount(self.left, weights=np.maximum(-faces, 0), minlength=len(self.names))
        downstream = np.bincount(self.left, weights=np.maximum(faces, 0), minlength=len(self.names))
        downstream += np.bincount(self.right, weights=np.maximum(-faces, 0), minlength=len(self.names))
        if not self.closed:
            upstream[self.inlet] += main
            upstream[self.outlet] += max(0.0, -boundary_out)
            downstream[self.outlet] += max(0.0, boundary_out)
        return (upstream + downstream) / 2

    def transport(self, heat, faces, main, outlet, slope, intercept, h_in, release_node, released):
        upstream = np.where(faces >= 0, self.left, self.right)
        downstream = np.where(faces >= 0, self.right, self.left)
        flow = abs(faces)
        np.add.at(heat.matrix, (upstream, upstream), flow * slope[upstream])
        np.add.at(heat.matrix, (downstream, upstream), -flow * slope[upstream])
        np.add.at(heat.rhs, upstream, -flow * intercept[upstream])
        np.add.at(heat.rhs, downstream, flow * intercept[upstream])
        heat.matrix[release_node, release_node] += released * slope[release_node]
        heat.rhs[release_node] -= released * intercept[release_node]
        if not self.closed:
            heat.rhs[self.inlet] += main * h_in
            heat.matrix[self.outlet, self.outlet] += max(0.0, outlet) * slope[self.outlet]
            heat.rhs[self.outlet] += max(0.0, -outlet) * h_in - max(0.0, outlet) * intercept[self.outlet]

    def friction_cells_Pa(self, flow, density, viscosity, scs=0.0):
        i = self.friction_cells
        flows = flow * self.main_share[i] + scs * self.scs_share[i]
        drop = friction_dp(flows, density[i], viscosity[i], self.length[i],
                           self.diameter[i], self.area[i], roughness=self.roughness, phi_s=self.phi[i])
        return i, drop * self.main_share[i]

    def calibrate_losses(self, density, viscosity):
        """Fit residual local losses to the source's PSID segment targets at rated flow."""
        friction = np.zeros(len(self.names))
        i, rated_loss = self.friction_cells_Pa(self.rated_flow, density, viscosity)
        friction[i] = rated_loss
        # Plenums and exits share the adjoining pipe's flow area when a form-loss
        # reference area is unavailable. Their mass and geometry stay separate.
        self.loss_calibration = {}
        self.loss_sections = {}
        nodes, coeffs, shared = [], [], []
        for name, segment in self.loss_cards.items():
            j = self.cells.get(node_id(segment["ref"]))
            if j is None:
                continue
            keys = [node_id(n) for n in np.atleast_1d(segment.get("cells", ())).tolist()]
            nodes_for_loss = [path for key in keys for path in (
                self.geometry.bypass_paths if key == self.geometry.channels["bypass"] and self.geometry.bypass_paths
                else (key,))]
            indices = [idx for key in nodes_for_loss if key in self.cells for idx in self.cells[key]]
            wall_loss = float(friction[indices].sum())
            target = number(segment, "dp")
            remainder = max(0.0, target - wall_loss)
            ref = j[-1]
            coefficient = remainder * density[ref] / self.rated_flow**2
            nodes.append(ref)
            coeffs.append(coefficient)
            shared.append(bool(segment.get("shared_scs", False)))
            self.loss_sections[name] = (ref, coefficient)
            self.loss_calibration[name] = dict(target_Pa=target, friction_Pa=wall_loss, form_Pa=remainder)
        self.loss_nodes = np.array(nodes, dtype=int)
        self.loss_coeff = np.asarray(coeffs)
        self.loss_shared = np.asarray(shared, dtype=bool)

    def loss(self, flow, density, viscosity, scs=0.0):
        _, pipe_loss = self.friction_cells_Pa(flow, density, viscosity, scs)
        section_flow = flow + scs * self.loss_shared
        form = np.sum(section_flow * abs(section_flow) * self.loss_coeff / density[self.loss_nodes])
        return float(pipe_loss.sum()), float(form)

    def buoyancy(self, density):
        local = self.main_share * density * self.dz
        z_ends = self.z_in[self.right] - self.z_out[self.left]
        junction = self.main_route * z_ends * (density[self.left] + density[self.right]) / 2
        return float(-GRAVITY * (local.sum() + junction.sum()))

    def momentum(self, old, dt, driving_head, density, viscosity, check_valve, *, valve_drag=0., pump_slope=0., scs=0.):
        """Freeze each path resistance at its previous flow, as in MiniLite."""
        i = self.friction_cells
        share = self.main_share[i]
        branch = scs * self.scs_share[i]
        reference = np.maximum(abs(old * share + branch), 1e-12)
        resistance = friction_dp(reference, density[i], viscosity[i], self.length[i],
                                 self.diameter[i], self.area[i], roughness=self.roughness,
                                 phi_s=self.phi[i]) / reference
        local = self.loss_coeff * abs(old + scs * self.loss_shared) / density[self.loss_nodes]
        drag = (resistance * share**2).sum() + local.sum() + valve_drag * abs(old)
        offset = (resistance * share * branch).sum() + (local * scs * self.loss_shared).sum()
        inertia = self.inertia / dt
        flow = (inertia * old + driving_head - offset) / (inertia + drag - pump_slope)
        return max(0., flow) if check_valve else flow

    def reynolds(self, cell_flow, viscosity):
        result = np.zeros(len(self.names))
        i = np.flatnonzero(self.diameter > 0)
        result[i] = reynolds(cell_flow[i], self.diameter[i], self.area[i], viscosity[i])
        return result


class NodalPressure:
    """Recover the prescribed-flow primary loop's local pressures from face momentum."""

    def __init__(self, deck, loop):
        self.loop = loop
        self.reference = node_id(deck.one("plant")["pressure_ref_node"])
        reference_cell, = loop.cells[self.reference]
        if loop.diameter[reference_cell] > 0:
            raise ValueError("The nodal pressure reference must be a plenum")
        self.reference_cell = reference_cell
        self.ends = ends = np.stack((loop.left, loop.right))
        self.pipe = loop.diameter[ends] > 0
        self.area = np.where(self.pipe, loop.area[ends], 1.0)
        self.diameter = np.where(self.pipe, loop.diameter[ends], 1.0)
        self.length = np.where(self.pipe, loop.length[ends] / 2, 0.0)
        self.phi = loop.phi[ends]
        self.dz = np.stack((loop.z_out[loop.left] - loop.z[loop.left],
                            loop.z[loop.right] - loop.z_in[loop.right]))
        self.epsilon = np.maximum(loop.rated_flow * loop.main_route * 1e-4, 1e-6)

        self.inlet_face = ~self.pipe[0] & self.pipe[1]
        self.outlet_face = self.pipe[0] & ~self.pipe[1]
        self.internal_face = self.pipe[0] & self.pipe[1]
        self.k_forward = 0.5 * self.inlet_face + self.outlet_face
        self.k_reverse = self.inlet_face + 0.5 * self.outlet_face
        connections = {name: edge for name, _, _, _, edge in loop.active_connections}
        for name, card in deck.cards["junction"].items():
            if name in connections:
                edge = connections[name]
                extra = float(card.get("K_form", 0.0))
                self.k_forward[edge] += extra
                self.k_reverse[edge] += extra
        if not np.all(np.isfinite(self.k_forward)) or np.any(self.k_forward < 0) or np.any(self.k_reverse < 0):
            raise ValueError("Nodal junction loss coefficients must be finite and nonnegative")

        self.pump_edge = connections[loop.geometry.pump_junction]
        self.core_paths = tuple(np.flatnonzero(loop.core_edge_channel == i) for i in range(len(loop.core_cells)))
        self.bypass_fraction = loop.shares.get(loop.geometry.channels["bypass"])
        tree_edges = loop.main_route > 0
        tree_edges[self.pump_edge] = False
        tree_edges[loop.core_exit_edges & (loop.core_edge_channel != 0)] = False
        self.tree = loop.spanning_tree(reference_cell, tree_edges)

    def terms(self, edges, flow, density, viscosity):
        rho = density[self.ends[:, edges]]
        mu = viscosity[self.ends[:, edges]]
        a = self.area[:, edges]
        m = np.asarray(flow, dtype=float)
        dynamic = 0.5 * m**2 / (rho * a**2)
        acc = self.inlet_face[edges] * dynamic[1] - self.outlet_face[edges] * dynamic[0]
        mean_area = (a[0] + a[1]) / 2
        mean_density = (rho[0] + rho[1]) / 2
        acc += self.internal_face[edges] * (
            (m / mean_area)**2 * (1 / rho[1] - 1 / rho[0])
            + 0.5 * m**2 / mean_density * (1 / a[1]**2 - 1 / a[0]**2))
        eps = self.epsilon[edges]
        direction = (1 + np.tanh(m / eps)) / 2
        k = direction * self.k_forward[edges] + (1 - direction) * self.k_reverse[edges]
        form = k * 0.5 * m * np.hypot(m, eps) / np.where(self.pipe[1, edges], rho[1] * a[1]**2, rho[0] * a[0]**2)
        friction = friction_dp(m, rho, mu, self.length[:, edges], self.diameter[:, edges], a,
                               roughness=self.loop.roughness, phi_s=self.phi[:, edges]).sum(axis=0)
        gravity = GRAVITY * (rho * self.dz[:, edges]).sum(axis=0)
        return friction, form, gravity, acc

    def channel_flow(self, flow, density, viscosity, previous=None):
        """Solve the two heated paths at equal plenum drop while fixing the Type-I bypass share."""
        bypass = flow * self.bypass_fraction
        heated = flow - bypass
        average_edges, hot_edges, _ = self.core_paths

        if previous is not None:
            # Freeze the local loss slopes for the two paths at the old flow.
            drops, slopes = [], []
            for edges, old in zip((average_edges, hot_edges), previous[:2], strict=True):
                delta = 1e-5 * max(1., abs(old))
                drop = np.sum(self.terms(edges, old, density, viscosity))
                shifted = np.sum(self.terms(edges, old + delta, density, viscosity))
                drops.append(drop)
                slopes.append((shifted - drop) / delta)
            hot = (drops[0] - drops[1] + slopes[0] * (heated - previous[0])
                   + slopes[1] * previous[1]) / sum(slopes)
            return np.array([heated - hot, hot, bypass])

        def difference(hot_flow):
            mean_drop = np.sum(self.terms(average_edges, heated - hot_flow, density, viscosity))
            hot_drop = np.sum(self.terms(hot_edges, hot_flow, density, viscosity))
            return mean_drop - hot_drop

        extent = max(abs(flow), self.loop.rated_flow)
        hot = brentq(difference, min(0.0, heated) - extent, max(0.0, heated) + extent, xtol=1e-10)
        return np.array([heated - hot, hot, bypass])

    def pressures(self, p_ref, faces, density, viscosity, core_cell_drop=None):
        loop = self.loop
        drop = np.sum(self.terms(np.arange(len(loop.left)), faces, density, viscosity), axis=0)
        if core_cell_drop is not None:
            # Put half the parallel momentum balance on each face of each cell.
            half = np.zeros(len(loop.names))
            half[loop.core_cells] = core_cell_drop / 2
            drop[loop.core_edges] = (half[loop.left] + half[loop.right])[loop.core_edges]
        pressure = np.empty(len(loop.names))
        pressure[self.reference_cell] = p_ref
        for parent, child, edge, sign in self.tree:
            pressure[child] = pressure[parent] - sign * drop[edge]
        a, b = self.ends[:, self.pump_edge]
        inlet = pressure[a] + density[a] * GRAVITY * (loop.z[a] - loop.z_out[a])
        outlet = pressure[b] + density[b] * GRAVITY * (loop.z[b] - loop.z_in[b])
        return pressure, float(inlet), float(outlet)


class ParallelCore:
    """One momentum balance per path and a common plenum pressure difference."""

    def __init__(self, loop, density, viscosity, *, recover_pressure=False):
        cells = loop.core_cells
        self.area, self.diameter, self.length = loop.area[cells], loop.diameter[cells], loop.length[cells]
        self.dz, self.phi = loop.dz[cells], loop.phi[cells]
        self.inertance = (self.length / self.area).sum(axis=1)
        self.roughness = loop.roughness
        self.rated = loop.rated_core_flow
        self.cells = cells
        rho, mu = density[cells], viscosity[cells]
        gravity = GRAVITY * (rho * self.dz).sum(axis=1)
        base = self.friction(self.rated, rho, mu) + gravity
        target = number(loop.loss_cards["core"], "dp") + np.average(gravity, weights=self.rated)
        self.rated_head = max(target, float(base.max()))
        if loop.rated_plenum_drop is not None:
            self.rated_head = loop.rated_plenum_drop
            if max(base) > self.rated_head + 1e-4:
                raise ValueError("Rated vessel split requires a negative local pressure loss")
        self.loss_coeff = np.maximum(0., self.rated_head - base) * rho[:, -1] / self.rated**2
        self.cell_drop = None
        if recover_pressure:
            self.cell_drop = self.cell_friction(self.rated, rho, mu) + GRAVITY * rho * self.dz
            self.cell_drop[:, -1] += self.loss_coeff * self.rated**2 / rho[:, -1]

    def friction(self, flow, rho, mu):
        return self.cell_friction(flow, rho, mu).sum(axis=1)

    def cell_friction(self, flow, rho, mu):
        return friction_dp(flow[:, None], rho, mu, self.length, self.diameter, self.area,
                           roughness=self.roughness, phi_s=self.phi)

    def advance(self, old, total, dt, density, viscosity):
        rho, mu = density[self.cells], viscosity[self.cells]
        inertia = self.inertance / dt
        gravity = GRAVITY * (rho * self.dz).sum(axis=1)
        reference = np.maximum(abs(old), 1e-12)
        wall = self.cell_friction(reference, rho, mu)
        resistance = wall.sum(axis=1) / reference + self.loss_coeff * abs(old) / rho[:, -1]
        mobility = 1 / (inertia + resistance)
        free_flow = mobility * (inertia * old - gravity)
        head = (total - free_flow.sum()) / mobility.sum()
        flow = free_flow + mobility * head
        if self.cell_drop is not None:
            self.cell_drop = (wall * (flow / reference)[:, None] + GRAVITY * rho * self.dz
                              + self.length / self.area * ((flow - old) / dt)[:, None])
            self.cell_drop[:, -1] += self.loss_coeff * abs(old) * flow / rho[:, -1]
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
        self.full_open = number(card, "full_Pa", default=500.0, minimum=self.crack, strict=True)
        if self.leakage > 1.0:
            raise ValueError("Valve leakage area fraction must be no greater than one")

    def target(self, head):
        x = np.clip((head - self.crack) / (self.full_open - self.crack), 0.0, 1.0)
        return float(x * x * (3 - 2 * x))

    def advance(self, old, target, dt):
        return float(old + np.clip(target - old, -dt / self.close_time, dt / self.open_time))

    def resistance(self, opening, density):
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
        self.c0, self.c1, self.c2 = card["head_curve"]
        self.b0, self.b1, self.b2 = card["torque_curve"]
        if (not np.isfinite([self.c0, self.c1, self.c2, self.b0, self.b1, self.b2]).all()
                or self.c2 < 0 or self.c0 + self.c1 <= self.c2):
            raise ValueError("Invalid circulator head or torque curve")
        self.flow, self.power = flow, power

    def head(self, flow, speed, rho_ratio, rated_head):
        # The performance map uses inlet volume flow Q/Q_r, not mass flow.
        q = flow / (self.flow * rho_ratio)
        return rated_head * rho_ratio * (self.c0 * speed**2 + self.c1 * speed * q - self.c2 * q * abs(q))

    def torque(self, flow, speed, rho_ratio):
        q = max(flow / (self.flow * rho_ratio), 0.0)
        return max(0.0, rho_ratio * self.power / self.omega *
                   (self.b0 * speed**2 + self.b1 * speed * q + self.b2 * q**2))

    def coastdown(self, old, flow, rho_ratio, dt):
        if old <= 0.:
            return 0.
        drag = self.torque(flow, old, rho_ratio) / old
        return old / (1 + dt * drag / (self.inertia * self.omega))

    def coastdown_power(self, old, speed, dt):
        """Step-average shaft power from the decrease in rotor kinetic energy."""
        return 0.5 * self.inertia * self.omega**2 * (old - speed) * (old + speed) / dt


def blowdown(mass, pressure_per_kg, gas, temperature, area, back_pressure, dt):
    """Implicit scalar inventory update with frozen gas temperature."""
    lower = back_pressure / pressure_per_kg
    if area == 0 or lower >= mass:
        return mass
    rate = area * gas.mass_flux(mass * pressure_per_kg, temperature, back_pressure)
    # Freeze the outflow coefficient on the inventory above back pressure.
    excess = mass - lower
    return lower + excess / (1 + dt * rate / excess)

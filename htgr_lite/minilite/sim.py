"""Advance power, inventory and momentum, then solve the implicit heat block."""

from bisect import bisect_right
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from scipy.optimize import NoConvergence, anderson, brentq

from .core import Core, Heat, SolidProperties, SolidStorage, SteamGenerator, WaterCooler, heat_capacity_secant, structures
from .deck import DEFAULT_DECK, Deck, grid, node_id, number
from .loop import (Air, CellPressure, CellPressureConvergenceError, Circulator, Geometry, GRAVITY, Helium,
                   HydraulicState, Loop, NodalPressure, ParallelCore, Valve, blowdown, friction_dp)


RELIEF_OPEN_MAX_STEP_S = 0.1


@dataclass(frozen=True)
class Step:
    flow: float
    scs: float
    power: float
    pump: float
    mass: float
    release: float = 0.0
    isolated: bool = False
    core_flow: np.ndarray | None = None
    speed: float = 1.0
    mlsv_opening: float = 1.0
    slsv_opening: float = 0.0
    pump_head: float | None = None
    scs_pump_heat: float = 0.0
    hydraulic: HydraulicState | None = None


class Simulation:
    def __init__(self, deck=DEFAULT_DECK, case="s0", *, cell_pressure=False):
        if not isinstance(deck, Deck):
            deck = Deck(deck)
        self.case = deck.case(case)
        self.model_input_sha256 = deck.model_input_sha256(self.case)
        if self.case.get("fuel_rings"):
            deck = deck.with_fuel_rings()
        cell_pressure = cell_pressure or self.case.get("cell_pressure", False)
        if cell_pressure:
            self.case["cell_pressure"] = True
        self.name = case
        domain = self.case["domain"]
        if domain not in ("loop", "core"):
            raise ValueError("Case domain must be loop or core")
        self.closed = domain == "loop"
        plant = deck.one("plant")
        pump = deck.one("pump")
        self.geometry = Geometry(deck, split_bypass=self.case.get("split_bypass", False))
        self.solid_properties = SolidProperties(self.case)
        stagnant = self.case.get("stagnant_volumes", "state")
        if stagnant not in ("state", "comparison_only"):
            raise ValueError("stagnant_volumes must be state or comparison_only")
        scs_installed = self.case.get("scs_installed", "scs" in self.case)
        if scs_installed and not self.closed:
            raise ValueError("An installed SCS requires a closed loop")
        self.loop = loop = Loop(deck, self.geometry, self.closed, scs_installed,
                                include_stagnant=stagnant == "state")
        self.rated_power = number(plant, "power_W", strict=True)
        self.rated_pump_heat = number(pump, "heat_W") if self.closed else 0.0
        self.gases = {"helium": Helium(), "air": Air()}
        self.gas = self.gases["helium"]
        self.initial_pressure = number(self.case, "pressure_Pa", default=plant["pressure_Pa"], strict=True)
        self.duration = number(self.case, "end_s", default=0.0)
        self.grid = grid(self.case)
        self.inventory_tolerance = number(self.case, "inventory_pressure_spread", default=0.)
        self.signals = {}
        for target in ("power", "flow", "pressure", "shutdown", "break", "scs"):
            if target in self.case:
                signal = deck.signals[self.case[target]]
                if min(signal.values) < 0 or (target == "pressure" and min(signal.values) == 0):
                    raise ValueError(f"Invalid {target} signal values")
                self.signals[target] = signal
        self.trip = number(self.case, "trip_s", default=-1.0, minimum=-1.0)
        self.scram = number(self.case, "scram_s", default=-1.0, minimum=-1.0)
        self.sg_isolation = number(self.case, "isolate_s", default=-1.0, minimum=-1.0)
        self.scs_start = number(self.case, "scs_start_s", default=-1.0, minimum=-1.0)
        self.scs_stop = number(self.case, "scs_stop_s", default=-1.0, minimum=-1.0)
        self.coastdown = number(self.case, "coastdown_s", default=pump["tau"], strict=True)
        self.scram_flow = number(self.case, "scram_below_kg_s", default=0.0)
        self.scram_delay = number(self.case, "scram_delay_s", default=0.0)
        self.air_threshold = number(self.case, "air_below_Pa", default=0.0)
        self.use_relief = self.case.get("relief", False)
        self.fixed_sg = self.case.get("fixed_sg", False)
        self.check_valve = self.case.get("check_valve", False)
        self.circulator = Circulator(pump, loop.rated_flow, self.rated_pump_heat) if self.closed and "rotor_J" in pump else None
        devices = deck.cards["device"]
        self.mlsv = Valve(devices["350"]) if self.check_valve and "350" in devices else None
        self.slsv = Valve(devices["420"]) if scs_installed and "420" in devices else None
        scs_pump = devices.get("410", {})
        self.scs_rated_flow = number(scs_pump, "flow_kg_s", default=11.6, strict=True)
        self.scs_rated_heat = number(scs_pump, "heat_W", default=0.0)
        if "flow" in self.signals and self.trip >= 0:
            raise ValueError("Choose either a prescribed flow or momentum coastdown")
        if not scs_installed and ("scs" in self.signals or self.scs_start >= 0):
            raise ValueError("SCS operation requires an installed branch")
        if self.scs_stop >= 0 and not 0 <= self.scs_start < self.scs_stop:
            raise ValueError("SCS stop must be after SCS start")
        if self.air_threshold and ("break" not in self.signals or "air" not in self.gases):
            raise ValueError("Air replacement requires a break signal and an air gas card")
        if ((self.closed and "pressure" in self.signals)
                or (not self.closed and (self.trip >= 0 or self.sg_isolation >= 0 or self.scs_start >= 0
                                         or self.use_relief or {"break", "scs"} & self.signals.keys()))):
            raise ValueError("An open core prescribes pressure and flow. Break, SG, SCS and relief require a loop")
        if cell_pressure and (not self.closed or "break" in self.signals or self.air_threshold):
            raise ValueError("Cell pressure requires a closed single-species helium loop with an optional relief valve")
        self.cell_pressure = self.hydraulic_state = self.nodal_pressure = None
        if self.case.get("nodal_pressure", False) and not cell_pressure:
            if (not self.closed or self.trip >= 0 or self.check_valve or scs_installed
                    or self.case.get("fuel_rings") or self.geometry.bypass_paths or self.case.get("parallel_core", False)
                    or (stagnant == "state" and self.geometry.stagnant)):
                raise ValueError("Nodal pressure requires prescribed flow, Type-I bypass and comparison-only stagnant volumes")
            self.nodal_pressure = NodalPressure(deck, loop)
        self.events = {}
        self.relief_active = False

        solid_names, solid_mass, materials, capacities = [], [], [], []

        def solid(names, mass, material, *, constant_capacity=0.0):
            start, count = len(loop.names) + len(solid_names), len(names)
            solid_names.extend(names)
            solid_mass.extend(mass)
            materials.extend(np.broadcast_to(material, (count,)))
            capacities.extend(np.broadcast_to(constant_capacity, (count,)))
            return np.arange(start, start + count)

        self.core = Core(deck, self.geometry, loop, self.solid_properties, self.case, solid)
        self.sg = SteamGenerator(deck.one("sg"), loop, self.solid_properties, solid,
                                 model=self.case.get("sg_model", "SG-R"),
                                 retained_profile=self.case.get("sg_retained_profile", False)) if self.closed else None
        self.structures = tuple(structures(deck, loop, self.core, self.case, solid))
        self.plenum_radiation = next((part.enclosure for part in self.structures if part.enclosure is not None), None)
        # The RPV peak covers HS-07 and its sections above and below the riser span.
        self.rpv_cells = np.concatenate([self.core.vessel, *(part.cells.ravel() for part in self.structures
                                                              if part.rpv)])
        self.pump_cell = loop.cells[node_id(pump["to"])][0] if self.closed else loop.inlet
        self.main_pump_id = node_id(pump["from"])
        if self.closed:
            pump_return = self.geometry.junction_groups["pump_return"][-1]
            self.main_return_cell = loop.cells[str(self.geometry.junctions[pump_return]["from"])][-1]
        release = deck.one("release")
        release_node = self.case.get("break_node", release["node"])
        self.release_cell = loop.cells[node_id(release_node)][0] if self.closed else loop.outlet
        self.release_cd = number(self.case, "break_cd", default=release["cd"], strict=True)
        self.release_back = number(self.case, "break_back_Pa", default=release["back_Pa"], strict=True)
        self.relief_back = number(release, "relief_back_Pa", strict=True)
        self.relief_close = number(release, "close_Pa", minimum=self.relief_back, strict=True)
        self.relief_open = number(release, "open_Pa", minimum=self.relief_close, strict=True)
        flux = self.gas.mass_flux(self.relief_open, number(release, "ref_K", strict=True), self.relief_back)
        self.relief_area = number(release, "rated_kg_s", strict=True) / flux
        if self.release_cd > 1 or (self.air_threshold and self.air_threshold <= self.release_back):
            raise ValueError("Invalid discharge coefficient or air replacement pressure")
        if self.use_relief and "break" in self.signals:
            raise ValueError("Select a break or relief discharge path for each case")
        scs = deck.one("scs")
        self.scs_cooler = WaterCooler(scs, loop) if "UA_W_K" in scs and scs_installed else None
        self.scs_sink = number(scs, "water_K", strict=True)
        self.scs_water_cp = number(scs, "water_kg_s") * number(scs, "water_cp", strict=True)
        self.scs_efficiency = number(scs, "effectiveness", default=0.8, strict=True)
        if self.scs_efficiency >= 1:
            raise ValueError("SCS effectiveness must be below one")

        self.size = len(loop.names) + len(solid_names)
        self.state_names = tuple("T_K." + name for name in (*loop.names, *solid_names))
        self.solid_materials = tuple(materials)
        self.gas_cells = slice(0, len(loop.names))
        self.solid_cells = slice(len(loop.names), self.size)
        self.solid_storage = SolidStorage(self.solid_properties, solid_mass, materials, capacities)
        self.diagonal = np.arange(self.size)
        self.temperature = np.full(self.size, loop.inlet_temperature)
        self.stagnant_T = number(plant, "stagnant_K", strict=True)
        self.stagnant_cells = np.array([loop.cells[node][0] for node in self.geometry.stagnant
                                        if node in loop.cells], dtype=int)
        self.stagnant_comparison_volume = sum(self.geometry.cells[node]["volume"].sum()
                                              for node in self.geometry.stagnant if node not in loop.cells)
        self.stagnant_edges = np.flatnonzero(np.isin(loop.right, self.stagnant_cells))
        self.temperature[self.stagnant_cells] = self.stagnant_T
        self.core_feeds = loop.core_feed_edges
        self.t = 0.0
        self.flow = loop.rated_flow
        self.pressure = self.initial_pressure
        self._steady()
        fluid = self._fluid()
        loop.calibrate_losses(fluid["rho"], fluid["mu"])
        # The deck books the fully-open MLSV loss in the local inlet section.
        # Its form drop acts on the flap but is already in the momentum balance.
        section = devices["350"].get("open_loss_section") if self.mlsv else None
        self.mlsv_open_form = loop.loss_sections[section][1] if section else 0.
        if cell_pressure:
            self.cell_pressure = CellPressure(deck, loop, fluid["rho"], fluid["mu"], self.release_cell)
            self._steady()
            self.hydraulic_state = self.last_step.hydraulic
            self.mass = float(self.hydraulic_state.mass.sum())
            self.mass_fraction = self.hydraulic_state.mass / self.mass
            fluid = self._fluid()
        else:
            self.mass_fraction = self._eos_fraction(self.temperature)
            self.mass = self.initial_pressure / self.pressure_factor()
        self.initial_mass = self.mass
        self.initial_energy = self.energy()
        self.circulator_rho = fluid["rho"][self.main_return_cell] if self.closed else None
        self.parallel_core = None
        if not self.cell_pressure and (self.geometry.bypass_paths or self.case.get("parallel_core", False)):
            self.parallel_core = ParallelCore(loop, fluid["rho"], fluid["mu"])
        self.core_flow = self.last_step.core_flow if self.nodal_pressure else loop.rated_core_flow.copy()
        if self.cell_pressure:
            pump_in, pump_out = self.cell_pressure.device_ports(
                self.hydraulic_state, fluid["rho"], fluid["mu"], self.cell_pressure.main_edge)
            self.rated_head = pump_out - pump_in
        elif self.nodal_pressure:
            _, pump_in, pump_out = self.nodal_pressure.pressures(self.pressure, self.face_flow, fluid["rho"], fluid["mu"])
            self.rated_head = pump_out - pump_in
        else:
            self.rated_head = sum(loop.loss(self.flow, fluid["rho"], fluid["mu"])) - loop.buoyancy(fluid["rho"])
        self.net_mass = self.net_energy = self.vented = 0.0
        self.replacement_mass = self.replacement_energy = 0.0
        self.max_cell_mass_error = self.max_step_energy_error = 0.0
        self.max_face_momentum_error = (self.hydraulic_state.momentum_error if self.hydraulic_state is not None else 0.)
        self.step_limit = np.inf
        self.step_retries = 0
        self.min_dt = np.inf
        self.max_dt = 0.
        self.last_dt = None
        self.coupled_history = []
        self.steps = 0
        self.peaks = {}
        self.fluid_ranges = {}
        self._handle_events()
        self._record()

    def pressure_factor(self):
        """Circuit pressure per kg of a uniform-pressure ideal gas, p = M R / sum(V_i / T_i)."""
        return self._pressure_factor(self.temperature)

    def _pressure_factor(self, temperature):
        return self.gas.r / float(np.sum(self.loop.volume / temperature[self.gas_cells]))

    def _eos_fraction(self, temperature):
        """Cell shares of the gas inventory at one pressure, m_i proportional to V_i / T_i."""
        shares = self.loop.volume / temperature[self.gas_cells]
        return shares / shares.sum()

    def energy(self):
        gas_temperature = self.temperature[self.gas_cells]
        u = self.gas.enthalpy(self.pressure, gas_temperature) - self.gas.r * gas_temperature
        return float(self.mass * (self.mass_fraction @ u) + self.solid_storage.energy(
            self.temperature[self.solid_cells]).sum())

    def _fluid(self):
        return self.gas.state(self._gas_pressures(), self.temperature[self.gas_cells])

    def _gas_pressures(self):
        return self.hydraulic_state.pressure if self.hydraulic_state is not None else self.pressure

    def _relief_pressure(self):
        return (float(self.hydraulic_state.pressure[self.release_cell]) if self.hydraulic_state is not None
                else self.pressure)

    def _assemble(self, step, storage, state):
        loop = self.loop
        heat = Heat(self.size)
        if step.hydraulic is None:
            fixed_pump = self.mlsv is not None and 0 <= self.trip <= self.t
            faces, boundary_out = loop.faces(step.flow, step.scs, storage, self.release_cell, step.release,
                                             step.core_flow, fixed_pump=fixed_pump)
            pressure = self.pressure
        else:
            faces, boundary_out = step.hydraulic.faces, 0.
            pressure = step.hydraulic.pressure
        cell_flow = loop.cell_flow(faces, step.flow, boundary_out)
        if self.closed:
            heat.rhs[self.pump_cell] += step.pump
            self.sg.add_heat(heat, abs(step.flow) / loop.rated_flow, step.isolated, self.fixed_sg)
        old = self.temperature
        water_ua = None
        if self.geometry.scs_node in loop.cells:
            cells = loop.cells[self.geometry.scs_node]
            area = self.geometry.scs_area
            parent = loop.outlet
            ua = state["k"][parent] * loop.area[cells[0]] / loop.length[cells[0]]
            heat.link(parent, cells[0], ua)
            heat.link(cells[:-1], cells[1:], ua)
            heat.rhs[loop.inlet] += step.scs_pump_heat
            if self.scs_cooler:
                water_ua = self.scs_cooler.add_heat(heat, step.scs)
            elif step.scs > 0:
                gas_capacity = step.scs * float(state["cp"][cells].mean())
                effective = self.scs_efficiency * min(1.0, self.scs_water_cp / gas_capacity)
                if effective > 0:
                    ua = gas_capacity * ((1 - effective) ** (-1 / len(cells)) - 1)
                    h = self.core.convection.coefficient(state, cell_flow, cells,
                                                         np.full(len(cells), self.scs_sink))
                    film = h * area * loop.length[cells] / loop.length[cells].sum()
                    heat.sink(cells, 1 / (1 / ua + 1 / film), self.scs_sink, "scs")
        exchanged = self.core.add_heat(heat, old, step.power, state, cell_flow, self.gas, pressure)
        for structure in self.structures:
            structure.add_heat(heat, old, state, cell_flow, self.gas, pressure)
        return heat, faces, boundary_out, cell_flow, exchanged, water_ua

    def _transport(self, heat, step, faces, bound_out, slope, intercept):
        h_in = self.gas.enthalpy(self.pressure, self.loop.inlet_temperature)
        self.loop.transport(heat, faces, step.flow, bound_out, slope, intercept, h_in,
                            self.release_cell, step.release)

    def _solve_heat(self, heat):
        # Eliminate the fixed-temperature columns before equilibrating the
        # energy rows. Their unit diagonals can otherwise be poor pivots.
        cells = self.stagnant_cells
        heat.rhs -= heat.matrix[:, cells].sum(axis=1) * self.stagnant_T
        heat.matrix[:, cells] = 0.0
        heat.matrix[cells, :] = 0.0
        heat.matrix[cells, cells] = 1.0
        heat.rhs[cells] = self.stagnant_T
        diagonal = heat.matrix.diagonal()
        if np.any(diagonal <= 0) or not np.all(np.isfinite(diagonal)):
            raise FloatingPointError("Invalid diagonal in the heat balance")
        return np.linalg.solve(heat.matrix / diagonal[:, None], heat.rhs / diagonal)

    def _rates(self, step, assembled):
        heat, faces, bound_out, cell_flow, exchanged, water_ua = assembled
        self.face_flow = faces
        self.last_step = step
        self.cell_flow = cell_flow
        removed = heat.removals(self.temperature)
        scs_removed = removed.get("scs", 0.0)
        self.scs_water_out = ()
        if self.scs_cooler:
            self.scs_water_out = self.scs_cooler.outlets(self.temperature, water_ua)
            scs_removed = self.scs_cooler.capacity * (self.scs_water_out[0] - self.scs_cooler.inlet)
        t_out = self.temperature[self.loop.outlet] if bound_out >= 0 else self.loop.inlet_temperature
        boundary_heat = 0.0 if self.closed else (
            step.flow * self.gas.enthalpy(self.pressure, self.loop.inlet_temperature)
            - bound_out * self.gas.enthalpy(self.pressure, t_out))
        breathing = faces[self.stagnant_edges]
        t_neighbour = self.temperature[self.loop.left[self.stagnant_edges]]
        h_up = self.gas.enthalpy(self.pressure, np.where(breathing >= 0, t_neighbour, self.stagnant_T))
        u_stagnant = self.gas.enthalpy(self.pressure, self.stagnant_T) - self.gas.r * self.stagnant_T
        wall_heat = float(np.sum(breathing * (u_stagnant - h_up)))
        air_capacity = exchanged["rccs_air_capacity"]
        exchanged = {k: v for k, v in exchanged.items() if k != "rccs_air_capacity"}
        if self.core.rccs_air:
            exchanged["rccs_air_out_K"] = self.core.ambient + (removed["rccs"] / air_capacity if air_capacity else 0.0)
        self.rates = dict(power_W=step.power, pump_W=step.pump, scs_pump_W=step.scs_pump_heat,
                          sg_W=removed.get("sg", 0.0), rccs_W=removed["rccs"], scs_W=scs_removed,
                          vent_W=step.release * self.gas.enthalpy(self.pressure, self.temperature[self.release_cell]),
                          boundary_W=boundary_heat, stagnant_wall_W=wall_heat, vent_kg_s=step.release,
                          primary_flow_kg_s=step.flow, core_flow_kg_s=float(faces[self.core_feeds].sum()),
                          scs_flow_kg_s=step.scs, **exchanged)

    def _steady(self):
        """Balance heat at the rated point and match the SG outlet temperature."""
        step = Step(self.flow, 0.0, self.rated_power, self.rated_pump_heat, 0.0)
        storage = np.zeros(len(self.loop.names))
        pressure = np.full(len(storage), self.pressure) if self.cell_pressure else self.pressure
        faces = self.flow * self.loop.main_route if self.cell_pressure else None
        for _ in range(140):
            temperature = self.temperature[self.gas_cells]
            if self.cell_pressure:
                hydraulic = self.cell_pressure.solve(self.gas, temperature, pressure, faces, main_flow=self.flow,
                                                     reference_pressure=self.initial_pressure)
                pressure, faces = hydraulic.pressure, hydraulic.faces
                step = replace(step, hydraulic=hydraulic)
            state = self.gas.state(pressure, temperature)
            if self.nodal_pressure:
                flow = self.nodal_pressure.channel_flow(self.flow, state["rho"], state["mu"])
                step = replace(step, core_flow=flow)
            assembled = self._assemble(step, storage, state)
            heat, faces, out = assembled[:3]
            self._transport(heat, step, faces, out, state["cp"], np.zeros(len(storage)))
            updated = self._solve_heat(heat)
            change = np.max(abs(updated - self.temperature))
            self.temperature = (self.temperature + updated) / 2
            if self.sg:
                calibrated = self.sg.calibrated_u(self.flow * state["cp"][self.sg.inlet], updated[self.sg.inlet])
                if abs(calibrated / self.sg.overall_u - 1) > 1e-10:
                    self.sg.overall_u = (self.sg.overall_u + calibrated) / 2
                    continue
            if change < 1e-7:
                self.temperature = updated
                self._rates(step, assembled)
                return
        raise ValueError("Rated thermal balance failed to converge")

    def _input(self, name, end, default, *, origin=0.0):
        signal = self.signals.get(name)
        return default if signal is None else signal.at(end - origin, start=self.t - origin)

    def _vent(self, end, factor, dt):
        release_area, back = self._input("break", end, 0.0) * self.release_cd, self.release_back
        if self.relief_active:
            release_area, back = self.relief_area, self.relief_back
        if self.gas.name != "helium":
            release_area = 0.0
        return blowdown(self.mass, factor, self.gas, self.temperature[self.release_cell], release_area, back, dt)

    def _step_inputs(self, end, dt, pressure_factor):
        power_fraction = self._input("power", end, 1.0)
        if 0 <= self.scram <= self.t:
            power_fraction = self._input("shutdown", end, 1.0, origin=self.scram)
        flow = self._input("flow", end, 1.0) * self.loop.rated_flow
        speed = 1.0
        head = None
        mlsv_opening = self.last_step.mlsv_opening
        state = self._fluid()
        density, mu = state["rho"], state["mu"]
        ratio = abs(flow) / self.loop.rated_flow
        pump = self.rated_pump_heat * (ratio**3 if self.sg and self.sg.model == "SG-0" else ratio)
        scs_open = 0 <= self.scs_start <= self.t and (self.scs_stop < 0 or self.t < self.scs_stop)
        scs = self._input("scs", end, 0.0) if scs_open else 0.0
        if 0 <= self.trip <= self.t:
            flow, speed, head, pump, mlsv_opening = self._coastdown(end, dt, density, mu, scs)
        elif self.closed and not (self.nodal_pressure or self.cell_pressure):
            head = (sum(self.loop.loss(flow, density, mu)) - self.loop.buoyancy(density)
                    + self.loop.inertia * (flow - self.flow) / dt)
        slsv_opening = self.slsv.advance(self.last_step.slsv_opening, float(scs_open), dt) if self.slsv else 0.0
        scs_heat = self.scs_rated_heat * (scs / self.scs_rated_flow)**3
        core_flow = None
        if self.nodal_pressure:
            core_flow = self.nodal_pressure.channel_flow(flow, density, mu)
        elif self.parallel_core:
            core_flow = self.parallel_core.advance(self.core_flow, flow + scs, dt, density, mu)
        if self.cell_pressure:
            mass, release = self.mass, 0.
        elif self.closed:
            mass = self._vent(end, pressure_factor, dt)
            release = (self.mass - mass) / dt
        else:
            mass = self._input("pressure", end, self.initial_pressure) / pressure_factor
            release = 0.0
        return Step(flow, scs, self.rated_power * power_fraction, pump, mass, release=release,
                    isolated=0 <= self.sg_isolation <= self.t, core_flow=core_flow, speed=speed,
                    mlsv_opening=mlsv_opening, slsv_opening=slsv_opening, pump_head=head, scs_pump_heat=scs_heat)

    def _coastdown(self, end, dt, density, viscosity, scs):
        loop = self.loop
        buoyancy = loop.buoyancy(density)
        if self.circulator is None or self.case.get("coastdown_s") is not None:
            speed = 1 / (1 + (end - self.trip) / self.coastdown)
            head = self.rated_head * speed**2
            flow = loop.momentum(self.flow, dt, head + buoyancy, density, viscosity, self.check_valve)
            return flow, speed, head, self.rated_pump_heat * speed**2 * max(0.0, flow / loop.rated_flow), 1.0
        pump = self.circulator
        inlet_density = density[self.main_return_cell]
        rho_ratio = inlet_density / self.circulator_rho
        old_speed = self.last_step.speed
        old = self.last_step.mlsv_opening
        if self.cell_pressure:
            # The network solves rotor speed, flow and flap position together.
            return self.flow, old_speed, None, 0., old

        def drive(flow):
            speed = pump.coastdown(old_speed, flow, rho_ratio, dt)
            head = pump.head(flow, speed, rho_ratio, self.rated_head)
            if self.mlsv is None:
                return head
            opening = self.mlsv.opening_at_flow(old, dt, flow, inlet_density, self.mlsv_open_form)
            return head - self.mlsv.resistance(opening, inlet_density) * flow * abs(flow)

        buoyancy -= loop.shared_inertia * (scs - self.last_step.scs) / dt
        flow = loop.momentum(self.flow, dt, buoyancy, density, viscosity, self.check_valve and self.mlsv is None,
                             drive=drive, scs=scs)
        opening = self.mlsv.opening_at_flow(old, dt, flow, inlet_density, self.mlsv_open_form) if self.mlsv else old
        speed = pump.coastdown(old_speed, flow, rho_ratio, dt)
        power = pump.coastdown_power(old_speed, speed, dt)
        return flow, speed, pump.head(flow, speed, rho_ratio, self.rated_head), power, opening

    def _temperature_step(self, step, dt):
        # Cell masses move to the ideal-gas shares of the start-of-step
        # temperatures. The faces carry that redistribution with its enthalpy,
        # so mass and energy stay conserved; the shares lag the gas by one step.
        old_mass = self.mass_fraction * self.mass
        fraction = self._eos_fraction(self.temperature)
        if self.closed and self.inventory_tolerance and self.last_dt and dt < self.last_dt:
            # The unapplied inventory change accumulated over the previous accepted step.
            # Scale its rate to this retry or event interval so storage flux stays finite.
            fraction = self.mass_fraction + dt / self.last_dt * (fraction - self.mass_fraction)
        storage = (fraction * step.mass - old_mass) / dt
        state = self._fluid()
        assembled = self._assemble(step, storage, state)
        updated = self._energy_temperature(step, dt, fraction, old_mass, state, assembled)
        if self.closed and self.inventory_tolerance:
            local = fraction * self.gas.r * updated[self.gas_cells] / self.loop.volume
            if np.ptp(local) > self.inventory_tolerance * self._pressure_factor(updated):
                raise FloatingPointError("Lagged inventories exceed the uniform pressure spread tolerance")
        return updated, assembled, storage, fraction

    def _energy_temperature(self, step, dt, fraction, old_mass, state, assembled):
        base, faces, bound_out = assembled[:3]
        gas, old_gas = self.gas, self.temperature[self.gas_cells]
        old_h = gas.enthalpy(self.pressure, old_gas)
        old_solid = self.temperature[self.solid_cells]
        trial = self.temperature
        for _ in range(16):
            g, s = trial[self.gas_cells], trial[self.solid_cells]
            if gas.name == "helium":
                slope = state["cp"]
            else:
                slope = heat_capacity_secant(old_gas, g, lambda t: gas.enthalpy(self.pressure, t),
                                              lambda t: gas.cp(self.pressure, t))
            intercept = old_h - slope * old_gas
            solid_c = self.solid_storage.secant_capacity(old_solid, s)
            heat = base.copy()
            self._transport(heat, step, faces, bound_out, slope, intercept)
            capacity = np.r_[fraction * step.mass * (slope - gas.r), solid_c]
            storage_rhs = np.r_[old_mass * (old_h - gas.r * old_gas) - fraction * step.mass * intercept,
                                solid_c * old_solid]
            heat.matrix[self.diagonal, self.diagonal] += capacity / dt
            heat.rhs += storage_rhs / dt
            updated = self._solve_heat(heat)
            if not np.all(np.isfinite(updated)) or min(updated) <= 0:
                raise FloatingPointError(f"Invalid temperature at t={self.t + dt:g} s")
            change = np.max(abs(updated - trial))
            if change <= 2e-9:
                return updated
            trial = updated
        raise FloatingPointError(f"Heat capacity update failed at t={self.t + dt:g} s (temperature change {change:g} K)")

    def _coupled_step(self, step, dt):
        network, old = self.cell_pressure, self.hydraulic_state
        inlet = self.main_return_cell
        main_flow, pump_head = step.flow, None
        tripped = 0 <= self.trip <= self.t
        if tripped and (self.mlsv or not self.check_valve or step.flow != 0.):
            main_flow = None
            if self.circulator and "coastdown_s" not in self.case:
                def pump_head(flow, density):
                    ratio = density / self.circulator_rho
                    speed = self.circulator.coastdown(self.last_step.speed, flow, ratio, dt)
                    return self.circulator.head(flow, speed, ratio, self.rated_head)
            else:
                def pump_head(flow, density):
                    return step.pump_head
        valve_drop = None
        moving_valve = tripped and self.mlsv and self.circulator and "coastdown_s" not in self.case
        if self.mlsv:
            def valve_drop(flow, density):
                opening = (self.mlsv.opening_at_flow(self.last_step.mlsv_opening, dt, flow, density,
                                                     self.mlsv_open_form) if moving_valve else step.mlsv_opening)
                return self.mlsv.resistance(opening, density) * flow * abs(flow)
        release_area = self.relief_area if self.relief_active else 0.
        gas_temperature = self.temperature[self.gas_cells]
        pressure, faces = old.pressure, old.faces
        seed = gas_temperature
        if len(self.coupled_history) == 2:
            # Extrapolate only the starting guess. All three balances still
            # have to meet their original tolerances at the new time.
            (h0, older), (h1, previous) = self.coupled_history
            if dt <= 2 * min(h0, h1):
                current = (gas_temperature, pressure, faces)
                guesses = []
                for now, last, first in zip(current, previous, older, strict=True):
                    slope = (now - last) / h1
                    curvature = (slope - (last - first) / h0) / (h0 + h1)
                    guesses.append(now + dt * (slope + (dt + h1) * curvature))
                if np.min(guesses[0]) > 0 and np.min(guesses[1]) > 0:
                    seed, pressure, faces = guesses
        solution = None
        evaluated_temperature = None
        tolerance = 1e-6

        def energy_residual(target):
            nonlocal pressure, faces, solution, evaluated_temperature
            if not np.isfinite(target).all() or np.any(target <= 0.):
                raise CellPressureConvergenceError("Invalid temperature in the coupled pressure/energy iteration")
            if evaluated_temperature is not None and np.array_equal(target, evaluated_temperature):
                return solution[1][self.gas_cells] - target
            hydraulic = network.solve(self.gas, target, pressure, faces, old=old, dt=dt, main_flow=main_flow,
                                      scs_flow=step.scs, pump_head=pump_head, valve_drop=valve_drop,
                                      release_area=release_area, back_pressure=self.relief_back)
            pressure, faces = hydraulic.pressure, hydraulic.faces
            flow = float(faces[network.main_edge])
            state = self.gas.state(pressure, gas_temperature)
            pump, speed = step.pump, step.speed
            density = hydraulic.mass[inlet] / self.loop.volume[inlet]
            if tripped and self.circulator and "coastdown_s" not in self.case:
                speed = self.circulator.coastdown(self.last_step.speed, flow, density / self.circulator_rho, dt)
                pump = self.circulator.coastdown_power(self.last_step.speed, speed, dt)
            elif tripped:
                pump = self.rated_pump_heat * step.speed**2 * max(0., flow / self.loop.rated_flow)
            mass = float(hydraulic.mass.sum())
            opening = (self.mlsv.opening_at_flow(self.last_step.mlsv_opening, dt, flow, density,
                                                 self.mlsv_open_form) if moving_valve else step.mlsv_opening)
            head = pump_head(flow, density) if pump_head else step.pump_head
            current = replace(step, flow=flow, mass=mass, speed=speed, pump=pump, pump_head=head, mlsv_opening=opening,
                              release=hydraulic.release, hydraulic=hydraulic)
            fraction = hydraulic.mass / mass
            storage = (hydraulic.mass - old.mass) / dt
            assembled = self._assemble(current, storage, state)
            updated = self._energy_temperature(current, dt, fraction, old.mass, state, assembled)
            solution = current, updated, assembled, storage, fraction
            evaluated_temperature = target.copy()
            return updated[self.gas_cells] - target

        try:
            first_residual = energy_residual(seed)
        except (FloatingPointError, np.linalg.LinAlgError):
            if seed is gas_temperature:
                raise
            seed, pressure, faces = gas_temperature, old.pressure, old.faces
            first_residual = energy_residual(seed)
        if np.max(abs(first_residual)) <= tolerance:
            return solution
        try:
            target = anderson(energy_residual, seed, alpha=0.5, M=5, f_tol=tolerance,
                              maxiter=30, line_search=None)
        except NoConvergence as error:
            raise CellPressureConvergenceError(f"Cell pressure/energy coupling failed at t={self.t + dt:g} s") from error
        # Evaluate the accepted state because the nonlinear solver can make trial calls.
        energy_residual(target)
        return solution

    def _open_pressure_step(self, step, dt, target):
        # The open-core inventory is set by its pressure boundary. Rebalance only
        # this scalar if the new energy solution changes the gas temperature.
        def evaluate(mass):
            trial = replace(step, mass=mass)
            result = self._temperature_step(trial, dt)
            return mass * self._pressure_factor(result[0]) / target - 1, (trial, *result)

        residual, result = evaluate(step.mass)
        if abs(residual) < 1e-10:
            return result

        # The ideal-gas estimate is normally close. Try a few local secant
        # updates before evaluating wide brackets with unphysical trial flows.
        previous_mass, previous_residual = step.mass, residual
        candidate = step.mass / (1 + residual)
        for _ in range(5):
            if not 0.5 * step.mass < candidate < 2 * step.mass:
                break
            current_residual, current = evaluate(candidate)
            if abs(current_residual) < 1e-10:
                return current
            difference = current_residual - previous_residual
            if difference == 0:
                break
            correction = current_residual * (candidate - previous_mass) / difference
            previous_mass, previous_residual = candidate, current_residual
            candidate -= correction

        def pressure_residual(mass):
            return evaluate(mass)[0]

        multiplier = 0.5 if residual > 0 else 2.0
        other = step.mass * multiplier
        for _ in range(12):
            if residual * pressure_residual(other) <= 0:
                lower, upper = sorted((step.mass, other))
                mass = brentq(pressure_residual, lower, upper, xtol=step.mass * 1e-11)
                return evaluate(mass)[1]
            other *= multiplier
        raise FloatingPointError(f"Open-core pressure balance failed at t={self.t + dt:g} s")

    def _step_solution(self, end, pressure_factor):
        dt = end - self.t
        step = self._step_inputs(end, dt, pressure_factor)
        if self.cell_pressure:
            return self._coupled_step(step, dt)
        if self.closed:
            return step, *self._temperature_step(step, dt)
        target = self._input("pressure", end, self.initial_pressure)
        return self._open_pressure_step(step, dt, target)

    def _relief_crossing(self, end, solution, pressure_factor):
        """Locate an opening or reseating event without committing trial states."""
        threshold = self.relief_close if self.relief_active else self.relief_open
        direction = 1 if self.relief_active else -1

        def residual(candidate):
            step, temperature, *_ = candidate
            pressure = (step.hydraulic.pressure[self.release_cell] if step.hydraulic is not None
                        else step.mass * self._pressure_factor(temperature))
            return direction * (pressure - threshold)

        upper_residual = residual(solution)
        if upper_residual > 0:
            return end, solution
        # Illinois false position. A nonpositive upper residual ensures that
        # the accepted step triggers the existing valve-state update.
        lower, upper = self.t, end
        lower_weight = direction * (self._relief_pressure() - threshold)
        upper_weight = upper_residual
        moved = None
        for _ in range(60):
            if upper_residual >= -1e-8 * threshold or upper - lower <= 1e-9 * max(1.0, upper):
                break
            time = upper - upper_weight * (upper - lower) / (upper_weight - lower_weight)
            if not lower < time < upper:
                time = (lower + upper) / 2
            candidate = self._step_solution(time, pressure_factor)
            value = residual(candidate)
            if value <= 0:
                upper, upper_residual, upper_weight = time, value, value
                solution = candidate
                if moved == "upper":
                    lower_weight /= 2
                moved = "upper"
            else:
                lower, lower_weight = time, value
                if moved == "lower":
                    upper_weight /= 2
                moved = "lower"
        return upper, solution

    def step(self, end):
        """Advance to an explicitly requested step end, resolving relief events and retries."""
        if not isfinite(end - self.t) or end <= self.t:
            raise ValueError("Step end must be after current time")
        while self.t < end:
            self._advance(end)

    def _advance(self, end):
        if self.relief_active:
            # Update gas temperature and discharge during the brief venting interval.
            end = min(end, self.t + RELIEF_OPEN_MAX_STEP_S)
        pressure_factor = self.pressure_factor()
        step_limit = self.step_limit
        end = min(end, self.t + step_limit)
        while True:
            try:
                solution = self._step_solution(end, pressure_factor)
                if self.use_relief:
                    end, solution = self._relief_crossing(end, solution, pressure_factor)
                break
            except (FloatingPointError, np.linalg.LinAlgError) as error:
                step_limit = (end - self.t) / 2
                if step_limit <= np.spacing(max(1., self.t)) or self.t + step_limit <= self.t:
                    raise FloatingPointError(f"No converged representable step at t={self.t:g} s: {error}") from error
                end = self.t + step_limit
                self.step_retries += 1
        self.step_limit = step_limit * 1.5

        dt = end - self.t
        self.last_dt = dt
        self.min_dt = min(self.min_dt, dt)
        self.max_dt = max(self.max_dt, dt)
        original_energy = self.energy()
        step, updated, assembled, storage, fraction = solution
        _, faces, boundary_out, *_ = assembled
        if self.hydraulic_state is not None:
            self.coupled_history.append((dt, (self.temperature[self.gas_cells], self.hydraulic_state.pressure,
                                              self.hydraulic_state.faces)))
            self.coupled_history = self.coupled_history[-2:]
        self.temperature = updated
        self.mass_fraction = fraction
        self.hydraulic_state = step.hydraulic
        self._rates(step, assembled)
        r = self.rates
        power_balance = (r["power_W"] + r["pump_W"] + r["scs_pump_W"] + r["boundary_W"] + r["stagnant_wall_W"]
                         - r["sg_W"] - r["rccs_W"] - r["scs_W"] - r["vent_W"])
        self.t, self.flow, self.mass = float(end), step.flow, step.mass
        if step.core_flow is not None:
            self.core_flow = step.core_flow
        self.pressure = self.mass * self.pressure_factor()
        self.vented += step.release * dt
        self.net_energy += power_balance * dt
        self.net_mass += ((0.0 if self.closed else step.flow - boundary_out) - step.release) * dt
        cell_mass_error = self.loop.balance(faces) - storage
        cell_mass_error[self.release_cell] -= step.release
        if not self.closed:
            cell_mass_error[self.loop.inlet] += step.flow
            cell_mass_error[self.loop.outlet] -= boundary_out
        self.max_cell_mass_error = max(self.max_cell_mass_error, float(np.max(abs(cell_mass_error))))
        if self.hydraulic_state is not None:
            self.max_face_momentum_error = max(self.max_face_momentum_error, self.hydraulic_state.momentum_error)
        defect = self.energy() - original_energy - power_balance * dt
        self.max_step_energy_error = max(self.max_step_energy_error, abs(defect) / (self.rated_power * dt))
        self.steps += 1
        self._handle_events()
        self._record()

    def _handle_events(self):
        if self.mlsv and 0 <= self.trip <= self.t and self.last_step.mlsv_opening == 0.:
            self.events.setdefault("mlsv_closed", self.t)
        for label, time in (("trip", self.trip), ("scram", self.scram),
                            ("sg_isolated", self.sg_isolation), ("scs_enabled", self.scs_start),
                            ("scs_disabled", self.scs_stop)):
            if 0 <= time <= self.t:
                self.events.setdefault(label, time)
        if (self.scram_flow and self.scram < 0 and "low_flow" not in self.events
                and self.flow < self.scram_flow):
            self.events["low_flow"] = self.t
            self.scram = self.t + self.scram_delay
            if self.scram_delay == 0:
                self.events["scram"] = self.scram
        if self.use_relief:
            pressure = self._relief_pressure()
            if self.relief_active and pressure <= self.relief_close:
                self.relief_active = False
                self.events.setdefault("relief_closed", []).append(self.t)
            elif not self.relief_active and pressure >= self.relief_open:
                self.relief_active = True
                self.events.setdefault("relief_opened", []).append(self.t)
        if self.gas.name == "helium" and self.air_threshold and self.pressure <= self.air_threshold:
            before_energy, before_mass = self.energy(), self.mass
            self.gas = self.gases["air"]
            self.mass = self.pressure / self.pressure_factor()
            self.replacement_mass = self.mass - before_mass
            self.replacement_energy = self.energy() - before_energy
            self.events["air_replacement"] = self.t

    def observation(self):
        loop, core = self.loop, self.core
        fluid = self._fluid()
        friction, form = loop.loss(self.flow, fluid["rho"], fluid["mu"], self.last_step.scs)
        re = loop.reynolds(self.cell_flow, fluid["mu"])
        inlet = loop.upper
        local_pressure = self._gas_pressures()
        gas_in_range = (self.gas.valid_p_Pa[0] <= np.min(local_pressure)
                        and np.max(local_pressure) <= self.gas.valid_p_Pa[1]
                        and self.gas.valid_T_K[0] <= np.min(fluid["T_bulk"])
                        and np.max(fluid["T_bulk"]) <= self.gas.valid_T_K[1])
        plenum = {}
        if self.plenum_radiation is not None:
            _, radiation, surface = self.plenum_radiation.evaluate(self.temperature, fluid, self.cell_flow, self.gas)
            plenum = dict(plenum_floor_radiation_W=float(sum(radiation[:-2])),
                          plenum_roof_radiation_in_W=float(-radiation[-2]),
                          plenum_side_radiation_in_W=float(-radiation[-1]),
                          plenum_roof_hot_face_K=float(surface[-2]), plenum_side_hot_face_K=float(surface[-1]))
            if getattr(self.plenum_radiation, "floor_length", None) is not None:
                plenum["plenum_floor_convection_to_gas_W"] = float(self.plenum_radiation.floor_convection_W.sum())
        return dict(time_s=self.t, pressure_Pa=self.pressure, gas=self.gas.name,
                    inventory_kg=self.mass, vented_kg=self.vented,
                    comparison_stagnant_kg=self.stagnant_comparison_volume * self.pressure / (self.gas.r * self.stagnant_T),
                    core_inlet_K=self.temperature[loop.upper], core_outlet_K=self.temperature[loop.outlet],
                    sg_outlet_K=self.temperature[self.sg.cells[-1]] if self.sg else None,
                    vessel_K=float(np.max(self.temperature[self.rpv_cells])),
                    fuel_center_K=core.peak_fuel(self.temperature, self.gas, local_pressure),
                    gas_max_K=float(np.max(fluid["T_bulk"])), gas_min_K=float(np.min(fluid["T_bulk"])),
                    gas_in_range=bool(gas_in_range),
                    rho_core_inlet_kg_m3=fluid["rho"][inlet], cp_core_inlet_J_kgK=fluid["cp"][inlet],
                    mu_core_inlet_Pa_s=fluid["mu"][inlet], k_core_inlet_W_mK=fluid["k"][inlet],
                    **self._fuel_reynolds(re),
                    primary_friction_Pa=friction, primary_form_loss_Pa=form,
                    primary_buoyancy_Pa=loop.buoyancy(fluid["rho"]),
                    sg_isolated=0 <= self.sg_isolation <= self.t,
                    relief_open=self.relief_active, **plenum, **self.rates, **self.hydraulic_observation(fluid))

    def _fuel_reynolds(self, reynolds):
        channels = self.geometry.fuel_channels
        labels = ("average",) if "average" in channels else channels
        return {f"max_core_{label}_Re": float(np.max(reynolds[self.loop.cells[channels[label]]])) for label in labels}

    def hydraulic_observation(self, fluid):
        """Report signed junction fluxes and the solved zero-volume device port drops."""
        step, loop = self.last_step, self.loop
        out = {f"junction.{name}.kg_s": float(self.face_flow[edge])
               for name, _, _, _, edge in loop.active_connections}
        for kind, mask in (("inlet", loop.core_feed_edges), ("outlet", loop.core_exit_edges)):
            for edge in np.flatnonzero(mask):
                name = self.geometry.core_channels[loop.core_edge_channel[edge]]
                out[f"core_flow.{name}.{kind}_kg_s"] = float(self.face_flow[edge])
        if self.cell_pressure:
            out.update(self._coupled_pressure_observation(fluid))
        elif self.nodal_pressure:
            pressure, inlet, outlet = self.nodal_pressure.pressures(
                self.pressure, self.face_flow, fluid["rho"], fluid["mu"])
            out.update({f"pressure.{name}.Pa": float(value)
                        for name, value in zip(loop.names, pressure, strict=True)})
            pump_id = self.main_pump_id
            out.update({f"device.{pump_id}.inlet_Pa": inlet, f"device.{pump_id}.outlet_Pa": outlet,
                        f"device.{pump_id}.speed_ratio": step.speed})
        elif self.closed:
            rho = fluid["rho"][self.main_return_cell]
            flow = out[f"junction.{self.geometry.pump_junction}.kg_s"]
            drop = ((self.mlsv_open_form / rho + self.mlsv.resistance(step.mlsv_opening, rho)) * flow * abs(flow)
                    if self.mlsv else 0.0)
            head = step.pump_head if step.pump_head is not None else self.rated_head
            inlet = self.pressure - drop
            pump_id = self.main_pump_id
            out.update({f"device.{pump_id}.inlet_Pa": inlet, f"device.{pump_id}.outlet_Pa": inlet + head,
                        f"device.{pump_id}.speed_ratio": step.speed})
            if self.mlsv:
                out.update({"device.350.opening": step.mlsv_opening,
                            "device.350.inlet_Pa": self.pressure, "device.350.outlet_Pa": inlet})
        if self.slsv and not self.cell_pressure:
            cells = self.scs_cooler.cells if self.scs_cooler else loop.cells[self.geometry.scs_node]
            density, viscosity = fluid["rho"][cells], fluid["mu"][cells]
            flow = out["junction.J22.kg_s"]
            pipe_drop = friction_dp(flow, density, viscosity, loop.length[cells], loop.diameter[cells],
                                    loop.area[cells]).sum() + GRAVITY * (density * loop.dz[cells]).sum()
            # Parallel paths have common end pressures. The middle ring (legacy
            # average channel) supplies the representative density for this diagnostic.
            ref_path = self.geometry.channels.get("middle") or next(iter(self.geometry.fuel_channels.values()))
            path = np.r_[self.core.riser, loop.cells[ref_path]]
            path_flow = step.flow + step.scs
            rho_path, mu_path = fluid["rho"][path], fluid["mu"][path]
            friction = friction_dp(self.cell_flow[path] * np.sign(path_flow), rho_path, mu_path,
                                   loop.length[path], loop.diameter[path], loop.area[path]).sum()
            return_pressure = self.pressure + friction + GRAVITY * (rho_path * loop.dz[path]).sum()
            for section in ("riser", "core"):
                if section in loop.loss_sections:
                    cell, coefficient = loop.loss_sections[section]
                    return_pressure += coefficient / fluid["rho"][cell] * path_flow * abs(path_flow)
            out.update(self._scs_ports(self.pressure - pipe_drop, return_pressure, density[-1], flow))
        out.update({f"sche.920.outlet.{i + 1}_K": float(value) for i, value in enumerate(self.scs_water_out)})
        return out

    def _scs_ports(self, pump_inlet, valve_outlet, density, flow):
        opening = self.last_step.slsv_opening
        if opening == 0 and flow == 0:
            # The seated valve supports the static pressure difference across the idle branch.
            valve_inlet = pump_inlet
        else:
            valve_inlet = valve_outlet + self.slsv.resistance(opening, density) * flow * abs(flow)
        return {"device.410.inlet_Pa": pump_inlet, "device.410.outlet_Pa": valve_inlet,
                "device.420.inlet_Pa": valve_inlet, "device.420.outlet_Pa": valve_outlet,
                "device.420.opening": opening}

    def _coupled_pressure_observation(self, fluid):
        network, state, step = self.cell_pressure, self.hydraulic_state, self.last_step
        density, viscosity = fluid["rho"], fluid["mu"]
        out = {f"pressure.{name}.Pa": float(value) for name, value in zip(self.loop.names, state.pressure, strict=True)}
        up, down = network.device_ports(state, density, viscosity, network.main_edge)
        if self.mlsv:
            drop = self.mlsv.resistance(step.mlsv_opening, density[self.main_return_cell]) * step.flow * abs(step.flow)
            open_drop = self.mlsv_open_form * step.flow * abs(step.flow) / density[self.main_return_cell]
            out.update({"device.350.opening": step.mlsv_opening,
                        "device.350.inlet_Pa": up + open_drop, "device.350.outlet_Pa": up - drop})
            up -= drop
        pump = self.main_pump_id
        out.update({f"device.{pump}.inlet_Pa": up, f"device.{pump}.outlet_Pa": down, f"device.{pump}.speed_ratio": step.speed})
        if self.slsv:
            edge = network.scs_edge
            up, down = network.device_ports(state, density, viscosity, edge)
            out.update(self._scs_ports(up, down, density[self.loop.left[edge]], step.scs))
        if self.use_relief:
            out["relief_inlet_Pa"] = self._relief_pressure()
        return out

    def _record(self):
        row = self.observation()
        self.record = row
        ranges = self.fluid_ranges.setdefault(row["gas"], {
            "min_K": row["gas_min_K"], "max_K": row["gas_max_K"], "min_Pa": row["pressure_Pa"],
            "max_Pa": row["pressure_Pa"], "outside_range_samples": 0})
        ranges["min_K"] = min(ranges["min_K"], row["gas_min_K"])
        ranges["max_K"] = max(ranges["max_K"], row["gas_max_K"])
        local_pressure = self._gas_pressures()
        ranges["min_Pa"] = min(ranges["min_Pa"], float(np.min(local_pressure)))
        ranges["max_Pa"] = max(ranges["max_Pa"], float(np.max(local_pressure)))
        ranges["outside_range_samples"] += int(not row["gas_in_range"])
        for name in ("fuel_center_K", "vessel_K", "core_outlet_K", "rccs_W", "scs_W", "vent_kg_s", "pressure_Pa"):
            if name not in self.peaks or row[name] > self.peaks[name]["value"]:
                self.peaks[name] = {"value": row[name], "time_s": self.t}
        if ("minimum_pressure_Pa" not in self.peaks
                or row["pressure_Pa"] < self.peaks["minimum_pressure_Pa"]["value"]):
            self.peaks["minimum_pressure_Pa"] = {"value": row["pressure_Pa"], "time_s": self.t}

    def balances(self):
        out = dict(mass_error_kg=self.mass - self.initial_mass - self.replacement_mass - self.net_mass,
                   energy_error_J=self.energy() - self.initial_energy - self.replacement_energy - self.net_energy,
                   cell_mass_error_kg_s=self.max_cell_mass_error,
                   step_energy_error_fraction=self.max_step_energy_error,
                   replacement_mass_kg=self.replacement_mass, replacement_energy_J=self.replacement_energy,
                   step_retries=self.step_retries, min_accepted_dt_s=self.min_dt if self.steps else 0.,
                   max_accepted_dt_s=self.max_dt)
        if self.cell_pressure:
            out["face_momentum_error_Pa"] = self.max_face_momentum_error
            out["cell_pressure_step_retries"] = self.step_retries
        return out

    def run(self, end, dt=None):
        """Yield observations at accepted steps, with exact input and grid boundaries."""
        if not isfinite(end) or end < self.t or (dt is not None and (not isfinite(dt) or dt <= 0)):
            raise ValueError("End time must be finite and dt must be positive and finite")
        yield self.record
        starts, steps = self.grid
        knots = [self.trip, self.sg_isolation, self.scs_start, self.scs_stop]
        if self.slsv:
            if self.scs_start >= 0:
                knots.append(self.scs_start + self.slsv.open_time)
            if self.scs_stop >= 0:
                knots.append(self.scs_stop + self.slsv.close_time)
        for name, signal in self.signals.items():
            if name != "shutdown":
                knots.extend(signal.times)
        knots = sorted(set(knots) | (set(starts) if dt is None else set()))
        while self.t < end:
            i = bisect_right(starts, self.t) - 1
            boundary = knots[bisect_right(knots, self.t):]
            if self.scram >= 0:
                history = self.signals.get("shutdown")
                boundary.extend(self.scram + x for x in (history.times if history else (0.0,))
                                if self.scram + x > self.t)
            limit = min([end, *boundary])
            next_time = self.t + (steps[i] if dt is None else dt)
            if next_time <= self.t:
                raise ValueError("Time step is too small to advance time")
            self._advance(limit if next_time >= limit - 1e-10 else next_time)
            yield self.record

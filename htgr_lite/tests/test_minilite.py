import json
from dataclasses import replace
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from htgr_lite.__main__ import main, write_geometry
from htgr_lite.core_cutaway import core_tracks, radial_cells, track_layout
from htgr_lite.minilite.core import Heat
from htgr_lite.minilite.deck import DEFAULT_DECK, Deck, Signal
from htgr_lite.minilite.loop import CellPressureConvergenceError, GRAVITY
from htgr_lite.minilite.sim import Simulation


def run(case, end, dt=None, deck=None):
    sim = Simulation(deck or Deck(), case)
    return sim, list(sim.run(end, dt))


@pytest.mark.parametrize("case", ["s0", "s0-loop"])
def test_rated_hold_and_energy_balance(case):
    sim, rows = run(case, 10)
    start, final = rows[0], rows[-1]
    assert start["core_outlet_K"] == pytest.approx(960.15, abs=2.0)
    assert final["core_outlet_K"] == pytest.approx(start["core_outlet_K"], abs=1e-5)
    assert final["pressure_Pa"] == pytest.approx(start["pressure_Pa"], abs=0.1)
    assert sim.balances()["step_energy_error_fraction"] < 1e-8


@pytest.mark.parametrize("cell_pressure", [False, True])
def test_closed_loop_accidents_start_from_the_same_rated_plant(cell_pressure):
    deck = Deck()
    rated = Simulation(deck, "s0-loop", cell_pressure=cell_pressure)
    assert rated.geometry.fuel_channels == {"inner": "201", "middle": "202", "outer": "203"}
    assert set(rated.geometry.core_channels) == set(rated.geometry.fuel_channels.values()) | set(rated.geometry.bypass_paths)
    assert len(rated.geometry.bypass_paths) == 6
    assert {part.name for part in rated.structures} == {
        "HS-07_upper", "HS-07_lower", "HS-10", "HS-11", "HS-13",
    }
    for name in ("s0-loop", "s1", "s1b", "s2"):
        sim = rated if name == "s0-loop" else Simulation(deck, name, cell_pressure=cell_pressure)
        assert sim.sg.model == "SG-R"
        assert sim.core.rccs_air is not None
        assert all(device is not None for device in (sim.circulator, sim.mlsv, sim.slsv, sim.scs_cooler))
        assert sim.use_relief
        assert sim.record["scs_flow_kg_s"] == sim.record["device.420.opening"] == sim.record["scs_W"] == 0
        assert sim.record["device.410.inlet_Pa"] == sim.record["device.410.outlet_Pa"]
        assert sim.record["device.420.inlet_Pa"] == sim.record["device.410.outlet_Pa"]
        assert sim.record["device.420.outlet_Pa"] > sim.record["device.420.inlet_Pa"]
        assert sim.record["sg_W"] == rated.record["sg_W"] > 0
        assert sim.loop.active_connections == rated.loop.active_connections
        assert sim.state_names == rated.state_names
        np.testing.assert_array_equal(sim.solid_storage.constant_capacity, rated.solid_storage.constant_capacity)
        np.testing.assert_array_equal(sim.solid_storage.mass, rated.solid_storage.mass)
        np.testing.assert_array_equal(sim.temperature, rated.temperature)
        np.testing.assert_array_equal(sim.face_flow, rated.face_flow)
        np.testing.assert_array_equal(sim.mass_fraction, rated.mass_fraction)
        assert sim.pressure == rated.pressure
        assert sim.initial_mass == rated.initial_mass
        assert sim.initial_energy == rated.initial_energy
        if cell_pressure:
            np.testing.assert_array_equal(sim.hydraulic_state.pressure, rated.hydraulic_state.pressure)


def test_ring_partition_conserves_inventories_and_deposits_the_prescribed_heat():
    deck = Deck()
    sim = Simulation(deck, "s2", cell_pressure=True)
    source = Simulation(deck, "s0")
    core, grid = sim.core, sim.core.model
    assert [c.count for c in grid.columns] == [18, 24, 24]
    for field in ("V_fuel", "V_block", "N_c", "N_f"):
        np.testing.assert_allclose(sum(getattr(c, field) for c in grid.columns),
                                   sum(getattr(c, field) for c in source.core.model.columns))
    assert core.axial.sum() == pytest.approx(1.)
    assert core.axial[3:13][[0, 4, -1]] == pytest.approx([.07218383, .11916006, .07218383], abs=1e-8)
    assert [core.channel_power[c.label] for c in grid.columns] == pytest.approx(np.array([18, 24, 24]) / 66)
    assert np.count_nonzero(core.axial) == 10
    # Compare the actual assembled source in watts; every other RHS term cancels.
    def source_vector(power):
        heat = Heat(sim.size)
        core.add_heat(heat, sim.temperature, power, sim._fluid(), sim.cell_flow, sim.gas, sim._gas_pressures())
        return heat.rhs
    unpowered = source_vector(0.)
    for power in (sim.rated_power, 1.8e6):
        deposition = source_vector(power) - unpowered
        assert np.count_nonzero(deposition) == 30
        assert deposition.sum() == pytest.approx(power)
        for c in grid.columns:
            cells = core.cells[grid.slices[c.label, "fuel"]]
            np.testing.assert_allclose(deposition[cells] / power, c.count / 66 * core.axial[c.fuel])
    previous = grid.fuel_ri
    for c in grid.columns:
        lo, hi = grid.fuel_bounds[c.label]
        assert lo == previous
        assert (hi**2 - lo**2) / (grid.fuel_ro**2 - grid.fuel_ri**2) == pytest.approx(c.count / 66)
        previous = hi
    assert previous == grid.fuel_ro
    conduction = Heat(sim.size)
    grid.add_conduction(conduction, core.cells, sim.temperature, sim.gas, sim.pressure)
    groups = [("inner_reflector",), ("inner", "block"), ("middle", "block"), ("outer", "block"), ("outer_reflector",)]
    for i, left in enumerate(groups):
        a = core.cells[grid.slices[left]]
        for j, right in enumerate(groups[i+1:], start=i+1):
            b = core.cells[grid.slices[right]]
            conductance = -conduction.matrix[a, b]
            if j == i + 1:
                assert np.all(conductance > 0)
            else:
                assert np.all(conductance == 0)
            np.testing.assert_array_equal(conduction.matrix[b, a], -conductance)


def test_ring_density_weights_are_normalized_and_incorrect_inventories_rejected():
    deck = Deck()
    deck.cards["fuel_ring"]["201"]["relative_density"] = 2.
    cards = deck.with_fuel_rings().cards["channel"]
    assert [cards[n]["power"] for n in ("201", "202", "203")] == pytest.approx(np.array([36, 24, 24]) / 84)
    assert set(deck.cards["channel"]) == {"200", "210", "220"}
    deck.cards["fuel_ring"]["201"]["columns"] = (6., 13.)
    with pytest.raises(ValueError, match="inventories"):
        deck.with_fuel_rings()


def test_buoyancy_supports_flow_with_zero_pump_head():
    sim = Simulation(Deck(), "s2-natural")
    state = sim._fluid()
    loop = sim.loop
    density, viscosity = state["rho"], state["mu"]
    buoyancy = loop.buoyancy(density)
    assert buoyancy != 0
    natural = loop.momentum(0., 1e9, buoyancy, density, viscosity, False)
    assert sum(loop.loss(natural, density, viscosity)) == pytest.approx(buoyancy, rel=1e-5)
    assert loop.momentum(natural, 1.0, buoyancy, density, viscosity, False) == pytest.approx(natural)
    assert loop.momentum(0., 1e9, -buoyancy, density, viscosity, False) == pytest.approx(-natural)


def test_power_step_does_not_act_in_the_interval_before_the_boundary():
    sim, rows = run("power-step", 512, 3)
    power = {row["time_s"]: row["power_W"] for row in rows}
    assert power[400] == 350e6
    assert power[403] == 280e6
    assert power[500] == 280e6
    assert power[503] == pytest.approx(245e6)
    assert rows[-1]["fuel_center_K"] < rows[0]["fuel_center_K"]
    assert abs(sim.balances()["energy_error_J"]) < 1


def test_scs_transport_conserves_energy_and_splits_at_events():
    sim, rows = run("s1b", 480, 1.3)
    assert sim.events["sg_isolated"] == 10
    assert sim.events["scs_enabled"] == 300
    assert {10, 300, 310, 450} <= {row["time_s"] for row in rows}
    opening = {row["time_s"]: row["device.420.opening"] for row in rows}
    assert opening[300] == 0.0
    assert opening[305] == pytest.approx(1.0)
    assert rows[-1]["sg_W"] == 0
    assert rows[-1]["scs_flow_kg_s"] == 11.7
    assert rows[-1]["scs_W"] > 0
    assert rows[-1]["scs_W"] == pytest.approx(
        (rows[-1]["sche.920.outlet.1_K"] - sim.scs_cooler.inlet) * sim.scs_cooler.capacity)
    assert rows[-1]["sche.920.outlet.1_K"] > rows[-1]["sche.920.outlet.2_K"] > sim.scs_cooler.inlet
    assert rows[-1]["device.100.speed_ratio"] < 1
    assert rows[-1]["device.410.outlet_Pa"] == rows[-1]["device.420.inlet_Pa"]
    assert rows[-1]["device.420.inlet_Pa"] > rows[-1]["device.420.outlet_Pa"]
    assert rows[-1]["junction.J21.kg_s"] == rows[-1]["junction.J22.kg_s"] == rows[-1]["junction.J23.kg_s"]
    assert abs(sim.balances()["energy_error_J"]) < 1
    assert sim.balances()["cell_mass_error_kg_s"] < 1e-9


def test_smaller_time_steps_reduce_difference_in_pcc_response():
    coarse, medium, fine = [run("s2", 90, dt)[1][-1]["pressure_Pa"] for dt in (0.2, 0.1, 0.05)]
    assert abs(medium - fine) < abs(coarse - medium)


def test_blowdown_and_replacement_have_separate_mass_energy_ledgers():
    sim, rows = run("s3-air", 650)
    switch_time = sim.events["air_replacement"]
    switch = next(row for row in rows if row["time_s"] == switch_time)
    assert switch["gas"] == "air"
    assert switch["pressure_Pa"] <= 101000
    assert rows[-1]["vent_kg_s"] == 0
    assert rows[-1]["vented_kg"] > 0
    assert sim.balances()["replacement_mass_kg"] > 0
    assert abs(sim.balances()["mass_error_kg"]) < 1e-8
    assert abs(sim.balances()["energy_error_J"]) < 1


def test_s3_shutdown_preserves_the_ramp_and_interpolates_positive_times_loglog():
    deck = Deck()
    signal = deck.signals["shutdown-dcc"]
    for case in ("s3", "s3-air", "s3-pressure"):
        assert deck.case(case)["shutdown"] == "shutdown-dcc"
    assert deck.case("s1")["shutdown"] == "shutdown"
    assert signal.at(0) == 1.0
    assert signal.at(5) == pytest.approx((1.0 + 0.065) / 2)
    assert signal.at(10) == 0.065
    assert signal.at(600) == pytest.approx(np.sqrt(0.038 * 0.015))
    np.testing.assert_allclose([signal.at(t) for t in signal.times], signal.values, rtol=1e-14)
    assert signal.at(2 * signal.times[-1]) == signal.values[-1]
    with pytest.raises(ValueError, match="positive values"):
        Signal.read({"t_s": (0, 10, 20), "values": (1, 0.1, 0), "mode": "loglog"})


def test_srdc10_uses_report_boundaries_and_block_conductivity():
    sim, rows = run("s3", 30)
    assert sim.events == {"sg_isolated": 0, "scram": 20}
    assert sim.release_cell == sim.loop.cells["110"][0]
    assert rows[1]["vent_kg_s"] > 0
    assert rows[-1]["primary_flow_kg_s"] == 0
    assert rows[-1]["sg_W"] == 0
    assert all(row["gas"] == "helium" for row in rows)
    assert sim.core.duct_fraction == pytest.approx(0.4136671345)
    heat = Heat(sim.size)
    sim.core._vessel_heat(heat, sim.temperature, sim._fluid(), np.zeros(len(sim.loop.names)),
                          sim.gas, sim.pressure)
    barrel, wall = np.nonzero(sim.core.vessel_overlap)
    assert np.all(heat.matrix[sim.core.barrel[barrel], sim.core.vessel_grid[wall, 0]] < 0)

    model = sim.core.model
    reflector_outer = model.ring_bounds["permanent_reflector"][1]
    barrel_inner = model.ring_bounds["core_barrel"][0]
    assert barrel_inner - reflector_outer == pytest.approx(0.0035)
    temperature, pressure = 900.0, 100000.0
    radial, _ = model.unit_cell_conductivities(model.by_label["hot"], temperature, sim.gas, pressure)
    assert radial == pytest.approx(22.33, abs=0.01)
    assert model.radial_gap_conductivity(radial, temperature, sim.gas, pressure) == pytest.approx(18.50, abs=0.01)


def test_s3_bypass_gas_exchanges_heat_only_with_adjacent_solids():
    deck = Deck()
    for case in ("s3", "s3-air", "s3-pressure"):
        assert deck.case(case)["split_bypass"] is True
    sim = Simulation(deck, "s3-pressure")
    core, model, loop = sim.core, sim.core.model, sim.loop
    assert len(sim.geometry.bypass_paths) == 6
    regions = {"fuel": np.concatenate([core.cells[model.slices[(col.label, "block")]] for col in model.columns])}
    regions.update({name: core.cells[model.slices[(name,)]] for name in model.rings})
    expected = {"220.fuel_gap": {"fuel"}, "220.inner_gap": {"inner_reflector"},
                "220.inner_rods": {"inner_reflector"}, "220.outer_gap": {"outer_reflector"},
                "220.outer_rods": {"outer_reflector"}, "220.barrel_gap": {"permanent_reflector", "core_barrel"}}
    heat, *_ = sim._assemble(sim.last_step, np.zeros(len(loop.names)), sim._fluid())
    for path in sim.geometry.bypass_paths:
        gas = loop.cells[path]
        linked = {name for name, cells in regions.items() if np.any(heat.matrix[np.ix_(gas, cells)] != 0)}
        assert linked == expected[path], (path, linked)


def test_relief_valve_reseats_at_the_lower_threshold():
    deck = Deck()
    deck.cards["case"]["s0-loop"]["relief"] = True
    initial_pressure = Simulation(deck, "s0-loop").initial_pressure
    release = deck.one("release")
    release["open_Pa"] = initial_pressure - 1000
    release["close_Pa"] = initial_pressure - 10000
    sim, rows = run("s0-loop", 10, deck=deck)
    assert sim.events["relief_opened"][0] == 0
    assert sim.events["relief_closed"][0] > 0
    assert not rows[-1]["relief_open"]
    assert rows[-1]["vented_kg"] > 0
    assert abs(sim.balances()["mass_error_kg"]) < 1e-8


def test_relief_valve_stops_venting_at_the_closing_pressure_for_any_step():
    vented = []
    for dt in (0.05, 1.0):
        deck = Deck()
        deck.cards["case"]["s0-loop"]["relief"] = True
        pressure = deck.one("plant")["pressure_Pa"]
        release = deck.one("release")
        release["open_Pa"], release["close_Pa"] = pressure - 1000, pressure - 10000
        sim, rows = run("s0-loop", 3, dt, deck=deck)
        closed, = sim.events["relief_closed"]
        row = next(row for row in rows if row["time_s"] == closed)
        assert release["close_Pa"] * (1 - 1e-5) <= row["pressure_Pa"] <= release["close_Pa"]
        assert rows[-1]["vented_kg"] == pytest.approx(row["vented_kg"])
        assert abs(sim.balances()["mass_error_kg"]) < 1e-8
        vented.append(sim.vented)
    # Without the reseat cut the 1 s step vented 3.3 times the 0.05 s amount.
    assert vented[1] == pytest.approx(vented[0], rel=0.02)


def test_relief_opens_at_pressure_threshold_inside_a_step():
    deck = Deck()
    deck.cards["case"]["s0-loop"].update(relief=True, isolate_s=0)
    release = deck.one("release")
    release.update(open_Pa=6340000, close_Pa=6000000)
    sim, rows = run("s0-loop", 1, dt=1, deck=deck)
    opened = sim.events["relief_opened"][0]
    assert 0 < opened < 1
    event = next(row for row in rows if row["time_s"] == opened)
    assert event["pressure_Pa"] == pytest.approx(release["open_Pa"], abs=0.1)
    assert event["vented_kg"] == 0
    assert rows[-1]["vented_kg"] > 0

    direct_step = Simulation(deck, "s0-loop")
    direct_step.step(1)
    assert direct_step.t == 1
    assert direct_step.vented == pytest.approx(sim.vented)
    assert abs(direct_step.balances()["mass_error_kg"]) < 1e-8


def test_cell_masses_follow_one_system_pressure():
    sim, _ = run("s1", 30)
    gas = sim.temperature[sim.gas_cells]
    volume = sim.loop.volume
    assert sim.pressure == pytest.approx(sim.mass * sim.gas.r / np.sum(volume / gas), rel=1e-12)
    # A rated-state mass partition left the cell pressures 30 % apart here.
    local = sim.mass_fraction * sim.mass * sim.gas.r * gas / volume
    assert np.ptp(local) < 0.02 * sim.pressure
    assert sim.balances()["cell_mass_error_kg_s"] < 1e-9
    assert abs(sim.balances()["energy_error_J"]) < 1


def test_cell_pressure_resolves_hydrostatic_head_and_preserves_inventory():
    sim = Simulation(Deck(), "s1", cell_pressure=True)
    loop = sim.loop
    temperature = np.full(len(loop.names), 600.)
    equilibrium = sim.cell_pressure.solve(sim.gas, temperature, sim.hydraulic_state.pressure,
                                          np.zeros_like(sim.face_flow), main_flow=0.,
                                          reference_pressure=sim.initial_pressure)
    bottom, top = np.argmin(loop.z), np.argmax(loop.z)
    expected_ratio = np.exp(GRAVITY * (loop.z[top] - loop.z[bottom]) / (sim.gas.r * temperature[0]))
    assert equilibrium.pressure[bottom] / equilibrium.pressure[top] == pytest.approx(expected_ratio, rel=1e-8)
    assert np.max(abs(equilibrium.faces)) < 1e-4

    initial_mass = sim.mass
    for row in sim.run(0.4):
        phase = sim.hydraulic_state
        reconstructed = phase.pressure * loop.volume / (sim.gas.r * sim.temperature[sim.gas_cells])
        np.testing.assert_allclose(phase.mass, reconstructed, rtol=3e-9)
        assert np.ptp(phase.pressure) > 1e4
        assert row["junction.J01.kg_s"] == pytest.approx(loop.rated_flow * (1 - row["time_s"] / 30))
    assert sim.mass == pytest.approx(initial_mass, abs=1e-8)
    assert sim.balances()["cell_mass_error_kg_s"] < 2e-9
    assert sim.balances()["face_momentum_error_Pa"] < 2e-4
    assert sim.balances()["step_energy_error_fraction"] < 1e-8


def test_cell_pressure_drives_relief_opening_reseat_and_discharge():
    deck = Deck()
    inlet_pressure = Simulation(deck, "s2", cell_pressure=True).record["relief_inlet_Pa"]
    deck.one("release").update(open_Pa=inlet_pressure + 100, close_Pa=inlet_pressure - 1000)
    sim = Simulation(deck, "s2", cell_pressure=True)
    rows, temperatures = {}, {}
    for row in sim.run(1.6, 0.2):
        rows[row["time_s"]] = row
        temperatures[row["time_s"]] = sim.temperature[sim.release_cell]
    opened, = sim.events["relief_opened"]
    closed, = sim.events["relief_closed"]
    assert 0 < opened < closed < 1.6
    assert rows[opened]["pressure_Pa"] < sim.relief_open
    assert rows[opened]["pressure.110.Pa"] == pytest.approx(sim.relief_open, abs=0.1)
    assert rows[closed]["relief_inlet_Pa"] == pytest.approx(sim.relief_close, abs=0.1)
    expected = sim.relief_area * sim.gas.mass_flux(rows[closed]["pressure.110.Pa"], temperatures[closed], sim.relief_back)
    assert rows[closed]["vent_kg_s"] == pytest.approx(expected, rel=1e-8)
    assert rows[1.6]["vented_kg"] == pytest.approx(rows[closed]["vented_kg"])
    assert abs(sim.balances()["mass_error_kg"]) < 1e-8


@pytest.mark.parametrize("error", [CellPressureConvergenceError, FloatingPointError, np.linalg.LinAlgError])
def test_cell_pressure_retries_an_unconverged_step_without_committing_it(monkeypatch, error):
    sim = Simulation(Deck(), "s1", cell_pressure=True)
    solve = sim._step_solution

    def limit_step(end, pressure_factor):
        if end - sim.t > 0.06:
            raise error("test time-step limit")
        return solve(end, pressure_factor)

    monkeypatch.setattr(sim, "_step_solution", limit_step)
    rows = list(sim.run(0.1, 0.1))
    assert [row["time_s"] for row in rows] == pytest.approx([0., 0.05, 0.1])
    assert sim.steps == 2
    assert sim.balances()["cell_pressure_step_retries"] == 1
    assert abs(sim.balances()["mass_error_kg"]) < 1e-8


def test_pressure_comparison_checks_model_cards_and_archived_topology():
    from htgr_lite.plot_analysis import same_model

    deck = Deck()
    case = deck.case("s2")
    signature = deck.model_input_sha256(case)
    assert deck.model_input_sha256(dict(case, cell_pressure=True)) == signature
    old = {"core_flow_paths": ["220.fuel_gap"]}
    new = dict(old, model_input_sha256=signature)
    assert same_model(old, new)
    assert not same_model(old, {"core_flow_paths": ["220.fuel_gap_inner", "220.fuel_gap_outer"]})
    deck.cards["bypass_path"]["fuel_gap"]["wall"] = "outer_reflector"
    assert not same_model(new, dict(old, model_input_sha256=deck.model_input_sha256(case)))


def test_default_step_halves_repeatedly_on_heat_failure(monkeypatch):
    sim = Simulation(Deck(), "s2")
    solve = sim._step_solution
    trials = []

    def limit_first(end, pressure_factor):
        if sim.t == 0.:
            trials.append(end)
            if end > 0.125:
                raise FloatingPointError("heat iteration did not converge")
        return solve(end, pressure_factor)

    monkeypatch.setattr(sim, "_step_solution", limit_first)
    times = [row["time_s"] for row in sim.run(1.)]
    assert trials == [0.5, 0.25, 0.125]
    assert times[1] == 0.125 and times[-1] == 1.
    assert sim.steps == len(times) - 1
    assert sim.balances()["step_retries"] == 2
    assert np.max(np.diff(times)) <= 0.5


def test_flap_and_throttling_use_the_same_local_flow():
    sim = Simulation(Deck(), "s1b")
    valve = sim.mlsv
    rho = sim._fluid()["rho"][sim.main_return_cell]
    for flow in (157.1, 25., 2., 0., -2.):
        opening = valve.opening_at_flow(0.5, 0.5, flow, rho, sim.mlsv_open_form)
        drop = (sim.mlsv_open_form / rho + valve.resistance(opening, rho)) * flow * abs(flow)
        assert opening == pytest.approx(valve.advance(0.5, valve.target(drop), 0.5))
    assert valve.opening_at_flow(0., 0.5, -2., rho, sim.mlsv_open_form) == 0.
    assert 0 < valve.resistance(1., rho) + sim.mlsv_open_form / rho < valve.resistance(0., rho) < np.inf


def test_circulator_map_uses_inlet_volume_flow_and_density():
    pump = Simulation(Deck(), "s1b").circulator
    flow, speed, head = 45., 0.5, 91000.
    for density_ratio in (0.7, 1.3):
        assert pump.head(flow * density_ratio, speed, density_ratio, head) == pytest.approx(
            density_ratio * pump.head(flow, speed, 1., head))
        assert pump.torque(flow * density_ratio, speed, density_ratio) == pytest.approx(
            density_ratio * pump.torque(flow, speed, 1.))
        assert pump.head(flow, 0., density_ratio, head) == pytest.approx(
            pump.head(flow, 0., 1., head) / density_ratio)


@pytest.mark.parametrize("cell_pressure", [False, True])
def test_coastdown_credits_the_rotor_energy_lost_during_each_accepted_step(cell_pressure):
    sim = Simulation(Deck(), "s1b", cell_pressure=cell_pressure)
    pump = sim.circulator
    energy = 0.5 * pump.inertia * pump.omega**2
    rows = list(sim.run(5., 0.5))
    for before, after in zip(rows, rows[1:]):
        if before["time_s"] >= sim.trip:
            old = before["device.100.speed_ratio"]
            new = after["device.100.speed_ratio"]
            assert new < old
            assert after["pump_W"] * (after["time_s"] - before["time_s"]) == pytest.approx(
                energy * (old**2 - new**2), rel=1e-10)


def test_upper_plenum_radiation_conserves_energy_and_heats_the_cooler_surfaces():
    sim = Simulation(Deck(), "s2")
    cavity = sim.plenum_radiation
    area = cavity.areas[:, None] * cavity.view
    np.testing.assert_allclose(area, area.T, atol=1e-12)
    np.testing.assert_allclose(cavity.view.sum(axis=1), 1., atol=1e-12)
    assert np.min(cavity.view) >= 0.
    # Independently integrate the parallel-surface view kernel for the fuel
    # annulus facing the roof. The solver uses an analytic disc difference.
    radius = cavity.side.shield.faces[0]
    height = cavity.side.shield.elevations[1] - max(sim.geometry.core_faces)
    ri, ro = sim.core.model.fuel_bounds["middle"]
    x, w = np.polynomial.legendre.leggauss(24)
    source_r = (ri + (x + 1.) * (ro - ri) / 2)[:, None]
    target_r = (x + 1.) * radius / 2
    separation = height**2 + source_r**2 + target_r**2
    kernel = source_r * target_r * separation / (separation**2 - (2 * source_r * target_r)**2)**1.5
    view_to_roof = height**2 * (ro - ri) * radius * (w @ kernel @ w) / (ro**2 - ri**2)
    assert cavity.view[cavity.labels.index("middle"), cavity.labels.index("roof")] == pytest.approx(
        view_to_roof, abs=1e-12)
    assert cavity.roof.material[:3] == ["alloy_800H", "thermal_insulation", "thermal_insulation"]
    j, depth = cavity.roof.back_gap
    assert cavity.roof.material[j + 1] == "pressure_vessel"
    assert depth * cavity.roof.area_in == pytest.approx(22.9)
    initial = np.full_like(sim.temperature, 800.)
    state = sim._fluid()
    _, radiation, _ = cavity.evaluate(initial, state, sim.cell_flow)
    np.testing.assert_allclose(radiation, 0., atol=1e-7)
    hot = cavity.labels.index("middle")
    initial[cavity.cells[hot]] = 1200.
    ua, radiation, surface = cavity.evaluate(initial, state, sim.cell_flow)
    assert radiation[hot] > 0 and radiation[-1] < 0 and radiation[-2] < 0
    assert sum(radiation) == pytest.approx(0., abs=1e-7)
    assert 800 < surface[hot] < 1200
    assert np.min(ua) >= -1e-10
    heat = Heat(sim.size)
    cavity.add_heat(heat, initial, state, sim.cell_flow)
    assert (heat.matrix @ initial)[cavity.cells[hot]] == pytest.approx(radiation[hot])
    np.testing.assert_allclose(heat.matrix.sum(axis=1), 0., atol=1e-8)


def test_plenum_floor_film_and_radiation_share_the_exposed_surfaces():
    deck = Deck()
    deck.cards["case"]["s0-loop"]["plenum_floor_convection"] = True
    sim = Simulation(deck, "s2")
    enclosure = sim.plenum_radiation
    temp = np.full_like(sim.temperature, 850.)
    temp[enclosure.cells[0]] = 1050.
    temp[enclosure.cells[1]] = 700.
    gas = sim.gas
    state = gas.state(sim._gas_pressures(), temp[sim.gas_cells])
    heat = Heat(sim.size)
    enclosure.add_heat(heat, temp, state, sim.cell_flow, gas)
    _, radiation, surface = enclosure.evaluate(temp, state, sim.cell_flow, gas)
    direct = enclosure.floor_convection_W
    assert direct[0] > 0 > direct[1]
    net_out = (heat.matrix @ temp)[enclosure.cells]
    np.testing.assert_allclose(net_out[:-3], radiation[:-2] + direct, atol=1e-5)
    walls_to_gas = (surface[-2:] - temp[enclosure.cells[-1]]) * enclosure.films * [
        enclosure.roof.h_inner, enclosure.side.h_inner]
    assert net_out[-1] == pytest.approx(-direct.sum() - walls_to_gas.sum(), abs=1e-5)
    assert sum(net_out) == pytest.approx(0., abs=1e-6)


def test_fuel_gap_partition_preserves_geometry_and_only_wets_the_local_ring():
    deck = Deck()
    card = deck.cards["bypass_path"]["fuel_gap"]
    card["per_fuel_ring"] = False
    base = Simulation(deck, "s2")
    card["per_fuel_ring"] = True
    split = Simulation(deck, "s2")
    old = base.loop.cells["220.fuel_gap"]
    for key in ("volume", "area"):
        total = sum(getattr(split.loop, key)[split.loop.cells[path]]
                    for path, data in split.geometry.bypass_paths.items() if data["wall"] == "fuel")
        np.testing.assert_allclose(total, getattr(base.loop, key)[old])
    heat, *_ = split._assemble(split.last_step, np.zeros(len(split.loop.names)), split._fluid())
    for role in split.geometry.fuel_channels:
        path = f"220.fuel_gap_{role}"
        np.testing.assert_allclose(split.loop.diameter[split.loop.cells[path]], base.loop.diameter[old])
        assert split.core.bypass_targets[path] == {(role, "block"): 1.}
        for other in split.geometry.fuel_channels:
            blocks = split.core.cells[split.core.model.slices[other, "block"]]
            ua = -heat.matrix[split.loop.cells[path], blocks]
            if other == role:
                assert np.all(ua > 0)
            else:
                np.testing.assert_array_equal(ua, 0.)
    assert "220.fuel_gap" not in split.loop.cells


def test_plenum_heat_reaches_steel_through_the_shield_on_the_overlap():
    sim = Simulation(Deck(), "s2")
    wall, = (part for part in sim.structures if part.shield is not None)
    shield = wall.shield
    assert shield.elevations == pytest.approx((13.59, 16.1779))
    assert not np.isin(shield.cells, sim.rpv_cells).any()
    assert wall.area_out == pytest.approx(2 * np.pi * 3.408 * 3.8663)
    heat = Heat(sim.size)
    wall.add_heat(heat, sim.temperature, sim._fluid(), sim.cell_flow, sim.gas, sim.pressure)
    chain = [sim.loop.upper, *shield.cells, wall.cells[0, 0]]
    assert all(heat.matrix[a, b] < 0 for a, b in zip(chain, chain[1:]))
    assert heat.matrix[chain[0], chain[-1]] == 0.
    np.testing.assert_allclose(heat.matrix, heat.matrix.T)
    np.testing.assert_allclose(heat.matrix.sum(axis=1), 0., atol=1e-8)


def test_cli_cell_pressure_exports_cell_values_to_history_and_properties(tmp_path: Path):
    assert main(["s1b", "--cell-pressure", "--end", "0.1", "--output", str(tmp_path)]) == 0
    path = tmp_path / "s1b"
    geometry = json.loads((path / "geometry.json").read_text(encoding="utf-8"))
    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    assert geometry["pressure_model"] == "cell"
    fields = (path / "history.csv").read_text(encoding="utf-8").splitlines()[0].split(",")
    assert {"pressure.110.Pa", "pressure.150.Pa", "device.350.opening"} <= set(fields)
    properties = (path / "properties.csv").read_text(encoding="utf-8").splitlines()
    coolant = next(line.split(",") for line in properties if line.startswith("final,110,"))
    assert float(coolant[4]) == summary["final"]["pressure.110.Pa"]


def test_open_core_keeps_the_prescribed_pressure_after_flow_stops():
    sim, rows = run("s3-pressure", 40)
    assert sim.events["scram"] == 30
    assert rows[0]["pressure_Pa"] == pytest.approx(6390000)
    assert rows[-1]["primary_flow_kg_s"] == 0
    assert rows[-1]["pressure_Pa"] == pytest.approx(100000, abs=0.01)


def test_cli_writes_history_summary_and_cell_temperatures(tmp_path: Path):
    assert main(["s0", "--end", "0.2", "--output", str(tmp_path)]) == 0
    path = tmp_path / "s0"
    assert {file.name for file in path.iterdir()} == {
        "history.csv", "summary.json", "temperatures.csv", "geometry.json", "properties.csv", "cell_history.npz"}
    time = np.loadtxt(path / "history.csv", delimiter=",", skiprows=1, usecols=0)
    snapshots = np.genfromtxt(path / "temperatures.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
    with np.load(path / "cell_history.npz") as history:
        assert "T_K.200.17" in history["names"]
        np.testing.assert_array_equal(history["time_s"], time)
        np.testing.assert_array_equal(history["names"], snapshots["state"])
        assert history["temperature_K"].shape == (len(time), len(snapshots))
        np.testing.assert_array_equal(history["temperature_K"][[0, -1]],
                                      [snapshots["initial_K"], snapshots["final_K"]])


def test_card_hydraulic_mesh_connections_and_storage():
    deck = Deck()
    sim = Simulation(deck, "s1b")
    geo, loop = sim.geometry, sim.loop
    assert loop.volume[loop.cells["150"]] == pytest.approx([92.5])
    assert loop.volume[loop.cells["barrel_rpv_gap"]] == pytest.approx([19.6])
    assert loop.volume[loop.cells["uptps_upper_space"]] == pytest.approx([22.9])
    assert loop.volume[loop.cells["400"]].sum() == pytest.approx(1.64 * 4)
    original = [deck.cards["channel"][n] for n in ("200", "210")]
    new_cells = [loop.cells[n] for n in geo.fuel_channels.values()]
    np.testing.assert_allclose(sum(loop.area[c] for c in new_cells), np.sum([c["A"] for c in original], axis=0))
    np.testing.assert_allclose(sum(4 * loop.area[c] / loop.diameter[c] for c in new_cells),
                               sum(4 * np.array(c["A"]) / c["D"] for c in original))
    for node in geo.fuel_channels.values():
        cells = loop.cells[node]
        assert len(cells) == 17
        np.testing.assert_allclose(loop.volume[cells], loop.area[cells] * abs(np.diff(geo.core_faces)))
    connections = {name: (left, right) for name, left, right, _, _ in loop.active_connections}
    assert {name: connections[name] for name in ("J19", "J01", "J21", "J22", "J23")} == {
        "J19": ("350", "100"), "J01": ("100", "110"),
        "J21": ("400", "410"), "J22": ("410", "420"), "J23": ("420", "130"),
    }
    assert len(sim.sg.cells) == 9
    np.testing.assert_allclose(sim.sg.area, deck.one("sg")["area"])
    assert {"HS-10", "HS-11", "HS-13", "HS-07_upper", "HS-07_lower"} == {wall.name for wall in sim.structures}
    assert len(sim.core.vessel) == 5


def test_rpv_side_wall_radiates_over_the_r1_vessel_height():
    sim = Simulation(case="s0")
    core = sim.core
    sections = [part for part in sim.structures if part.rpv]
    assert {part.name for part in sections} == {"HS-07_upper", "HS-07_lower"}
    # R1 Table I.10: the side wall from z 0 to the RPV top at 1745.63 cm faces the RCCS.
    height = core.vessel_dz.sum() + sum(part.axial_length * len(part.inner) for part in sections)
    area = core.radiative_area.sum() + sum(part.area_out * len(part.inner) for part in sections)
    assert height == pytest.approx(17.4563)
    assert area == pytest.approx(2 * np.pi * 3.408 * 17.4563, rel=1e-9)
    assert all(part.emissivity == core.rccs_eps for part in sections)
    assert all(set(part.cells.ravel()) <= set(sim.rpv_cells) for part in sections)
    assert sim.record["vessel_K"] == np.max(sim.temperature[sim.rpv_cells])


def test_nodal_benchmark_matches_the_steady_nodal_diagram(tmp_path: Path):
    sim = Simulation(case="s0-loop-nodal")
    assert len(sim.loop.names) == 79
    assert len(sim.state_names) == 229
    assert sim.stagnant_comparison_volume == pytest.approx(42.5)
    assert sim.record["inventory_kg"] == pytest.approx(2305.028, abs=0.01)
    assert sim.record["comparison_stagnant_kg"] == pytest.approx(243.6276, abs=0.01)
    assert sim.record["pressure.230.Pa"] == pytest.approx(6337300.0)
    assert sim.record["pressure.150.Pa"] == pytest.approx(6371970.7508, abs=1.0)
    assert sim.record["device.100.inlet_Pa"] == pytest.approx(6288660.038, abs=1.0)
    assert sim.record["device.100.outlet_Pa"] == pytest.approx(6380539.839, abs=1.0)
    assert sim.record["core_flow.210.inlet_kg_s"] == pytest.approx(2.1440820, abs=1e-5)
    assert sim.record["fuel_center_K"] == pytest.approx(1118.6255, abs=0.01)
    assert sim.core.vessel_grid.shape == (5, 1)
    assert {part.name: part.cells.shape for part in sim.structures} == {
        "HS-11": (2, 4), "HS-13": (3, 3), "HS-07_upper": (1, 3), "HS-07_lower": (1, 3)}
    state, storage = sim._fluid(), np.zeros(len(sim.loop.names))
    heat, *_ = sim._assemble(sim.last_step, storage, state)
    for part in sim.structures:
        assert np.all(heat.matrix[part.cells[:-1], part.cells[1:]] < 0)
    assert sim.sg.sink == 466.15
    assert sim.sg.wall.size == sim.sg.water.size == 0
    pulse = sim.temperature.copy()
    pulse[sim.sg.cells] += 10.0
    assert heat.removals(pulse)["sg"] - heat.removals(sim.temperature)["sg"] == pytest.approx(
        10 * sim.sg.overall_u * sim.sg.area.sum())
    isolated, *_ = sim._assemble(replace(sim.last_step, isolated=True), storage, state)
    assert isolated.removals(pulse).get("sg", 0.0) == 0.0

    assert main(["s0-loop-nodal", "--end", "0.1", "--output", str(tmp_path)]) == 0
    path = tmp_path / "s0-loop-nodal"
    geo = json.loads((path / "geometry.json").read_text(encoding="utf-8"))
    assert geo["pressure_reference_node"] == "230"
    assert geo["sg_model"] == "SG-0"
    assert geo["rccs_boundary_node"] == "930"
    assert geo["rccs_fixed_boundary_K"] == 303.15
    assert geo["riser_duct_coverage_fraction"] == pytest.approx(0.4136671345)
    assert geo["comparison_stagnant_volumes_m3"] == {"barrel_rpv_gap": 19.6, "uptps_upper_space": 22.9}


def test_s2_has_six_independent_bypass_paths_and_cellwise_sg_storage():
    sim, rows = run("s2", 35)
    loop = sim.loop
    paths = tuple(sim.geometry.bypass_paths)
    assert len(paths) == 6
    assert all(len(loop.cells[path]) == 17 for path in paths)
    assert "220" not in loop.cells
    assert len(loop.names) == 185
    np.testing.assert_allclose(sum(loop.area[loop.cells[p]] for p in paths), sim.geometry.cells["220"]["area"])
    heat, *_ = sim._assemble(sim.last_step, np.zeros(len(loop.names)), sim._fluid())
    np.testing.assert_array_less(
        heat.matrix[loop.cells["220.barrel_gap"], sim.core.barrel], np.zeros(17))
    row = rows[-1]
    assert row["primary_flow_kg_s"] == 0
    assert all(row[f"core_flow.{node}.inlet_kg_s"] < 0 for node in sim.geometry.fuel_channels.values())
    assert row["core_flow.220.outer_rods.inlet_kg_s"] > 0
    assert sim.core_flow.sum() == pytest.approx(0, abs=1e-10)
    solid_temperature = sim.temperature[sim.solid_cells]
    caps = sim.solid_storage.secant_capacity(solid_temperature, solid_temperature)
    np.testing.assert_allclose(caps[sim.sg.water - sim.solid_cells.start], [143.0328 * 2521] * 3 + [946.4961 * 3053] * 6)
    np.testing.assert_allclose(caps[sim.sg.wall - sim.solid_cells.start], [4786838] + [5462343] * 8)
    assert sim.balances()["cell_mass_error_kg_s"] < 1e-9
    assert abs(sim.balances()["energy_error_J"]) < 1


def test_feature_matrix_exports_rpv_radial_cells_and_rccs_air(tmp_path: Path):
    assert main(["feature-matrix", "--end", "0.2", "--output", str(tmp_path)]) == 0
    path = tmp_path / "feature-matrix"
    geo = json.loads((path / "geometry.json").read_text(encoding="utf-8"))
    assert len(geo["vessel_radial_faces_m"]) == 5
    assert len(geo["vessel_elevations_m"]) == 6
    assert geo["vessel_extensions"]["HS-07_lower"]["elevations_m"] == pytest.approx([0.0, 0.85])
    assert geo["vessel_extensions"]["HS-07_upper"]["elevations_m"] == pytest.approx([13.59, 17.4563])
    assert all(len(section["radial_faces_m"]) == 4 for section in geo["vessel_extensions"].values())
    temperatures = (path / "temperatures.csv").read_text(encoding="utf-8").splitlines()
    assert sum(row.startswith("T_K.HS-07.") for row in temperatures) == 20
    assert any(row.startswith("T_K.HS-07.5.4,") for row in temperatures)
    final = json.loads((path / "summary.json").read_text(encoding="utf-8"))["final"]
    assert final["rccs_air_kg_s"] > 0
    assert final["rccs_air_out_K"] > Deck().one("rccs")["ambient_K"]


@pytest.mark.parametrize("case, bypass_count", [("s2", 6), ("s3", 6)])
def test_cutaway_maps_compacts_blocks_and_flow_paths_to_solver_cells(case, bypass_count):
    sim = Simulation(Deck(), case)
    file = StringIO()
    write_geometry(file, sim)
    geometry = json.loads(file.getvalue())
    groups = core_tracks(geometry, geometry["core_axial_materials"])
    for role, node in sim.geometry.fuel_channels.items():
        name = f"{role.title()} · {node}"
        compact, block, coolant = (track.cells for track in groups[name])
        assert [cell.z for cell in compact] == [cell.z for cell in block[3:13]]
        assert [cell.z for cell in block] == [cell.z for cell in coolant]
        assert [cell.state for cell in compact] == [f"T_K.core.{role}.fuel.{i}" for i in range(1, 11)]
    assert len(groups["Bypass"]) == bypass_count
    assert all(len(track.cells) == 17 for track in groups["Bypass"])
    assert len(groups["Riser · 140"][0].cells) == 5
    cells, ports, _, _ = track_layout(groups, geometry)
    assert all(ports[node][0][2] > ports[node][1][2] for node in sim.geometry.fuel_channels.values())
    assert ports["140"][0][2] < ports["140"][1][2]
    assembly = list(radial_cells(geometry, groups))
    for role, bounds in sim.core.model.fuel_bounds.items():
        assert sum(cell.state.startswith(f"T_K.core.{role}.block.") and np.allclose(radii, bounds)
                   for cell, radii in assembly) == 17
    assert all(cell.state in sim.state_names for cell, _ in [*assembly, *cells])
    assert sum(cell.state.startswith("T_K.HS-07") for cell, _ in assembly) == 11


def test_geometry_change_changes_churchill_and_core_heat_transfer(tmp_path: Path):
    deck = Deck()
    base = Simulation(deck, "s0")
    diameters = deck.cards["channel"]["200"]["D"]
    path = tmp_path / "edited.inp"
    lines = deck.path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        if line.split()[:2] == ["channel", "200"]:
            fields = line.split()
            index = next(i for i, field in enumerate(fields) if field.startswith("D="))
            fields[index] = "D=" + ":".join(str(.9 * d) for d in diameters)
            lines[i] = " ".join(fields)
            break
    else:
        pytest.fail("Average channel card 200 not found")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    changed = Simulation(Deck(path), "s0")
    assert base.record["primary_friction_Pa"] == pytest.approx(18664.59, abs=0.1)
    assert changed.record["primary_friction_Pa"] == pytest.approx(20903.15, abs=0.1)
    assert changed.rates["core_average_UA_W_K"] == pytest.approx(6400342.1, abs=10.)


def test_coolant_and_solid_properties_are_used_in_a_timestep():
    sim, rows = run("s3", 1.0)
    assert sim.solid_properties.mode == "temperature_fluence"
    assert sim.solid_properties.conductivity("graphite_H451", 600) != pytest.approx(
        sim.solid_properties.conductivity("graphite_H451", 1100))
    first, last = rows[0], rows[-1]
    assert first["cp_core_inlet_J_kgK"] == 5195
    assert last["mu_core_inlet_Pa_s"] != pytest.approx(first["mu_core_inlet_Pa_s"], rel=1e-6, abs=0)
    assert last["k_core_inlet_W_mK"] != pytest.approx(first["k_core_inlet_W_mK"])
    assert last["core_average_UA_W_K"] != pytest.approx(first["core_average_UA_W_K"])
    assert last["primary_friction_Pa"] != pytest.approx(first["primary_friction_Pa"])


def test_card_deck_and_existing_minilite_files_run_without_the_repository(tmp_path: Path):
    source = DEFAULT_DECK.parent
    target = tmp_path / "htgr_lite"
    expected = {"__init__.py", "deck.py", "loop.py", "core.py", "sim.py"}
    assert {path.name for path in (source / "minilite").glob("*.py")} == expected
    (target / "minilite").mkdir(parents=True)
    for name in expected:
        shutil.copy2(source / "minilite" / name, target / "minilite" / name)
    for name in ("__init__.py", "__main__.py", "mhtgr350.inp"):
        shutil.copy2(source / name, target / name)
    check = """
import sys
sys.path.insert(0, sys.argv[1])
from htgr_lite.__main__ import main
assert main(['s3', '--end', '0.2']) == 0
assert not {'config', 'models', 'physics', 'solvers', 'yaml'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-E", "-c", check, str(tmp_path)], cwd=tmp_path, check=True)
    summary = json.loads((target / "outputs" / "s3" / "summary.json").read_text(encoding="utf-8"))
    check = summary["temperature_checks"]["fuel_center_K"]
    assert check["limit_K"] == 1873.15
    assert check["margin_K"] == pytest.approx(1873.15 - summary["peaks"]["fuel_center_K"]["value"])

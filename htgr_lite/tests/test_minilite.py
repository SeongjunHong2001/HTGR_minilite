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
from htgr_lite.minilite.core import FuelColumn, Heat
from htgr_lite.minilite.deck import DEFAULT_DECK, Deck, Signal
from htgr_lite.minilite.loop import GRAVITY, friction_dp
from htgr_lite.minilite.sim import Simulation


def run(case, end, dt=None, deck=None):
    sim = Simulation(deck or Deck(), case)
    return sim, list(sim.run(end, dt))


def staged_deck(case):
    deck = Deck()
    deck.cards["case"][case].update(grid_s=(0., 10.), dt_s=(.5, 1.))
    return deck


@pytest.mark.parametrize("case", ["s0", "s0-loop"])
def test_rated_hold_and_energy_balance(case):
    sim, rows = run(case, 10)
    start, final = rows[0], rows[-1]
    assert start["core_outlet_K"] == pytest.approx(960.15, abs=2.0)
    assert final["core_outlet_K"] == pytest.approx(start["core_outlet_K"], abs=1e-5)
    assert final["pressure_Pa"] == pytest.approx(start["pressure_Pa"], abs=0.1)
    assert sim.balances()["step_energy_error_fraction"] < 1e-8


def test_closed_loop_accidents_start_from_the_same_rated_plant():
    deck = Deck()
    rated = Simulation(deck, "s0-loop")
    assert rated.geometry.fuel_channels == {"inner": "201", "middle": "202", "outer": "203"}
    assert [c.count for c in rated.core.model.columns] == [18, 24, 24]
    assert [rated.core.channel_power[k] for k in ("inner", "middle", "outer")] == pytest.approx(np.array([18, 24, 24])/66)
    assert set(rated.geometry.core_channels) == set(rated.geometry.fuel_channels.values()) | set(rated.geometry.bypass_paths)
    assert len(rated.geometry.bypass_paths) == 9
    assert {part.name for part in rated.structures} == {
        "HS-07_upper", "HS-07_lower", "HS-10", "HS-11", "HS-13", "HS-09_lower_head", "HS-09_floor",
    }
    for name in ("s0-loop", "s1", "s1b", "s2"):
        sim = rated if name == "s0-loop" else Simulation(deck, name)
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


def test_ring_partition_conserves_inventories_and_deposits_the_prescribed_heat():
    deck = Deck()
    sim = Simulation(deck, "s2")
    core, grid = sim.core, sim.core.model
    templates = [FuelColumn(deck.cards["channel"][n], deck.one("core"), deck.one("fuel"), grid.dz)
                 for n in ("200", "210")]
    assert [c.count for c in grid.columns] == [18, 24, 24]
    for field in ("V_fuel", "V_block", "N_c", "N_f"):
        np.testing.assert_allclose(sum(getattr(c, field) for c in grid.columns),
                                   sum(getattr(c, field) for c in templates))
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
    from scipy.optimize import brentq
    natural = brentq(lambda q: sum(loop.loss(q, density, viscosity)) - buoyancy,
                     -loop.rated_flow, loop.rated_flow)
    assert loop.momentum(0., 1., buoyancy, density, viscosity, False) * buoyancy > 0
    assert loop.momentum(natural, 1., buoyancy, density, viscosity, False) == pytest.approx(natural)
    assert loop.momentum(-natural, 1., -buoyancy, density, viscosity, False) == pytest.approx(-natural)


def test_power_step_does_not_act_in_the_interval_before_the_boundary():
    sim, rows = run("power-step", 512, 1)
    power = {row["time_s"]: row["power_W"] for row in rows}
    assert power[400] == 350e6
    assert power[403] == 280e6
    assert power[500] == 280e6
    assert power[503] == pytest.approx(245e6)
    assert rows[-1]["fuel_center_K"] < rows[0]["fuel_center_K"]
    assert abs(sim.balances()["energy_error_J"]) < 1


def test_scs_transport_conserves_energy_on_fixed_grid():
    sim, rows = run("s1b", 480)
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


def test_s2_cases_share_the_vessel_benchmark_decay_curve():
    from htgr_lite.pcc_benchmark import s_core_deck

    deck = Deck()
    shutdown = deck.signals["shutdown-pcc"]
    for name in deck.cards["case"]:
        if name == "s2" or name.startswith("s2-"):
            assert deck.case(name)["shutdown"] == "shutdown-pcc"
    assert shutdown.mode == "loglog"
    assert shutdown.at(1.5) == pytest.approx((1 + 0.065) / 2)
    assert shutdown.at(6) == pytest.approx(0.065)
    reference = s_core_deck().signals["shutdown-pcc"]
    table_times, table_fractions = reference.times[2:], reference.values[2:]
    np.testing.assert_array_equal(shutdown.times[2:], table_times)
    np.testing.assert_allclose(shutdown.values[2:], table_fractions)
    mid_times = np.sqrt(np.array(table_times[:-1], dtype=float) * table_times[1:])
    mid_fractions = np.sqrt(np.array(table_fractions[:-1]) * table_fractions[1:])
    np.testing.assert_allclose([shutdown.at(t) for t in mid_times], mid_fractions)


def test_inl_comparisons_change_only_requested_conditions():
    deck = Deck()
    baseline = deck.case("s2")
    for suffix, changes in [
        ("scram", {"scram_s": 0}), ("flow", {"flow": "flow60"}),
        ("outlet", {"fixed_outlet_pressure": True}),
        ("three", {"scram_s": 0, "flow": "flow60", "fixed_outlet_pressure": True}),
    ]:
        case = deck.case("s2-inl-" + suffix)
        assert {k: v for k, v in case.items() if k != "description"} == {
            k: v for k, v in (baseline | changes).items() if k != "description"}
    assert [deck.signals["flow60"].at(t) for t in (0, 30, 60, 90)] == [1, .5, 0, 0]


def test_fixed_vessel_outlet_conserves_mass_and_upwind_enthalpy():
    sim = Simulation(case="s2-inl-outlet")
    assert sim.loop.names[sim.loop.outlet] == "230"
    rated_pressure = sim.initial_pressure
    # Excite both directions at the same port with two small pressure steps.
    for ratio, sign in [(1.001, -1), (1., 1)]:
        sim.initial_pressure = rated_pressure * ratio
        old_mass = sim.mass
        list(sim.run(sim.t + .05, .05))
        q = sim.rates["outlet_exchange_kg_s"]
        assert sign * q > 0
        assert sim.pressure == pytest.approx(sim.initial_pressure, abs=.001, rel=0)
        assert sim.mass - old_mass == pytest.approx(-q * .05, abs=1e-9)
        donor = sim.temperature[sim.loop.outlet] if q > 0 else sim.outlet_backflow_K
        assert sim.rates["boundary_W"] == pytest.approx(-q * sim.gas.enthalpy(sim.pressure, donor))
        balance = sim.balances()
        assert abs(balance["energy_error_J"]) < 1
        assert balance["cell_mass_error_kg_s"] < 1e-8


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
    radial, _ = model.unit_cell_conductivities(model.by_label["outer"], temperature, sim.gas, pressure)
    assert radial == pytest.approx(22.33, abs=0.01)
    assert model.radial_gap_conductivity(radial, temperature, sim.gas, pressure) == pytest.approx(19.72, abs=0.01)


def test_s3_bypass_gas_exchanges_heat_only_with_adjacent_solids():
    deck = Deck()
    for case in ("s3", "s3-air", "s3-pressure"):
        assert deck.case(case)["split_bypass"] is True
    sim = Simulation(deck, "s3-pressure")
    core, model, loop = sim.core, sim.core.model, sim.loop
    expected = {
        "220.fuel_gap": {("middle", "block")},
        **{f"220.inner_{kind}": {("inner_reflector",)} for kind in ("gap", "rods", "cooling")},
        "220.outer_rods": {("outer_reflector",)}, "220.outer_gap_1": {("outer_reflector",)},
        "220.outer_gap_2": {("outer_reflector_2",)},
        "220.outer_interface": {("outer_reflector", "face_out"), ("outer_reflector_2", "face_in")},
        "220.barrel_gap": {("permanent_reflector", "face_out"), ("core_barrel", "face_in")},
    }
    assert set(sim.geometry.bypass_paths) == expected.keys()
    heat, *_ = sim._assemble(sim.last_step, np.zeros(len(loop.names)), sim._fluid())
    for path, adjacent in expected.items():
        gas = loop.cells[path]
        linked = {key for key, region in model.slices.items()
                  if np.any(heat.matrix[np.ix_(gas, core.cells[region])] != 0)}
        assert linked == adjacent, (path, linked)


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
        deck = staged_deck("s0-loop")
        deck.cards["case"]["s0-loop"]["relief"] = True
        pressure = deck.one("plant")["pressure_Pa"]
        release = deck.one("release")
        release["open_Pa"], release["close_Pa"] = pressure - 1000, pressure - 10000
        sim, rows = run("s0-loop", 3, dt, deck=deck)
        closed, = sim.events["relief_closed"]
        row = next(row for row in rows if row["time_s"] == closed)
        assert row["pressure_Pa"] <= release["close_Pa"]
        assert closed / dt == pytest.approx(round(closed / dt))
        assert rows[-1]["vented_kg"] == pytest.approx(row["vented_kg"])
        assert abs(sim.balances()["mass_error_kg"]) < 1e-8
        vented.append(sim.vented)
    assert min(vented) > 0


def test_relief_opens_at_first_grid_point_above_threshold():
    deck = staged_deck("s0-loop")
    deck.cards["case"]["s0-loop"].update(relief=True, isolate_s=0)
    release = deck.one("release")
    release.update(open_Pa=6340000, close_Pa=6000000)
    sim, rows = run("s0-loop", 1, dt=1, deck=deck)
    opened = sim.events["relief_opened"][0]
    assert opened == 1
    event = next(row for row in rows if row["time_s"] == opened)
    assert event["pressure_Pa"] >= release["open_Pa"]
    assert event["vented_kg"] == 0
    assert list(sim.run(1.5, .5))[-1]["vented_kg"] > 0

    direct_step = Simulation(deck, "s0-loop")
    direct_step.step(1)
    assert direct_step.t == 1
    assert direct_step.vented == event["vented_kg"]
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


@pytest.mark.parametrize("case", ["s0", "s0-loop-nodal", "s1b", "s2", "s2-inl-outlet", "s3-air"])
def test_transient_has_one_pass_and_one_energy_solve(case, monkeypatch):
    import htgr_lite.minilite.core as core_module
    import htgr_lite.minilite.loop as loop_module
    sim = Simulation(case=case)
    def forbidden(*args, **kwargs):
        pytest.fail("A transient step called a nonlinear root finder")
    monkeypatch.setattr(core_module, "brentq", forbidden)
    monkeypatch.setattr(loop_module, "brentq", forbidden)
    calls = []
    def trace(obj, name):
        original = getattr(obj, name)
        def wrapped(*args, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)
        monkeypatch.setattr(obj, name, wrapped)
    for obj, name in ((sim, "_power_step"), (sim.core, "step_fuel"), (sim, "_flow_step"),
                      (sim, "_coolant_step"), (sim, "_solve_heat")):
        trace(obj, name)
    dt = sim.grid[1][0]
    list(sim.run(3 * dt))
    assert calls == ["_power_step", "step_fuel", "_flow_step", "_coolant_step", "_solve_heat"] * 3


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


def test_staged_grid_propagates_failure_without_advancing(monkeypatch):
    sim = Simulation(staged_deck("s1"), "s1")
    before = sim.temperature.copy()
    attempts = []
    def fail(end, factor):
        attempts.append(end)
        raise FloatingPointError("test failure")
    monkeypatch.setattr(sim, "_step_solution", fail)
    with pytest.raises(FloatingPointError, match="test failure"):
        list(sim.run(1.))
    assert attempts == [.5]
    assert sim.t == sim.steps == sim.step_retries == 0
    np.testing.assert_array_equal(sim.temperature, before)


def test_fixed_step_preserves_grid_at_events_output_and_failure(tmp_path, monkeypatch):
    from htgr_lite.__main__ import run_to_directory
    from htgr_lite.minilite.deck import grid
    from htgr_lite.pcc_benchmark import DECK

    for deck in (Deck(), Deck(DECK)):
        for name in deck.cards["case"]:
            if name in ("s-primary", "s-core"):
                assert grid(deck.case(name)) == ((0., 60., 300., 3600.), (.05, .5, 5., 30.))
            elif not name.startswith("s3"):
                assert grid(deck.case(name)) == ((0.,), (.1,))
    sim = Simulation(case="s2")
    sim.scram = .15
    result = run_to_directory(tmp_path, sim, .6, save_interval=.2)
    with np.load(tmp_path / "cell_history.npz") as history:
        np.testing.assert_allclose(history["time_s"], [0, .2, .4, .6])
    assert result["time_grid"] == dict(mode="fixed", integration_dt_s=.1, save_interval_s=.2)
    assert sim.steps == 6 and sim.step_retries == 0
    assert sim.min_dt == pytest.approx(.1) and sim.max_dt == pytest.approx(.1)
    with pytest.raises(ValueError, match="off the"):
        sim.step(.65)
    with pytest.raises(ValueError, match="constant"):
        list(sim.run(.8, .05))

    def fail(end, pressure_factor):
        raise FloatingPointError("unconverged")

    monkeypatch.setattr(sim, "_step_solution", fail)
    with pytest.raises(FloatingPointError, match="Fixed step"):
        sim.step(.7)
    assert sim.steps == 6 and sim.step_retries == 0


def test_inl_vessel_candidate_and_acceptance(tmp_path):
    from htgr_lite.pcc_benchmark import assessment, benchmark_deck, calculate

    deck, case = benchmark_deck("18-24-24", "both")
    assert [sum(r["columns"]) for r in deck.cards["fuel_ring"].values()] == [18, 24, 24]
    assert deck.cards["bypass_path"]["fuel_gap"]["fuel_ring"] == "middle"
    assert deck.case(case)["domain"] == "core"
    summary = calculate(tmp_path, "18-24-24", end=.1, save_interval=.1, enclosures="both")
    partial = assessment(summary)
    assert not partial["primary_expansion_ready"]
    assert partial["checks"]["fuel_peak_h"]["passed"] is None
    assert abs(summary["conservation"]["energy_error_J"]) < 1.
    # Exercise all five inclusive limits and each independent veto.
    simulated = dict(summary, duration_s=150 * 3600, initial={"rccs_W": 655500.},
                     peaks={"fuel_center_K": {"value": 854. + 273.15, "time_s": 37. * 3600},
                            "vessel_K": {"value": 300. + 273.15, "time_s": 89. * 3600}})
    assert assessment(simulated)["primary_expansion_ready"]
    for key, item, delta in (("fuel_center_K", "value", .01), ("fuel_center_K", "time_s", -1.),
                              ("vessel_K", "value", -.01), ("vessel_K", "time_s", 1.)):
        simulated["peaks"][key][item] += delta
        assert not assessment(simulated)["primary_expansion_ready"]
        simulated["peaks"][key][item] -= delta
    simulated["initial"]["rccs_W"] -= 1.
    assert not assessment(simulated)["primary_expansion_ready"]


def test_inl_decay_inference_keeps_scram_and_sets_late_balance():
    from htgr_lite.pcc_benchmark import benchmark_deck

    base, case = benchmark_deck("18-24-24")
    inferred, _ = benchmark_deck("18-24-24", decay="inferred-77h")
    card = inferred.case(case)
    assert all(card[name] for name in ("he_enclosure_convection", "cavity_enclosure_convection",
                                       "plenum_floor_convection"))
    name = card["shutdown"]
    assert inferred.signals[name].at(100.) == base.signals[name].at(100.)
    assert inferred.signals[name].at(77 * 3600.) * 350. == pytest.approx(1.235)
    assert base.model_input_sha256(base.case(case)) != inferred.model_input_sha256(card)


def test_flap_and_throttling_use_the_same_local_flow():
    sim = Simulation(Deck(), "s1b")
    valve = sim.mlsv
    rho = sim._fluid()["rho"][sim.main_return_cell]
    for flow in (157.1, 25., 2., 0., -2.):
        opening = valve.opening_at_flow(0.5, 0.5, flow, rho, sim.mlsv_open_form)
        drop = (sim.mlsv_open_form / rho + valve.resistance(.5, rho)) * flow * abs(flow)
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


def test_coastdown_credits_the_rotor_energy_lost_during_each_accepted_step():
    sim = Simulation(Deck(), "s1b")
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
    deck = Deck()
    deck.cards["case"]["s2"]["plenum_floor_convection"] = False
    sim = Simulation(deck, "s2")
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
    deck.cards["case"]["s2"]["fuel_rings"] = True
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


def test_s2_reflector_rows_conserve_inventory_and_close_each_shared_surface():
    deck = Deck()
    sim = Simulation(deck, "s2-reflector-combined")
    core, grid = sim.core, sim.core.model
    paths = sim.geometry.bypass_paths
    old_gap = deck.cards["bypass_path"]["outer_gap"]
    for key in ("A", "P"):
        total = sum(np.asarray(paths["220." + name][key])
                    for name in ("outer_gap_1", "outer_interface", "outer_gap_2"))
        np.testing.assert_allclose(total, old_gap[key])
    outer = deck.cards["ring"]["outer_reflector"]
    gross = np.pi * (outer["ro"]**2 - outer["ri"]**2)
    helium = sum(sim.loop.area[sim.loop.cells[name]] for name in paths
                 if paths[name]["wall"] in ("outer_reflector", "outer_reflector_2", "outer_interface"))
    np.testing.assert_allclose(grid.ring_areas["outer_reflector"] + grid.ring_areas["outer_reflector_2"] + helium, gross)
    assert core.bypass_targets["220.outer_rods"] == {("outer_reflector",): 1.}
    heat = Heat(sim.size)
    core.add_heat(heat, sim.temperature, sim.last_step.power, sim._fluid(), sim.cell_flow, sim.gas, sim.pressure)
    for name, (a, b) in grid.surface_gaps.items():
        gas = sim.loop.cells["220." + name]
        bulk_a, bulk_b = (core.cells[grid.slices[k,]] for k in (a, b))
        face_a, face_b = (core.cells[grid.slices[k]] for k in ((a, "face_out"), (b, "face_in")))
        for surface, bulk, opposite in ((face_a, bulk_a, face_b), (face_b, bulk_b, face_a)):
            for peer in (bulk, opposite, gas):
                assert np.all(heat.matrix[surface, peer] < 0)
            np.testing.assert_array_equal((heat.matrix[surface] < 0).sum(axis=1), 3)
            np.testing.assert_allclose(heat.matrix[surface].sum(axis=1), 0., atol=1e-8)
            np.testing.assert_array_equal(sim.solid_storage.mass[surface - sim.solid_cells.start], 0.)
        np.testing.assert_array_equal(heat.matrix[bulk_a, bulk_b], 0.)
        np.testing.assert_array_equal(heat.matrix[bulk_a, gas], 0.)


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


def test_iterative_cell_pressure_mode_is_unavailable():
    with pytest.raises(ValueError, match="retired"):
        Simulation(case="s2", cell_pressure=True)
    with pytest.raises(SystemExit) as error:
        main(["s2", "--cell-pressure"])
    assert error.value.code == 2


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
        assert all(f"T_K.{node}.17" in history["names"] for node in ("201", "202", "203"))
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
    duct_wall = next(wall for wall in sim.structures if wall.name == "HS-11")
    assert duct_wall.cells.shape == (4, 4)
    np.testing.assert_array_equal(duct_wall.inner, loop.cells["240"])
    np.testing.assert_array_equal(duct_wall.outer, loop.cells["120"][::-1])
    for node in ("120", "240"):
        cells = loop.cells[node]
        np.testing.assert_allclose(loop.length[cells], [1.38] * 4)
        assert loop.volume[cells].sum() == pytest.approx(5.52 * deck.cards["pipe"][node]["A"])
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
    assert len(loop.cells["400"]) == 8
    assert {"HS-10", "HS-11", "HS-13", "HS-07_upper", "HS-07_lower", "HS-09_lower_head", "HS-09_floor"} == {wall.name for wall in sim.structures}
    assert len(sim.core.vessel) == 5


def test_rpv_side_wall_radiates_over_the_r1_vessel_height():
    sim = Simulation(case="s0")
    core = sim.core
    sections = [part for part in sim.structures if part.rpv]
    assert {part.name for part in sections} == {"HS-07_upper", "HS-07_lower"}
    assert core.vessel_grid.shape == (5, 1)
    assert all(part.cells.shape == (1, 1) for part in sections)
    # R1 Table I.10: the side wall from z 0 to the RPV top at 1745.63 cm faces the RCCS.
    height = core.vessel_dz.sum() + sum(part.axial_length * len(part.inner) for part in sections)
    area = core.radiative_area.sum() + sum(part.area_out * len(part.inner) for part in sections)
    assert height == pytest.approx(17.4563)
    assert area == pytest.approx(2 * np.pi * 3.408 * 17.4563, rel=1e-9)
    assert all(part.emissivity == core.rccs_eps for part in sections)
    assert all(set(part.cells.ravel()) <= set(sim.rpv_cells) for part in sections)
    assert sim.record["vessel_K"] == np.max(sim.temperature[sim.rpv_cells])


@pytest.mark.parametrize("radial_cells", [1, 4])
def test_continuous_vessel_wall_spans_both_axial_joints(radial_cells):
    deck = Deck()
    deck.cards["case"]["s2"]["rpv_radial_nodes"] = radial_cells
    sim = Simulation(deck, "s2")
    core = sim.core
    for wall in (w for w in sim.structures if w.rpv):
        inner, outer, ua = wall.vessel_joint
        top = wall.name == "HS-07_upper"
        end = -1 if top else 0
        assert set(inner) == set(core.vessel_grid[end])
        assert set(outer) == set(wall.cells[0])
        area = np.pi * (core.ro**2 - core.ri**2)
        k = core.props.conductivity("pressure_vessel")
        assert sum(ua) == pytest.approx(2 * k * area / (core.vessel_dz[end] + wall.axial_length))
        heat = Heat(sim.size)
        wall.add_heat(heat, sim.temperature, sim._fluid(), sim.cell_flow, sim.gas, sim.pressure)
        link = -heat.matrix[np.ix_(np.unique(inner), np.unique(outer))]
        np.testing.assert_allclose(link.T, -heat.matrix[np.ix_(np.unique(outer), np.unique(inner))])
        assert link.sum() == pytest.approx(sum(ua))


def test_nodal_benchmark_matches_the_steady_nodal_diagram(tmp_path: Path):
    sim = Simulation(case="s0-loop-nodal")
    assert sim.stagnant_comparison_volume == pytest.approx(42.5)
    assert 0 < sim.record["comparison_stagnant_kg"] < sim.record["inventory_kg"]
    assert sim.record["pressure.230.Pa"] == pytest.approx(6337300.0)
    assert sim.record["pressure.150.Pa"] - sim.record["pressure.230.Pa"] == pytest.approx(25800.)
    assert sim.record["device.100.outlet_Pa"] > sim.record["device.100.inlet_Pa"] > 0
    np.testing.assert_allclose(sim.parallel_core.cell_drop.sum(axis=1), 25800., atol=1e-5)
    assert sim.core.vessel_grid.shape == (5, 1)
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


def test_s2_bypass_geometry_and_cellwise_sg_storage():
    sim, rows = run("s2", 35)
    loop = sim.loop
    paths = tuple(sim.geometry.bypass_paths)
    assert len(paths) == 9
    assert all(len(loop.cells[path]) == 17 for path in paths)
    assert "220" not in loop.cells
    assert len(loop.names) == 246
    np.testing.assert_allclose(sum(loop.area[loop.cells[p]] for p in paths), sim.geometry.cells["220"]["area"])
    heat, *_ = sim._assemble(sim.last_step, np.zeros(len(loop.names)), sim._fluid())
    grid = sim.core.model
    for wall in (("permanent_reflector", "face_out"), ("core_barrel", "face_in")):
        cells = sim.core.cells[grid.slices[wall]]
        assert np.all(heat.matrix[loop.cells["220.barrel_gap"], cells] < 0)
    assert sim.core.bypass_targets["220.fuel_gap"] == {("middle", "block"): 1.}
    geometry = sim.geometry
    np.testing.assert_allclose(geometry.cells["220.inner_cooling"]["area"], 96 * np.pi * .01336594**2 / 4)
    for role in ("inner_reflector", "outer_reflector"):
        ri, ro = grid.ring_bounds[role]
        void = sum(geometry.cells[p]["area"] for p,c in geometry.bypass_paths.items() if c["wall"] == role)
        np.testing.assert_allclose(grid.ring_areas[role] + void, np.pi * (ro**2 - ri**2))
    ri, ro = grid.ring_bounds["permanent_reflector"][1], grid.ring_bounds["core_barrel"][0]
    np.testing.assert_allclose(geometry.cells["220.barrel_gap"]["diameter"], 2 * (ro - ri))
    from htgr_lite.pcc_bypass_audit import forward_head_check
    check = forward_head_check(Simulation(case="s2"))
    assert check["head_kPa"] == pytest.approx(25.8)
    assert check["bypass_pct"] == pytest.approx(10.8, abs=.05)
    assert check["max_branch_flow_difference_kg_s"] < 1e-7
    row = rows[-1]
    assert row["primary_flow_kg_s"] == 0
    assert all(row[f"core_flow.{node}.inlet_kg_s"] < 0 for node in sim.geometry.fuel_channels.values())
    assert row["core_flow.220.outer_rods.inlet_kg_s"] > 0
    assert sim.core_flow.sum() == pytest.approx(0, abs=1e-10)
    solid_temperature = sim.temperature[sim.solid_cells]
    caps = sim.solid_storage.capacity(solid_temperature)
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
    for section in geo["vessel_extensions"].values():
        np.testing.assert_allclose(section["radial_faces_m"], [3.275, 3.408])
    temperatures = (path / "temperatures.csv").read_text(encoding="utf-8").splitlines()
    assert sum(row.startswith("T_K.HS-07.") for row in temperatures) == 20
    assert any(row.startswith("T_K.HS-07.5.4,") for row in temperatures)
    final = json.loads((path / "summary.json").read_text(encoding="utf-8"))["final"]
    assert final["rccs_air_kg_s"] > 0
    assert final["rccs_air_out_K"] > Deck().one("rccs")["ambient_K"]


@pytest.mark.parametrize("case, bypass_count", [("s2", 9), ("s3", 9)])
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
    assert sum(cell.state.startswith("T_K.HS-07") for cell, _ in assembly) == 7


def test_geometry_change_changes_churchill_and_core_heat_transfer(tmp_path: Path):
    deck = Deck()
    base = Simulation(deck, "s0")
    path = tmp_path / "edited.inp"
    lines = deck.path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(lines):
        fields = line.split()
        if fields[:2] in (["channel", "200"], ["channel", "210"]):
            diameters = deck.cards["channel"][fields[1]]["D"]
            index = next(i for i, field in enumerate(fields) if field.startswith("D="))
            fields[index] = "D=" + ":".join(str(1.02 * d) for d in diameters)
            lines[i] = " ".join(fields)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    changed = Simulation(Deck(path), "s0")
    assert changed.record["primary_friction_Pa"] < base.record["primary_friction_Pa"]
    assert changed.rates["core_inner_UA_W_K"] < base.rates["core_inner_UA_W_K"]


def test_coolant_and_solid_properties_are_used_in_a_timestep():
    sim, rows = run("s3", 1.0)
    assert sim.solid_properties.mode == "temperature_fluence"
    assert sim.solid_properties.conductivity("graphite_H451", 600) != pytest.approx(
        sim.solid_properties.conductivity("graphite_H451", 1100))
    first, last = rows[0], rows[-1]
    assert first["cp_core_inlet_J_kgK"] == 5195
    assert last["mu_core_inlet_Pa_s"] != pytest.approx(first["mu_core_inlet_Pa_s"], rel=1e-6, abs=0)
    assert last["k_core_inlet_W_mK"] != pytest.approx(first["k_core_inlet_W_mK"])
    assert last["core_inner_UA_W_K"] != pytest.approx(first["core_inner_UA_W_K"])
    assert last["primary_friction_Pa"] != pytest.approx(first["primary_friction_Pa"])


def test_s_core_cli_keeps_partial_fuel_assessment_pending(tmp_path):
    from htgr_lite.pcc_benchmark import s_core_deck

    assert main(["S-core", "--decay", "extrapolated-decay", "--end", "1", "--output", str(tmp_path)]) == 0
    run = tmp_path / "s-core"
    report = json.loads((run / "core_assessment.json").read_text(encoding="utf-8"))
    assert report["core_passed"] is None and report["decay"] == "extrapolated-decay"
    assert set(report["fuel_checks"]) == {"fuel_peak_C", "fuel_peak_h"}
    with (run / "history.csv").open() as history:
        assert "inner_center_C" in history.readline()
    deck = s_core_deck()
    assert deck.case("s-core")["domain"] == "core"
    assert deck.case("s-core")["asymmetric_barrel_film"]
    common = Deck()
    reference, actual = (Simulation(d, "s-core") for d in (deck, common))
    assert reference.state_names == actual.state_names
    np.testing.assert_array_equal(reference.temperature, actual.temperature)
    np.testing.assert_array_equal(reference.face_flow, actual.face_flow)
    for decay, name in (("extrapolated-decay", "shutdown-pcc-low"), ("deck", "shutdown-pcc-psid")):
        signal = s_core_deck(decay).signals["shutdown-pcc"]
        np.testing.assert_array_equal(common.signals[name].times, signal.times)
        np.testing.assert_array_equal(common.signals[name].values, signal.values)


def test_s_primary_connects_nominal_vessel_and_balances_both_flow_routes():
    from htgr_lite.pcc_benchmark import s_core_deck, s_primary_deck

    vessel = s_core_deck()
    sim = Simulation(s_primary_deck(), "s-primary")
    loop = sim.loop
    common = Deck()
    for kind in ("core", "channel", "fuel_ring", "bypass_path", "rccs", "loss", "wall"):
        for name, fields in vessel.cards[kind].items():
            assert common.cards[kind][name] == fields
    for case in common.cards["case"]:
        config = common.case(case)
        for key in ("fuel_rings", "outer_reflector_rows", "local_barrel_film",
                    "rated_bypass_at_core_dp", "shared_barrel_faces", "permanent_radial_nodes"):
            assert config[key] == vessel.case("s-core")[key]
    assert sim.closed and not sim.fixed_outlet_pressure and sim.sg.model == "SG-R"
    assert sim.scs_cooler and sim.circulator and not sim.signals.get("scs")
    assert [col.count for col in sim.core.model.columns] == [18, 24, 24]
    assert len(sim.geometry.bypass_paths) == 9 and loop.rated_plenum_drop == 25800
    fractions = loop.rated_core_flow / loop.rated_flow
    for route in (loop.main_route, loop.scs_route):
        np.testing.assert_allclose(route[loop.core_feed_edges], fractions, atol=1e-12)
        np.testing.assert_allclose(loop.balance(route), 0, atol=1e-12)
    assert sim.record["sg_W"] + sim.record["rccs_W"] == pytest.approx(
        sim.record["power_W"] + sim.record["pump_W"], abs=1.)
    assert [sim.signals["flow"].at(t) for t in (0, 30, 60)] == [1, .5, 0]


def test_pcc_decay_extrapolation_and_window_controls():
    from htgr_lite.pcc_benchmark import benchmark_deck

    def curve(name, window=False):
        deck, case = benchmark_deck("18-24-24", decay=name, decay_window_only=window)
        return deck.signals[deck.case(case)["shutdown"]]

    nominal = curve("inl-proxy")
    low = curve("extrapolated-decay")
    slope = np.log(nominal.at(36*3600)/nominal.at(26*3600)) / np.log(36/26)
    for h in (0, 2, 4, 26, 60, 150):
        assert low.at(h*3600) == pytest.approx(nominal.at(h*3600))
    for h in (4 + 30/3600, 10, 20):
        assert low.at(h*3600) == pytest.approx(nominal.at(26*3600) * (h/26)**slope)
    for name in ("deck", "extrapolated-decay"):
        alternate, control = curve(name), curve(name, True)
        for t in (4*3600, 10*3600, 10*3600+30, 20*3600, 60*3600, 60*3600+30, 150*3600):
            expected = alternate if 10*3600 < t <= 60*3600 else nominal
            assert control.at(t) == pytest.approx(expected.at(t))


def test_central_reflector_split_preserves_inventory_and_coolant_connections():
    from htgr_lite.pcc_benchmark import s_core_deck

    old = Simulation(s_core_deck(), "s-core")
    new = Simulation(s_core_deck(split_central_reflector=True), "s-core")
    a, b = old.core.model, new.core.model
    names = ("central_ring_1", "central_ring_2_solid", "inner_reflector")
    assert old.model_input_sha256 != new.model_input_sha256
    np.testing.assert_allclose(sum(b.ring_areas[n] for n in names), a.ring_areas["inner_reflector"])
    for sim, rows in ((old, ["inner_reflector"]), (new, names)):
        plenum = sim.plenum_radiation
        floor = sum(plenum.areas[plenum.labels.index(n)] for n in rows)
        assert floor == pytest.approx(a.ring_areas["inner_reflector"][0])
    for k in ("area", "diameter", "volume"):
        np.testing.assert_array_equal(getattr(old.loop, k), getattr(new.loop, k))
    np.testing.assert_allclose(sum(new.core.bypass_targets["220.inner_gap"].values()), 1.)
    for path in ("220.inner_cooling", "220.inner_rods"):
        assert new.core.bypass_targets[path] == {("inner_reflector",): 1.}
    assert b.surface_gaps["central_interface"] == names[:2]


def test_pcc_inner_barrel_film_recovers_laminar_wall_modes():
    from htgr_lite.pcc_benchmark import benchmark_deck

    deck, case = benchmark_deck("18-24-24")
    sim = Simulation(deck, case)
    core, state = sim.core, sim._fluid()
    gas = sim.loop.cells["220.barrel_gap"]
    ref = core.cells[core.model.slices["permanent_reflector", "face_out"]]
    barrel = core.cells[core.model.slices["core_barrel", "face_in"]]
    state["rho"][gas] = 1e-4  # Isolate the forced laminar limit.
    temperature = sim.temperature.copy()
    area = 4 * sim.loop.area[gas] * sim.loop.length[gas] / sim.loop.diameter[gas]
    scale = area * state["k"][gas] / sim.loop.diameter[gas]
    for other_wall in (-10., 10.):
        temperature[ref] = temperature[gas] + 10.
        temperature[barrel] = temperature[gas] + other_wall
        heat = Heat(sim.size)
        core.add_heat(heat, temperature, sim.last_step.power, state, sim.cell_flow * 0,
                      sim.gas, sim.pressure, air_flow=sim.rates["rccs_air_kg_s"])
        solid = Heat(sim.size)
        core.model.add_conduction(solid, core.cells, temperature, sim.gas, sim.pressure)
        idx = np.r_[ref, barrel, gas]
        # Subtract pure radiation and use only the paired helium links.
        g = -(heat.matrix - solid.matrix)[np.ix_(idx, idx)]
        np.fill_diagonal(g, 0.)
        flux = (g * (temperature[idx, None] - temperature[idx])).sum(axis=1)
        qr, qb, qgas = np.split(flux, 3)
        np.testing.assert_allclose(qr + qb + qgas, 0., atol=1e-8)
        # Finite concentric wall areas differ by 0.12% in this narrow slit.
        nu = 4. if other_wall < 0 else 140/17
        np.testing.assert_allclose(qr/scale, 5*nu, rtol=.002)
        np.testing.assert_allclose(qb/scale, other_wall*nu/2, rtol=.002)


def test_pcc_barrel_gap_closes_both_wall_faces_in_either_direction():
    from htgr_lite.minilite.core import EMISSIVITY, STEFAN_BOLTZMANN, barrel_gap_surfaces
    from htgr_lite.minilite.loop import Helium

    gas, pressure = Helium(), 6.3373e6
    ri, ro = 3.049, 3.275
    b, v = np.array([650., 520., 600.]), np.array([520., 650., 600.])
    rb = ri * np.log(ri / 3.011) / 17.8
    rv = ri * np.log(3.3415 / ro) / 40.
    hot, cold, (hr, hk, hn), coefficient = barrel_gap_surfaces(gas, pressure, ri, ro, b, v, rb, rv, True)
    flux = coefficient * (b - v)
    for resistance_drop in ((b - hot) / rb, (cold - v) / rv):
        np.testing.assert_allclose(flux, resistance_drop, rtol=1e-8, atol=1e-6)
    eps = 1 / (1 / EMISSIVITY + ri / ro * (1 / EMISSIVITY - 1))
    rad = eps * STEFAN_BOLTZMANN * (hot**4 - cold**4)
    np.testing.assert_allclose(hr * (hot - cold), rad)
    np.testing.assert_allclose(flux, rad + (hk + hn) * (hot - cold), rtol=1e-8)
    assert flux[0] > 0 > flux[1] and flux[2] == 0
    assert hn[0] > 0 and hn[2] == 0


def test_pcc_barrel_riser_film_uses_the_barrel_wall_temperature():
    from htgr_lite.pcc_benchmark import benchmark_deck

    deck, case = benchmark_deck("18-24-24")
    sim = Simulation(deck, case)
    core, state = sim.core, sim._fluid()

    def barrel_to_riser(temperature):
        heat = Heat(sim.size)
        core._vessel_heat(heat, temperature, state, np.zeros_like(sim.cell_flow), sim.gas, sim.pressure)
        return -heat.matrix[np.ix_(core.barrel, core.riser)]

    initial = barrel_to_riser(sim.temperature)
    altered = sim.temperature.copy()
    altered[core.vessel_grid[:, 0]] += 60.
    np.testing.assert_array_equal(barrel_to_riser(altered), initial)
    altered[core.barrel] += 60.
    assert not np.allclose(barrel_to_riser(altered), initial)


def test_pcc_permanent_reflector_refinement_preserves_inventory_and_top_boundary():
    from htgr_lite.pcc_benchmark import benchmark_deck

    deck, case = benchmark_deck("18-24-24", decay="inl-proxy")
    signal = deck.signals[deck.case(case)["shutdown"]]
    assert signal.at(77 * 3600) * 350 == pytest.approx(1.23375)
    assert np.all(np.diff(signal.values) <= 0)
    base = Simulation(deck, case)
    deck.cards["case"][case]["permanent_radial_nodes"] = 3
    refined = Simulation(deck, case)
    assert base.model_input_sha256 != refined.model_input_sha256
    for sim in (base, refined):
        grid = sim.core.model
        capacity = sim.solid_storage.capacity(np.full_like(sim.temperature[sim.solid_cells], 800.))
        idx = np.concatenate([sim.core.cells[grid.slices[name,]] for name in grid.permanent_shells])
        stored = capacity[idx - sim.solid_cells.start].sum()
        radiation = sim.plenum_radiation
        lengths = [radiation.floor_length[radiation.labels.index(name)] for name in grid.permanent_shells]
        if sim is base:
            one_capacity, one_length = stored, lengths[0]
        else:
            assert stored == pytest.approx(one_capacity)
            assert lengths == pytest.approx([one_length] * 3)


def test_benchmark_rccs_lower_head_closes_both_rated_heat_balances():
    from htgr_lite.pcc_benchmark import benchmark_deck
    from htgr_lite.s2_heat_paths import heat_paths

    for view in (None, 0):
        deck, case = benchmark_deck("18-24-24", lower_head_view=view)
        sim = Simulation(deck, case)
        q = {path: values[0] for path, values in heat_paths(sim).items()}
        assert q["inside_to_vessel_steel"] == pytest.approx(q["vessel_steel_to_panel"], abs=.01)
        assert q["inlet_he_lower_head"] == pytest.approx(q["lower_head_panel"], abs=.01)
        exterior = q["side_panel"] + q["head_panel"] + q["lower_head_panel"]
        assert exterior == pytest.approx(sim.record["rccs_W"], abs=.01)
        if view == 0:
            assert q["lower_head_panel"] == 0
            assert exterior < nominal_removal
        else:
            assert q["lower_head_panel"] > 0
            assert exterior == pytest.approx(690000., rel=.05)
            nominal_removal = exterior


def test_vessel_bypass_split_tracks_heated_resistance_and_hole_diameter():
    from htgr_lite.pcc_benchmark import benchmark_deck, rated_pressure_check
    from htgr_lite.pcc_bypass_audit import forward_head_check

    # Reference flows were obtained before the separate barrel-gap faces were added.
    deck, case = benchmark_deck("18-24-24", lower_head_view=0, legacy_barrel_gap=True)
    sim = Simulation(deck, case)
    replay = forward_head_check(sim)
    assert replay["head_kPa"] == pytest.approx(25.8, abs=1e-6)
    assert replay["bypass_pct"] == pytest.approx(10.8, abs=1e-5)
    assert replay["max_branch_flow_difference_kg_s"] < 1e-7
    assert np.all(sim.parallel_core.loss_coeff >= 0)
    assert sim.loop.rated_flow * sim.loop.shares["220.fuel_gap"] == pytest.approx(.67583, abs=1e-5)

    deck.cards["bypass_path"]["inner_cooling"]["diameter_m"] = .0127
    smaller = rated_pressure_check(Simulation(deck, case))
    assert smaller["model_common_head_kPa"] == pytest.approx(25.8)
    assert smaller["rated_bypass_pct"] == pytest.approx(10.65194, abs=1e-5)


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

"""Run and assess the INL 2010 vessel-only PCC benchmark."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .__main__ import ring_observations, run_to_directory
from .minilite.deck import DEFAULT_DECK, Deck, Signal
from .minilite.core import Heat
from .minilite.loop import GRAVITY, friction_dp
from .minilite.sim import Simulation
from .s2_heat_paths import heat_paths


DECK = Path(__file__).with_name("mhtgr350_inl_pcc.inp")


def benchmark_deck(partition, enclosures="both", decay="deck", *, legacy_bypass=False, lower_head_view=None,
                   legacy_barrel_gap=False, symmetric_barrel_film=False, decay_window_only=False, source=DECK):
    deck = Deck(source)
    card = deck.case("pcc-42-24")
    if symmetric_barrel_film or legacy_barrel_gap or legacy_bypass:
        card.pop("asymmetric_barrel_film", None)
    if legacy_barrel_gap or legacy_bypass:
        card.pop("barrel_gap_faces", None)
    if legacy_bypass:
        del deck.cards["bypass_path"]["inner_cooling"]
        deck.order.remove(("bypass_path", "inner_cooling"))
        card.pop("rated_bypass_at_core_dp")
        card.pop("local_barrel_film", None)
        if lower_head_view is None:
            lower_head_view = 0.  # Historical benchmark also used an adiabatic lower head.
    if lower_head_view is not None:
        head = deck.cards["wall"]["HS-09_lower_head"]
        if not 0 <= lower_head_view <= 1:
            raise ValueError("Lower head view factor must be between zero and one")
        if lower_head_view == 0:
            for field in ("radiation", "emissivity", "panel_view_factor"):
                head.pop(field)
        else:
            head["panel_view_factor"] = lower_head_view
    case = f"pcc-{partition}"
    if partition == "18-24-24":
        # INL §8.1.1: three fuel rings. Only the middle ring wets the core gap.
        rings = deck.cards["fuel_ring"]
        rings["201"]["columns"] = (6, 12)
        deck.cards["fuel_ring"] = {"201": rings["201"],
                                   "202": dict(rings["203"], role="middle"),
                                   "203": rings["203"]}
        deck.cards["bypass_path"]["fuel_gap"]["fuel_ring"] = "middle"
        card["description"] = "INL 2010 PCC vessel, separate inner / middle / outer fuel rings"
    elif partition == "18-48":
        # Same 18/24/24 physical rows. The middle row now belongs to Outer.
        deck.cards["fuel_ring"]["201"]["columns"] = (6, 12)
        deck.cards["fuel_ring"]["203"]["columns"] = (48, 0)
        deck.cards["bypass_path"]["fuel_gap"]["fuel_ring"] = "outer"
        card["description"] = "INL PCC vessel benchmark, 18 inner / 48 outer"
    elif partition != "42-24":
        raise ValueError(f"Unknown PCC partition {partition}")
    if enclosures not in ("none", "air", "helium", "both"):
        raise ValueError(f"Unknown enclosure sensitivity {enclosures}")
    card["he_enclosure_convection"] = enclosures in ("helium", "both")
    card["cavity_enclosure_convection"] = enclosures in ("air", "both")
    card["plenum_floor_convection"] = True
    if decay == "inferred-77h":
        # Fig. 8-8 and §8.1.2 give a single late-time constraint. Preserve
        # the tabulated early scram through 100 s and its late-time slopes.
        name = card["shutdown"]
        rated = deck.one("plant")["power_W"]
        ratio = 1.235e6 / (rated * deck.signals[name].at(77 * 3600.))
        table = deck.cards["signal"][name]
        table["values"] = tuple(v * ratio if t >= 3600 else v
                                for t, v in zip(table["t_s"], table["values"], strict=True))
        deck.signals[name] = Signal.read(table)
    elif decay in ("inl-2012-shape", "inl-proxy", "extrapolated-decay"):
        # Independent sensitivity. The first plot is scaled HTTF (time x2,
        # power x32); the last three points are from the MHTGR curve.
        # INL/EXT-12-24701 Figs. 6-38 and 6-37, respectively.
        points = ((26, 1.74117), (36, 1.57578), (42, 1.50322), (60, 1.34230),
                  (77, 1.23375), (84, 1.19835), (90, 1.17000), (120, 1.05382), (150, .96627))
        name = card["shutdown"]
        table = deck.cards["signal"][name]
        # Proxy: join the last PSID knot before 20 h to the first legible
        # scaled point at 26 h. Leave 20 h as interpolation, not a source datum.
        early_end = 20 if decay == "inl-2012-shape" else 10
        early = [(t, v) for t, v in zip(table["t_s"], table["values"], strict=True) if t <= early_end * 3600]
        rated = deck.one("plant")["power_W"]
        if decay == "extrapolated-decay":
            # Replay the 20 h audit at every 30 s integration endpoint.
            # Preserve the state at 4 h, join the extrapolated curve on
            # the next step, then rejoin the published knots at 26 h.
            start = 4 * 3600.
            first = start + 30.
            (h1, q1), (h2, q2) = points[:2]
            slope = np.log(q2 / q1) / np.log(h2 / h1)
            early = [(t, v) for t, v in early if t < start]
            early.extend([(start, deck.signals[name].at(start)),
                          (first, q1 * (first / (3600 * h1))**slope * 1e6 / rated)])
        values = early + [(h * 3600, mw * 1e6 / rated) for h, mw in points]
        if decay in ("inl-proxy", "extrapolated-decay"):
            # Continue with the PSID log slopes beyond the observed time range.
            end_time = 166 * 3600.
            end_fraction = .92771e6 / rated
            values.append((end_time, end_fraction))
            tail_scale = end_fraction / deck.signals[name].at(end_time)
            values.extend((t, v * tail_scale) for t, v in zip(table["t_s"], table["values"], strict=True)
                          if t > end_time)
        table["t_s"], table["values"] = zip(*values)
        deck.signals[name] = Signal.read(table)
    elif decay != "deck":
        raise ValueError(f"Unknown decay heat input {decay}")
    if decay_window_only:
        if decay not in ("deck", "extrapolated-decay"):
            raise ValueError("The window control compares PSID or extrapolated decay against the nominal curve")
        baseline, baseline_case = benchmark_deck(partition, enclosures, "inl-proxy", source=source)
        base = baseline.signals[baseline.case(baseline_case)["shutdown"]]
        name = card["shutdown"]
        alternate = deck.signals[name]
        start, stop = 10 * 3600., 60 * 3600.
        # On the common 30 s grid the BDF1 right endpoints use the alternate
        # only in (10 h, 60 h]. Preserve both original curves elsewhere.
        times = sorted(set(t for t in base.times if t <= start or t > stop)
                       | set(t for t in alternate.times if start < t <= stop)
                       | {start, start + 30., stop, stop + 30.})
        table = deck.cards["signal"][name]
        table["t_s"] = tuple(times)
        table["values"] = tuple((alternate if start < t <= stop else base).at(t) for t in times)
        deck.signals[name] = Signal.read(table)
    deck.cards["case"][case] = card
    return deck, case


def s_core_deck(decay="inl-proxy", source=DECK, *, split_central_reflector=False):
    """Use the vessel-only PCC thermal boundaries for the fuel acceptance case."""
    deck, case = benchmark_deck("18-24-24", decay=decay, source=source)
    deck.cards["case"]["s-core"] = dict(deck.case(case), description="S-core: INL PCC fuel peak assessment",
                                        permanent_radial_nodes=3, grid_s=(0., 60., 300., 3600.),
                                        dt_s=(.05, .5, 5., 30.))
    if split_central_reflector:
        deck.cards["case"]["s-core"]["split_central_reflector"] = True
    return deck


def s_core_assessment(summary, decay):
    result = assessment(summary)
    fuel = {k: v for k, v in result["checks"].items() if k.startswith("fuel_")}
    passed = all(check["passed"] for check in fuel.values()) if result["complete_transient"] else None
    return dict(scenario="S-core", decay=decay, reference=result["reference"],
                duration_s=summary["duration_s"], complete_transient=result["complete_transient"],
                fuel_checks=fuel, core_passed=passed)


def s_primary_deck(primary_source=DEFAULT_DECK):
    """Load the common primary circuit, including its benchmark vessel cards."""
    return Deck(primary_source)


def rated_temperatures(sim):
    core = sim.core
    grid = core.model
    temperatures = {}
    for col in grid.columns:
        cells = core.cells[grid.slices[col.label, "fuel"]]
        temperatures[col.label + "_compact_active_height"] = np.average(sim.temperature[cells], weights=grid.dz[col.fuel])
    for ring in grid.rings:
        cells = core.cells[grid.slices[(ring,)]]
        temperatures[ring] = np.average(sim.temperature[cells], weights=grid.dz)
    if grid.central_gap_walls:
        shells = ("central_ring_2_solid", "inner_reflector")
        weights = np.array([grid.ring_areas[n] * grid.dz for n in shells])
        temperatures["central_ring_2_combined"] = np.average(
            [sim.temperature[core.cells[grid.slices[n,]]] for n in shells], weights=weights)
    if len(grid.permanent_shells) > 1:
        shells = grid.permanent_shells
        temperatures["permanent_reflector"] = np.average(
            [temperatures[name] for name in shells], weights=[grid.ring_areas[name] for name in shells])
    walls = [s for s in sim.structures if s.rpv]
    vessel_T = [sim.temperature[core.vessel_grid].ravel(), *(sim.temperature[s.cells].ravel() for s in walls)]
    volumes = [(core.vessel_dz[:, None] * core.vessel_area).ravel(),
               *((np.ones_like(s.cells) * s.axial_area * s.axial_length).ravel() for s in walls)]
    temperatures["vessel_cylinder_full_steel"] = np.average(np.concatenate(vessel_T), weights=np.concatenate(volumes))
    temperatures["vessel_cylinder_riser_span"] = np.average(vessel_T[0], weights=volumes[0])
    return {k: float(v - 273.15) for k, v in temperatures.items()}


def rated_pressure_check(sim, *, plenum_drop_kPa=25.8):
    """Bound bypass capacity at a specified plenum drop using rated local properties."""
    model = sim.parallel_core
    state = sim._fluid()
    rho, mu = state["rho"][model.cells], state["mu"][model.cells]
    gravity = GRAVITY * (rho * model.dz).sum(axis=1)
    reference = plenum_drop_kPa * 1000.
    capacity = {}
    for i, name in enumerate(sim.geometry.core_channels):
        if name not in sim.geometry.bypass_paths:
            continue

        def residual(flow):
            friction = friction_dp(flow, rho[i], mu[i], model.length[i], model.diameter[i],
                                   model.area[i], roughness=model.roughness, phi_s=model.phi[i])
            return friction.sum() + gravity[i] - reference

        capacity[name] = brentq(residual, 0., sim.loop.rated_flow)
    bypass_flow = sum(flow for name, flow in zip(sim.geometry.core_channels, model.rated, strict=True)
                      if name in capacity)
    return dict(model_common_head_kPa=model.rated_head / 1000., reference_kPa=reference / 1000.,
                nominal_bypass_kg_s=bypass_flow, rated_bypass_pct=100 * bypass_flow / sim.loop.rated_flow,
                rated_split_method=("heated_common_head" if sim.loop.rated_plenum_drop is not None
                                    else "inlet_properties_fixed_total_bypass"),
                friction_only_capacity_kg_s=sum(capacity.values()), capacity_by_path_kg_s=capacity)


def infer_barrel_gap(deck, case):
    """Fit the annular clearance to Table 8-4 with the selected rated flow model."""
    card = deck.cards["case"][case]

    def reynolds_error(width):
        card["reflector_barrel_gap_m"] = width
        sim = Simulation(deck, case)
        cells = sim.loop.cells["220.barrel_gap"][sim.core.model.columns[0].fuel]
        re = sim.loop.reynolds(sim.cell_flow, sim._fluid()["mu"])[cells]
        return np.average(re, weights=sim.loop.length[cells]) - 12592.

    # The 1 mm inter-block gap and the upper bracket bound the numerical
    # search; neither is a measurement of this reflector/barrel clearance.
    width = brentq(reynolds_error, .001, .005, xtol=1e-9)
    card["reflector_barrel_gap_m"] = width
    return width


def reheat_diagnostics(history):
    """The post-coastdown heatup is distinct from the all-time maximum at t=0."""
    peak = None
    crossing = previous = None
    with history.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            t = float(row["time_s"])
            difference = float(row["rccs_W"]) - float(row["power_W"])
            if crossing is None and previous and previous[1] < 0 <= difference:
                t0, d0 = previous
                crossing = (t0 - d0 * (t - t0) / (difference - d0)) / 3600.
            previous = t, difference
            value = float(row["fuel_center_K"]) - 273.15
            if t >= 4 * 3600 and (peak is None or value > peak["value_C"]):
                peak = dict(value_C=value, time_h=t / 3600.)
    return dict(sampled_fuel_max_from_4h=peak, interpolated_first_rccs_decay_crossing_h=crossing)


def uniform_shell_check(sim, cells=None, wall_C=218.):
    """Solve the panel balance with specified cylinder cells held isothermal."""
    core = sim.core
    temperature = sim.temperature.copy()
    temperature[sim.rpv_cells if cells is None else cells] = wall_C + 273.15
    state = sim._fluid()

    def panel_balance(panel_K):
        temperature[core.panel] = panel_K
        heat = Heat(sim.size)
        core.add_heat(heat, temperature, sim.rated_power, state, sim.cell_flow, sim.gas, sim.pressure)
        for wall in sim.structures:
            wall.add_heat(heat, temperature, state, sim.cell_flow, sim.gas, sim.pressure)
        return heat

    def residual(panel_K):
        heat = panel_balance(panel_K)
        return heat.rhs[core.panel] - heat.matrix[core.panel] @ temperature

    panel_K = brentq(residual, core.ambient, max(temperature))
    heat = panel_balance(panel_K)
    return dict(prescribed_cylinder_C=wall_C, panel_C=panel_K - 273.15,
                rccs_MW=heat.removals(temperature)["rccs"] / 1e6,
                assumption="Specified cylinder steel held isothermal; remaining structures held at model rated temperatures.")


def upper_shell_inference(sim):
    """Diagnose the exterior heat deficit by varying only the upper extension."""
    upper, = (s for s in sim.structures if s.shield is not None)
    cells = upper.cells.ravel()

    def heat_at(temp):
        return uniform_shell_check(sim, cells, temp)["rccs_MW"]

    lower = sim.core.ambient - 273.15
    upper_C = float(sim.temperature.max()) - 273.15
    return dict(rated_outer_surface_C=float(sim.temperature[upper.cells[0, -1]] - 273.15),
                imposed_upper_218_rccs_MW=heat_at(218.),
                required_uniform_upper_C_for_0690_MW=brentq(lambda t: heat_at(t) - .690, lower, upper_C)
                if heat_at(lower) <= .690 <= heat_at(upper_C) else None)


def assessment(summary):
    complete = summary["duration_s"] >= 150 * 3600
    checks = {}

    def compare(name, value, reference, tolerance):
        delta = None if value is None else value - reference
        checks[name] = dict(value=value, reference=reference, tolerance=tolerance, delta=delta,
                            passed=None if delta is None else abs(delta) <= tolerance + 1e-10)

    compare("rated_rccs_MW", summary["initial"]["rccs_W"] / 1e6, .690, .690 * .05)
    for key, label, temp, hour in (("fuel_center_K", "fuel", 844., 42.), ("vessel_K", "vessel", 310., 84.)):
        peak = summary["peaks"][key]
        compare(label + "_peak_C", peak["value"] - 273.15 if complete else None, temp, 10.)
        compare(label + "_peak_h", peak["time_s"] / 3600 if complete else None, hour, 5.)
    return dict(reference="INL/EXT-10-19803, Table 8-1 and section 8.1.2; 350 MW base PCC",
                duration_s=summary["duration_s"], complete_transient=complete,
                primary_expansion_ready=all(c["passed"] is True for c in checks.values()), checks=checks)


def calculate(output, partition, step_scale=None, *, end=None, save_interval=60., enclosures="both",
              staged=False, decay=None, fit_barrel=False, legacy_bypass=False, lower_head_view=None,
              permanent_nodes=None, shared_riser_film=False, legacy_barrel_gap=False, symmetric_barrel_film=False,
              decay_window_only=False, split_central_reflector=False):
    if decay is None:
        decay = "deck" if legacy_bypass else "inl-proxy"
    if permanent_nodes is None:
        permanent_nodes = 1 if legacy_bypass else 3
    if step_scale is None:
        # A 60 s late step changes the hottest axial vessel cell on the broad
        # plateau. The 30 s and 15 s solutions select the same cell and time.
        revised = decay in ("inl-proxy", "extrapolated-decay") or decay_window_only
        step_scale = .5 if staged and revised and not legacy_bypass else 1.
    if not np.isfinite(step_scale) or step_scale <= 0:
        raise ValueError("The step scale must be positive")
    deck, case = benchmark_deck(partition, enclosures, decay, legacy_bypass=legacy_bypass,
                                lower_head_view=lower_head_view, legacy_barrel_gap=legacy_barrel_gap,
                                symmetric_barrel_film=symmetric_barrel_film, decay_window_only=decay_window_only)
    card = deck.cards["case"][case]
    if shared_riser_film:
        card.pop("local_barrel_film", None)
    card["permanent_radial_nodes"] = permanent_nodes
    if split_central_reflector:
        card["split_central_reflector"] = True
    width = infer_barrel_gap(deck, case) if fit_barrel else None
    if staged:
        card["grid_s"] = (0., 60., 300., 3600.)
        card["dt_s"] = tuple(dt * step_scale for dt in (.1, 1., 10., 60.))
    else:
        card["dt_s"] *= step_scale
    sim = Simulation(deck, case)
    rated = rated_temperatures(sim)
    pressure_check = rated_pressure_check(sim)
    rated_heat = {key: value[0] for key, value in heat_paths(sim).items()}
    # Diagnostic assemblies mutate cached surface operators. Use a separate
    # instance for the imposed-wall calculation so integration starts cleanly.
    diagnostic = Simulation(deck, case)
    imposed = uniform_shell_check(diagnostic)
    upper_shell = upper_shell_inference(diagnostic)
    summary = run_to_directory(output, sim, sim.duration if end is None else end,
                               save_interval=save_interval, observations=ring_observations)
    report = dict(assessment(summary), partition=partition, enclosures=enclosures, decay=decay,
                  decay_window_only=decay_window_only,
                  permanent_radial_nodes=permanent_nodes,
                  shutdown_signal=deck.cards["signal"][card["shutdown"]], rated_structure_C=rated,
                  fitted_barrel_gap_m=width, rated_heat_paths_W=rated_heat,
                  lower_head_view_factor=deck.cards["wall"]["HS-09_lower_head"].get("panel_view_factor", 0.),
                  imposed_shell_diagnostic=imposed, imposed_upper_shell_diagnostic=upper_shell,
                  rated_pressure_check=pressure_check,
                  transient_diagnostics=reheat_diagnostics(output / "history.csv"),
                  model_input_sha256=sim.model_input_sha256, solver=summary["solver"])
    (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report["checks"], ensure_ascii=True), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=["18-24-24", "42-24", "18-48"], default="18-24-24")
    parser.add_argument("--enclosures", choices=["none", "air", "helium", "both"], default="both",
                        help="apply buoyancy-enhanced vertical gap transfer in helium and/or cavity air")
    parser.add_argument("--staged", action="store_true", help="use a staged grid; default revised PCC uses 0.05/0.5/5/30 s")
    parser.add_argument("--decay", choices=["deck", "inferred-77h", "inl-2012-shape", "inl-proxy", "extrapolated-decay"],
                        help="choose PSID, a crossing-based normalization, or a published-curve reconstruction")
    parser.add_argument("--permanent-nodes", type=int, help="radial storage cells in the permanent reflector (default: 3)")
    parser.add_argument("--split-central-reflector", action="store_true", help="resolve two central rings and the bored outer half")
    parser.add_argument("--decay-window-only", action="store_true", help="apply the alternate decay only from 10 to 60 h")
    parser.add_argument("--fit-barrel", action="store_true", help="infer barrel clearance from Table 8-4 Re")
    parser.add_argument("--legacy-bypass", action="store_true", help="reproduce the archived eight-path cold split")
    parser.add_argument("--shared-riser-film", action="store_true", help="replay the previous barrel film at vessel temperature")
    parser.add_argument("--symmetric-barrel-film", action="store_true", help="replay independent equal-flux films inside the barrel")
    parser.add_argument("--legacy-barrel-gap", action="store_true", help="replay the centre-temperature barrel gap closure")
    parser.add_argument("--lower-head-view", type=float, help="effective lower head view of RCCS, 0 for adiabatic")
    parser.add_argument("--step-scale", type=float, help="multiplier on the historical 0.1/1/10/60 s staged grid")
    parser.add_argument("--end", type=float, help="end time in seconds (default: full benchmark)")
    parser.add_argument("--save-interval", type=float, default=60., help="uniform output interval in seconds")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calculate(args.output, args.partition, args.step_scale, end=args.end, save_interval=args.save_interval,
              enclosures=args.enclosures, staged=args.staged, decay=args.decay, fit_barrel=args.fit_barrel,
              legacy_bypass=args.legacy_bypass, lower_head_view=args.lower_head_view, permanent_nodes=args.permanent_nodes,
              shared_riser_film=args.shared_riser_film, legacy_barrel_gap=args.legacy_barrel_gap,
              symmetric_barrel_film=args.symmetric_barrel_film, decay_window_only=args.decay_window_only,
              split_central_reflector=args.split_central_reflector)

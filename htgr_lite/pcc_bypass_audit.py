"""Audit rated heat transfer and momentum in the INL vessel bypass paths."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from .minilite.loop import GRAVITY, ParallelCore, friction_dp
from .minilite.sim import Simulation
from .pcc_benchmark import benchmark_deck, rated_pressure_check


def fuel_gap_budget(sim):
    loop = sim.loop
    name = "220.fuel_gap"
    cells = loop.cells[name]
    area, dh, length = loop.area[cells], loop.diameter[cells], loop.length[cells]
    flow = loop.rated_flow * loop.shares[name]
    state = sim._fluid()
    rho, mu = state["rho"][cells], state["mu"][cells]

    def losses(density, viscosity):
        return friction_dp(flow, density, viscosity, length, dh, area,
                           roughness=loop.roughness, phi_s=loop.phi[cells])

    drop = losses(rho, mu)
    cold = sim.gas.state(sim.pressure, loop.inlet_temperature)
    # Analytical fully developed slit limit (Darcy f Re = 96).
    slit = 48 * mu * length * flow / (rho * area * dh**2)
    z = loop.z[cells]
    active = sim.core.model.columns[0].fuel
    regions = {"above": z > max(z[active]), "active": active, "below": z < min(z[active])}
    return dict(flow_kg_s=flow, static_head_kPa=sim.parallel_core.rated_head/1000,
                bypass_pct=100*sum(loop.shares[n] for n in sim.geometry.bypass_paths),
                diameter_mm=1000*dh[0], area_m2=area[0], cold_friction_kPa=losses(cold["rho"], cold["mu"]).sum()/1000,
                hot_friction_kPa=drop.sum()/1000, laminar_slit_kPa=slit.sum()/1000,
                regions={n:dict(length_m=length[m].sum(), friction_kPa=drop[m].sum()/1000)
                         for n, m in regions.items()})


def forward_head_check(sim):
    """Recover the head from total inlet flow with temperatures and local losses frozen."""
    model = sim.parallel_core
    fluid = sim._fluid()
    rho, mu = fluid["rho"][model.cells], fluid["mu"][model.cells]
    gravity = GRAVITY*(rho*model.dz).sum(axis=1)
    def flows(head):
        result = []
        for i, g in enumerate(gravity):
            def residual(flow):
                wall = friction_dp(flow, rho[i], mu[i], model.length[i], model.diameter[i], model.area[i],
                                   roughness=model.roughness, phi_s=model.phi[i])
                return wall.sum() + model.loss_coeff[i]*flow**2/rho[i, -1] + g - head
            result.append(brentq(residual, 0., sim.flow))
        return np.array(result)

    head = brentq(lambda h: sum(flows(h))-sim.flow, 0., 2*model.rated_head)
    result = flows(head)
    bypass = [n in sim.geometry.bypass_paths for n in sim.geometry.core_channels]
    return dict(head_kPa=head/1000, bypass_pct=100*result[bypass].sum()/result.sum(),
                max_branch_flow_difference_kg_s=max(abs(result-model.rated)))


def audit(*, legacy=False):
    # Reproduce the hydraulic comparison with its original thermal boundary.
    deck, case = benchmark_deck("18-24-24", legacy_bypass=legacy, lower_head_view=0)
    sim = Simulation(deck, case)
    loop, core, momentum = sim.loop, sim.core, sim.parallel_core
    state = sim._fluid()
    temp = sim.temperature
    heat = sim._assemble(sim.last_step, np.zeros(len(loop.names)), state)[0]
    matrix = heat.matrix
    active = core.model.columns[0].fuel
    flows = momentum.rated
    rho, mu = state["rho"][momentum.cells], state["mu"][momentum.cells]
    friction = momentum.friction(flows, rho, mu)
    form = momentum.loss_coeff * flows**2 / rho[:, -1]
    gravity = GRAVITY * (rho * momentum.dz).sum(axis=1)
    re = loop.reynolds(sim.cell_flow, state["mu"])
    paths = {}
    for i, name in enumerate(sim.geometry.core_channels):
        if name not in sim.geometry.bypass_paths:
            continue
        cells = loop.cells[name]
        area, length, dh = loop.area[cells], loop.length[cells], loop.diameter[cells]
        perimeter = 4 * area / dh
        walls = {}
        wall_heat = np.zeros(len(cells))
        reverse_error = 0.
        area_error = 0.
        for key, fraction in core.bypass_targets[name].items():
            solid = core.cells[core.model.slices[key]]
            ua = -matrix[cells, solid]
            reverse_error = max(reverse_error, np.max(abs(ua + matrix[solid, cells])))
            q = ua * (temp[solid] - temp[cells])
            if name == "220.barrel_gap" and heat.barrel_film_correction is not None:
                ref, inner, correction = heat.barrel_film_correction
                sign = -1 if key == ("permanent_reflector", "face_out") else 1
                q += sign * correction * (temp[ref] - temp[inner])
            wall_heat += q
            shape = sim.geometry.cells[name]["shape"]
            h = core.convection.coefficient(state, sim.cell_flow, cells, temp[solid], shape=shape)
            area_error = max(area_error, np.max(abs(ua / h - fraction * perimeter * length)))
            walls[".".join(key)] = dict(area_m2=np.sum(fraction * perimeter * length),
                                        min_cell_UA_W_K=ua.min(), UA_W_K=ua.sum(), to_gas_W=q.sum())
        # Independent steady cell energy ledger. The top plenum feeds the
        # first cell and each upstream cell feeds the next at rated flow.
        enthalpy = sim.gas.enthalpy(sim.pressure, np.r_[temp[loop.upper], temp[cells]])
        delta_h = flows[i] * np.diff(enthalpy)
        paths[name] = dict(
            flow_area_upper_lower_m2=[area[0], area[-1]], perimeter_upper_lower_m=[perimeter[0], perimeter[-1]],
            hydraulic_diameter_upper_lower_mm=[1e3 * dh[0], 1e3 * dh[-1]],
            axial_length_m=length.sum(), wetted_m2=perimeter @ length, walls=walls,
            rated_flow_kg_s=flows[i], active_length_weighted_Re=np.average(re[cells][active], weights=length[active]),
            rated_drop_kPa=dict(friction=friction[i]/1000, local=form[i]/1000, gravity=gravity[i]/1000),
            wall_to_gas_W=wall_heat.sum(), enthalpy_gain_W=delta_h.sum(),
            max_cell_energy_residual_W=np.max(abs(wall_heat - delta_h)),
            max_wall_reciprocity_error_W_K=reverse_error, max_cell_film_area_error_m2=area_error)

    # Independent dimensions from the 2010 1 mm case and MHTGR design
    # drawings. The three outer sub-paths have only a common block inventory.
    def relative_errors(names, ref_area, ref_perimeter):
        a = sum(np.array(paths["220."+n]["flow_area_upper_lower_m2"]) for n in names)
        p = sum(np.array(paths["220."+n]["perimeter_upper_lower_m"]) for n in names)
        return dict(area_error_pct=(100*(a/ref_area-1)).tolist(),
                    perimeter_error_pct=(100*(p/ref_perimeter-1)).tolist())

    dimensions = {}
    for names, count in ((["fuel_gap"], 66), (["inner_gap"], 19),
                         (["outer_gap_1", "outer_interface", "outer_gap_2"], 78)):
        p = count * 6 * .36 / np.sqrt(3.)
        dimensions["+".join(names)] = relative_errors(names, .001*p/2, p)
    for name, count in (("inner_rods", 6), ("outer_rods", 24)):
        radius = np.array([.0508, .0125])
        dimensions[name] = relative_errors([name], count*np.pi*radius**2, count*2*np.pi*radius)
    ro, ri = 2.973, 2.973 - .0035
    dimensions["barrel_gap"] = relative_errors(["barrel_gap"], np.pi*(ro**2-ri**2), 2*np.pi*(ro+ri))
    fuel = loop.cells["220.fuel_gap"][active]
    dz = loop.length[fuel]
    middle_contact = dict(model_active_wetted_m2=(4*loop.area[fuel]/loop.diameter[fuel]) @ dz,
                          middle_24_columns_six_faces_m2=24*6*.36/np.sqrt(3.)*dz.sum())
    pressure = rated_pressure_check(sim)
    target = pressure["nominal_bypass_kg_s"]

    def capacity_error(head):
        return rated_pressure_check(sim, plenum_drop_kPa=head)["friction_only_capacity_kg_s"] - target

    pressure["minimum_common_head_at_nominal_bypass_kPa"] = brentq(capacity_error, 0., pressure["model_common_head_kPa"]+1.)
    # Also show the comparison if the tabulated drop excludes gravity.
    pressure["rated_flow_weighted_friction_plus_local_kPa"] = np.average(friction+form, weights=flows)/1000
    pressure["rated_head_spread_Pa"] = np.ptp(friction+form+gravity)
    pressure["fixed_resistances_forward_solution"] = forward_head_check(sim)
    budgets = {"as_run": fuel_gap_budget(sim)}
    if not legacy:
        old_deck, old_case = benchmark_deck("18-24-24", legacy_bypass=True)
        budgets["legacy"] = fuel_gap_budget(Simulation(old_deck, old_case))
        old_deck.cards["case"][old_case]["rated_bypass_at_core_dp"] = True
        budgets["heated_eight_paths"] = fuel_gap_budget(Simulation(old_deck, old_case))
        nominal, candidate = benchmark_deck("18-24-24", lower_head_view=0)
        nominal.cards["bypass_path"]["inner_cooling"]["diameter_m"] = .0127
        budgets["heated_nine_paths_12p7_mm"] = fuel_gap_budget(Simulation(nominal, candidate))
        def bypass_error(diameter):
            nominal.cards["bypass_path"]["inner_cooling"]["diameter_m"] = diameter
            trial = Simulation(nominal, candidate)
            return sum(trial.loop.shares[n] for n in trial.geometry.bypass_paths) - .108

        pressure["inferred_reflector_hole_diameter_mm"] = 1000*brentq(bypass_error, .010, .016)

    # Test the actual semi-implicit momentum step after forced flow reaches
    # zero. Its friction coefficients and density are lagged by one step.
    sim.step(60.)
    previous = sim.core_flow.copy()
    state = sim._fluid()
    rho, mu = state["rho"][momentum.cells], state["mu"][momentum.cells]
    speed = np.maximum(abs(previous), 1e-12)
    resistance = momentum.friction(speed, rho, mu)/speed + momentum.loss_coeff * abs(previous)/rho[:, -1]
    sim.step(60.1)
    current = sim.core_flow
    head = momentum.inertance*(current-previous)/sim.last_dt + resistance*current + GRAVITY*(rho*momentum.dz).sum(axis=1)
    transient = dict(time_s=sim.t, imposed_inlet_kg_s=sim.flow, sum_channels_kg_s=current.sum(),
                     common_head_spread_Pa=np.ptp(head), signed_channel_flows_kg_s=dict(zip(sim.geometry.core_channels, current)))

    # Isolate thermal contact from hydraulic area. Leave the balance of the
    # wetted perimeter adiabatic in this sensitivity and re-solve rated heat.
    sensitivity = Simulation(deck, case)
    sensitivity.core.bypass_targets["220.fuel_gap"][("middle", "block")] = 24/66
    sensitivity._steady()
    fluid = sensitivity._fluid()
    sensitivity.parallel_core = ParallelCore(sensitivity.loop, fluid["rho"], fluid["mu"])
    middle_contact["adiabatic_remainder_pressure_check"] = rated_pressure_check(sensitivity)
    return dict(model_sha256=sim.model_input_sha256, pressure=pressure, paths=paths, middle_contact=middle_contact,
                reference_geometry=dimensions, coastdown=transient, fuel_gap_budgets=budgets)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--legacy-bypass", action="store_true")
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit(legacy=args.legacy_bypass), indent=2, allow_nan=False)+"\n", encoding="utf-8")

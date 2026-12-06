"""Resolve the signed direct barrel-gap flux and steel inventory at a PCC vessel cell."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from .minilite.core import barrel_gap_surfaces, barrel_gap_terms
from .minilite.loop import GRAVITY
from .minilite.sim import Simulation
from .pcc_benchmark import benchmark_deck
from .s2_heat_paths import heat_paths


def audit(output, cell_name, legacy, *, symmetric_barrel_film=False):
    deck, case = benchmark_deck("18-24-24", decay="inl-proxy", legacy_barrel_gap=legacy,
                                symmetric_barrel_film=symmetric_barrel_film)
    deck.cards["case"][case].update(permanent_radial_nodes=3, grid_s=(0., 60., 300., 3600.),
                                    dt_s=(.05, .5, 5., 30.))
    sim, probe = Simulation(deck, case), Simulation(deck, case)
    core = sim.core
    cell = sim.state_names.index(cell_name)
    j, = np.flatnonzero(core.vessel_grid[:, 0] == cell)
    i = np.flatnonzero(core.vessel_overlap[:, j])
    ri, ro = core.gap_b
    rb_mid = np.mean(core.model.ring_bounds["core_barrel"])
    steel = cell - sim.solid_cells.start
    area = core.barrel_area[i] * core.vessel_overlap[i, j] * (1 - core.duct_fraction)
    rv = ri * np.log(core.vessel_radial_centers[0] / ro) / core.props.conductivity("pressure_vessel")
    rows = []
    for _ in sim.run(20 * 3600.):
        if sim.t < 10 * 3600. or sim.t % 600:
            continue
        probe.temperature[:] = sim.temperature
        probe.cell_flow, probe.pressure = sim.cell_flow, sim.pressure
        probe.rates, probe.last_step = sim.rates, sim.last_step
        paths = heat_paths(probe, vessel_cell=cell)
        b, v = sim.temperature[core.barrel[i]], sim.temperature[cell]
        rb = ri * np.log(ri / rb_mid) / core.props.conductivity("alloy_800H", b)
        hot, cold, terms, coeff = barrel_gap_surfaces(sim.gas, sim.pressure, ri, ro, b, v, rb, rv, core.he_enclosure)
        face_model_W = area @ (coeff * (b - v))
        if legacy:
            # Archived model evaluated coefficients at cell centres and included
            # only the barrel half wall in series for its single-node vessel.
            terms = barrel_gap_terms(sim.gas, sim.pressure, ri, ro, b, v, core.he_enclosure, exact_radiation=False)
            q = sum(terms) * (b - v) / (1 + sum(terms) * rb)
            hot, cold = b - q * rb, np.full_like(b, v)
        rad, mol, buoyancy = [area @ (h * (hot - cold)) for h in terms]
        actual = paths["barrel_to_local_steel"][0]
        if not np.isclose(actual, rad + mol + buoyancy, rtol=1e-8, atol=1e-3):
            raise ValueError("Resolved gap components disagree with the assembled barrel link")
        t1, t2 = (b, v) if legacy else (hot, cold)
        film = (t1 + t2) / 2
        state = sim.gas.state(sim.pressure, film)
        pr = state["mu"] * state["cp"] / state["k"]
        ra = GRAVITY * abs(t1 - t2) * (ro - ri)**3 / film * state["rho"]**2 * pr / state["mu"]**2
        riser, axial, panel = [paths[k][0] for k in ("riser_to_local_steel", "adjacent_steel_to_local",
                                                      "local_steel_to_panel")]
        dt = np.average(b - v, weights=area)
        rows.append(dict(hour=sim.t / 3600., barrel_C=np.average(b, weights=area) - 273.15,
                         vessel_C=v - 273.15, bulk_delta_K=dt, barrel_face_C=np.average(hot, weights=area) - 273.15,
                         vessel_face_C=np.average(cold, weights=area) - 273.15, face_delta_K=np.average(hot-cold, weights=area),
                         Ra_min=min(ra), Ra_max=max(ra), Pr_mean=np.average(pr, weights=area),
                         Nu_mean=np.average(np.maximum(1., .046 * np.cbrt(ra)), weights=area),
                         radiation_kW=rad/1000, molecular_kW=mol/1000, convection_increment_kW=buoyancy/1000,
                         direct_kW=actual/1000, effective_UA_kW_K=actual/(1000 * dt),
                         face_model_same_state_kW=face_model_W/1000, riser_kW=riser/1000, adjacent_steel_kW=axial/1000,
                         panel_out_kW=panel/1000, net_kW=(actual + riser + axial - panel)/1000,
                         steel_energy_GJ=sim.solid_storage.energy(sim.temperature[sim.solid_cells])[steel]/1e9))
    first, last = rows[0], rows[-1]
    means = {k: float(trapezoid([r[k] for r in rows], x=[r["hour"] for r in rows])/10)
             for k in first if k.endswith("_kW")}
    capacity = sim.solid_storage.capacity(sim.temperature[sim.solid_cells])[steel]
    volume = np.pi * (core.ro**2-core.ri**2) * core.vessel_dz[j]
    stored = last["steel_energy_GJ"] - first["steel_energy_GJ"]
    # Symmetric product decomposition of Q = UA_eff × area-weighted centre ΔT.
    delta_effect = (last["bulk_delta_K"]-first["bulk_delta_K"]) * (
        last["effective_UA_kW_K"]+first["effective_UA_kW_K"])/2
    result = dict(model_input_sha256=sim.model_input_sha256, legacy=legacy, cell=cell_name,
                  elevation_m=core.vessel_faces[j:j+2].tolist(), exposed_barrel_area_m2=area.sum(),
                  barrel_area_by_overlap_m2=area.tolist(), barrel_cells=[sim.state_names[n] for n in core.barrel[i]],
                  duct_fraction=core.duct_fraction, gap_m=ro-ri, vessel_volume_m3=volume,
                  mass_kg=sim.solid_storage.mass[steel], capacity_MJ_K=capacity/1e6,
                  capacity_from_geometry_MJ_K=volume*core.props.density("pressure_vessel")*core.props.cp("pressure_vessel", v)/1e6,
                  samples=[r for r in rows if r["hour"] in (10,15,20)], average_kW=means,
                  direct_increase_from_delta_kW=delta_effect,
                  direct_increase_from_UA_kW=last["direct_kW"]-first["direct_kW"]-delta_effect,
                  stored_GJ=stored, integrated_net_GJ=means["net_kW"]*.036,
                  storage_residual_MJ=(means["net_kW"]*.036-stored)*1000)
    output.mkdir(exist_ok=True, parents=True)
    stem = ("previous" if legacy else "corrected") + "-" + cell_name.removeprefix("T_K.")
    with (output / (stem + ".csv")).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=first)
        w.writeheader()
        w.writerows(rows)
    (output / (stem + ".json")).write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cell", default="T_K.HS-07.4")
    parser.add_argument("--legacy-barrel-gap", action="store_true")
    parser.add_argument("--symmetric-barrel-film", action="store_true")
    args = parser.parse_args()
    audit(args.output, args.cell, args.legacy_barrel_gap, symmetric_barrel_film=args.symmetric_barrel_film)

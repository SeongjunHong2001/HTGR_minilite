"""Isolate early PCC heat paths and one-at-a-time sensitivities on the benchmark time grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from .minilite.sim import Simulation
from .pcc_benchmark import benchmark_deck, rated_temperatures
from .s2_heat_paths import heat_paths


def reflector_initial_condition(sim):
    # Table 8-2 constrains axial means only. Preserve each axial profile and
    # the permanent reflector's radial gradient in this initial-state test.
    grid = sim.core.model
    rated = rated_temperatures(sim)
    offsets = {"outer_reflector": 309. - rated["outer_reflector"],
               "outer_reflector_2": 283. - rated["outer_reflector_2"]}
    offsets.update(dict.fromkeys(grid.permanent_shells, 267. - rated["permanent_reflector"]))
    for key, offset_slice in grid.slices.items():
        if key[0] in offsets:
            sim.temperature[sim.core.cells[offset_slice]] += offsets[key[0]]
    energy_shift = sim.energy() - sim.initial_energy
    sim.initial_energy = sim.energy()
    sim._record()
    return energy_shift


def audit(output, control, vessel_cell, *, legacy_barrel_gap=False):
    decay = {"psid": "deck", "extrapolated-decay": "extrapolated-decay"}.get(control, "inl-proxy")
    deck, case = benchmark_deck("18-24-24", decay=decay,
                                legacy_barrel_gap=legacy_barrel_gap)
    deck.cards["case"][case].update(permanent_radial_nodes=3, grid_s=(0., 60., 300., 3600.),
                                    dt_s=(.05, .5, 5., 30.))
    sim = Simulation(deck, case)
    diagnostic = Simulation(deck, case)  # Thermal assembly updates surface operator caches.
    energy_shift = reflector_initial_condition(sim) if control == "reflector" else 0.
    location = sim.state_names.index(vessel_cell)
    if location not in sim.rpv_cells:
        raise ValueError("The observation location must be a vessel cylinder cell")
    rates = ("riser_vessel", "inlet_he_lower_head", "helium_to_steel", "gap_he_barrel",
             "barrel_vessel", "inside_to_vessel_steel", "vessel_steel_to_panel",
             "barrel_to_local_steel", "riser_to_local_steel", "adjacent_steel_to_local", "local_steel_to_panel")
    rows = []
    energy_J = 0.
    for record in sim.run(20 * 3600.):
        if sim.t > 4 * 3600:
            energy_J += record["power_W"] * sim.last_dt
        if sim.t % 600:
            continue
        if sim.t == 4 * 3600 and control == "no-circulation":
            # Inlet flow is already zero. Remove loop momentum only; gas
            # inventory redistribution and all local wall films remain active.
            sim.parallel_core.advance = lambda old, total, dt, density, viscosity: total * (
                sim.loop.rated_core_flow / sim.loop.rated_flow)
        diagnostic.temperature[:] = sim.temperature
        diagnostic.cell_flow = sim.cell_flow
        diagnostic.pressure = sim.pressure
        diagnostic.rates = sim.rates
        diagnostic.last_step = sim.last_step
        paths = heat_paths(diagnostic, vessel_cell=location)
        edges = sim.loop.core_feed_edges
        upward = np.maximum(-sim.face_flow[edges], 0.)
        top = sim.loop.right[edges]
        excess_h = (sim.gas.enthalpy(sim.pressure, sim.temperature[top])
                    - sim.gas.enthalpy(sim.pressure, sim.temperature[sim.loop.upper]))
        rows.append(dict(hour=sim.t / 3600, fuel_C=record["fuel_center_K"] - 273.15,
                         vessel_at_fixed_cell_C=sim.temperature[location] - 273.15,
                         decay_MW=record["power_W"] / 1e6, rccs_MW=record["rccs_W"] / 1e6,
                         upflow_kg_s=upward.sum(), upper_excess_enthalpy_MW=upward @ excess_h / 1e6,
                         **{key + "_MW": paths[key][0] / 1e6 for key in rates}))
    window = [r for r in rows if r["hour"] >= 4.]
    means = {key: trapezoid([r[key] for r in window], x=[r["hour"] for r in window]) / 16
             for key in window[0] if key.endswith(("_MW", "_kg_s"))}
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{control}.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = dict(control=control, model_input_sha256=sim.model_input_sha256, vessel_cell=vessel_cell,
                  initial_energy_shift_GJ=energy_shift / 1e9,
                  decay_4_20_GJ=energy_J / 1e9, mean_4_20=means, balances=sim.balances(),
                  samples=[r for r in rows if r["hour"] in (0., 4., 6., 10., 15., 20.)])
    (output / f"{control}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", choices=("nominal", "reflector", "psid", "extrapolated-decay", "no-circulation"),
                        default="nominal")
    parser.add_argument("--vessel-cell", required=True, help="All-time peak cell from the nominal 150 h run")
    parser.add_argument("--legacy-barrel-gap", action="store_true")
    args = parser.parse_args()
    audit(args.output, args.control, args.vessel_cell, legacy_barrel_gap=args.legacy_barrel_gap)

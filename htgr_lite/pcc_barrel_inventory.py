"""Resolve the whole-cell heat balance of barrel rings opposite HS-07.4."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from .minilite.core import Heat
from .minilite.sim import Simulation
from .pcc_benchmark import benchmark_deck


def audit(output, symmetric):
    deck, case = benchmark_deck("18-24-24", decay="inl-proxy", symmetric_barrel_film=symmetric)
    deck.cards["case"][case].update(permanent_radial_nodes=3, grid_s=(0., 60., 300., 3600.),
                                    dt_s=(.05, .5, 5., 30.))
    sim, probe = Simulation(deck, case), Simulation(deck, case)
    core = probe.core
    vessel = core.vessel_grid[:, 0]
    j, = np.flatnonzero(vessel == sim.state_names.index("T_K.HS-07.4"))
    selected = np.flatnonzero(core.vessel_overlap[:, j])
    barrel = core.barrel[selected]
    def face(part, side):
        return core.cells[core.model.slices[part, side]][selected]
    ref, inner = face("permanent_reflector", "face_out"), face("core_barrel", "face_in")
    gas = sim.loop.cells["220.barrel_gap"][selected]
    steel = barrel - sim.solid_cells.start
    rows = []
    for _ in sim.run(20 * 3600.):
        if sim.t < 36000. or sim.t % 600:
            continue
        t = sim.temperature
        state = sim._fluid()
        heat = Heat(sim.size)
        core.add_heat(heat, t, sim.last_step.power, state, sim.cell_flow, sim.gas, sim.pressure,
                      air_flow=sim.rates["rccs_air_kg_s"])
        m = heat.matrix
        correction = heat.barrel_film_correction[2][selected] if heat.barrel_film_correction is not None else 0.
        delta = t[ref] - t[inner]
        rad = (-m[ref, inner] + correction) * delta
        he = -m[gas, inner] * (t[gas] - t[inner]) - correction * delta
        ref_he = -m[ref, gas] * (t[ref] - t[gas]) - correction * delta
        def outgoing(other):
            return -m[np.ix_(barrel, other)] * (t[barrel, None] - t[other])
        rpv, riser = outgoing(vessel), outgoing(core.riser).sum(axis=1)
        axial_in = -outgoing(core.barrel).sum(axis=1)
        net = rad + he + axial_in - rpv.sum(axis=1) - riser
        energy = sim.solid_storage.energy(t[sim.solid_cells])[steel]
        capacity = sim.solid_storage.capacity(t[sim.solid_cells])[steel]
        re = sim.loop.reynolds(sim.cell_flow, state["mu"])[gas]
        for k, i in enumerate(selected):
            rows.append(dict(hour=sim.t/3600., ring=int(i+1), hs074_fraction=core.vessel_overlap[i,j],
                             ref_face_C=t[ref[k]]-273.15, helium_C=t[gas[k]]-273.15,
                             inner_face_C=t[inner[k]]-273.15, barrel_C=t[barrel[k]]-273.15,
                             gap_Re=float(re[k]), mass_flow_kg_s=sim.cell_flow[gas[k]],
                             radiation_kW=rad[k]/1000, helium_in_kW=he[k]/1000,
                             reflector_to_helium_kW=ref_he[k]/1000, axial_in_kW=axial_in[k]/1000,
                             vessel_out_kW=rpv[k].sum()/1000, hs074_out_kW=rpv[k,j]/1000,
                             riser_out_kW=riser[k]/1000, net_kW=net[k]/1000, energy_MJ=energy[k]/1e6,
                             capacity_MJ_K=capacity[k]/1e6,
                             face_residual_W=rad[k]+he[k]+m[inner[k],barrel[k]]*(t[inner[k]]-t[barrel[k]])))
    per_ring = []
    for i in selected:
        data = [r for r in rows if r["ring"] == i+1]
        hours = [r["hour"] for r in data]
        if len(hours) != 61 or hours[0] != 10 or hours[-1] != 20:
            raise ValueError("Incomplete 10–20 h integration")
        means = {k: trapezoid([r[k] for r in data], x=hours)/10 for k in data[0] if k.endswith("_kW")}
        means["storage_kW"] = (data[-1]["energy_MJ"] - data[0]["energy_MJ"])/36
        means["residual_kW"] = means["net_kW"] - means["storage_kW"]
        per_ring.append(dict(ring=int(i+1), start_C=data[0]["barrel_C"], end_C=data[-1]["barrel_C"],
                             hs074_fraction=data[0]["hs074_fraction"], capacity_MJ_K=data[0]["capacity_MJ_K"], **means))
    totals = {k: sum(r[k] for r in per_ring) for k in per_ring[0] if k.endswith("_kW")}
    result = dict(model_input_sha256=sim.model_input_sha256, per_ring=per_ring, whole_cells_kW=totals,
                  Re_range=[min(r["gap_Re"] for r in rows), max(r["gap_Re"] for r in rows)],
                  max_abs_face_residual_W=max(abs(r["face_residual_W"]) for r in rows))
    output.mkdir(parents=True, exist_ok=True)
    stem = "symmetric" if symmetric else "paired"
    with (output/f"{stem}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (output/f"{stem}.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--symmetric-barrel-film", action="store_true")
    args = parser.parse_args()
    audit(args.output, args.symmetric_barrel_film)

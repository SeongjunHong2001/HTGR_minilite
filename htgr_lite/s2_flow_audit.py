"""Record signed heat and enthalpy transfers for the pressurized scenarios."""
import argparse
import json
from pathlib import Path

import numpy as np

from .minilite.sim import Simulation
from .minilite.deck import grid_index


def record_audit(output, case="s2", save_interval=None):
    sim = Simulation(case=case)
    if save_interval is None:
        save_interval = 10. if case in ("s1", "s1b") else 3600.
    stride = grid_index(save_interval, sim.grid[1][0])
    grid_index(sim.duration, save_interval)
    loop = sim.loop
    initial = sim._assemble(sim.last_step, np.zeros(len(loop.names)), sim._fluid())
    a, b = np.nonzero(np.triu(initial[0].matrix, 1))
    pairs = {(i, j): k for k, (i, j) in enumerate(zip(a, b, strict=True))}
    fuel_edges = np.array([pairs[i, j] for i, j in zip(sim.core.fuel_cells, sim.core.fuel_receivers, strict=True)])
    left, right = loop.left, loop.right
    cumulative_heat = np.zeros(len(a))
    cumulative_advection = np.zeros(len(left))
    cumulative_external = np.zeros(sim.size)
    cumulative_rates = np.zeros(9)
    rate_keys = ("power_W", "pump_W", "scs_pump_W", "sg_W", "scs_W", "rccs_W",
                 "vent_W", "boundary_W", "stagnant_wall_W")
    current = {}
    cooler = sim.scs_cooler
    if cooler is not None:
        # Counterflow water enters at the last SCHE cell. Its eliminated
        # upstream temperatures contribute only above the diagonal. The lower
        # triangle holds just the physical, symmetric helium conduction links.
        cooler_incidence = ((cooler.cells[:, None] == b).astype(int)
                            - (cooler.cells[:, None] == a).astype(int))

    def transfers(assembled, dt):
        heat, faces = assembled[:2]
        t = sim.temperature
        ua = -heat.matrix[b, a]
        q = ua * (t[a] - t[b])
        adv = faces * sim.gas.enthalpy(sim.pressure, np.where(faces >= 0, t[left], t[right]))
        ext = heat.rhs.copy()
        fuel = sim.last_step.fuel
        if fuel is not None:
            ua[fuel_edges] = fuel.conductance
            q[fuel_edges] = fuel.to_block
            ext[sim.core.fuel_cells] += fuel.generation
            ext[sim.core.fuel_receivers] -= fuel.to_block
        for _, cells, conductance, _ in heat.sinks:
            np.add.at(ext, cells, -conductance * t[cells])
        if cooler is not None and np.any(assembled[5]):
            cells = cooler.cells
            ext[cells] = heat.rhs[cells] - heat.matrix[cells] @ t - cooler_incidence @ q
        ext[sim.release_cell] -= sim.rates["vent_W"]
        # Fixed-temperature dead-end helium pockets exchange heat with their bath.
        edges = sim.stagnant_edges
        m = faces[edges]
        h_up = sim.gas.enthalpy(sim.pressure, np.where(m >= 0, t[left[edges]], sim.stagnant_T))
        u_fixed = sim.gas.enthalpy(sim.pressure, sim.stagnant_T) - sim.gas.r * sim.stagnant_T
        np.add.at(ext, right[edges], m * (u_fixed - h_up))
        cumulative_heat[:] += dt * q
        cumulative_advection[:] += dt * adv
        cumulative_external[:] += dt * ext
        cumulative_rates[:] += dt * np.array([sim.rates[k] for k in rate_keys])
        current.update(heat_W=q, heat_UA_W_K=ua, advection_W=adv, face_kg_s=faces, external_W=ext)

    transfers(initial, 0.)
    original_rates = sim._rates

    def accepted_rates(step, assembled):
        original_rates(step, assembled)
        transfers(assembled, sim.last_dt)

    sim._rates = accepted_rates
    obs = [k for k, v in sim.record.items() if isinstance(v, (int, float, np.number, np.bool_))]
    frames = {}
    reference_energy = None
    times = []
    for i, _ in enumerate(sim.run(sim.duration)):
        if i % stride:
            continue
        target = sim.t
        times.append(target)
        tg = sim.temperature[sim.gas_cells]
        gas_mass = sim.mass_fraction * sim.mass
        u = np.r_[gas_mass * (sim.gas.enthalpy(sim.pressure, tg) - sim.gas.r * tg),
                  sim.solid_storage.energy(sim.temperature[sim.solid_cells])]
        if reference_energy is None:
            reference_energy = u.copy()
        du = u - reference_energy
        net = cumulative_external.copy()
        np.add.at(net, a, -cumulative_heat)
        np.add.at(net, b, cumulative_heat)
        np.add.at(net, left, -cumulative_advection)
        np.add.at(net, right, cumulative_advection)
        residual = du - net
        fields = dict(**current, heat_J=cumulative_heat, advection_J=cumulative_advection,
                      external_J=cumulative_external, rate_J=cumulative_rates,
                      energy_change_J=du, cell_residual_J=residual, gas_mass_kg=gas_mass,
                      temperature_K=sim.temperature, observations=[sim.record[k] for k in obs])
        for name, values in fields.items():
            frames.setdefault(name, []).append(np.array(values, copy=True))
        if target % 36000 == 0:
            print(f"{target/3600:.0f} h | {sim.steps} steps | cell closure {max(abs(residual)):.3g} J", flush=True)
    np.savez_compressed(output, case=case, peaks_json=json.dumps(sim.peaks),
                        balance_json=json.dumps(sim.balances()), time_s=times,
                        state_names=sim.state_names, heat_left=a, heat_right=b,
                        face_from=left, face_to=right, observation_names=obs, rate_names=rate_keys,
                        model_cards_sha256=sim.model_input_sha256, **frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--save-interval", type=float, help="uniform output interval in seconds")
    parser.add_argument("--case", choices=("s1", "s1b", "s2", "s2-reflector-rows", "s2-barrel-faces", "s2-reflector-combined"),
                        default="s2")
    args = parser.parse_args()
    record_audit(args.output, args.case, args.save_interval)

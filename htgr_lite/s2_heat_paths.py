"""S2 시간별 셀 온도와 주요 열전달 경로를 동일 상태에서 비교한다."""
import argparse
import json
from pathlib import Path

import numpy as np

from .minilite.core import Heat
from .minilite.deck import Deck, Signal, grid_index
from .minilite.sim import Simulation


def heat_paths(sim, *, vessel_cell=None):
    core, t = sim.core, sim.temperature
    state = sim._fluid()
    heat = Heat(sim.size)
    core.add_heat(heat, t, sim.last_step.power, state, sim.cell_flow, sim.gas, sim.pressure,
                  air_flow=sim.rates["rccs_air_kg_s"])
    for wall in sim.structures:
        wall.add_heat(heat, t, state, sim.cell_flow, sim.gas, sim.pressure)
    ring = {k: core.cells[v] for k, v in core.model.slices.items()}
    walls = {w.name: w.cells.ravel() for w in sim.structures}
    solid = core.vessel
    barrel = core.barrel
    panel = [core.panel]
    last_outer = ring.get(("outer_reflector_2",), ring["outer_reflector",])
    graphite_surface = ring.get(("permanent_reflector", "face_out"), ring["permanent_reflector",])
    barrel_surface = ring.get(("core_barrel", "face_in"), barrel)
    groups = [
        ("fuel_block", np.concatenate([ring[col.label, "fuel"] for col in core.model.columns]),
         np.concatenate([ring[col.label, "block"] for col in core.model.columns])),
        ("block_outer_reflector", ring["outer" if core.model.fuel_bounds else "average", "block"],
         ring["outer_reflector",]),
        ("outer_permanent", last_outer, ring[core.model.permanent_shells[0],]),
        ("permanent_barrel", graphite_surface, barrel_surface),
        ("permanent_gap_he", graphite_surface, sim.loop.cells["220.barrel_gap"]),
        ("gap_he_barrel", sim.loop.cells["220.barrel_gap"], barrel_surface),
        ("barrel_riser", barrel, core.riser),
        ("barrel_vessel", barrel, solid),
        ("riser_vessel", core.riser, solid),
        ("side_upper_joint", solid, walls["HS-07_upper"]),
        ("side_lower_joint", solid, walls["HS-07_lower"]),
        ("side_panel", sim.rpv_cells, panel),
        ("head_panel", walls["HS-10"], panel),
    ]
    if ("outer_reflector_2",) in ring:
        a, b = ring["outer_reflector", "face_out"], ring["outer_reflector_2", "face_in"]
        gas = sim.loop.cells["220.outer_interface"]
        groups.extend([("outer_rows_radiation", a, b), ("first_row_gap_he", a, gas),
                       ("gap_he_second_row", gas, b)])
    if "HS-09_lower_head" in walls:
        lower = next(w for w in sim.structures if w.name == "HS-09_lower_head")
        groups.extend([("inlet_he_lower_head", lower.inner, walls[lower.name]),
                       ("lower_head_panel", walls[lower.name], panel)])
    # Include steel cells only. Excluding internal steel links makes each sum a
    # power crossing the vessel boundary, including the shield and inlet helium.
    steel = [sim.rpv_cells]
    for wall in sim.structures:
        if wall.name in ("HS-10", "HS-09_lower_head"):
            steel.append(wall.cells[:, np.array(wall.material) == "pressure_vessel"].ravel())
    vessel_steel = np.concatenate(steel)
    internal = np.setdiff1d(np.arange(sim.size), np.r_[vessel_steel, panel])
    groups.extend([("inside_to_vessel_steel", internal, vessel_steel),
                   ("vessel_steel_to_panel", vessel_steel, panel)])
    if vessel_cell is not None:
        groups.append(("helium_to_steel", np.arange(sim.size)[sim.gas_cells], vessel_steel))
        groups.extend([("barrel_to_local_steel", barrel, [vessel_cell]),
                       ("riser_to_local_steel", core.riser, [vessel_cell]),
                       ("adjacent_steel_to_local", vessel_steel[vessel_steel != vessel_cell], [vessel_cell]),
                       ("local_steel_to_panel", [vessel_cell], panel)])
    result = {}
    coupled_q = 0.
    correction_ua = 0.
    if heat.barrel_film_correction is not None:
        ref, inner, correction = heat.barrel_film_correction
        coupled_q = float(correction @ (t[ref] - t[inner]))
        correction_ua = float(correction.sum())
    for name, left, right in groups:
        g = -heat.matrix[np.ix_(left, right)]
        ua = float(g.sum())
        q = float((g * (t[left][:, None] - t[right])).sum())
        if name == "permanent_barrel":
            q += coupled_q
            ua += correction_ua
        elif name in ("permanent_gap_he", "gap_he_barrel"):
            q -= coupled_q
        result[name] = [q, ua, q / ua if ua else None]
    ua = next(ua for name, _, ua, _ in heat.sinks if name == "rccs")
    delta = t[core.panel] - core.ambient
    result["panel_air"] = [ua * delta, ua, delta]
    return result


def calculate(output, legacy=False, step_scale=1., log_decay=False, *, linear_decay=False, case="s2"):
    deck = Deck()
    if legacy:
        deck.cards["case"]["s2"]["rpv_axial_joints"] = False
    if log_decay and linear_decay:
        raise ValueError("Choose one decay interpolation")
    if log_decay or linear_decay:
        signal_name = deck.case("s2")["shutdown"]
        card = deck.cards["signal"][signal_name]
        card["mode"] = "linear" if linear_decay else "loglog"
        deck.signals[signal_name] = Signal.read(card)
    sim = Simulation(deck, case)
    frames = []
    keys = ("power_W", "rccs_W", "fuel_center_K", "vessel_K", "pressure_Pa")
    dt = sim.grid[1][0] * step_scale
    save_interval = 3600
    grid_index(save_interval, dt)
    times = (i * save_interval for i in range(grid_index(sim.duration, save_interval) + 1))
    out_kg = in_kg = net_boundary_J = max_pressure_error = 0.
    if sim.fixed_outlet_pressure:
        keys += ("outlet_exchange_kg_s", "boundary_W", "inventory_kg")
    for target in times:
        start = sim.t
        for row in sim.run(target, dt):
            if sim.fixed_outlet_pressure:
                elapsed = row["time_s"] - start
                exchange = row["outlet_exchange_kg_s"] * elapsed
                out_kg += max(0., exchange)
                in_kg += max(0., -exchange)
                net_boundary_J += row["boundary_W"] * elapsed
                max_pressure_error = max(max_pressure_error, abs(row["pressure_Pa"] - sim.initial_pressure))
                start = row["time_s"]
        frames.append(dict(time_s=sim.t, values=[float(row[k]) for k in keys],
                           cells_C=np.round(sim.temperature - 273.15, 3).tolist(), paths=heat_paths(sim)))
        if target % 36000 == 0:
            print(f"{target / 3600:.0f} h / {sim.steps} steps", flush=True)
    result = dict(case=case, model_sha256=sim.model_input_sha256, axial_joints=not legacy,
                  decay_interpolation=sim.signals["shutdown"].mode,
                  step_scale=step_scale, dt_s=dt, save_interval_s=save_interval,
                  state_names=sim.state_names, columns=keys, path_columns=["Q_W", "UA_W_K", "weighted_delta_K"],
                  peaks=sim.peaks, balance=sim.balances(), frames=frames)
    if sim.fixed_outlet_pressure:
        result["outlet_boundary"] = dict(node=sim.loop.names[sim.loop.outlet], pressure_Pa=sim.initial_pressure,
                                         backflow_temperature_K=sim.outlet_backflow_K, inflow_kg=in_kg,
                                         outflow_kg=out_kg, energy_into_loop_J=net_boundary_J,
                                         max_pressure_error_Pa=max_pressure_error)
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--case", choices=("s2", "s2-inl-scram", "s2-inl-flow", "s2-inl-outlet", "s2-inl-three",
                                          "s2-reflector-rows", "s2-barrel-faces", "s2-reflector-combined"), default="s2")
    parser.add_argument("--legacy", action="store_true", help="disable conduction at both vessel joints")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--log-decay", action="store_true", help="use the standard S2 PSID log-log interpolation")
    modes.add_argument("--linear-decay", action="store_true", help="replay the previous linear interpolation of the same PSID table")
    parser.add_argument("--step-scale", type=float, default=1.)
    args = parser.parse_args()
    if not 0 < args.step_scale <= 1:
        parser.error("--step-scale must be in (0, 1]")
    calculate(args.output, args.legacy, args.step_scale, args.log_decay, linear_decay=args.linear_decay, case=args.case)

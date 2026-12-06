"""Postprocess the saved S-core inner-ring block 6 budget without advancing a simulation."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from .minilite.core import CoreGrid, Heat, SolidProperties, SolidStorage, convection
from .minilite.loop import Geometry, Helium
from .pcc_benchmark import s_core_deck


def audit(directory):
    def load(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    geom, case = load("geometry.json"), load("summary.json")["input"]
    report = "core_assessment.json" if (directory / "core_assessment.json").is_file() else "benchmark.json"
    deck = s_core_deck(load(report)["decay"], split_central_reflector=case.get("split_central_reflector", False))
    if deck.model_input_sha256(case) != geom["model_input_sha256"]:
        raise ValueError("S-core model inputs differ from the archive")
    deck = deck.with_fuel_rings().with_outer_reflector_rows().with_resolved_bypass_geometry(case)
    geometry = Geometry(deck, split_bypass=True, resistance_split=True)
    props, gas = SolidProperties(case), Helium()
    grid = CoreGrid(deck, geometry, props, int(case.get("hot_neighbors", 6)), case)
    idx = np.arange(len(grid.names))
    col = grid.by_label["inner"]
    level = 5  # Zero-based full-height block index, including the upper reflector.
    block = idx[grid.slices["inner", "block"]]
    b = block[level]
    active_levels = list(np.flatnonzero(col.fuel))
    fuel = idx[grid.slices["inner", "fuel"]][active_levels.index(level)]
    store = SolidStorage(props, grid.mass, grid.materials, np.zeros(len(idx)))
    radial = [idx[grid.slices["inner_reflector",]][level], idx[grid.slices["middle", "block"]][level]]
    neighbors = [*radial, block[level-1], block[level+1]]
    path = geom["core_fuel_channels"]["inner"]
    node = geom["hydraulic_nodes"][path]
    if any("inner block" in targets for targets in geom["core_bypass_heat_targets"].values()):
        raise ValueError("Additional gas paths contact the selected block")
    area, diameter, length, volume = (np.asarray(node[key]) for key in ("area", "diameter", "length", "volume"))
    wall_area = 4 * area * length / diameter
    with np.load(directory / "cell_history.npz") as archive:
        names = list(archive["names"])
        time, temperature = archive["time_s"], archive["temperature_K"]
    tc = temperature[:, [names.index("T_K." + n) for n in grid.names]]
    tg = temperature[:, [names.index(f"T_K.{path}.{i+1}") for i in range(len(block))]]
    with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    np.testing.assert_array_equal(time, [float(r["time_s"]) for r in rows])
    pressure = np.array([float(r["pressure_Pa"]) for r in rows])
    mass = pressure[:, None] * volume / (gas.r * tg)
    # Accumulation in every upstream cell corrects the archived inlet flow.
    dm = np.gradient(mass, time, axis=0)
    inlet = np.array([float(r[f"core_flow.{path}.inlet_kg_s"]) for r in rows])
    faces = inlet[:, None] - np.column_stack([np.zeros(len(time)), np.cumsum(dm, axis=1)])
    history = []
    for i in np.flatnonzero((time >= 20*3600) & (time <= 60*3600)):
        row, t, helium = rows[i], tc[i], tg[i]
        if int(row["inner_level"]) != level+1:
            raise ValueError("Archived peak-cell source refers to another level")
        m = Heat(len(idx))
        grid.add_conduction(m, idx, t, gas, pressure[i], include_fuel=False)
        linked = set(np.flatnonzero(m.matrix[b]))
        if linked != {b, *neighbors}:
            raise ValueError("Unaccounted solid link at the selected block")
        q = -m.matrix[b, neighbors] * (t[b] - t[neighbors]) / 1000
        flow = (abs(faces[i, :-1]) + abs(faces[i, 1:])) / 2
        state = gas.state(pressure[i], helium)
        def film(wall):
            return wall_area * convection(flow, diameter, area, wall, helium, state["rho"],
                                          state["mu"], state["k"], state["cp"])
        wall_ua = grid.wall_conductance(col, t[block])
        first = film(t[block])
        wall = (wall_ua*t[block] + first*helium) / (wall_ua + first)
        ua = 1 / (1/wall_ua + 1/film(wall))
        he = ua[level] * (t[b] - helium[level]) / 1000
        if max(faces[i, level:level+2]) >= 0:
            raise ValueError("Expected upward helium flow through both faces during the audit")
        # Sensible heat picked up by the stream from the lower donor cell.
        pickup = -faces[i, level+1] * (gas.enthalpy(pressure[i], helium[level])
                                       - gas.enthalpy(pressure[i], helium[level+1])) / 1000
        energy = store.energy(t)
        history.append(dict(hour=time[i]/3600, source_kW=float(row["inner_local_source_W"])/1000,
                            to_reflector_kW=q[0], to_middle_kW=q[1], axial_up_kW=q[2], axial_down_kW=q[3],
                            to_helium_kW=he, helium_stream_pickup_kW=pickup,
                            graphite_MJ=energy[b]/1e6, fuel_MJ=energy[fuel]/1e6,
                            fuel_center_C=float(row["inner_center_C"]), graphite_C=t[b]-273.15,
                            helium_C=helium[level]-273.15, reflector_C=t[radial[0]]-273.15,
                            middle_C=t[radial[1]]-273.15, signed_flow_kg_s=np.mean(faces[i, level:level+2]),
                            inlet_outlet_reconstruction_error_kg_s=faces[i,-1]-float(row[f"core_flow.{path}.outlet_kg_s"]),
                            channel_UA_relative_error=ua.sum()/float(row["core_inner_UA_W_K"])-1))
    windows = []
    for a, b_h in [(20,30),(30,42),(41,43),(42,50),(50,60),(42,60),(20,60)]:
        span = [r for r in history if a <= r["hour"] <= b_h]
        start, end = span[0], span[-1]
        if (start["hour"], end["hour"]) != (a, b_h):
            raise ValueError("Missing time-window endpoint")
        h = [r["hour"] for r in span]
        val = {k: trapezoid([r[k] for r in span], x=h)/(b_h-a) for k in start if k.endswith("_kW")}
        for part in ("graphite", "fuel"):
            val[part+"_storage_kW"] = (end[part+"_MJ"]-start[part+"_MJ"])/(3.6*(b_h-a))
        val["fuel_to_graphite_kW"] = val["source_kW"] - val["fuel_storage_kW"]
        val["out_kW"] = sum(val[k] for k in ("to_reflector_kW","to_middle_kW","axial_up_kW","axial_down_kW","to_helium_kW"))
        val["residual_kW"] = val["fuel_to_graphite_kW"] - val["out_kW"] - val["graphite_storage_kW"]
        val["pair_storage_kW"] = val["graphite_storage_kW"] + val["fuel_storage_kW"]
        windows.append(dict(start_h=a, end_h=b_h, **val))
    result = dict(model_input_sha256=geom["model_input_sha256"], fuel=grid.names[fuel], graphite=grid.names[b],
                  columns=int(col.count), elevations_m=node["faces"][level:level+2], windows=windows,
                  sampling_s=float(time[1]-time[0]), positive_flux="outward from the graphite",
                  storage_method="endpoint differences of mass times integrated cp; compact and block separately",
                  flux_method="trapezoidal integration of fluxes reconstructed on archived temperature and flow samples",
                  max_abs_channel_UA_relative_error=max(abs(r["channel_UA_relative_error"]) for r in history),
                  max_abs_outlet_flow_error_kg_s=max(abs(r["inlet_outlet_reconstruction_error_kg_s"]) for r in history))
    with (directory/"inner-block-6-history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    (directory/"inner-block-6-balance.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    audit(parser.parse_args().directory)

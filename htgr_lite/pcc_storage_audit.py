"""Compare PCC decay input, solid inventories and heat rates on a common time grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid

from .minilite.core import Heat
from .minilite.sim import Simulation
from .pcc_benchmark import benchmark_deck


def audit(directory, history_path=None):
    report = json.loads((directory / "benchmark.json").read_text(encoding="utf-8"))
    deck, case = benchmark_deck(report["partition"], report["enclosures"], report["decay"],
                                lower_head_view=report["lower_head_view_factor"],
                                decay_window_only=report.get("decay_window_only", False))
    deck.cards["case"][case]["permanent_radial_nodes"] = report.get("permanent_radial_nodes", 1)
    saved_input = json.loads((directory / "summary.json").read_text(encoding="utf-8"))["input"]
    if saved_input.get("split_central_reflector"):
        deck.cards["case"][case]["split_central_reflector"] = True
    if not saved_input.get("asymmetric_barrel_film"):
        deck.cards["case"][case].pop("asymmetric_barrel_film", None)
    if not saved_input.get("barrel_gap_faces"):
        deck.cards["case"][case].pop("barrel_gap_faces", None)
    if not saved_input.get("local_barrel_film"):
        deck.cards["case"][case].pop("local_barrel_film", None)
    if report["fitted_barrel_gap_m"] is not None:
        deck.cards["case"][case]["reflector_barrel_gap_m"] = report["fitted_barrel_gap_m"]
    sim = Simulation(deck, case)
    if sim.model_input_sha256 != report["model_input_sha256"]:
        raise ValueError("Saved history and thermal audit model inputs differ")
    grid, core = sim.core.model, sim.core
    blocks = [core.cells[grid.slices[c.label, "block"]] for c in grid.columns]
    fuel_region = np.concatenate([core.fuel_cells, *blocks])
    reflector = np.concatenate([core.cells[grid.slices[name,]] for name in grid.rings if name != "core_barrel"])
    vessel = [sim.rpv_cells]
    for wall in sim.structures:
        if wall.name in ("HS-10", "HS-09_lower_head"):
            vessel.append(wall.cells[:, np.asarray(wall.material) == "pressure_vessel"].ravel())
    groups = {"core": fuel_region, "reflector": reflector, "vessel": np.concatenate(vessel),
              "panel": np.array([core.panel])}
    solid_start = sim.solid_cells.start
    with directory.joinpath("history.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    with np.load(directory / "cell_history.npz") as frames:
        times, temperatures = frames["time_s"], frames["temperature_K"]
        if (not np.array_equal(times, [float(row["time_s"]) for row in rows])
                or not np.array_equal(frames["names"], sim.state_names)):
            raise ValueError("Time or thermal grid mismatch")
    ranges = ((20, 42), (42, 77), (77, 84), (84, 100), (100, 150), (20, 100),
              (41, 43), (76, 78), (83, 85))
    if not np.all(np.isin(np.unique(ranges) * 3600., times)):
        raise ValueError("Audit needs saved states at each window endpoint from 20 to 150 hours")
    # Follow one physical vessel cell over time, as in INL Fig. 8-7.
    hottest = sim.rpv_cells[np.argmax(temperatures[:, sim.rpv_cells].max(axis=0))]
    steel = groups["vessel"]
    quiet = np.zeros_like(sim.cell_flow)
    values = []
    for t, temp, row in zip(times, temperatures, rows, strict=True):
        if t < 20 * 3600:
            continue
        energy = sim.solid_storage.energy(temp[sim.solid_cells])
        sample = {name + "_J": energy[idx - solid_start].sum() for name, idx in groups.items()}
        # Direct solid-to-solid conduction at the inner and outer fuel interfaces.
        heat = Heat(sim.size)
        pressure = float(row["pressure_Pa"])
        grid.add_conduction(heat, core.cells, temp, sim.gas, pressure)
        g = -heat.matrix[np.ix_(fuel_region, reflector)]
        sample["core_to_reflector_W"] = (g * (temp[fuel_region, None] - temp[reflector])).sum()
        # Extract the exterior and solid links only. Their coefficients are
        # independent of the primary gas velocity. Recover other input by balance.
        state = sim.gas.state(pressure, temp[sim.gas_cells])
        core._vessel_heat(heat, temp, state, quiet, sim.gas, pressure, float(row["rccs_air_kg_s"]))
        for wall in sim.structures:
            wall.add_heat(heat, temp, state, quiet, sim.gas, pressure)
        sample["vessel_to_panel_W"] = -heat.matrix[steel, core.panel] @ (temp[steel] - temp[core.panel])
        sample["hot_J"] = energy[hottest - solid_start]
        sample["hot_K"] = temp[hottest]
        sample["barrel_to_hot_W"] = -heat.matrix[core.barrel, hottest] @ (temp[core.barrel] - temp[hottest])
        sample["steel_to_hot_W"] = -heat.matrix[steel, hottest] @ (temp[steel] - temp[hottest])
        sample["hot_to_panel_W"] = -heat.matrix[hottest, core.panel] * (temp[hottest] - temp[core.panel])
        sample.update(time_h=t / 3600, power_W=float(row["power_W"]), rccs_W=float(row["rccs_W"]),
                      fuel_K=float(row["fuel_center_K"]), vessel_K=float(row["vessel_K"]))
        values.append(sample)
    hours = np.array([s["time_h"] for s in values])
    if history_path is not None:
        with history_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["hour", "decay_MW", "rccs_MW", "core_to_reflector_conduction_MW",
                             "vessel_to_panel_MW", *(n + "_since_20h_GJ" for n in groups),
                             "fuel_peak_C", "vessel_peak_C", "fixed_vessel_hotspot_C"])
            for s in values:
                writer.writerow([s["time_h"], *(s[k] / 1e6 for k in ("power_W", "rccs_W", "core_to_reflector_W", "vessel_to_panel_W")),
                                 *((s[n + "_J"] - values[0][n + "_J"]) / 1e9 for n in groups),
                                 *(s[k] - 273.15 for k in ("fuel_K", "vessel_K", "hot_K"))])
    windows = []
    for start, end in ranges:
        mask = (hours >= start) & (hours <= end)
        x = hours[mask]
        interval = [s for s, use in zip(values, mask, strict=True) if use]
        sec = (end - start) * 3600

        def mean(key):
            return trapezoid([s[key] for s in interval], x) / (end - start) / 1e6

        storage = {name: (interval[-1][name + "_J"] - interval[0][name + "_J"]) / sec / 1e6 for name in groups}
        source, rccs, direct = (mean(k) for k in ("power_W", "rccs_W", "core_to_reflector_W"))
        to_panel = mean("vessel_to_panel_W")
        hot_storage = (interval[-1]["hot_J"] - interval[0]["hot_J"]) / sec / 1e6
        barrel_input, adjacent_steel, panel_output = (mean(k) for k in ("barrel_to_hot_W", "steel_to_hot_W", "hot_to_panel_W"))
        windows.append(dict(start_h=start, end_h=end, decay_MW=source, rccs_MW=rccs,
                            fuel_peak_slope_K_h=(interval[-1]["fuel_K"] - interval[0]["fuel_K"]) / (end-start),
                            vessel_peak_slope_K_h=(interval[-1]["vessel_K"] - interval[0]["vessel_K"]) / (end-start),
                            storage_rate_MW=storage, core_total_export_MW=source-storage["core"],
                            core_to_reflector_conduction_MW=direct,
                            reflector_net_export_excluding_core_conduction_MW=direct-storage["reflector"],
                            vessel_total_inward_MW=to_panel+storage["vessel"], vessel_to_panel_MW=to_panel,
                            vessel_hotspot=dict(cell=sim.state_names[hottest], storage_MW=hot_storage,
                                                temperature_start_C=interval[0]["hot_K"]-273.15,
                                                temperature_end_C=interval[-1]["hot_K"]-273.15,
                                                barrel_in_MW=barrel_input, adjacent_steel_in_MW=adjacent_steel,
                                                other_in_by_balance_MW=hot_storage+panel_output-barrel_input-adjacent_steel,
                                                panel_out_MW=panel_output),
                            panel_balance_error_MW=to_panel-rccs-storage["panel"]))
    return windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (args.directory / "storage_windows.json").write_text(
        json.dumps(audit(args.directory, args.directory / "storage_history.csv"), indent=2, allow_nan=False) + "\n",
        encoding="utf-8")

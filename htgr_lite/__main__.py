"""Run a minilite MHTGR-350 case from its card deck."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .minilite.deck import DEFAULT_DECK, Deck, number
from .minilite.sim import Simulation


def write_geometry(file, sim):
    geo, loop = sim.geometry, sim.loop
    nodes = {}
    solid_geometry = sim.core.model
    for name in loop.cells:
        cell = geo.cells[name]
        nodes[name] = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in cell.items()}
    state_capacity = sim.solid_storage.secant_capacity(sim.temperature[sim.solid_cells], sim.temperature[sim.solid_cells])
    first_solid = sim.solid_cells.start
    devices = []
    if sim.closed:
        devices.append(sim.main_pump_id)
    if sim.mlsv:
        devices.append("350")
    if sim.slsv:
        devices.extend(("410", "420"))
    data = dict(
        source=str(geo.path.resolve()),
        hydraulic_nodes=nodes, original_junctions=geo.junctions,
        active_connections=[dict(id=name, upstream=a, downstream=b, model=kind)
                            for name, a, b, kind, _ in loop.active_connections],
        active_devices=devices, core_flow_paths=list(geo.core_channels),
        pressure_reference_node=sim.nodal_pressure.reference if sim.nodal_pressure else None,
        comparison_stagnant_volumes_m3={name: float(geo.cells[name]["volume"].sum())
                                        for name in geo.stagnant if name not in loop.cells},
        core_fuel_volume_m3={col.label: col.V_fuel.tolist() for col in solid_geometry.columns},
        core_block_volume_m3={col.label: col.V_block.tolist() for col in solid_geometry.columns},
        core_reflector_radii_m=solid_geometry.ring_bounds,
        vessel_radii_m=[sim.core.ri, sim.core.ro], vessel_elevations_m=sim.core.vessel_faces.tolist(),
        vessel_radial_faces_m=sim.core.vessel_radial_faces.tolist(),
        riser_duct_coverage_fraction=sim.core.duct_fraction,
        rccs_boundary_node=sim.core.rccs_boundary_node,
        rccs_fixed_boundary_K=sim.core.fixed_sink if sim.core.fixed else None,
        sg_area_m2=sim.sg.area.tolist() if sim.sg else None,
        sg_model=sim.sg.model if sim.sg else None,
        sg_sink_temperature_K=sim.sg.sink if sim.sg else None,
        sg_wall_heat_capacity_J_K=state_capacity[sim.sg.wall - first_solid].tolist() if sim.sg else None,
        sg_secondary_heat_capacity_J_K=state_capacity[sim.sg.water - first_solid].tolist() if sim.sg else None,
        active_heat_structures=[part.name for part in sim.structures],
        heat_structure_grid={part.name: list(part.cells.shape) for part in sim.structures},
        design_loss_calibration=loop.loss_calibration, rated_head_Pa=sim.rated_head,
    )
    json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
    file.write("\n")


def write_properties(file, sim, initial, first, last):
    writer = csv.writer(file)
    writer.writerow(("sample", "cell", "material", "temperature_K", "pressure_Pa", "density_kg_m3",
                     "cp_J_kgK", "viscosity_Pa_s", "conductivity_W_mK"))
    for sample, state, row in (("initial", initial, first), ("final", sim.temperature, last)):
        gas = sim.gases[row["gas"]]
        p, t = row["pressure_Pa"], state[sim.gas_cells]
        fluid = gas.state(p, t)
        writer.writerows((sample, cell, gas.name, t[i], p, fluid["rho"][i], fluid["cp"][i],
                          fluid["mu"][i], fluid["k"][i]) for i, cell in enumerate(sim.loop.names))
        model = sim.core.model
        block_conductivity = {}
        if model.effective_block_conduction:
            for column in model.columns:
                cells = sim.core.cells[model.slices[(column.label, "block")]][column.fuel]
                radial, _ = model.unit_cell_conductivities(column, state[cells], gas, p)
                block_conductivity.update(zip(cells, radial, strict=True))
        for i, material in enumerate(sim.solid_materials, start=sim.solid_cells.start):
            if material:
                props = sim.solid_properties
                cell, temp = sim.state_names[i], state[i]
                conductivity = block_conductivity[i] if i in block_conductivity else props.conductivity(material, temp)
                writer.writerow((sample, cell.removeprefix("T_K."), material, temp, None, props.density(material),
                                 props.cp(material, temp), None, conductivity))


def write_results(path, sim, initial, rows):
    path.mkdir(parents=True, exist_ok=True)
    with (path / "history.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (path / "temperatures.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("state", "initial_K", "final_K"))
        writer.writerows(zip(sim.state_names, initial, sim.temperature))
    with (path / "geometry.json").open("w", encoding="utf-8") as file:
        write_geometry(file, sim)
    with (path / "properties.csv").open("w", encoding="utf-8", newline="") as file:
        write_properties(file, sim, initial, rows[0], rows[-1])
    summary = dict(
        case=sim.name, description=sim.case["description"], input=sim.case,
        duration_s=sim.t, case_duration_s=sim.duration, steps=sim.steps,
        events=sim.events, peaks=sim.peaks, conservation=sim.balances(),
        solid_properties=sim.solid_properties.describe(), coolant_ranges=sim.fluid_ranges,
        property_sources=dict(helium="R1 Table AIV.13, minilite.loop", air="minilite.loop AIR_TABLE",
                              solid="R1 AIV.1–12, minilite.core"),
        initial=rows[0], final=rows[-1],
    )
    temperature_checks = {}
    for output, field in (("fuel_center_K", "fuel_limit_K"), ("vessel_K", "vessel_limit_K")):
        if field in sim.case:
            limit = number(sim.case, field, strict=True)
            peak = sim.peaks[output]
            temperature_checks[output] = dict(peak_K=peak["value"], peak_time_s=peak["time_s"],
                                              limit_K=limit, margin_K=limit - peak["value"])
    if temperature_checks:
        summary["temperature_checks"] = temperature_checks
    with (path / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", default="s0-loop")
    parser.add_argument("--deck", type=Path, default=DEFAULT_DECK)
    parser.add_argument("--list", action="store_true", help="list valid case names")
    parser.add_argument("--inspect", action="store_true", help="show active equipment and rated conditions")
    parser.add_argument("--end", type=float, help="end time in seconds")
    parser.add_argument("--dt", type=float, help="override the deck's time intervals in seconds")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "outputs")
    args = parser.parse_args(argv)
    try:
        deck = Deck(args.deck)
        if args.list:
            for name, fields in deck.cards["case"].items():
                print(f"{name:20} {fields['description']}")
            return 0
        sim = Simulation(deck, args.case)
        if args.inspect:
            print(f"{sim.name}: {sim.case['description']}")
            print(f"Input deck: {sim.geometry.path.resolve()}")
            for name, cells in sim.loop.cells.items():
                print(f"  {name:20} {len(cells):2} cells, {sim.loop.volume[cells].sum():9.4f} m3")
            print(f"Gas cells: {len(sim.loop.names)}, solid/secondary cells: {len(sim.solid_materials)}")
            axial, radial = sim.core.vessel_grid.shape
            print(f"RPV wall: {axial} axial x {radial} radial cells")
            for part in sim.structures:
                axial, radial = part.cells.shape
                print(f"{part.name}: {axial} axial x {radial} radial cells")
            if sim.sg:
                print(f"SG model: {sim.sg.model}, secondary boundary {sim.sg.sink:g} K")
            if sim.core.fixed:
                node = f" {sim.core.rccs_boundary_node}" if sim.core.rccs_boundary_node else ""
                print(f"RCCS-0 boundary{node} at {sim.core.fixed_sink:g} K")
            if sim.nodal_pressure:
                print(f"System pressure reference: {sim.nodal_pressure.reference}")
            print("Active junctions:", " ".join(name for name, _, _, _, _ in sim.loop.active_connections))
            print(f"Rated flow: {sim.flow:g} kg/s, pressure: {sim.pressure:g} Pa")
            return 0
        initial = sim.temperature.copy()
        rows = list(sim.run(sim.duration if args.end is None else args.end, args.dt))
        output = (args.output / sim.name).resolve()
        summary = write_results(output, sim, initial, rows)
    except (KeyError, OSError, ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as error:
        parser.exit(2, f"{error}\n")
    fuel, vessel = (summary["peaks"][key] for key in ("fuel_center_K", "vessel_K"))
    print(f"{sim.name}: {sim.t:g} s / {sim.steps} steps, final pressure {sim.pressure / 1e6:.5f} MPa")
    print(f"Peak compact center {fuel['value']:.2f} K at {fuel['time_s']:g} s; "
          f"peak vessel {vessel['value']:.2f} K at {vessel['time_s']:g} s")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

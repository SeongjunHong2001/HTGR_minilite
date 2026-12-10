"""Run a minilite MHTGR-350 case from its card deck."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .minilite.deck import DEFAULT_DECK, EVENT_FIELDS, Deck, grid_index, number
from .minilite.sim import Simulation


def vessel_extension_geometry(sim):
    sections = {}
    for part in sim.structures:
        if part.vessel_elevations is not None:
            sections[part.name] = dict(elevations_m=part.vessel_elevations.tolist(), radial_faces_m=part.radial_faces.tolist(),
                                       temperature_columns=[[sim.state_names[i] for i in row] for row in part.cells])
            if part.shield is not None:
                shield = part.shield
                sections[part.name]["plenum_shield"] = dict(
                    elevations_m=list(shield.elevations), radial_faces_m=shield.faces.tolist(),
                    gas_film_area_m2=shield.film_area, vessel_overlap_area_m2=part.area_in * shield.fraction,
                    temperature_columns=[sim.state_names[i] for i in shield.cells])
    return sections


def write_geometry(file, sim):
    # 결과의 셀 이름을 실제 부품과 연결한다. 예를 들어 3D 화면은 여기 저장된 높이로 용기 벽을 그린다.
    geo, loop = sim.geometry, sim.loop
    nodes = {}
    solid_geometry = sim.core.model
    for name in loop.cells:
        cell = geo.cells[name]
        nodes[name] = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in cell.items()}
    state_capacity = sim.solid_storage.capacity(sim.temperature[sim.solid_cells])
    first_solid = sim.solid_cells.start
    devices = []
    if sim.closed:
        devices.append(sim.main_pump_id)
    if sim.mlsv:
        devices.append("350")
    if sim.slsv:
        devices.extend(("410", "420"))
    data = dict(
        source=str(geo.path.resolve()), model_input_sha256=getattr(sim, "model_input_sha256", None),
        plant_sha256=sim.plant_sha256, run_kind=sim.run_kind,
        rpv_axial_links={
            part.name: [[sim.state_names[i], sim.state_names[j], float(ua)]
                        for i, j, ua in zip(*part.vessel_joint, strict=True)]
            for part in sim.structures if part.vessel_joint is not None
        },
        hydraulic_nodes=nodes, original_junctions=geo.junctions,
        active_connections=[dict(id=name, upstream=a, downstream=b, model=kind)
                            for name, a, b, kind, _ in loop.active_connections],
        active_devices=devices, core_flow_paths=list(geo.core_channels),
        pressure_model="recovered" if sim.nodal_pressure else "uniform",
        pressure_reference_node=sim.nodal_pressure.reference if sim.nodal_pressure else None,
        comparison_stagnant_volumes_m3={name: float(geo.cells[name]["volume"].sum())
                                        for name in geo.stagnant if name not in loop.cells},
        core_fuel_volume_m3={col.label: col.V_fuel.tolist() for col in solid_geometry.columns},
        core_block_volume_m3={col.label: col.V_block.tolist() for col in solid_geometry.columns},
        core_axial_materials=solid_geometry.columns[0].material,
        core_fuel_channels=geo.fuel_channels, core_fuel_ring_radii_m=solid_geometry.fuel_bounds,
        core_fuel_columns={col.label: col.column_counts for col in solid_geometry.columns},
        core_block_footprint_m2={col.label: col.block_area for col in solid_geometry.columns},
        core_relative_power_density={col.label: col.relative_density for col in solid_geometry.columns
                                     if col.relative_density is not None},
        core_power_fractions={col.label: (sim.core.channel_power[col.label] * sim.core.axial).tolist()
                              for col in solid_geometry.columns},
        core_fuel_radii_m=[solid_geometry.fuel_ri, solid_geometry.fuel_ro],
        core_reflector_radii_m=solid_geometry.ring_bounds,
        core_riser_node=sim.core.riser_node,
        core_bypass_heat_targets={path: [" ".join(group) for group in targets]
                                  for path, targets in sim.core.bypass_targets.items()},
        vessel_radii_m=[sim.core.ri, sim.core.ro], vessel_elevations_m=sim.core.vessel_faces.tolist(),
        vessel_radial_faces_m=sim.core.vessel_radial_faces.tolist(),
        vessel_temperature_columns=[[sim.state_names[i] for i in layer] for layer in sim.core.vessel_grid],
        vessel_extensions=vessel_extension_geometry(sim),
        component_dimensions=dict(
            cylinder_radii_m={w.name: w.radial_faces.tolist() for w in sim.structures if hasattr(w, "radial_faces")},
            slabs={w.name: dict(thickness_m=w.thickness.tolist(), area_m2=w.area_in)
                   for w in sim.structures if hasattr(w, "thickness")},
            riser_outer_radius_m=sim.core.gap_radius, rccs_radius_m=geo.panel_radius,
            scs=geo.scs_tube_data,
        ),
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
    radiation = sim.plenum_radiation
    if radiation is not None:
        data["upper_plenum_radiation"] = dict(
            surfaces=radiation.labels, area_m2=radiation.areas.tolist(), view_factors=radiation.view.tolist(),
            solid_columns=[sim.state_names[i] for i in radiation.cells[:-1]],
            head_materials=radiation.roof.material, backing_gap_m=radiation.roof.back_gap[1],
        )
        if getattr(radiation, "floor_length", None) is not None:
            data["upper_plenum_floor_convection"] = dict(
                surfaces=radiation.labels[:-2], area_m2=radiation.areas[:-2].tolist(),
                characteristic_length_m=radiation.floor_length.tolist())
    json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
    file.write("\n")


def write_properties(file, sim, initial, first, last):
    writer = csv.writer(file)
    writer.writerow(("sample", "cell", "material", "temperature_K", "pressure_Pa", "density_kg_m3",
                     "cp_J_kgK", "viscosity_Pa_s", "conductivity_W_mK"))
    for sample, state, row in (("initial", initial, first), ("final", sim.temperature, last)):
        gas = sim.gases[row["gas"]]
        p = row["pressure_Pa"]
        t = state[sim.gas_cells]
        cell_pressure = np.full(len(t), p)
        fluid = gas.state(cell_pressure, t)
        writer.writerows((sample, cell, gas.name, t[i], cell_pressure[i], fluid["rho"][i], fluid["cp"][i],
                          fluid["mu"][i], fluid["k"][i]) for i, cell in enumerate(sim.loop.names))
        model = sim.core.model
        block_conductivity = {}
        if model.effective_block_conduction:
            for column in model.columns:
                cells = sim.core.cells[model.slices[(column.label, "block")]][column.fuel]
                gas_cells = sim.loop.cells[sim.geometry.channels[column.label]][column.fuel]
                radial, _ = model.unit_cell_conductivities(column, state[cells], gas, cell_pressure[gas_cells])
                block_conductivity.update(zip(cells, radial, strict=True))
        for i, material in enumerate(sim.solid_materials, start=sim.solid_cells.start):
            if material:
                props = sim.solid_properties
                cell, temp = sim.state_names[i], state[i]
                conductivity = block_conductivity[i] if i in block_conductivity else props.conductivity(material, temp)
                writer.writerow((sample, cell.removeprefix("T_K."), material, temp, None, props.density(material),
                                 props.cp(material, temp), None, conductivity))


def run_to_directory(path, sim, end, dt=None, save_interval=None, *, observations=None):
    """Stream accepted samples so long runs do not retain every state in RAM."""
    if save_interval is not None and (not np.isfinite(save_interval) or save_interval <= 0):
        raise ValueError("Save interval must be positive and finite")
    stride = None
    if sim.fixed_step:
        interval = dt if dt is not None else (sim.fixed_dt or sim.grid[1][0])
        save_interval = interval if save_interval is None else save_interval
        stride = grid_index(save_interval, interval)
    initial = sim.temperature.copy()
    first = sim.record
    next_save = sim.t
    path.mkdir(parents=True, exist_ok=True)
    # 한 줄이 한 시각이다. history.csv에는 주요 값, cell_history.npz에는 같은 시각의 모든 셀 온도가 들어간다.
    with TemporaryDirectory(dir=path) as directory:
        temp = Path(directory)
        with (temp / "history.csv").open("w", encoding="utf-8", newline="") as history, \
                (temp / "temperature.bin").open("wb") as temperatures, (temp / "time.bin").open("wb") as times:
            extra_fields = observations(sim).keys() if observations else ()
            writer = csv.DictWriter(history, fieldnames=[*first, *extra_fields])
            writer.writeheader()
            for i, row in enumerate(sim.run(end, dt)):
                t = row["time_s"]
                if stride is not None and i % stride:
                    continue
                if stride is None and t < next_save and t != end:
                    continue
                writer.writerow(dict(row, **observations(sim)) if observations else row)
                times.write(np.float64(t).tobytes())
                temperatures.write(sim.temperature.tobytes())
                if stride is None and save_interval is not None:
                    next_save = (np.floor(t / save_interval) + 1) * save_interval
        times = np.memmap(temp / "time.bin", dtype=np.float64, mode="r")
        temperatures = np.memmap(temp / "temperature.bin", dtype=np.float64, mode="r",
                                 shape=(len(times), len(initial)))
        try:
            np.savez_compressed(temp / "cell_history.npz", time_s=times, names=sim.state_names,
                                temperature_K=temperatures)
        finally:
            del temperatures, times
        for name in ("history.csv", "cell_history.npz"):
            (temp / name).replace(path / name)
    return write_final_state(path, sim, initial, first, sim.record, save_interval=save_interval)


def write_final_state(path, sim, initial, first, last, *, save_interval=None):
    # temperatures.csv는 시작과 끝의 비교표다. 중간에 얼마나 더 뜨거웠는지는 아래 summary의 peaks에 기록한다.
    with (path / "temperatures.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("state", "initial_K", "final_K"))
        writer.writerows(zip(sim.state_names, initial, sim.temperature))
    with (path / "geometry.json").open("w", encoding="utf-8") as file:
        write_geometry(file, sim)
    with (path / "properties.csv").open("w", encoding="utf-8", newline="") as file:
        write_properties(file, sim, initial, first, last)
    summary = dict(
        case=sim.name, description=sim.case["description"], input=sim.case, solver="minilite-sequential-bdf1",
        plant_sha256=sim.plant_sha256, run_kind=sim.run_kind,
        duration_s=sim.t, case_duration_s=sim.duration, steps=sim.steps,
        events=sim.events, peaks=sim.peaks, conservation=sim.balances(),
        solid_properties=sim.solid_properties.describe(), coolant_ranges=sim.fluid_ranges,
        property_sources=dict(helium="R1 Table AIV.13, minilite.loop", air="minilite.loop AIR_TABLE",
                              solid="R1 AIV.1–12, minilite.core"),
        initial=first, final=last,
    )
    if sim.fixed_step:
        summary["time_grid"] = dict(mode="fixed", integration_dt_s=sim.fixed_dt, save_interval_s=save_interval)
    temperature_checks = {}
    for output, field in (("fuel_center_K", "fuel_limit_K"), ("vessel_K", "vessel_limit_K")):
        if field in sim.case:
            # 입력의 비교 온도에서 계산된 최고온도를 뺀다. 예를 들어 -14 K이면 기준을 14 °C 넘었다.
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


def ring_observations(sim):
    core = sim.core
    grid = core.model
    result = {}
    for col in grid.columns:
        f = sim.temperature[core.cells[grid.slices[col.label, "fuel"]]]
        b = sim.temperature[core.cells[grid.slices[col.label, "block"]]][col.fuel]
        q = grid.fuel_block_conductance(col, f, b, sim.gas, sim.pressure) * (f - b)
        k = core.props.conductivity("fuel_compact", f)
        center = f + q / (8 * np.pi * k * col.N_f * col.dz[col.fuel])
        i = int(np.argmax(center))
        # 각 연료 링에서 이 시각에 가장 뜨거운 높이를 골라, 그곳의 온도와 발열·방열을 함께 기록한다.
        # 다음 시각에는 가장 뜨거운 위치(level)가 바뀔 수 있다. 표에서 층 번호는 1부터 센다.
        result[col.label + "_center_C"] = float(center[i] - 273.15)
        result[col.label + "_level"] = int(np.flatnonzero(col.fuel)[i] + 1)
        result[col.label + "_fuel_to_block_W"] = float(q[i])
        result[col.label + "_local_source_W"] = float(
            sim.record["power_W"] * core.channel_power[col.label] * core.axial[col.fuel][i])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", default="s0-loop")
    parser.add_argument("--deck", type=Path, help="override the scenario's input deck")
    parser.add_argument("--split-central-reflector", action="store_true", help="use the split central reflector in S-core")
    parser.add_argument("--decay", choices=("inl-proxy", "extrapolated-decay", "deck"),
                        help="S-core shutdown power: nominal, low extrapolation, or PSID")
    listing = parser.add_mutually_exclusive_group()
    listing.add_argument("--list", action="store_true", help="list scenarios on the common plant")
    listing.add_argument("--list-checks", action="store_true", help="list model check definitions in a supplied deck")
    parser.add_argument("--inspect", action="store_true", help="show active equipment and rated conditions")
    parser.add_argument("--end", type=float, help="end time in seconds")
    parser.add_argument("--dt", type=float, help="set the time step in seconds for the whole run")
    parser.add_argument("--save-interval", type=float, help="sample output every N seconds (default: every accepted step)")
    parser.add_argument("--output", type=Path, help="output root (default: outputs)")
    args = parser.parse_args(argv)
    try:
        deck = Deck(args.deck or DEFAULT_DECK)
        if args.list or args.list_checks:
            # 목록을 볼 때는 입력에 등록된 이름만 읽는다. 정상상태나 사고 계산은 시작하지 않는다.
            for name, fields in deck.cards["check" if args.list_checks else "case"].items():
                print(f"{name:20} {fields['description']}")
            return 0
        case_name = args.case.lower()
        if case_name in deck.cards["check"]:
            raise ValueError(f"Calculation is disabled for model check {case_name!r}")
        if case_name not in deck.cards["case"]:
            raise ValueError(f"Unknown scenario {case_name!r}. Available: {', '.join(deck.cards['case'])}")
        is_core_assessment = case_name == "s-core"
        is_primary = case_name == "s-primary"
        if is_core_assessment:
            from .benchmark import s_core_assessment
            decay = args.decay or "inl-proxy"
            card = deck.cards["case"][case_name]
            if decay != "inl-proxy":
                card["shutdown"] = {"deck": "shutdown-pcc-psid", "extrapolated-decay": "shutdown-pcc-low"}[decay]
            if args.split_central_reflector:
                card["split_central_reflector"] = True
            sim = Simulation(deck, case_name)
        else:
            if args.split_central_reflector:
                parser.error("--split-central-reflector is specific to S-core")
            if args.decay:
                parser.error("--decay is specific to S-core")
            sim = Simulation(deck, case_name)
        if args.inspect:
            print(f"{sim.name}: {sim.case['description']}")
            print(f"Input deck: {sim.geometry.path.resolve()}")
            if deck.cards["model"]:
                model_name, = deck.cards["model"]
                events = ", ".join(f"{key}={sim.case[key]}" for key in sorted(EVENT_FIELDS & sim.case.keys()))
                print(f"Plant: {model_name} (operating scenario)")
                print(f"Equipment events: {events or 'none'}")
                print(f"Fuel paths: {', '.join(sim.geometry.fuel_channels.values())}")
                print(f"SCS installed: {sim.scs_cooler is not None}, main check valve: {sim.check_valve}, relief valve: {sim.use_relief}")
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
        default_output = Path(__file__).resolve().parent / "outputs"
        output = ((args.output or default_output) / sim.name).resolve()
        # 두 벤치마크의 기본 CSV는 10분마다 저장하지만, 최고온도와 도달 시각은 그 사이 계산 스텝까지 포함한다.
        save_interval = 600. if (is_core_assessment or is_primary) and args.save_interval is None else args.save_interval
        summary = run_to_directory(output, sim, sim.duration if args.end is None else args.end,
                                   args.dt, save_interval, observations=ring_observations if sim.case.get("fuel_rings") else None)
        if is_core_assessment:
            report = s_core_assessment(summary, decay)
            (output / "core_assessment.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                                        encoding="utf-8")
    except (KeyError, OSError, ValueError, TypeError, FloatingPointError, np.linalg.LinAlgError) as error:
        parser.exit(2, f"{error}\n")
    fuel, vessel = (summary["peaks"][key] for key in ("fuel_center_K", "vessel_K"))
    print(f"{sim.name}: {sim.t:g} s / {sim.steps} steps, final pressure {sim.pressure / 1e6:.5f} MPa")
    if is_core_assessment:
        decision = {True: "PASS", False: "FAIL", None: "PENDING"}[report["core_passed"]]
        print(f"S-core {decision}: peak fuel {fuel['value'] - 273.15:.2f} C at {fuel['time_s']/3600:.2f} h")
    else:
        print(f"Peak compact center {fuel['value']:.2f} K at {fuel['time_s']:g} s; "
              f"peak vessel {vessel['value']:.2f} K at {vessel['time_s']:g} s")
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

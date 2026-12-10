"""Plot HTGR Lite time histories and interactive 3D views from saved results."""

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

if __package__:
    from .core_cutaway import axial_materials, power_mesh, reactor_mesh
    from .plant_view import plant_scene, temperature_series, write_plant_view
else:
    from core_cutaway import axial_materials, power_mesh, reactor_mesh
    from plant_view import plant_scene, temperature_series, write_plant_view


DEFAULT_Y = ("core_inlet_K", "core_outlet_K", "fuel_center_K", "vessel_K", "pressure_Pa")
SECONDS_PER_UNIT = {"s": 1, "min": 60, "h": 3600}


def read_history(path, *, include_flags=False):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        names = next(reader, [])
        rows = list(reader)
    if not rows or "time_s" not in names:
        raise ValueError(f"{path} must contain time_s and at least one data row")
    columns = {}
    for name, values in zip(names, zip(*rows, strict=True), strict=True):
        try:
            series = np.asarray([float(value) if value else np.nan for value in values])
        except ValueError:
            if not include_flags or any(value not in ("", "True", "False") for value in values):
                continue
            series = np.asarray([float(value == "True") if value else np.nan for value in values])
        if np.isfinite(series).any():
            columns[name] = series
    return columns


def read_temperatures(directory, time):
    # 같은 줄 번호끼리 연결하려면 CSV와 셀 온도 파일이 같은 시각을 가리켜야 한다.
    path = directory / "cell_history.npz"
    if path.exists():
        with np.load(path) as data:
            if not np.array_equal(data["time_s"], time):
                raise ValueError("cell_history.npz and history.csv have different time axes")
            return time, dict(zip(data["names"], data["temperature_K"].T, strict=True)), False

    # Older runs saved only two snapshots. Preserve the recorded times.
    with (directory / "temperatures.csv").open(encoding="utf-8-sig", newline="") as file:
        columns = {row["state"]: np.array([float(row["initial_K"]), float(row["final_K"])])
                   for row in csv.DictReader(file)}
    if len(time) == 1:
        return time, {name: values[:1] for name, values in columns.items()}, True
    return time[[0, -1]], columns, True


def sampled_system_history(directory, frames):
    """Read only the displayed frames of long (multi-GB) system-temperature runs."""
    archive = directory / "cell_history.npz"
    recorded = None
    indices = set()
    if archive.is_file():
        with np.load(archive) as data:
            recorded, names = data["time_s"], data["names"].tolist()
        # 화면에는 저장된 시점 중 일부만 표시한다. 짧은 피크가 그림에서 빠질 수 있으므로 정확한 피크는 summary.json을 본다.
        indices = set(np.linspace(0, len(recorded)-1, min(frames, len(recorded)), dtype=int))

    fields = ("time_s", "power_W", "rccs_W", "fuel_center_K", "vessel_K", "pressure_Pa")
    scs_fields = ("scs_W", "scs_flow_kg_s", "device.420.opening")
    rows = []
    with (directory / "history.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        header = next(reader, [])
        if all(k in header for k in scs_fields):
            fields += scs_fields
        cols = [header.index(k) for k in fields]
        previous = -np.inf
        count = 0
        for i, row in enumerate(reader):
            t = float(row[cols[0]])
            if not np.isfinite(t) or t <= previous:
                raise ValueError("time_s must be finite and strictly increasing")
            if recorded is not None and (i >= len(recorded) or t != recorded[i]):
                raise ValueError("cell_history.npz and history.csv have different time axes")
            if i == 0 or i in indices:
                rows.append([float(row[j]) for j in cols])
            previous, count = t, i+1
        if not count or (recorded is not None and count != len(recorded)):
            raise ValueError("Missing or inconsistent history rows")
        if recorded is None and count > 1:
            rows.append([float(row[j]) for j in cols])
    history = dict(zip(fields, np.asarray(rows).T, strict=True))
    time = history["time_s"]
    if recorded is None:
        _, temperatures, _ = read_temperatures(directory, time)
        return history, temperatures, True

    # npz members are compressed NPY arrays. Advance in file order so a long
    # transient never needs a full uncompressed state matrix in memory or on disk.
    samples = sorted(indices)
    with ZipFile(archive) as zipped, zipped.open("temperature_K.npy") as file:
        version = np.lib.format.read_magic(file)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read_header(file)
        if shape != (len(recorded), len(names)) or dtype.kind not in "fiu":
            raise ValueError("Temperature matrix must have one numeric value per time and state")
        values = np.empty((len(samples), len(names)))
        if fortran:
            for j in range(len(names)):
                column = np.frombuffer(file.read(len(recorded) * dtype.itemsize), dtype)
                values[:, j] = column[samples]
        else:
            start = file.tell()
            stride = len(names) * dtype.itemsize
            for j, i in enumerate(samples):
                file.seek(start + int(i) * stride)
                values[j] = np.frombuffer(file.read(stride), dtype)
    return history, dict(zip(names, values.T, strict=True)), False


def unit(name):
    if name.startswith("T_K."):
        return "K"
    for suffix, label in (
        ("_W_K", "W/K"), ("_W_mK", "W/(m·K)"), ("_J_kgK", "J/(kg·K)"),
        ("_kg_m3", "kg/m³"), ("_Pa_s", "Pa·s"), ("_kg_s", "kg/s"), (".kg_s", "kg/s"),
        ("_K", "K"), ("_Pa", "Pa"), (".Pa", "Pa"), ("_W", "W"), ("_kg", "kg"),
    ):
        if name.endswith(suffix):
            return label
    return ""


def time_plot(case, time, data, selected, time_unit):
    groups = {}
    for name in selected:
        groups.setdefault(unit(name), []).append(name)
    fig = make_subplots(rows=len(groups), cols=1, shared_xaxes=True)
    x = time / SECONDS_PER_UNIT[time_unit]
    for row, (label, names) in enumerate(groups.items(), start=1):
        fig.update_yaxes(title_text=label or "Value", row=row, col=1)
        for name in names:
            y = data[name]
            mode = "lines" if np.isfinite(y).sum() > 1 else "markers"
            fig.add_trace(go.Scatter(x=x, y=y, name=name, mode=mode), row=row, col=1)
    fig.update_xaxes(title_text=f"Time ({time_unit})", row=len(groups), col=1)
    fig.update_layout(title=f"{case} · Time history", height=max(460, 260 * len(groups)),
                      hovermode="x unified", template="plotly_white")
    return fig


def color_range(values):
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if low == high:
        padding = max(abs(low) * 0.01, 0.001)
        return low - padding, high + padding
    return low, high


def hydraulic_positions(geometry):
    layout = {
        "110": (7, 1), "120": (3, 1.5), "130": (-1, 0), "140": (-4, 0),
        "150": (0, 0), "230": (0, 0), "240": (3, -1), "300": (7, -1),
        "310": (7, -1), "320": (7, -1), "330": (7, -1), "340": (9, 1),
        "350": (8, 1), "400": (-2, -3), "barrel_rpv_gap": (-3, 2),
        "uptps_upper_space": (2, 2),
    }
    core = geometry["core_flow_paths"]
    layout.update({name: ((i - (len(core) - 1) / 2) * 0.75, 0) for i, name in enumerate(core)})
    positions, names, labels = {}, [], []
    for node, data in geometry["hydraulic_nodes"].items():
        x, y = layout.get(node, (len(positions), 3))
        z = np.asarray(data["z"])
        count = len(z)
        spread = np.linspace(-0.6, 0.6, count) if count > 1 and np.ptp(z) == 0 else np.zeros(count)
        positions[node] = np.column_stack((x + spread, np.full(count, y), z))
        cells = [node] if count == 1 else [f"{node}.{i + 1}" for i in range(count)]
        names.extend(cells)
        labels.extend(f"{data['label']} ({name})" for name in cells)
    return positions, names, labels


def hydraulic_plot(geometry, mode, data, indices):
    positions, names, labels = hydraulic_positions(geometry)
    x, y, z = np.concatenate(list(positions.values())).T
    if mode == "pressure":
        coupled = geometry.get("pressure_model") == "cell"
        nodal = coupled or geometry.get("pressure_reference_node") is not None
        keys = [f"pressure.{name}.Pa" if nodal else "pressure_Pa" for name in names]
        values = np.column_stack([data[name] for name in keys]) / 1e6
        title, scale, hover_unit = "Pressure (MPa abs.)", "Viridis", "MPa abs."
        caption = ("Coupled cell pressure" if coupled else "Recovered nodal pressure" if nodal
                   else "Uniform primary-system pressure at each time")
        hover_value = "%{marker.color:.6f}"
    else:
        values = np.column_stack([data[f"T_K.{name}"] for name in names])
        title, scale, hover_unit = "Coolant temperature (K)", "Inferno", "K"
        caption = "Hydraulic cell temperatures"
        hover_value = "%{marker.color:.4g}"

    connections = [(str(link["upstream"]), str(link["downstream"])) for link in geometry["active_connections"]]
    for device in geometry["active_devices"]:
        if device in positions:
            continue
        neighbors = [positions[b][0] for a, b in connections if a == device and b in positions]
        neighbors.extend(positions[a][-1] for a, b in connections if b == device and a in positions)
        if neighbors:
            positions[device] = np.mean(neighbors, axis=0, keepdims=True)
    segments = list(positions.values())
    segments.extend(np.stack((positions[a][-1], positions[b][0])) for a, b in connections
                    if a in positions and b in positions)
    links = np.concatenate([np.vstack((segment, [np.nan] * 3)) for segment in segments])
    cmin, cmax = color_range(values)
    fig = go.Figure(go.Scatter3d(x=x, y=y, z=z, mode="markers", text=labels,
                                 marker=dict(size=3.5, color=values[indices[0]], cmin=cmin, cmax=cmax,
                                             colorscale=scale, colorbar=dict(title=title)),
                                 hovertemplate="%{text}<br>" + hover_value + " " + hover_unit
                                 + "<br>Elevation: %{z:.2f} m<extra></extra>"))
    fig.add_trace(go.Scatter3d(x=links[:, 0], y=links[:, 1], z=links[:, 2], mode="lines",
                               line=dict(color="#8493a5", width=3), hoverinfo="skip"))
    fig.update_scenes(xaxis=dict(title="Layout X", showticklabels=False),
                      yaxis=dict(title="Layout Y", showticklabels=False),
                      zaxis_title="Elevation (m)",
                      camera=dict(eye=dict(x=1.4, y=-2, z=0.85)),
                      aspectmode="manual", aspectratio=dict(x=1.05, y=0.7, z=1.45))
    updates = [(go.Scatter3d(marker=dict(color=values[index].tolist())),) for index in indices]
    return fig, updates, caption + " · Horizontal positions are schematic"


def set_3d_layout(fig, updates, time, time_unit, title, caption):
    fig.update_layout(title=dict(text=f"{title}<br><sup>{caption}</sup>"), template="plotly_white",
                      margin=dict(l=0, r=20, t=100, b=72), height=775, showlegend=False)
    fig.update_scenes(uirevision="camera")
    if len(updates) < 2:
        return
    trace_indices = list(range(len(updates[0])))
    fig.frames = [go.Frame(name=str(i), data=update, traces=trace_indices) for i, update in enumerate(updates)]
    steps = [dict(label=f"{t / SECONDS_PER_UNIT[time_unit]:.6g}", method="animate",
                  args=[[frame.name], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                            transition=dict(duration=0))])
             for t, frame in zip(time, fig.frames, strict=True)]
    fig.update_layout(sliders=[dict(steps=steps, currentvalue=dict(prefix=f"Time ({time_unit}): "),
                                    pad=dict(t=10), len=0.92, x=0.04, y=0.04)])


GEOMETRY_MODES = ("system-temperature", "temperature", "coolant-temperature", "pressure", "power")


def write_plots(directory, *, columns=None, modes=(), time_unit="s", frames=60, output=None):
    """Write HTML plots from one result directory and return the generated paths."""
    directory = Path(directory)
    output = directory / "plots" if output is None else Path(output)
    modes = (modes,) if isinstance(modes, str) else tuple(modes)
    if isinstance(columns, str):
        columns = [columns]
    if frames < 2 or time_unit not in SECONDS_PER_UNIT:
        raise ValueError("Use at least two frames and a supported time unit (s, min, h)")
    if any(mode not in GEOMETRY_MODES for mode in modes):
        raise ValueError(f"Available geometry modes: {', '.join(GEOMETRY_MODES)}")
    system_only = set(modes) == {"system-temperature"} and columns is None
    if system_only:
        history, temperatures, legacy = sampled_system_history(directory, frames)
    else:
        history = read_history(directory / "history.csv")
        temperatures, legacy = {}, True
    time = history.pop("time_s")
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("time_s must be finite and strictly increasing")
    temperature_time = time
    has_cell_history = (directory / "cell_history.npz").is_file()
    cell_time_series = has_cell_history and columns is not None
    temperature_geometry = bool({"system-temperature", "temperature", "coolant-temperature"}.intersection(modes))
    if not system_only and (cell_time_series or temperature_geometry):
        temperature_time, temperatures, legacy = read_temperatures(directory, time)

    data = history | ({} if legacy else temperatures)
    paths = []
    plots = {}
    if columns or not modes:
        selected = columns or [name for name in DEFAULT_Y if name in data]
        missing = [name for name in selected if name not in data]
        if missing or not selected:
            raise ValueError(f"No numeric time series for {', '.join(missing) or 'the default columns'}. "
                             "Use --list to find available columns.")
        plots["time_history"] = time_plot(directory.name, time, data, selected, time_unit)

    if modes:
        geometry = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
        for mode in dict.fromkeys(modes):
            times = time if mode in ("power", "pressure") else temperature_time
            indices = np.linspace(0, len(times) - 1, min(len(times), frames), dtype=int)
            if mode == "system-temperature":
                scene = plant_scene(geometry, axial_materials(geometry, directory), temperatures)
                series = temperature_series(directory.name, times, temperatures, indices, time, history)
                series.update(timeUnit=time_unit, endpoints=legacy)
                output.mkdir(parents=True, exist_ok=True)
                path = output / "geometry_system_temperature.html"
                write_plant_view(path, scene, series)
                paths.append(path.resolve())
                continue
            elif mode == "temperature":
                fig, updates = reactor_mesh(geometry, temperatures, indices, directory)
                title = "Core temperature and nodalization"
                caption = "Model elevations on both panels · Path spacing is schematic · Hover to inspect a cell"
                if "vessel_extensions" not in geometry:
                    caption += " · Archived geometry shows the riser-height vessel wall"
            elif mode == "power":
                fig, updates = power_mesh(geometry, history["power_W"], indices)
                title = "Fuel power by ring and elevation"
                caption = "Integrated MW per fuel cell · Color scale fixed for all times"
            else:
                fig, updates, caption = hydraulic_plot(geometry, mode, history if mode == "pressure" else temperatures,
                                                       indices)
                title = "Hydraulic pressure" if mode == "pressure" else "Coolant temperature"
            if legacy and mode in ("temperature", "coolant-temperature"):
                caption += " · Saved endpoints"
            set_3d_layout(fig, updates, times[indices], time_unit, f"{directory.name} · {title}", caption)
            plots[f"geometry_{mode.replace('-', '_')}"] = fig

    output.mkdir(parents=True, exist_ok=True)
    for name, fig in plots.items():
        path = output / f"{name}.html"
        fig.write_html(path, auto_play=False, config=dict(displaylogo=False, scrollZoom=True))
        paths.append(path.resolve())
    return paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="?", default="s0-loop", type=Path,
                        help="case name under htgr_lite/outputs or path to a result directory")
    parser.add_argument("--y", nargs="+", metavar="COLUMN", help="numeric columns to plot against time")
    parser.add_argument("--list", nargs="?", const="", metavar="FILTER", help="list numeric columns (optional text filter)")
    parser.add_argument("--geometry", nargs="+", choices=GEOMETRY_MODES,
                        help="create one or more interactive 3D views")
    parser.add_argument("--time-unit", choices=SECONDS_PER_UNIT, default="s")
    parser.add_argument("--frames", type=int, default=60, help="maximum saved time samples in each 3D slider")
    parser.add_argument("--output", type=Path, help="HTML destination (default: plots in the results directory)")
    args = parser.parse_args(argv)
    if args.frames < 2:
        parser.error("--frames must be at least 2")

    directory = args.results
    if not directory.is_dir() and len(directory.parts) == 1 and not directory.anchor:
        directory = Path(__file__).resolve().parent / "outputs" / directory
    try:
        if args.list is not None:
            history = read_history(directory / "history.csv")
            time = history.pop("time_s")
            if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
                raise ValueError("time_s must be finite and strictly increasing")
            names = list(history)
            if (directory / "cell_history.npz").is_file():
                with np.load(directory / "cell_history.npz", allow_pickle=False) as archive:
                    names.extend(str(name) for name in archive["names"] if name not in history)
            for name in names:
                if args.list.casefold() in name.casefold():
                    print(f"{name:<42} {unit(name)}".rstrip())
        else:
            for path in write_plots(directory, columns=args.y, modes=args.geometry or (),
                                    time_unit=args.time_unit, frames=args.frames, output=args.output):
                print(path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"{type(error).__name__}: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

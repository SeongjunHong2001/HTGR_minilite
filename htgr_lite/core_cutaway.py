"""Build a spatial cutaway and an aligned diagram of the simulated core cells."""

import csv
from itertools import pairwise, product
from typing import NamedTuple

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


CUT_ANGLES = (0, 246)


class Cell(NamedTuple):
    state: str
    z: tuple[float, float]
    label: str


class Track(NamedTuple):
    label: str
    cells: list[Cell]
    hydraulic_node: str | None = None


def axial_materials(geometry, directory):
    if "core_axial_materials" in geometry:
        return geometry["core_axial_materials"]
    # Older exports include each block's material in the initial properties rows.
    with (directory / "properties.csv").open(encoding="utf-8-sig", newline="") as file:
        blocks = {int(row["cell"].rsplit(".", 1)[1]): row["material"] for row in csv.DictReader(file)
                  if row["sample"] == "initial" and row["cell"].startswith("core.average.block.")}
    count = len(geometry["hydraulic_nodes"][geometry["core_flow_paths"][0]]["faces"]) - 1
    return [blocks[i] for i in range(1, count + 1)]


def fuel_channels(geometry):
    return geometry.get("core_fuel_channels") or dict(zip(("average", "hot"), geometry["core_flow_paths"][:2]))


def core_tracks(geometry, materials):
    """Map each track's visible cells to the stored states and solver elevations."""
    hydraulic = geometry["hydraulic_nodes"]
    paths = geometry["core_flow_paths"]
    groups = {}
    fuel_paths = fuel_channels(geometry)
    for role, node in fuel_paths.items():
        compact, block, coolant = [], [], []
        for axial, (bounds, material) in enumerate(zip(pairwise(hydraulic[node]["faces"]), materials,
                                                       strict=True), start=1):
            z = tuple(sorted(bounds))
            block.append(Cell(f"T_K.core.{role}.block.{axial}", z, f"{role.title()} block · {material} · axial {axial}"))
            gas_name = node if len(materials) == 1 else f"{node}.{axial}"
            coolant.append(Cell(f"T_K.{gas_name}", z, f"{role.title()} coolant · axial {axial}"))
            if material == "fuel_block":
                compact.append(Cell(f"T_K.core.{role}.fuel.{len(compact) + 1}", z,
                                    f"{role.title()} fuel compact · axial {axial}"))
        groups[f"{role.title()} · {node}"] = [Track("Fuel", compact), Track("Block", block), Track("He", coolant, node)]

    riser = geometry.get("core_riser_node")
    if riser is None:
        riser = next((node for node, data in hydraulic.items() if data["label"] == "riser"), None)
    bypass = []
    groups["Bypass"] = bypass
    fluid_paths = [node for node in paths if node not in fuel_paths.values()]
    if riser is not None:
        fluid_paths.append(riser)
    for node in fluid_paths:
        data = hydraulic[node]
        targets = geometry.get("core_bypass_heat_targets", {}).get(node, ())
        label = f"{data['label'].replace('_', ' ').title()} · {node}"
        if targets:
            label += "<br>Heat exchange · " + ", ".join(target.replace("_", " ") for target in targets)
        track = [Cell(f"T_K.{node}" if len(data["z"]) == 1 else f"T_K.{node}.{i}", tuple(sorted(bounds)),
                      f"{label}<br>Axial {i}")
                 for i, bounds in enumerate(pairwise(data["faces"]), start=1)]
        if node == riser:
            groups[f"Riser · {node}"] = [Track("He", track, node)]
        else:
            short = node
            if len(paths) > 3:
                parts = data["label"].split("_")
                short = f"{parts[0][0].upper()}<br>{parts[-1].removesuffix('s')}"
            bypass.append(Track(short, track, node))
    return groups


def radial_cells(geometry, groups):
    def at_radius(cell, radii):
        return cell._replace(label=f"{cell.label}<br>r {radii[0]:.6g}–{radii[1]:.6g} m"), radii

    rings = geometry["core_reflector_radii_m"]
    fuel = geometry.get("core_fuel_radii_m") or [rings["inner_reflector"][1], rings["outer_reflector"][0]]
    bounds = geometry.get("core_fuel_ring_radii_m") or {"average": fuel}
    nodes = fuel_channels(geometry)
    for role, radii in bounds.items():
        blocks = groups[f"{role.title()} · {nodes[role]}"][1].cells
        for block in blocks:
            yield at_radius(block, radii)
    axial_faces = geometry["hydraulic_nodes"][next(iter(nodes.values()))]["faces"]
    for index, z in enumerate(pairwise(axial_faces), start=1):
        for name, radii in rings.items():
            label = name.replace("_", " ").title()
            yield at_radius(Cell(f"T_K.core.{name}.ring.{index}", tuple(sorted(z)), f"{label} · axial {index}"), radii)

    main_grid = geometry.get("vessel_temperature_columns")
    radial_faces = geometry["vessel_radial_faces_m"]
    z_faces = geometry["vessel_elevations_m"]
    if main_grid is None:
        main_grid = [[f"T_K.HS-07.{i}" if len(radial_faces) == 2 else f"T_K.HS-07.{i}.{j}"
                      for j in range(1, len(radial_faces))] for i in range(1, len(z_faces))]
    sections = [{"radial_faces_m": radial_faces, "elevations_m": z_faces, "temperature_columns": main_grid}]
    sections.extend(geometry.get("vessel_extensions", {}).values())
    for section in sections:
        radial = list(pairwise(section["radial_faces_m"]))
        for i, (z, states) in enumerate(zip(pairwise(section["elevations_m"]), section["temperature_columns"],
                                           strict=True), start=1):
            for j, (radii, state) in enumerate(zip(radial, states, strict=True), start=1):
                yield at_radius(Cell(state, tuple(sorted(z)), f"Vessel wall · axial {i} · radial {j}"), radii)


def annular_cell(z, radii):
    theta = np.radians(np.linspace(*CUT_ANGLES, 17))
    n = len(theta)
    vertices = [(r * np.cos(a), r * np.sin(a), h) for h, r, a in product(z, radii, theta)]
    quads = [(a + i, a + i + 1, b + i + 1, b + i) for a, b in
             ((0, n), (n, 3 * n), (3 * n, 2 * n), (2 * n, 0)) for i in range(n - 1)]
    quads.extend((i, i + n, i + 3 * n, i + 2 * n) for i in (0, n - 1))
    triangles = [(a, b, c) for a, b, c, _ in quads] + [(a, c, d) for a, _, c, d in quads]
    outline = []
    ri, ro = radii
    lo, hi = z
    for angle, direction in ((theta[0], -1), (theta[-1], 1)):
        x, y = np.cos(angle), np.sin(angle)
        offset_x, offset_y = -y * 0.02 * direction, x * 0.02 * direction
        outline.append([(r*x + offset_x, r*y + offset_y, h)
                        for r, h in ((ri, lo), (ro, lo), (ro, hi), (ri, hi), (ri, lo))])
    return np.asarray(vertices), np.asarray(triangles), outline


def track_cell(z, center):
    left, right = center - 0.30, center + 0.30
    vertices = list(product(z, (-0.25, 0.25), (left, right)))
    xyz = np.asarray(vertices)[:, [2, 1, 0]]
    sides = ((0, 2, 3, 1), (0, 1, 5, 4), (1, 3, 7, 5), (3, 2, 6, 7), (2, 0, 4, 6), (4, 5, 7, 6))
    faces = [(a, b, c) for a, b, c, _ in sides] + [(a, c, d) for a, _, c, d in sides]
    outline = [[(x, -0.295, height) for x, height in
                ((left, z[0]), (right, z[0]), (right, z[1]), (left, z[1]), (left, z[0]))]]
    return xyz, np.asarray(faces), outline


def segments_trace(segments, **kwargs):
    points = np.concatenate([np.vstack((segment, [np.nan] * 3)) for segment in segments])
    return go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="lines", hoverinfo="skip", **kwargs)


def cell_edges(outlines):
    # Adjacent cells share edges in the cut plane.
    segments = {tuple(sorted((a, b))) for outline in outlines for a, b in pairwise(outline) if a != b}
    return segments_trace(sorted(segments), line=dict(color="#47566b", width=1.5), opacity=0.6)


def mesh(cells, cell_shape, temperatures, indices, *, decimals=3):
    vertices, faces, outlines, counts, labels, series = [], [], [], [], [], []
    offset = 0
    for cell, location in cells:
        points, triangles, edges = cell_shape(cell.z, location)
        vertices.append(points)
        faces.append(triangles + offset)
        outlines.extend(edges)
        counts.append(len(points))
        labels.append(f"{cell.label}<br>{cell.state}<br>z {cell.z[0]:.6g}–{cell.z[1]:.6g} m")
        series.append(temperatures[cell.state])
        offset += len(points)
    x, y, z = np.concatenate(vertices).T
    i, j, k = np.concatenate(faces).T
    values = np.column_stack(series)
    colors = [np.repeat(values[index], counts).round(decimals).tolist() for index in indices]
    trace = go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, intensity=colors[0], coloraxis="coloraxis",
                      text=np.repeat(labels, counts), flatshading=True, lighting=dict(ambient=0.86, diffuse=0.30),
                      hovertemplate="%{text}<br>Temperature · %{intensity:.2f} K<extra></extra>")
    return trace, cell_edges(outlines), colors, (float(values.min()), float(values.max()))


def power_mesh(geometry, total_power, indices):
    # 색은 해당 연료 셀에서 발생하는 열출력(MW)이다. 온도 그림과 달리 전체 노심 출력에 그 셀의 몫을 곱해 그린다.
    bounds = geometry.get("core_fuel_ring_radii_m")
    if not bounds:
        raise ValueError("The power cutaway requires results with resolved radial fuel rings")
    cells, series = [], {}
    for role, radii in bounds.items():
        node = geometry["core_fuel_channels"][role]
        faces = geometry["hydraulic_nodes"][node]["faces"]
        weights = geometry["core_power_fractions"][role]
        for i, (z, fraction, material) in enumerate(zip(pairwise(faces), weights, geometry["core_axial_materials"],
                                                         strict=True), start=1):
            if material == "fuel_block":
                key = f"{role} · {node} · {i}"
                label = f"{role.title()} ring · axial {i}<br>Core power share {100*fraction:.3f}%"
                cells.append((Cell(key, tuple(sorted(z)), label), radii))
                series[key] = total_power * fraction / 1e6
    trace, edges, colors, (_, high) = mesh(cells, annular_cell, series, indices, decimals=6)
    trace.hovertemplate = "%{text}<br>Cell power · %{intensity:.5g} MW<extra></extra>"
    fig = go.Figure([trace, edges])
    fig.update_layout(coloraxis=dict(colorscale="Inferno", cmin=0, cmax=high or 1, colorbar=dict(title="MW / cell")))
    fig.update_scenes(xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="Elevation (m)", aspectmode="data",
                      camera=dict(eye=dict(x=1.55, y=-2.05, z=0.85)))
    return fig, [(go.Mesh3d(intensity=color),) for color in colors]


def track_layout(groups, geometry):
    cells, ports, headings, labels = [], {}, [], []
    x = 0.0
    for title, tracks in groups.items():
        if not tracks:
            continue
        first = x
        for label, track, path in tracks:
            cells.extend((cell, x) for cell in track)
            labels.append((x, label))
            if path is not None:
                faces = geometry["hydraulic_nodes"][path]["faces"]
                ports[path] = ((x, 0, faces[0]), (x, 0, faces[-1]))
            x += 0.76
        headings.append(((first + x - 0.76) / 2, title))
        x += 0.38
    return cells, ports, headings, labels


def plenum_links(geometry, ports):
    """Draw the inlet and outlet junctions of the visible coolant paths."""
    junctions = {}
    hydraulic = geometry["hydraulic_nodes"]
    for link in geometry["active_connections"]:
        source, target = str(link["upstream"]), str(link["downstream"])
        if target in ports and source in hydraulic and source not in ports:
            junctions.setdefault(source, []).append(ports[target][0])
        if source in ports and target in hydraulic and target not in ports:
            junctions.setdefault(target, []).append(ports[source][1])
    segments, points, labels = [], [], []
    for node, ends in junctions.items():
        data = hydraulic[node]
        point = (float(np.mean([end[0] for end in ends])), 0, float(np.mean(data["z"])))
        segments.extend((point, end) for end in ends)
        points.append(point)
        labels.append(f"{node} · {data['label'].replace('_', ' ')}")
    if points:
        x, y, z = np.asarray(points).T
        return (segments_trace(segments, line=dict(color="#406487", width=3)),
                go.Scatter3d(x=x, y=y, z=z, mode="markers", text=labels, marker=dict(size=4, color="#406487"),
                             hovertemplate="%{text}<br>z %{z:.4g} m<extra></extra>"))
    return ()


def track_labels(entries, z, size, color):
    x, labels = zip(*entries, strict=True)
    return go.Scatter3d(x=x, y=[-0.27] * len(x), z=[z] * len(x), text=labels, mode="text",
                        textfont=dict(size=size, color=color), hoverinfo="skip")


def reactor_mesh(geometry, temperatures, indices, directory):
    tracks = core_tracks(geometry, axial_materials(geometry, directory))
    assembly, left_edges, left_colors, left_limits = mesh(radial_cells(geometry, tracks), annular_cell,
                                                          temperatures, indices)
    cells, ports, headings, labels = track_layout(tracks, geometry)
    columns, right_edges, right_colors, right_limits = mesh(cells, track_cell, temperatures, indices)

    fig = make_subplots(rows=1, cols=2, specs=[[{"type": "scene"}, {"type": "scene"}]],
                        column_widths=[0.39, 0.61], horizontal_spacing=0.025,
                        subplot_titles=("Radial cutaway · solid cells", "Parallel calculation paths · elevation (m)"))
    fig.add_trace(assembly, row=1, col=1)
    fig.add_trace(columns, row=1, col=2)
    fig.add_trace(left_edges, row=1, col=1)
    fig.add_trace(right_edges, row=1, col=2)
    links = plenum_links(geometry, ports)
    for trace in links:
        fig.add_trace(trace, row=1, col=2)
    bottom = min(assembly.z.min(), columns.z.min())
    top = max(assembly.z.max(), columns.z.max())
    if links:
        bottom = min(bottom, links[-1].z.min())
        top = max(top, links[-1].z.max())
    fig.add_trace(track_labels(headings, top + 0.7, 13, "#16324e"), row=1, col=2)
    fig.add_trace(track_labels(labels, bottom - 0.62, 11, "#41607b"), row=1, col=2)

    low, high = min(left_limits[0], right_limits[0]), max(left_limits[1], right_limits[1])
    if low == high:
        low, high = low - 1, high + 1
    fig.update_layout(coloraxis=dict(colorscale="Inferno", cmin=low, cmax=high,
                                     colorbar=dict(title="Temperature (K)", len=0.78, thickness=18)))
    fig.update_scenes(zaxis=dict(range=[bottom - 1.4, top + 1.65]), domain_y=[0.07, 1.0], uirevision="camera")
    fig.update_layout(
        scene=dict(xaxis=dict(showticklabels=False, ticks=""), yaxis=dict(showticklabels=False, ticks=""),
                   zaxis_title="Elevation (m)", aspectmode="data",
                   camera=dict(eye=dict(x=1.48, y=-2.24, z=0.8), projection=dict(type="orthographic"))),
        scene2=dict(xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(dtick=3), aspectmode="manual",
                    aspectratio=dict(x=1.8, y=0.14, z=1.72),
                    camera=dict(eye=dict(x=0.17, y=-3.1, z=0.40), projection=dict(type="orthographic"))),
    )
    updates = [(go.Mesh3d(intensity=left), go.Mesh3d(intensity=right))
               for left, right in zip(left_colors, right_colors, strict=True)]
    return fig, updates

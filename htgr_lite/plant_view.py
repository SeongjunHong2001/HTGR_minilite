"""Metric cutaway cells and their representative points for the MHTGR temperature viewer."""

import json
from collections import defaultdict
from itertools import pairwise
from math import cos, hypot, pi, radians, sin, sqrt
from pathlib import Path

import numpy as np

if __package__:
    from .core_cutaway import core_tracks, fuel_channels, radial_cells
else:
    from core_cutaway import core_tracks, fuel_channels, radial_cells


def vertical(x, low, high):
    return [[x, 0., min(low, high)], [x, 0., max(low, high)]]


def annular_radii(node):
    # A = pi*(ro²-ri²), Dh = 2*(ro-ri) for a concentric annulus.
    diameter = node["diameter"][0]
    mean = node["area"][0] / (pi * diameter)
    return [mean - diameter/4, mean + diameter/4]


def pipe_spans(node, start_x, direction=1):
    """Lay out each centreline in the x-z plane, preserving length and face elevations."""
    spans = []
    x = start_x
    for (z0, z1), length in zip(pairwise(node["faces"]), node["length"], strict=True):
        dz = abs(z1 - z0)
        if length + 1e-9 < dz:
            raise ValueError(f"{node['label']}: cell length is shorter than its elevation change")
        horizontal = sqrt(length**2 - dz**2) if length > dz + 1e-9 else 0.
        end = x + direction * horizontal
        spans.append([[x, 0., z0], [end, 0., z1]])
        x = end
    return spans


class Scene:
    def __init__(self):
        self.cells = {}
        self.links = []

    def cell(self, name, title, group, kind, span, radii, angles, *, angle=None, point=None,
             path="", detail="", length=None):
        """Assign the representative azimuth and the independent nodal position."""
        name = name.removeprefix("T_K.")
        a, b = span
        if point is None:
            dx, dz = b[0] - a[0], b[2] - a[2]
            norm = hypot(dx, dz)
            ux, uz = (dz / norm, -dx / norm) if norm else (1., 0.)
            r = sum(radii) / 2
            theta = radians(sum(angles) / 2 if angle is None else angle)
            point = [(a[0] + b[0]) / 2 + r * cos(theta) * ux,
                     (a[1] + b[1]) / 2 + r * sin(theta),
                     (a[2] + b[2]) / 2 + r * cos(theta) * uz]
        if name in self.cells:
            raise ValueError(f"Duplicate display cell {name}")
        self.cells[name] = dict(title=title, group=group, kind=kind, span=span, radii=radii,
                                angles=angles, point=point, path=path, detail=detail, length=length)
        return name

    def link(self, a, b, kind):
        self.links.append([a, b, kind])

    def chain(self, names, kind):
        for a, b in pairwise(names):
            self.link(a, b, kind)


def core_solids(scene, g, materials, radial, tracks):
    channels = fuel_channels(g)
    resolved = bool(g.get("core_fuel_ring_radii_m"))
    for i, (role, node) in enumerate(channels.items()):
        compact, blocks, _ = tracks[f"{role.title()} · {node}"]
        bounds = radial[role]
        # When average/hot channels share an annulus, expose separate azimuths at the same radii.
        width = 168 if resolved else 168 / len(channels)
        start = 0 if resolved else i * width
        block_keys, compacts = [], iter(compact.cells)
        for index, (block, material) in enumerate(zip(blocks.cells, materials, strict=True)):
            span = vertical(0, *block.z)
            k = scene.cell(block.state, f"{role} 블록 · {material}", "core", "block", span, bounds,
                           [start, start + width], angle=start + width * .20, path=node)
            block_keys.append(k)
            gas = hydraulic_key(node, index, len(materials))
            scene.link(k, gas, "neighbor")
            if material == "fuel_block":
                f = next(compacts)
                start_fuel = -174 if resolved else -174 + 60 * i / len(channels)
                width_fuel = 60 if resolved else 60 / len(channels)
                fuel = scene.cell(f.state, f"{role} 연료 컴팩트", "core", "fuel", span, bounds,
                                  [start_fuel, start_fuel + width_fuel], path=node,
                                  detail="이 링과 높이에 속한 컴팩트의 대표 부채꼴")
                scene.link(fuel, k, "neighbor")
        scene.chain(block_keys, "neighbor")

    last = {}
    radial_rows = {}
    for cell, radii in radial_cells(g, tracks):
        if ".block." in cell.state:
            radial_rows.setdefault(cell.z, []).append((radii[0], cell.state.removeprefix("T_K.")))
            continue
        k = cell.state.removeprefix("T_K.")
        if k.startswith("core."):
            family = k.split(".")[1]
            title = {"inner_reflector": "내측 반사체", "outer_reflector": "외측 반사체",
                     "permanent_reflector": "영구 반사체", "core_barrel": "노심 배럴"}.get(family, family)
            kind, angles = ("steel" if family == "core_barrel" else "graphite"), [0, 174]
            radial_rows.setdefault(cell.z, []).append((radii[0], k))
        else:
            family, title, kind, angles = (k.split(".")[0], radii[0]), "압력용기 측벽", "steel", [12, 170]
        detail = "이전 결과 · 연장 높이가 저장되지 않아 접면에 투영" if cell.z[0] == cell.z[1] else ""
        scene.cell(k, title, "core", kind, vertical(0, *cell.z), radii, angles, angle=145, detail=detail)
        if family in last:
            scene.link(last[family], k, "neighbor")
        last[family] = k
    # Resolve the two massless, facing walls wherever the archive declares
    # a shared gap. The gas, radiation and bulk links have distinct endpoints.
    separated = set()
    for path, targets in g.get("core_bypass_heat_targets", {}).items():
        surfaces = [target.split() for target in targets if target.endswith((" face_in", " face_out"))]
        if len(surfaces) != 2:
            continue
        faces = g["hydraulic_nodes"][path]["faces"]
        for i, span in enumerate(pairwise(faces), start=1):
            gas = f"{path}.{i}"
            bulk, pair = [], []
            for ring, side in surfaces:
                radius = g["core_reflector_radii_m"][ring][int(side == "face_out")]
                surface = f"core.{ring}.{side}.{i}"
                kind = "steel" if ring == "core_barrel" else "graphite"
                scene.cell(surface, f"{ring} · {side}", "core", kind, vertical(0, *sorted(span)),
                           [radius, radius], [0, 174], detail="열용량이 없는 접면")
                bulk.append(f"core.{ring}.ring.{i}")
                pair.append(surface)
                scene.link(bulk[-1], surface, "neighbor")
                scene.link(surface, gas, "neighbor")
            scene.link(*pair, "neighbor")
            separated.add(frozenset(bulk))
    for row in radial_rows.values():
        for a, b in pairwise(k for _, k in sorted(row)):
            if frozenset((a, b)) not in separated:
                scene.link(a, b, "neighbor")


def hydraulic_key(node, index, count):
    return node if count == 1 else f"{node}.{index + 1}"


def archived_vessel_sections(g):
    # Some archives retained the extension states but only the elevation of their common face.
    extensions = {}
    for name, elevation in (("HS-07_lower", min(g["vessel_elevations_m"])),
                            ("HS-07_upper", max(g["vessel_elevations_m"]))):
        if name in g.get("heat_structure_grid", {}):
            nz, nr = g["heat_structure_grid"][name]
            extensions[name] = dict(elevations_m=[elevation] * (nz+1),
                                    radial_faces_m=np.linspace(*g["vessel_radii_m"], nr+1).tolist(),
                                    temperature_columns=[[f"T_K.{name}.{i+1}.{j+1}" for j in range(nr)]
                                                         for i in range(nz)])
    return extensions


def hydraulic_cells(scene, g, fuel, radial, riser):
    nodes = g["hydraulic_nodes"]
    dimensions = g.get("component_dimensions", {})
    walls = dimensions.get("cylinder_radii_m", {})
    rings = g["core_reflector_radii_m"]
    fuel_bounds = [rings["inner_reflector"][1], rings["outer_reflector"][0]]
    barrel = rings["core_barrel"][1]
    vessel_in, vessel_out = g["vessel_radial_faces_m"][0], g["vessel_radial_faces_m"][-1]
    sg_area = max(nodes.get("320", {}).get("area", [1.]))
    sg_wall = walls.get("HS-13")
    sg_inner = sg_wall[0] if sg_wall else (annular_radii(nodes["340"])[1] if "340" in nodes else sqrt(sg_area/pi))
    sg_outer = sg_wall[-1] if sg_wall else sg_inner
    duct_wall = walls.get("HS-11")
    cross = {}
    if "240" in nodes:
        cross["240"] = pipe_spans(nodes["240"], vessel_out)
    far_x = cross["240"][-1][1][0] if cross else vessel_out
    if "120" in nodes:
        cross["120"] = pipe_spans(nodes["120"], far_x, -1)
    sg_x = far_x + sg_outer
    hot_r = sqrt(nodes.get("240", {}).get("area", [1.])[0] / pi)
    annulus_inner = duct_wall[-1] if duct_wall else (annular_radii(nodes["120"])[0] if "120" in nodes else hot_r)
    branches = g["core_flow_paths"]
    bypass = [k for k in branches if k not in fuel.values()]
    by_node = {}
    plenums = {"110", "130", "150", "230", "300", "330", "350"}
    for node, n in nodes.items():
        by_node[node] = keys = []
        is_pipe = node not in plenums and all(length > 0 for length in n["length"])
        start_x = sg_x if node in ("310", "320", "340") else 0.
        spans = cross.get(node)
        if spans is None and is_pipe:
            spans = pipe_spans(n, start_x)
        for i, ((lo, hi), z, area, length, volume) in enumerate(zip(
                pairwise(n["faces"]), n["z"], n["area"], n["length"], n["volume"], strict=True)):
            name = hydraulic_key(node, i, len(n["z"]))
            group, kind, angles, x = "core", "gas", [-102, -48], 0.
            point = None
            detail = ""
            if node in cross:
                group, kind = "duct", "hot" if node == "240" else "cold"
                ri = 0. if node == "240" else annulus_inner
                radii = [ri, sqrt(ri**2 + area / pi)]
                start, end = spans[i]
                angles = [-178, 178] if node == "240" else [4, 164]
                # The annulus marker is offset in y so both counterflows retain the deck elevation.
                point = [(start[0] + end[0]) / 2, 0. if node == "240" else sum(radii) / 2, z]
                detail = f"동축 교차덕트 · 전체 {sum(n['length']):g} m"
            elif node in fuel.values():
                role = next(role for role, path_id in fuel.items() if path_id == node)
                radii = radial[role]
                if not g.get("core_fuel_ring_radii_m"):
                    width = 54 / len(fuel)
                    start = -102 + list(fuel).index(role) * width
                    angles = [start, start + width]
                detail = "동일 링의 냉각공을 묶은 대표 부채꼴"
            elif node in bypass:
                targets = g.get("core_bypass_heat_targets", {}).get(node, ())
                radii = next((rings[t] for t in targets if t in rings), fuel_bounds)
                if "barrel_gap" in node:
                    radii = [rings["permanent_reflector"][1], rings["core_barrel"][0]]
                # Give each bypass a distinct representative azimuth for the node
                # layout and for packing equivalent materials into the cutaway.
                width = 44 / len(bypass)
                start = -46 + bypass.index(node) * width
                angles = [start, start + width * .86]
                detail = "간극·제어봉 유로의 대표 부채꼴"
            elif node == riser:
                radii = [barrel, dimensions.get("riser_outer_radius_m", vessel_in)]
                angles, kind = [-155, -87], "cold"
                detail = f"상승관 대표 단면 · 전체 {sum(n['length']):g} m"
            elif node in ("310", "320", "340"):
                group, x = "sg", sg_x
                if node == "340":
                    radii = [sqrt(max(0., sg_inner**2 - area / pi)), sg_inner]
                    kind, angles = "cold", [15, 167]
                else:
                    radii = [0., sqrt(area / pi)]
                    kind, angles = "hot", [0, 171]
                detail = f"등가 유로 단면 · 전체 {sum(n['length']):g} m"
            elif node == "400":
                group, kind, radii, angles = "scs", "scs", [0., sqrt(area / pi)], [-176, 136]
                detail = f"정지냉각기 헬륨 셸 · 전체 {sum(n['length']):g} m · 등가 유로 단면"
            elif node in plenums:
                in_reactor = node in ("130", "150", "230")
                group, x = ("core", 0.) if in_reactor else ("sg", sg_x)
                ri = 0.
                if node in ("130", "110"):
                    ri = 1.1 if in_reactor else sg_inner * .45
                radius = vessel_in if in_reactor else sg_inner
                height = length or volume / (pi * (radius**2 - ri**2))
                lo, hi = z - height / 2, z + height / 2
                radii = [ri, sqrt(ri**2 + volume / (pi * height))]
                kind = "hot" if node in ("230", "300") else "cold"
                angles = [-175, -8] if node in ("130", "350") else [8, 170]
                detail = f"혼합 체적 {volume:g} m³ · 중심 고도와 체적을 반영한 등가 단면"
                length = None
            elif is_pipe:
                group, radii = "duct", [0., sqrt(area / pi)]
                detail = f"등가 유로 단면 · 전체 {sum(n['length']):g} m · 수평 배치 추정"
            else:
                # Stagnant inventories have one model elevation and no axial pipe length.
                radii = [barrel, vessel_in] if node == "barrel_rpv_gap" else [0., vessel_in]
                height = volume / (pi * (radii[1]**2 - radii[0]**2))
                lo, hi = z - height / 2, z + height / 2
                angles = [-49, -22] if node == "barrel_rpv_gap" else [-42, -19]
                detail = f"집중 체적 {volume:g} m³ · 대표 부채꼴"
                length = None
            span = sorted(spans[i]) if spans else vertical(x, lo, hi)
            keys.append(scene.cell(name, n["label"], group, kind, span, radii, angles,
                                   path=node, detail=detail, point=point, length=length))
            if spans:
                scene.cells[name]["inletEnd"] = span.index(spans[i][0])
        scene.chain(keys, "flow")
    return by_node


def duct_and_sg_walls(scene, g, by_node, states):
    walls = g.get("component_dimensions", {}).get("cylinder_radii_m", {})
    for part in ("HS-11", "HS-13"):
        if part not in g.get("heat_structure_grid", {}):
            continue
        node = "240" if part == "HS-11" else "340"
        rows, cols = g["heat_structure_grid"][part]
        bounds = walls.get(part)
        # Older exports lack wall thickness. Only use a representative sector in this case.
        if bounds:
            faces = bounds
        elif part == "HS-11":
            hot_r = scene.cells[by_node["240"][0]]["radii"][1]
            annulus_inner = scene.cells[by_node["120"][0]]["radii"][0]
            faces = np.linspace(hot_r, annulus_inner, cols + 1).tolist()
        else:
            inner = scene.cells[by_node["340"][0]]["radii"][1]
            faces = np.linspace(inner, inner * 1.02, cols + 1).tolist()
        for i in range(rows):
            gas = by_node[node][i]
            span = scene.cells[gas]["span"]
            row = []
            for j, radii in enumerate(pairwise(faces), 1):
                k = scene.cell(f"{part}.{i+1}.{j}", "교차덕트 벽" if node == "240" else "증기발생기 용기벽",
                               "duct" if node == "240" else "sg", "steel", span, radii, [4, 176],
                               angle=90, detail="계산 벽층" if bounds else "이전 결과 · 벽 두께 표시용")
                row.append(k)
                if i:
                    scene.link(f"{part}.{i}.{j}", k, "neighbor")
            scene.chain([gas, *row], "neighbor")
            if node == "240" and "120" in by_node:
                scene.link(row[-1], by_node["120"][-1-i], "neighbor")

    sg_cells = by_node.get("310", []) + by_node.get("320", [])
    for i, gas in enumerate(sg_cells, 1):
        neighbors = [gas]
        for prefix, title, kind, angles in (("HS-12", "SG 전열관 벽", "steel", [-169, -97]),
                                           ("500", "SG 2차측", "water", [-89, -18])):
            k = f"{prefix}.{i}"
            if k in states:
                cell = scene.cells[gas]
                neighbors.append(scene.cell(k, title, "sg", kind, cell["span"], cell["radii"], angles,
                                            detail="같은 높이의 전열관 묶음을 나타내는 등가 부채꼴"))
        scene.chain(neighbors, "neighbor")


def vessel_walls(scene, g, by_node, states, riser):
    dimensions = g.get("component_dimensions", {})
    vessel_in, vessel_out = g["vessel_radial_faces_m"][0], g["vessel_radial_faces_m"][-1]
    for ext in g.get("vessel_extensions", {}).values():
        shield = ext.get("plenum_shield")
        if shield:
            for col, radii in zip(shield["temperature_columns"], pairwise(shield["radial_faces_m"]), strict=True):
                scene.cell(col, "상부 플레넘 측면 열차폐", "core", "steel",
                           vertical(0, *shield["elevations_m"]), radii, [4, 164])

    for part, parent in (("HS-10", "150"), ("HS-09_floor", "230"), ("HS-09_lower_head", "130")):
        if part not in g.get("heat_structure_grid", {}):
            continue
        _, count = g["heat_structure_grid"][part]
        slab = dimensions.get("slabs", {}).get(part)
        widths = slab["thickness_m"] if slab else [0.12 / count] * count
        radius = sqrt(slab["area_m2"] / pi) if slab else vessel_in
        base = scene.cells[parent]["span"][1 if part == "HS-10" else 0][2]
        direction = 1 if part == "HS-10" else -1
        previous = parent
        roof = g.get("upper_plenum_radiation", {}) if part == "HS-10" else {}
        for i, width in enumerate(widths):
            materials = roof.get("head_materials", [])
            if i and materials and materials[i] == "pressure_vessel" and materials[i-1] != materials[i]:
                base += roof.get("backing_gap_m", 0.)
            end = base + direction * width
            k = scene.cell(f"{part}.1.{i+1}", part, "core", "steel", vertical(0, base, end), [0., radius],
                           [0, 171], detail="등가 평판" if slab else "이전 결과 · 평판 두께 표시용")
            scene.link(previous, k, "neighbor")
            previous, base = k, end
    if "RCCS.panel" in states:
        radius = dimensions.get("rccs_radius_m", vessel_out * 1.35)
        heights = list(g["vessel_elevations_m"])
        for ext in g.get("vessel_extensions", {}).values():
            heights.extend(ext["elevations_m"])
        scene.cell("RCCS.panel", "원자로공동냉각 패널", "core", "panel", vertical(0, min(heights), max(heights)),
                   [radius, radius], [66, 149], detail="집중 열용량 · 패널 표면" if "rccs_radius_m" in dimensions
                   else "이전 결과 · 패널 반경 표시용")

    # Across each vessel section, keep the inlet gas, shield, steel and panel in radial order.
    vessel_rows = {}
    for k, c in scene.cells.items():
        if k.startswith("HS-07"):
            key = (k.split(".")[0], c["span"][0][2], c["span"][1][2])
            vessel_rows.setdefault(key, []).append((c["radii"][0], k))
    for (section, lo, hi), row in vessel_rows.items():
        if section in g.get("vessel_extensions", {}):
            parent = "150" if lo >= max(g["vessel_elevations_m"]) - 1e-8 else "130"
            shield_cols = g["vessel_extensions"][section].get("plenum_shield", {}).get("temperature_columns", [])
        else:
            parent = min(by_node[riser], key=lambda k: abs(scene.cells[k]["point"][2] - (lo + hi)/2))
            shield_cols = []
        chain = [parent, *(col.removeprefix("T_K.") for col in shield_cols), *(k for _, k in sorted(row))]
        if "RCCS.panel" in states:
            chain.append("RCCS.panel")
        scene.chain(chain, "neighbor")


def plant_scene(g, materials, state_names):
    if "vessel_extensions" not in g:
        g = dict(g, vessel_extensions=archived_vessel_sections(g))
    scene = Scene()
    nodes = g["hydraulic_nodes"]
    states = {s.removeprefix("T_K.") for s in state_names}
    riser = g.get("core_riser_node") or next(k for k, n in nodes.items() if n["label"] == "riser")
    fuel = fuel_channels(g)
    rings = g["core_reflector_radii_m"]
    radial = g.get("core_fuel_ring_radii_m") or dict.fromkeys(
        fuel, [rings["inner_reflector"][1], rings["outer_reflector"][0]])
    core_solids(scene, g, materials, radial, core_tracks(g, materials))
    by_node = hydraulic_cells(scene, g, fuel, radial, riser)
    duct_and_sg_walls(scene, g, by_node, states)
    vessel_walls(scene, g, by_node, states, riser)
    missing, extra = states - scene.cells.keys(), scene.cells.keys() - states
    if missing or extra:
        raise ValueError(f"Temperature/geometry mismatch: missing {sorted(missing)}, extra {sorted(extra)}")
    devices = {}
    if "400" in nodes:
        bottom = min(nodes["400"]["faces"])
        device_positions = {"410": [-.85, 0., bottom - .4], "420": [-1.8, 0., nodes["130"]["z"][0]]}
    else:
        device_positions = {}
    if "350" in nodes:
        device_positions["100"] = [scene.cells["350"]["span"][0][0], 0., nodes["350"]["z"][0]]
    for k in g["active_devices"]:
        if k in device_positions and k not in scene.cells:
            devices[k] = dict(point=device_positions[k], group="sg" if k == "100" else "scs",
                              title={"100": "주순환기", "410": "정지냉각 순환기", "420": "차단밸브"}[k])
    for link in g["active_connections"]:
        a, b = str(link["upstream"]), str(link["downstream"])
        if (a in by_node or a in devices) and (b in by_node or b in devices):
            scene.link(by_node.get(a, [a])[-1], by_node.get(b, [b])[0], "junction")
    dimensions = g.get("component_dimensions", {})
    return dict(cells=scene.cells, devices=devices, links=scene.links, branches=g["core_flow_paths"], byNode=by_node,
                joints=[g["vessel_elevations_m"][i] for i in (0, -1)], vesselRadius=g["vessel_radial_faces_m"][-1],
                scs=dimensions.get("scs", {}))


def temperature_series(label, time, temperatures, indices, history_time, history):
    # 색으로 표시할 셀 온도와 옆에 보여 줄 계통 출력을 같은 저장 시각으로 맞춘다.
    # 셀 온도는 화면 파일의 크기를 줄이기 위해 0.1 °C 단위의 정수로 담는다.
    names = list(temperatures)
    values = np.column_stack([temperatures[k][indices] for k in names])
    if not np.isfinite(values).all():
        raise ValueError("Cell temperatures must be finite")
    indices_history = np.searchsorted(history_time, time[indices])
    metrics = ["power_W", "rccs_W", "fuel_center_K", "vessel_K", "pressure_Pa"]
    run = dict(label=label, cells=np.rint((values - 273.15) * 10).astype(int).tolist(),
               metrics=np.column_stack([history[k][indices_history] for k in metrics]).tolist())
    scs = ["scs_W", "scs_flow_kg_s", "device.420.opening"]
    if all(k in history for k in scs):
        run["scs"] = np.column_stack([history[k][indices_history] for k in scs]).tolist()
    return dict(cases={label: run}, times=time[indices].tolist(), names=[k.removeprefix("T_K.") for k in names])


def cutaway_sections(scene):
    """Open the components towards the front of the assembled view (y < 0)."""
    cells = scene["cells"]
    sections = {}
    levels = defaultdict(list)
    for k, c in cells.items():
        if k.startswith("core.") and c["radii"][0] == c["radii"][1]:
            sections[k] = [[0., 180.]]
            continue
        if c["group"] == "duct" and (c["path"] in {"120", "240"} or k.startswith("HS-11.")):
            sections[k] = [[0., 180.]]
        elif c["group"] == "sg":
            # Put the heat-transfer bundle on both sides of the primary coolant.
            # Cut the surrounding annulus and shell on the same plane.
            if k.startswith("HS-12."):
                sections[k] = [[0., 40.]]
            elif k.startswith("500."):
                sections[k] = [[140., 180.]]
            elif c["path"] in {"310", "320"}:
                sections[k] = [[40., 140.]]
            else:
                sections[k] = [[0., 180.]]
        elif c["group"] == "core":
            if k.startswith("core.") or c["path"] in scene["branches"]:
                level = tuple(round(p[2], 7) for p in c["span"])
                levels[level].append(k)
            elif c["kind"] == "gas" and c["length"] is None:
                # A lumped gas inventory can overlap several solid or plenum cells.
                # Keep its representative sector behind the exposed diametral face.
                width = c["angles"][1] - c["angles"][0]
                sections[k] = [[90. - width / 2, 90. + width / 2]]
            else:
                sections[k] = [[0., 180.]]

    for keys in levels.values():
        # A bypass can span several fuel rings. Pack all intersecting annuli together
        # so its angular slot is available in every ring it traverses.
        bands = []
        outer = -1.
        for k in sorted(keys, key=lambda name: tuple(cells[name]["radii"])):
            lo, hi = cells[k]["radii"]
            if lo >= outer - 1e-9:
                bands.append([])
                outer = hi
            else:
                outer = max(outer, hi)
            bands[-1].append(k)
        for band in bands:
            slots = defaultdict(list)
            for k in band:
                slots[tuple(cells[k]["angles"])].append(k)
            widths = {slot: slot[1] - slot[0] for slot in slots}
            scale = 180. / sum(widths.values())
            cursor = 0.
            # Expose compact and graphite on opposite cut faces. In an unfuelled
            # annulus expose the solid at both faces, with coolant sectors behind it.
            last = max(slots)
            split = len(slots) > 1 and not any(cells[k]["kind"] == "fuel" for k in band)
            if split:
                cursor = widths[last] * scale / 2
            for slot in sorted(slots):
                end = 180. if slot == last else cursor + widths[slot] * scale
                arcs = [[cursor, end]]
                if split and slot == last:
                    arcs.insert(0, [0., widths[last] * scale / 2])
                for k in slots[slot]:
                    sections[k] = arcs
                cursor = end
    return sections


def write_plant_view(path, scene, series):
    directory = Path(__file__).parent
    template = (directory / "plant_view.html").read_text(encoding="utf-8")

    def embed(data):
        return json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")

    html = template.replace("<!-- plant-renderer -->", (directory / "plant_view.js").read_text(encoding="utf-8"))
    scene = dict(scene, sections=cutaway_sections(scene))
    if "layouts" in series:
        series = dict(series, layouts={key: dict(layout, scene=dict(
            layout["scene"], sections=cutaway_sections(layout["scene"])))
            for key, layout in series["layouts"].items()})
    path.write_text(html.replace("<!-- scene-data -->", embed(scene)).replace("<!-- temperature-data -->", embed(series)),
                    encoding="utf-8")

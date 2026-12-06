"""Generate offline comparison charts for S1, S1b and S2 saved results."""

import argparse
import json
from dataclasses import dataclass
from html import escape
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .core_cutaway import axial_materials, core_tracks, fuel_channels
from .minilite.deck import Deck
from .plot_results import SECONDS_PER_UNIT, main as plot_results, read_history, read_temperatures


OUTPUTS = Path(__file__).resolve().parent / "outputs"
CASES = {"s1": ("강제유량 상실", "min", 60),
         "s1b": ("증기발생기 격리와 정지냉각 기동", "min", 360),
         "s2": ("가압 전도냉각", "h", 120)}
PATH_NAMES = {"fuel_gap": "연료 블록 간극", "fuel_gap_inner": "내측 연료 블록 간극",
              "fuel_gap_middle": "중간 연료 블록 간극", "fuel_gap_outer": "외측 연료 블록 간극",
              "inner_gap": "내측 간극", "outer_gap": "외측 간극",
              "inner_rods": "내측 제어봉", "outer_rods": "외측 제어봉", "barrel_gap": "배럴 간극"}
EVENT_NAMES = {"trip": "순환기 정지", "scram": "스크램", "sg_isolated": "SG 격리", "scs_enabled": "SCS 기동",
               "scs_disabled": "SCS 정지", "relief_opened": "릴리프 개방", "relief_closed": "릴리프 닫힘"}
COLORS = ("#0077a3", "#c44e30", "#367c55", "#7854a0", "#a56b00", "#16807f", "#974870", "#4e6087")
CONFIG = dict(displaylogo=False, responsive=True, toImageButtonOptions=dict(format="png", scale=2))


@dataclass(frozen=True)
class Run:
    directory: Path
    time: np.ndarray
    values: dict
    summary: dict
    geometry: dict

    @property
    def has_scs(self):
        return "device.420.opening" in self.values

    @classmethod
    def load(cls, directory):
        values = read_history(directory / "history.csv", include_flags=True)
        time = values.pop("time_s")
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        geometry = json.loads((directory / "geometry.json").read_text(encoding="utf-8"))
        if not np.isfinite(time).all() or (np.diff(time) <= 0).any() or time[-1] != summary["duration_s"]:
            raise ValueError(f"Inconsistent saved time axis in {directory}")
        return cls(directory, time, values, summary, geometry)


def same_model(a, b):
    if a.get("rpv_axial_links", {}) != b.get("rpv_axial_links", {}):
        return False
    keys = ("hydraulic_nodes", "active_connections", "active_devices", "core_flow_paths",
            "core_bypass_heat_targets", "core_axial_materials", "active_heat_structures",
            "heat_structure_grid", "sg_model", "sg_area_m2", "vessel_radial_faces_m",
            "core_fuel_volume_m3", "core_block_volume_m3", "core_fuel_ring_radii_m",
            "upper_plenum_radiation", "upper_plenum_floor_convection")
    if any(a[key] != b[key] for key in keys if key in a and key in b):
        return False
    # Older archives expose geometry but have no fingerprint of the original input.
    left, right = a.get("model_input_sha256"), b.get("model_input_sha256")
    return not (left and right) or left == right


def events(run):
    timeline = {}
    for key, times in run.summary["events"].items():
        for t in times if isinstance(times, list) else [times]:
            timeline.setdefault(t, []).append(EVENT_NAMES.get(key, key))
    return sorted(timeline.items())


def style_figure(fig, height):
    fig.update_layout(template="plotly_white", height=height,
                      font=dict(family="Malgun Gothic, Arial, sans-serif", size=12, color="#24354a"),
                      margin=dict(l=76, r=30, t=90, b=62),
                      legend=dict(orientation="h", yanchor="bottom", y=1.03, x=0, traceorder="normal", font=dict(size=11)))
    return fig


def time_figure(labels, unit, timeline=(), window_end=None):
    fig = make_subplots(rows=len(labels), cols=1, shared_xaxes=True, vertical_spacing=0.09)
    for row, label in enumerate(labels, start=1):
        fig.update_yaxes(title_text=label, row=row, col=1)
    fig.update_xaxes(title_text=f"시간 ({unit})", row=len(labels), col=1)
    fig.update_layout(hovermode="x unified")
    for t, _ in timeline:
        if 0 < t and (window_end is None or t <= window_end):
            fig.add_vline(x=t / SECONDS_PER_UNIT[unit], line_width=1, line_dash="dot", line_color="#8d98a6",
                          exclude_empty_subplots=False, layer="below")
    return style_figure(fig, 210 * len(labels) + 140)


def time_windows(fig, unit, early, end):
    """Zoom in time and fit the y axes to the samples in each window."""
    scale = SECONDS_PER_UNIT[unit]
    windows = [("전체 시간", 0., end)]
    if 0 < early < end:
        windows.extend((("초기 확대", 0., early), ("후기 확대", early, end)))
    buttons = []
    for label, left, right in windows:
        start, stop = left / scale, right / scale
        layout = {f"{trace.xaxis.replace('x', 'xaxis')}.range": [start, stop] for trace in fig.data}
        ranges = {}
        for trace in fig.data:
            x, y = np.asarray(trace.x), np.asarray(trace.y)
            selected = y[(x >= start) & (x <= stop) & np.isfinite(y)]
            axis = trace.yaxis.replace("y", "yaxis")
            if len(selected):
                lo, hi = ranges.get(axis, (np.inf, -np.inf))
                ranges[axis] = (min(lo, float(selected.min())), max(hi, float(selected.max())))
        for axis, (lo, hi) in ranges.items():
            padding = 0.07 * (hi - lo) if hi > lo else 0.01 * max(abs(hi), 1.)
            layout[f"{axis}.range"] = [lo - padding, hi + padding]
        buttons.append(dict(label=label, method="relayout", args=[layout]))
    fig.update_layout(updatemenus=[dict(type="buttons", buttons=buttons, direction="right", x=0, y=1.17,
                                        xanchor="left", yanchor="bottom")], margin=dict(t=152))
    return fig


def line(fig, row, run, values, label, unit, color, *, dash="solid", stop=None, shape="linear", legend=True):
    if isinstance(values, str):
        if values not in run.values:
            return
        values = run.values[values]
    end = len(run.time) if stop is None else np.searchsorted(run.time, stop, side="right")
    fig.add_trace(go.Scatter(x=run.time[:end] / SECONDS_PER_UNIT[unit], y=values[:end], name=label,
                             mode="lines" if end > 1 else "markers", line=dict(color=color, dash=dash, shape=shape),
                             showlegend=legend, hovertemplate="%{y:.5g}<extra>%{fullData.name}</extra>"), row=row, col=1)


def compare(fig, row, baseline, coupled, key, title, unit, color, *, divisor=1, stop=None):
    for run, mode, dash in ((baseline, "단일", "dash"), (coupled, "셀별", "solid")):
        if key in run.values:
            line(fig, row, run, run.values[key] / divisor, f"{title} · {mode}", unit, color, dash=dash, stop=stop)


def path_name(geometry, node):
    label = geometry["hydraulic_nodes"][node]["label"]
    return {"average": "평균", "hot": "고온", "inner": "내측 연료 링", "middle": "중간 연료 링",
            "outer": "외측 연료 링", "bypass": "통합 우회", **PATH_NAMES}.get(label, label)


def pressure_charts(baseline, coupled, unit, early):
    fig = time_figure(("절대압 (MPa)", "대표압 대비 (kPa)", "플레넘 차압 (kPa)"), unit, events(coupled))
    v = coupled.values
    compare(fig, 1, baseline, coupled, "pressure_Pa", "계통 대표압", unit, "#263b53", divisor=1e6)
    node_pressure = np.stack([v[f"pressure.{node}.Pa"] for node in coupled_nodes(coupled.geometry)])
    bulk = v["pressure_Pa"]
    x = coupled.time / SECONDS_PER_UNIT[unit]
    for y, fill, legend in ((node_pressure.min(axis=0), None, False), (node_pressure.max(axis=0), "tonexty", True)):
        fig.add_trace(go.Scatter(x=x, y=(y - bulk) / 1000, fill=fill, fillcolor="rgba(90,134,180,0.16)",
                                 line=dict(width=0), name="전체 셀의 최저–최고", hoverinfo="skip", showlegend=legend),
                      row=2, col=1)
    for node, title, color in zip(("110", "150", "230"), ("순환기 토출", "상부 플레넘", "하부 플레넘"), COLORS):
        name = f"{node} {title}"
        p = v[f"pressure.{node}.Pa"]
        line(fig, 1, coupled, p / 1e6, name, unit, color)
        line(fig, 2, coupled, (p - bulk) / 1000, name, unit, color, legend=False)
    line(fig, 3, coupled, (v["pressure.150.Pa"] - v["pressure.230.Pa"]) / 1000, "상부 − 하부", unit, COLORS[3])
    fig.add_hline(y=0, row=3, col=1, line_color="#a1adbb", line_width=1)
    return time_windows(fig, unit, early, coupled.time[-1])


def coupled_nodes(geometry):
    for node, data in geometry["hydraulic_nodes"].items():
        if len(data["z"]) == 1:
            yield node
        else:
            yield from (f"{node}.{i + 1}" for i in range(len(data["z"])))


def temperature_charts(baseline, coupled, unit):
    fig = time_figure(("최고 연료 (K)", "최고 용기 (K)", "헬륨 (K)"), unit, events(coupled))
    compare(fig, 1, baseline, coupled, "fuel_center_K", "연료 컴팩트 중심 최고", unit, COLORS[1])
    compare(fig, 2, baseline, coupled, "vessel_K", "용기 측벽 최고", unit, COLORS[3])
    for key, title, color in zip(("core_inlet_K", "core_outlet_K", "sg_outlet_K"), ("노심 입구", "노심 출구", "SG 출구"), COLORS):
        compare(fig, 3, baseline, coupled, key, title, unit, color)
    for run, mode, symbol in ((baseline, "단일", "diamond-open"), (coupled, "셀별", "diamond")):
        for row, key, color in ((1, "fuel_center_K", COLORS[1]), (2, "vessel_K", COLORS[3])):
            peak = run.summary["peaks"][key]
            fig.add_trace(go.Scatter(x=[peak["time_s"] / SECONDS_PER_UNIT[unit]], y=[peak["value"]], mode="markers",
                                     marker=dict(color=color, symbol=symbol, size=8), name=f"최고 · {mode}", showlegend=False),
                          row=row, col=1)
    return fig


def initial_charts(baseline, coupled, stop):
    fig = time_figure(("절대압 (MPa)", "노심 헬륨 (K)", "유량 (kg/s)"), "s", events(coupled), window_end=stop)
    compare(fig, 1, baseline, coupled, "pressure_Pa", "계통 대표압", "s", COLORS[0], divisor=1e6, stop=stop)
    line(fig, 1, coupled, coupled.values["pressure.110.Pa"] / 1e6, "110번 셀", "s", COLORS[1], stop=stop)
    compare(fig, 2, baseline, coupled, "core_outlet_K", "노심 출구", "s", COLORS[1], stop=stop)
    compare(fig, 3, baseline, coupled, "primary_flow_kg_s", "주순환", "s", COLORS[0], stop=stop)
    compare(fig, 3, baseline, coupled, "core_flow_kg_s", "노심 입구 합계", "s", COLORS[2], stop=stop)
    if coupled.has_scs:
        compare(fig, 3, baseline, coupled, "scs_flow_kg_s", "SCS", "s", COLORS[3], stop=stop)
    return fig


def flow_charts(baseline, coupled, unit, early):
    fig = time_figure(("계통·노심 합계 (kg/s)", "연료 유로 (kg/s)", "우회 통로 (kg/s)"), unit, events(coupled))
    compare(fig, 1, baseline, coupled, "primary_flow_kg_s", "주순환", unit, COLORS[0])
    compare(fig, 1, baseline, coupled, "core_flow_kg_s", "노심 입구 합계", unit, COLORS[1])
    if coupled.has_scs:
        compare(fig, 1, baseline, coupled, "scs_flow_kg_s", "SCS", unit, COLORS[2])
    fuel_nodes = set(fuel_channels(coupled.geometry).values())
    for i, node in enumerate(coupled.geometry["core_flow_paths"]):
        row = 2 if node in fuel_nodes else 3
        color = COLORS[i % len(COLORS)]
        title = f"{path_name(coupled.geometry, node)} {node}"
        compare(fig, row, baseline, coupled, f"core_flow.{node}.inlet_kg_s", title, unit, color)
        line(fig, row, coupled, f"core_flow.{node}.outlet_kg_s", f"{title} · 셀별 출구", unit, color,
             dash="dot", legend=False)
    fig.add_hline(y=0, line_color="#7c8da0", line_width=1, row="all", col=1)
    return time_windows(fig, unit, early, coupled.time[-1])


def right_integral(time, values):
    return np.r_[0., np.cumsum(np.diff(time) * values[1:])]


def heat_charts(baseline, coupled, unit, early):
    fig = time_figure(("출력·SG (MW)", "보조 열제거 (MW)", "누적 열제거 (GJ)", "순열 축적률 (MW)"), unit, events(coupled))
    for key, label, color in (("power_W", "원자로 출력", COLORS[1]), ("sg_W", "SG 열제거", COLORS[0])):
        compare(fig, 1, baseline, coupled, key, label, unit, color, divisor=1e6)
    paths = [("sg_W", "SG", COLORS[0]), ("rccs_W", "RCCS", COLORS[2])]
    if coupled.has_scs:
        paths.append(("scs_W", "SCS", COLORS[3]))
    for index, (key, title, color) in enumerate(paths):
        if index:
            compare(fig, 2, baseline, coupled, key, title, unit, color, divisor=1e6)
        for run, mode, dash in ((baseline, "단일", "dash"), (coupled, "셀별", "solid")):
            line(fig, 3, run, right_integral(run.time, run.values[key]) / 1e9, f"{title} 누적 · {mode}", unit, color, dash=dash)
    for run, mode, dash in ((baseline, "단일", "dash"), (coupled, "셀별", "solid")):
        gains = sum(run.values[key] for key in ("power_W", "pump_W", "scs_pump_W", "boundary_W", "stagnant_wall_W"))
        losses = sum(run.values[key] for key in ("sg_W", "rccs_W", "scs_W", "vent_W"))
        line(fig, 4, run, (gains - losses) / 1e6, f"순열 축적률 · {mode}", unit, COLORS[4], dash=dash)
    fig.add_hline(y=0, line_color="#7c8da0", line_width=1, row=4, col=1)
    return time_windows(fig, unit, early, coupled.time[-1])


def rccs_charts(baseline, coupled, unit):
    fig = time_figure(("RCCS 공기 유량 (kg/s)", "RCCS 공기 출구 (K)"), unit, events(coupled))
    compare(fig, 1, baseline, coupled, "rccs_air_kg_s", "공기 질량유량", unit, COLORS[0])
    compare(fig, 2, baseline, coupled, "rccs_air_out_K", "공기 출구 온도", unit, COLORS[1])
    return fig


def device_charts(baseline, coupled, unit):
    if coupled.has_scs:
        fig = time_figure(("속도·개도 (%)", "장치 차압 (kPa)", "SCHE 물 온도 (K)"), unit, events(coupled))
        for key, title, color in (("device.100.speed_ratio", "주순환기 속도", COLORS[0]),
                                  ("device.350.opening", "350 체크밸브", COLORS[1]),
                                  ("device.420.opening", "420 격리밸브", COLORS[2])):
            compare(fig, 1, baseline, coupled, key, title, unit, color, divisor=0.01)
        for run, mode, dash in ((baseline, "단일", "dash"), (coupled, "셀별", "solid")):
            for node, title, color, sign in (("100", "주순환기 수두", COLORS[0], 1), ("350", "350 밸브 차압", COLORS[1], -1),
                                             ("410", "정지냉각 순환기 수두", COLORS[2], 1), ("420", "420 밸브 차압", COLORS[3], -1)):
                if f"device.{node}.inlet_Pa" not in run.values:
                    continue
                dp = run.values[f"device.{node}.outlet_Pa"] - run.values[f"device.{node}.inlet_Pa"]
                line(fig, 2, run, sign * dp / 1000, f"{title} · {mode}", unit, color, dash=dash)
        for i, color in enumerate(COLORS[:2], start=1):
            compare(fig, 3, baseline, coupled, f"sche.920.outlet.{i}_K", f"냉각수 셀 {i} 출구", unit, color)
        yield "device", "밸브·순환기·SCHE", "순환기 수두는 출구압 − 입구압이고, 밸브 차압은 입구압 − 출구압이다.", fig

    if "relief_inlet_Pa" in coupled.values:
        fig = time_figure(("릴리프 압력 (MPa)", "개방 상태 (0/1)", "방출률 (kg/s)", "누적 방출 (kg)"), unit, events(coupled))
        line(fig, 1, coupled, coupled.values["relief_inlet_Pa"] / 1e6, "110번 릴리프 입구 · 셀별", unit, COLORS[0])
        line(fig, 1, baseline, baseline.values["pressure_Pa"] / 1e6, "릴리프 판정 압력 · 단일", unit, COLORS[0], dash="dash")
        source = Path(coupled.geometry["source"])
        if source.is_file():
            release = Deck(source).one("release")
            for key, label, color in (("open_Pa", "개방 설정값", COLORS[1]), ("close_Pa", "재착좌 설정값", COLORS[2])):
                line(fig, 1, coupled, np.full(len(coupled.time), release[key] / 1e6), label, unit, color, dash="dot")
        for run, mode, dash in ((baseline, "단일", "dash"), (coupled, "셀별", "solid")):
            line(fig, 2, run, "relief_open", f"릴리프 개방 · {mode}", unit, COLORS[3], dash=dash, shape="hv")
        compare(fig, 3, baseline, coupled, "vent_kg_s", "방출률", unit, COLORS[2])
        compare(fig, 4, baseline, coupled, "vented_kg", "누적 방출 질량", unit, COLORS[2])
        yield "relief", "릴리프 밸브", "설정선은 입력 덱의 개방·재착좌 값이고, 1은 해당 저장 시각의 개방 상태를 뜻한다.", fig


def solver_charts(baseline, coupled, unit):
    fig = time_figure(("결과 저장 간격 (s)", "계통 내 헬륨 (kg)", "누적 질량 편차 (mg)"), unit)
    for run, title, color in ((baseline, "단일 압력", COLORS[0]), (coupled, "셀별 압력", COLORS[1])):
        dt = np.r_[np.nan, np.diff(run.time)]
        line(fig, 1, run, dt, title, unit, color, shape="vh")
        line(fig, 2, run, "inventory_kg", title, unit, color, legend=False)
        error = (run.values["inventory_kg"] + run.values["vented_kg"] - run.values["inventory_kg"][0]) * 1e6
        line(fig, 3, run, error, title, unit, color, legend=False)
    fig.update_yaxes(type="log", row=1, col=1)
    return fig


def axial_charts(coupled, unit, early):
    times, temperatures, _ = read_temperatures(coupled.directory, coupled.time)
    groups = core_tracks(coupled.geometry, axial_materials(coupled.geometry, coupled.directory))
    pressure_nodes = coupled.geometry["core_flow_paths"]
    tracks = [track for group in groups.values() for track in group if track.hydraulic_node in pressure_nodes]
    solids = []
    for role, node in fuel_channels(coupled.geometry).items():
        fuel, block, _ = groups[f"{role.title()} · {node}"]
        label = path_name(coupled.geometry, node)
        solids.extend(((f"{label} 컴팩트", fuel), (f"{label} 블록", block)))
    events_to_sample = [0, early / 4, early, times[-1] / 2, times[-1]]
    events_to_sample.extend(coupled.summary["peaks"][name]["time_s"] for name in ("fuel_center_K", "vessel_K"))
    indices = sorted({int(np.argmin(abs(times - t))) for t in events_to_sample})
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.08,
                        subplot_titles=("헬륨 (K)", "연료·블록 (K)", "하부 플레넘 대비 압력 (kPa)"))
    buttons = []
    groups_by_time = []
    for i in indices:
        start = len(fig.data)
        index = int(np.searchsorted(coupled.time, times[i]))
        reference = coupled.values["pressure.230.Pa"][index]
        for j, track in enumerate(tracks):
            node = track.hydraulic_node
            title = path_name(coupled.geometry, node)
            z = [sum(cell.z) / 2 for cell in track.cells]
            temperature = [temperatures[cell.state][i] for cell in track.cells]
            pressure = [(coupled.values[f"pressure.{cell.state.removeprefix('T_K.')}.Pa"][index] - reference) / 1000
                        for cell in track.cells]
            for col, values in ((1, temperature), (3, pressure)):
                fig.add_trace(go.Scatter(x=values, y=z, mode="lines+markers", name=f"{title} {node}",
                                         showlegend=col == 1, line=dict(color=COLORS[j % len(COLORS)], width=2),
                                         marker=dict(size=4), visible=i == indices[0]), row=1, col=col)
        for j, (title, track) in enumerate(solids):
            fig.add_trace(go.Scatter(x=[temperatures[cell.state][i] for cell in track.cells],
                                     y=[sum(cell.z) / 2 for cell in track.cells], mode="lines+markers", name=title,
                                     line=dict(color=COLORS[j // 2], dash="dash" if j % 2 else "solid"),
                                     marker=dict(size=4), visible=i == indices[0]), row=1, col=2)
        groups_by_time.append((i, start, len(fig.data)))
    for i, start, end in groups_by_time:
        buttons.append(dict(label=f"{times[i] / SECONDS_PER_UNIT[unit]:.5g} {unit}", method="update",
                            args=[dict(visible=[start <= k < end for k in range(len(fig.data))]),
                                  {f"xaxis{col}.autorange": True for col in ("", 2, 3)}]))
    fig.update_yaxes(title_text="셀 중심 고도 (m)", row=1, col=1)
    fig.update_layout(updatemenus=[dict(type="dropdown", buttons=buttons, x=0, y=1.31, xanchor="left")])
    style_figure(fig, 570)
    fig.update_layout(margin=dict(t=146))
    return fig


def comparison_charts(cases, *, early):
    unit, stop = ("s", 120) if early else ("h", None)
    fig = time_figure(("대표압 (MPa)", "최고 연료 (K)", "최고 용기 (K)", "주순환 유량 (kg/s)", "RCCS 열제거 (MW)"), unit)
    for j, run in enumerate(cases):
        title = run.summary["case"].capitalize()
        for row, (key, divisor) in enumerate((("pressure_Pa", 1e6), ("fuel_center_K", 1), ("vessel_K", 1),
                                               ("primary_flow_kg_s", 1), ("rccs_W", 1e6)), start=1):
            line(fig, row, run, run.values[key] / divisor, title, unit, COLORS[j], legend=row == 1, stop=stop)
    return fig


PAGE_STYLE = """
body {margin:0; background:#edf2f7; color:#20344b; font:15px/1.65 'Malgun Gothic', Arial, sans-serif}
header {background:#17324e; color:#fff; padding:30px max(24px,calc((100vw - 1320px)/2));}
header a {color:#bfe7fa} h1 {margin:8px 0 4px; font-size:31px} h2 {margin:0; font-size:21px}
main {max-width:1320px; padding:20px 18px 36px; margin:auto} p {margin:6px 0 12px}
nav {display:flex; gap:8px 18px; flex-wrap:wrap; padding:4px 0} a {color:#006593}
section {background:#fff; border:1px solid #d8e2ec; border-radius:9px; padding:18px; margin:0 0 18px}
section .graph {margin-top:14px; overflow-x:auto} .graph > div {min-width:640px}
table {border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums}
th, td {text-align:left; padding:8px 14px; border-bottom:1px solid #dae3ec} th {background:#f1f6fb}
.table-wrap {overflow-x:auto} .cards {display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:16px}
"""


def table(headers, rows):
    head = "".join(f"<th>{escape(str(value))}</th>" for value in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def page(path, title, subtitle, intro, figures=()):
    toc = "".join(f'<a href="#{slug}">{escape(label)}</a>' for slug, label, _, _ in figures)
    sections = []
    for i, (slug, label, description, figure) in enumerate(figures):
        html = figure.to_html(full_html=False, include_plotlyjs=i == 0, config=CONFIG, div_id=f"plot-{slug}")
        sections.append(f'<section id="{slug}"><h2>{escape(label)}</h2><p>{escape(description)}</p>'
                        f'<div class="graph">{html}</div></section>')
    path.write_text(f'<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
                    f'<title>{escape(title)}</title><style>{PAGE_STYLE}</style><body><header>'
                    f'<nav><a href="index.html">결과 목록</a>{toc}</nav><h1>{escape(title)}</h1>'
                    f'<p>{escape(subtitle)}</p></header><main>{intro}{"".join(sections)}</main></body></html>', encoding="utf-8")


def case_page(path, baseline, coupled):
    case = coupled.summary["case"]
    label, unit, early = CASES[case]
    rows = []
    for run, title in ((baseline, "단일 압력"), (coupled, "셀별 압력")):
        s = run.summary
        c = s["conservation"]
        peak = s["peaks"]
        rows.append((title, f'{peak["fuel_center_K"]["value"]:.2f}', f'{peak["vessel_K"]["value"]:.2f}',
                     f'{peak["pressure_Pa"]["value"] / 1e6:.5f}', f'{s["final"]["vented_kg"]:.5g}',
                     f'{s["steps"]:,}', f'{c["cell_pressure_step_retries"]:,}' if "cell_pressure_step_retries" in c else "–",
                     f'{c["energy_error_J"]:.4g}', f'{c["face_momentum_error_Pa"]:.3g}' if "face_momentum_error_Pa" in c else "–"))
    summary_table = table(("계산", "최고 연료 (K)", "최고 용기 (K)", "최고 대표압 (MPa)", "방출 (kg)", "채택 스텝",
                           "스텝 재시도", "최종 에너지 수지 오차 (J)", "최대 접합부 잔차 (Pa)"), rows)
    timeline = " · ".join(f'{t:g} s {", ".join(labels)}' for t, labels in events(coupled))
    artifacts = " · ".join(f'<a href="3d/{case}/geometry_{mode}.html">{title}</a>' for mode, title in
                           (("system_temperature", "계통 온도 · 셀과 노드"), ("temperature", "노심 절개도"),
                            ("coolant_temperature", "냉각재 온도 3D"), ("pressure", "셀별 압력 3D")))
    intro = (f'<section><h2>계산 요약</h2>{summary_table}<p>셀별 압력 모드의 사건 시각 · {escape(timeline)}</p>'
             f'<p>{artifacts}</p></section>')
    figures = [
        ("initial", "초기 과도 확대", f"처음 {early:g}초의 압력과 출구 온도, 주순환·노심 유량을 비교한다.",
         initial_charts(baseline, coupled, early)),
        ("pressure", "계통·국소 압력", "최저–최고 띠는 같은 시각의 전체 유체 셀 압력 범위다. 후기 확대를 누르면 차압 축도 해당 구간에 맞춰진다.",
         pressure_charts(baseline, coupled, unit, early)),
        ("temperature", "연료·용기·헬륨 온도", "마름모는 각 모드에서 저장된 최고값의 시각이다.", temperature_charts(baseline, coupled, unit)),
        ("flow", "주순환·노심 유로별 유량", "실선은 셀별 압력의 유로 입구, 점선은 셀별 압력의 유로 출구다. 음수는 덱에서 정한 방향의 역방향이다.",
         flow_charts(baseline, coupled, unit, early)),
        ("heat", "원자로 출력과 열제거", "누적 열제거는 시간 간격별 저장 끝점의 열제거율을 사용한다. 순열 축적률은 열입력과 경계 열교환을 더한 뒤 열제거를 뺀 값이다.",
         heat_charts(baseline, coupled, unit, early)),
    ]
    if "rccs_air_out_K" in coupled.values:
        figures.append(("rccs", "RCCS 공기 상태", "자연통풍 공기 유량과 패널 유로 출구 온도다.", rccs_charts(baseline, coupled, unit)))
    figures.extend(device_charts(baseline, coupled, unit))
    figures.extend([
        ("axial", "축 방향 분포", "저장 시각을 선택하면 연료·우회유로의 헬륨과 컴팩트·블록 분포를 같은 셀 중심 고도로 볼 수 있다.", axial_charts(coupled, unit, early)),
        ("solver", "저장 간격과 질량수지", "저장 간격은 인접한 결과 행 사이의 시간이다. 한 저장 구간에 여러 계산 스텝이 포함될 수 있다. 질량 편차는 계통 재고와 누적 방출의 합에서 초기 재고를 뺀 값이다.",
         solver_charts(baseline, coupled, unit)),
    ])
    page(path, f"{case.capitalize()} · {label}", "실선은 셀별 압력, 파선은 단일 압력이다. 축을 드래그해 확대하고 범례를 클릭해 항목을 선택할 수 있다.", intro, figures)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coupled", type=Path, default=OUTPUTS / "cell-pressure")
    parser.add_argument("--baseline", type=Path, default=OUTPUTS / "cell-pressure-baseline")
    parser.add_argument("--archive", type=Path, default=OUTPUTS / "scenario-evaluation-2026-12-04")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = (args.output or args.coupled / "analysis").resolve()
    pairs = []
    for case in CASES:
        baseline = (args.baseline if (args.baseline / case / "summary.json").is_file() else args.archive) / case
        a, b = Run.load(baseline), Run.load(args.coupled / case)
        coupled_input = {k: v for k, v in b.summary["input"].items() if k != "cell_pressure"}
        baseline_input = {k: v for k, v in a.summary["input"].items() if k != "cell_pressure"}
        if (baseline_input != coupled_input or a.time[-1] != b.time[-1]
                or a.geometry.get("pressure_model") == "cell" or b.geometry.get("pressure_model") != "cell"
                or not same_model(a.geometry, b.geometry)):
            parser.error(f"{case}: result decks, horizons or pressure models do not match")
        pairs.append((a, b))
    output.mkdir(parents=True, exist_ok=True)
    cards = []
    for a, b in pairs:
        case = b.summary["case"]
        label, unit, _ = CASES[case]
        plot_results([str(b.directory), "--geometry", "system-temperature", "temperature", "coolant-temperature", "pressure",
                      "--time-unit", unit, "--output", str(output / "3d" / case)])
        case_page(output / f"{case}.html", a, b)
        cards.append(f'<section><h2><a href="{case}.html">{case.capitalize()} · {escape(label)}</a></h2>'
                     f'<p>계산 시간 {b.time[-1] / 3600:.4g} h · 채택 스텝 {b.summary["steps"]:,}개</p></section>')
    coupled = [b for _, b in pairs]
    page(output / "compare.html", "사례 간 비교", "셀별 압력 모드의 S1·S1b·S2 결과를 같은 시간축에서 비교한다.", "", [
        ("early", "초기 120초", "냉각재 유량 감소와 스크램 이후의 초기 응답을 비교한다.", comparison_charts(coupled, early=True)),
        ("full", "전체 이력", "각 선은 해당 사례의 저장 종료 시각까지 표시한다.", comparison_charts(coupled, early=False)),
    ])
    page(output / "index.html", "HTGR Lite 결과 해석", "S1·S1b·S2의 단일 압력과 셀별 압력 결과",
         f'<div class="cards">{"".join(cards)}</div><section><h2><a href="compare.html">사례 간 비교</a></h2>'
         '<p>초기 120초와 전체 시간 이력</p></section>')
    print(output / "index.html")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

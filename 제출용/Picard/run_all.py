"""MHTGR-350 기본 시나리오 Picard 반복 계산 및 대표변수 그래프 생성.

    python -m pip install numpy scipy matplotlib
    python run_all.py
    python run_all.py --dry-run
    python run_all.py --end 60 --output output/preview
"""

import argparse
import csv
from datetime import datetime, timedelta
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic


ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    # 작은 선형계를 반복해서 풀 때 BLAS 스레드가 과도하게 늘어나는 것을 방지한다.
    if "OMP_NUM_THREADS" not in os.environ:
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
    # Windows 기본 Python에 패키지가 없는 경우에만 별도 계산 환경을 사용한다.
    if any(importlib.util.find_spec(p) is None for p in ("numpy", "scipy", "matplotlib")):
        if os.name == "nt" and "LOCALAPPDATA" in os.environ:
            local = Path(os.environ["LOCALAPPDATA"]) / "HTGR_minilite/venv/Scripts/python.exe"
            if local.is_file() and not local.samefile(sys.executable):
                raise SystemExit(subprocess.call([str(local), "-X", "utf8", "-u", *sys.argv]))
        raise SystemExit("필요한 패키지를 설치하세요. python -m pip install numpy scipy matplotlib")

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from htgr_lite.minilite.deck import Deck, grid, grid_index
from htgr_lite.minilite.picard import PicardSimulation


# 각 패널의 제목, 그림 단위, 원본 관측값과 범례. CSV는 계산기의 SI 단위를 유지한다.
PANELS = (
    ("Fuel center", "°C", {"fuel_center_K": "Fuel"}),
    ("Reactor vessel", "°C", {"vessel_K": "Vessel"}),
    ("Core helium", "°C", {"core_inlet_K": "Inlet", "core_outlet_K": "Outlet"}),
    ("Primary pressure", "MPa", {"pressure_Pa": "Pressure"}),
    ("Helium flow", "kg/s", {"primary_flow_kg_s": "Primary", "core_flow_kg_s": "Core"}),
    ("Shutdown cooling flow", "kg/s", {"scs_flow_kg_s": "SCS"}),
    ("Thermal power", "MW", {"power_W": "Reactor", "sg_W": "Steam generator"}),
    ("Heat removal", "MW", {"rccs_W": "RCCS", "scs_W": "SCS", "vent_W": "Vent"}),
)
COLUMNS = ("time_s", *(key for _, _, series in PANELS for key in series))


def plot_history(path, name, data, peaks):
    """한 시나리오의 시간 이력을 화면 없이 PNG로 저장한다."""
    end = data["time_s"][-1]
    scale, unit = (3600, "h") if end >= 7200 else (60, "min") if end > 600 else (1, "s")
    x = data["time_s"] / scale
    fig = Figure(figsize=(12, 12), facecolor="white")
    axes = fig.subplots(4, 2, sharex=True)
    fig.subplots_adjust(left=.09, right=.97, top=.89, bottom=.065, hspace=.48, wspace=.23)
    fig.text(.09, .951, f"MHTGR-350    /    {name.capitalize()}    /    Picard",
             fontsize=21, weight="bold", color="#15354d")
    fig.text(.97, .955, f"0 – {x[-1]:g} {unit}", ha="right", fontsize=13, color="#39566c")
    colors = ("#006e80", "#cb561a", "#6553b4")
    for ax, (title, label, series) in zip(axes.flat, PANELS, strict=True):
        ax.set_title(f"{title}  ({label})", loc="left", weight="bold", fontsize=11, pad=10, color="#15354d")
        for i, (key, legend) in enumerate(series.items()):
            y = data[key]
            if label == "°C":
                y = y - 273.15
            elif label in ("MW", "MPa"):
                y = y / 1e6
            ax.plot(x, y, ("-", "--", ":")[i], label=legend, color=colors[i], linewidth=1.8)
        if len(series) > 1:
            ax.legend(loc="lower right", bbox_to_anchor=(1, 1.025), ncol=len(series),
                      frameon=False, fontsize=9, borderaxespad=0, columnspacing=1.1, handlelength=2)
        elif label == "°C":
            peak = peaks[next(iter(series))]
            if peak["time_s"] <= end:
                temp = peak["value"] - 273.15
                ax.scatter(peak["time_s"] / scale, temp, color=colors[1], s=28, zorder=3, clip_on=False)
                ax.set_title(f"Max {temp:.2f} °C at {peak['time_s']:,.12g} s",
                             loc="right", fontsize=9, pad=10, color="#a74010")
        # 정상상태의 부동소수점 오차를 큰 변화처럼 확대하지 않는다.
        low, high = ax.dataLim.intervaly
        pad = .01 * max(abs(low), abs(high), 1)
        if high - low < pad * 1e-5:
            ax.set_ylim(low - pad, high + pad)
        ax.set_xlim(0, x[-1])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.tick_params(colors="#435b6e", labelsize=9, length=0, pad=6, labelbottom=True)
        ax.grid(color="#dfe8ed", linewidth=.7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    fig.supxlabel(f"Time ({unit})", y=.018, fontsize=12, color="#15354d")
    fig.savefig(path, dpi=180)


def run_case(deck, name, end, directory):
    sim = PicardSimulation(deck, name, linear_solver="sparse")
    total_solves = max_solves = 0
    max_eos_error = 0.0
    directory.mkdir(parents=True, exist_ok=True)
    # 장기 계산도 초반 600초는 모든 스텝을 저장한다. 이후 출력만 약 10초 간격으로 줄인다.
    stride = max(1, round(10 / sim.grid[1][0])) if sim.fixed_step and end > 3600 else 1
    history = directory / "history.csv"
    start = next_log = monotonic()
    with history.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        for step, t in enumerate(sim.run_times(end)):
            # CSV 저장 간격과 관계없이 모든 물리 스텝의 반복 수와 수렴 잔차를 집계한다.
            total_solves += sim.last_iterations
            max_solves = max(max_solves, sim.last_iterations)
            max_eos_error = max(max_eos_error, sim.last_eos_residual)
            if t > 600 and step % stride and not math.isclose(t, end, rel_tol=1e-14):
                continue
            row = sim.record
            writer.writerow(row[k] for k in COLUMNS)
            now = monotonic()
            if now >= next_log:
                eta = timedelta(seconds=round((now - start) * (end - t) / t)) if t else "추정 중"
                print(f"  {name}  {t:,.1f} / {end:,g} s  ({t / end:.1%})  남은 시간 {eta}", flush=True)
                next_log = now + 30

    picard = dict(relaxation=sim.relaxation, tolerance=sim.tolerance, max_iterations=sim.max_iterations,
                  max_eos_error=max_eos_error, max_solves=max_solves,
                  mean_solves=total_solves / sim.steps if sim.steps else 0.)
    summary = dict(case=name, input=sim.case, duration_s=sim.t, steps=sim.steps,
                   solver="minilite-picard-bdf1", linear_solver=sim.energy_system.solver, picard=picard,
                   events=sim.events, peaks=sim.peaks, conservation=sim.balances())
    (directory / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    data = np.genfromtxt(history, delimiter=",", names=True, ndmin=1)
    plot_history(directory / "time_history.png", name, data, sim.peaks)
    if stride > 1:
        plot_history(directory / "first_600s.png", name, data[data["time_s"] <= 600], sim.peaks)
    print(f"  완료  {sim.steps:,} 스텝  |  {directory / 'time_history.png'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="결과 폴더 (기본 output/run_all/실행시각)")
    parser.add_argument("--dry-run", action="store_true", help="계산 없이 시나리오와 종료 시각만 확인")
    parser.add_argument("--end", type=float, metavar="SEC", help="시험용 종료 시각 상한 (초)")
    args = parser.parse_args(argv)
    if args.end is not None and (not math.isfinite(args.end) or args.end <= 0):
        parser.error("--end에 양의 유한한 초를 입력하세요.")

    # 공통 플랜트가 읽는 htgr_lite/scenarios/*.txt만 실행한다.
    print("MHTGR-350  |  Picard 반복 계산")
    deck = Deck()
    plan = {}
    for name in deck.scenario_files:
        case = deck.case(name)
        end = case["end_s"] if args.end is None else min(args.end, case["end_s"])
        _, steps = grid(case)
        if len(steps) == 1:
            grid_index(end, steps[0])
        plan[name] = end
        print(f"  {name:10} {end:>10,.12g} s  {case['description']}")
    if not plan:
        parser.error("기본 시나리오가 없습니다.")
    if args.dry_run:
        return 0

    root = (args.output or ROOT / "output/run_all" / datetime.now().strftime("%Y%m%d-%H%M%S")).resolve()
    root.mkdir(parents=True, exist_ok=args.output is not None)
    print(f"결과 폴더  {root}", flush=True)
    start = monotonic()
    failed = []
    for i, (name, end) in enumerate(plan.items(), 1):
        print(f"\n[{i}/{len(plan)}] {name}  정격 정상상태 초기화 중...", flush=True)
        try:
            run_case(deck, name, end, root / name)
        except Exception as error:
            failed.append(name)
            print(f"  {name} 실패  {error}", file=sys.stderr, flush=True)
    print(f"\n완료 {len(plan) - len(failed)}/{len(plan)}건 · 소요 시간 {monotonic() - start:.1f} s")
    if failed:
        print("실패한 시나리오  " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n실행을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(str(error))

"""Build the offline S2 cutaway and comparison from accepted-step heat ledgers."""
import argparse
import json
from pathlib import Path

import numpy as np

from .minilite.deck import Deck
from .minilite.sim import Simulation


CASES = (("s2", "기본 S2"), ("s2-reflector-rows", "외측 반사체 2열"),
         ("s2-barrel-faces", "배럴 공통 표면"), ("s2-reflector-combined", "두 보완 동시 적용"))
RING_LABELS = {"inner_reflector": "중앙 반사체", "outer_reflector": "외측 반사체",
               "outer_reflector_2": "외측 반사체 2열", "permanent_reflector": "영구 반사체",
               "core_barrel": "노심 배럴"}


def collect(directory, case, label, reference):
    path = directory / (case + ".npz")
    if case == "s2" and not path.exists():
        path = directory / "MHTGR-350_S2_셀별_열수지.npz"
    with np.load(path, allow_pickle=False) as archive:
        names = list(archive["state_names"])
        deck = Deck()
        if "T_K.core.inner.block.1" in names:
            deck.cards["case"][case]["fuel_rings"] = True
        sim = Simulation(deck, case)
        grid = sim.core.model
        assert names == list(sim.state_names)
        assert sim.model_input_sha256 == archive["model_cards_sha256"].item()
        if case != "s2":
            assert case == archive["case"].item()
        times, temperature = archive["time_s"], archive["temperature_K"]
        np.testing.assert_allclose(temperature[0], sim.temperature, rtol=0., atol=1e-4)
        edges_a, edges_b = archive["heat_left"], archive["heat_right"]
        flux, integrated = archive["heat_W"], archive["heat_J"]
        changes = archive["energy_change_J"]
        obs = dict(zip(archive["observation_names"], archive["observations"].T))
        flows = archive["face_kg_s"]
        upstream, downstream = archive["face_from"], archive["face_to"]
        residual = float(np.max(abs(archive["cell_residual_J"])))
        if "peaks_json" not in archive:
            assert reference["input_sha256"] == sim.model_input_sha256
            peaks = reference["runs"]["nominal"]["peaks"]
            balance = reference["runs"]["nominal"]["solver_balance"]
        else:
            actual = json.loads(archive["peaks_json"].item())
            balance = json.loads(archive["balance_json"].item())
            peaks = {f"{short}_{unit}": float(actual[key][field]) * factor + offset
                     for short, key in (("fuel", "fuel_center_K"), ("vessel", "vessel_K"))
                     for unit, field, factor, offset in (("h", "time_s", 1/3600, 0), ("C", "value", 1, -273.15))}
    z = sim.geometry.core_faces
    layers = []

    def add_layer(name, title, bounds, elevations, ids):
        layers.append(dict(key=name, label=title, radii=list(bounds), z=list(elevations),
                           C=np.round(temperature[:, ids] - 273.15, 2).tolist()))

    fuel_bounds = grid.fuel_bounds or {"average": (grid.fuel_ri, grid.fuel_ro)}
    for key in ("inner_reflector", *fuel_bounds, "outer_reflector", "outer_reflector_2",
                "permanent_reflector", "core_barrel"):
        if key in fuel_bounds:
            title = {"inner": "Inner fuel", "middle": "Middle fuel", "outer": "Outer fuel",
                     "average": "Average channel block"}[key]
            add_layer(key, title, fuel_bounds[key], z, sim.core.cells[grid.slices[key, "block"]])
        elif key in grid.rings:
            title = "외측 반사체 1열" if key == "outer_reflector" and "outer_reflector_2" in grid.rings else RING_LABELS[key]
            add_layer(key, title, grid.ring_bounds[key], z, sim.core.cells[grid.slices[key,]])
    add_layer("vessel", "압력용기 측벽", (sim.core.ri, sim.core.ro), sim.core.vessel_faces, sim.core.vessel)

    def mask(prefix):
        return np.array([name.startswith("T_K." + prefix + ".") or name == "T_K." + prefix for name in names])

    def heat(src, dst):
        a, b = mask(src), mask(dst)
        orient = ((a[edges_a] & b[edges_b]).astype(int) - (a[edges_b] & b[edges_a]).astype(int))
        return np.round(flux @ orient / 1e6, 6).tolist()

    def downflow(path):
        plenum, channel = mask("150"), mask("220." + path)
        direction = ((plenum[upstream] & channel[downstream]).astype(int)
                     - (plenum[downstream] & channel[upstream]).astype(int))
        return np.round(flows @ direction, 6).tolist()

    rows = "outer_reflector_2" in grid.rings
    shared = "barrel_gap" in grid.surface_gaps
    permanent = "core.permanent_reflector"
    outermost = "core.outer_reflector_2.ring" if rows else "core.outer_reflector.ring"
    graphite = permanent + (".face_out" if shared else ".ring")
    steel = "core.core_barrel." + ("face_in" if shared else "ring")
    rates = dict(outer=heat(outermost, permanent + ".ring"), rad=heat(graphite, steel),
                 toGas=heat(graphite, "220.barrel_gap"), fromGas=heat("220.barrel_gap", steel),
                 rccs=np.round(obs["rccs_W"]/1e6, 6).tolist(), barrelFlow=downflow("barrel_gap"))
    if rows:
        a, b = "core.outer_reflector.face_out", "core.outer_reflector_2.face_in"
        rates.update(rowRad=heat(a, b), rowToGas=heat(a, "220.outer_interface"),
                     rowFromGas=heat("220.outer_interface", b), rowFlow=downflow("outer_interface"))
    reflectors = np.array(["_reflector" in name and name.startswith("T_K.core.") for name in names])
    probes = {"배럴 간극 He": "220.barrel_gap"}
    if not grid.fuel_bounds:
        probes["Hot channel block"] = "core.hot.block"
    if shared:
        probes.update({"영구 반사체 바깥면": graphite, "배럴 안쪽 면": steel})
    if rows:
        probes.update({"외측 1열 바깥면": "core.outer_reflector.face_out", "두 열 사이 He": "220.outer_interface",
                       "외측 2열 안쪽 면": "core.outer_reflector_2.face_in"})
    signs = reflectors[edges_b].astype(int) - reflectors[edges_a].astype(int)
    stored = changes[:, reflectors].sum(axis=1)
    closure = float(np.max(abs(integrated @ signs - stored)))
    assert np.isfinite(temperature).all() and residual < 5 and closure < 10
    excess = obs["power_W"] - obs["rccs_W"]
    crossings = np.flatnonzero((excess[:-1] > 0) & (excess[1:] <= 0))
    cross_air_h = None
    if crossings.size:
        i = crossings[-1]
        cross_air_h = float((times[i] + np.diff(times)[i] * excess[i] / (excess[i] - excess[i+1])) / 3600)
    return dict(case=case, label=label, file=path.name, times=times.tolist(), layers=layers, rates=rates,
                probes={k: np.round(temperature[:, mask(v)]-273.15, 2).tolist() for k,v in probes.items()},
                peaks=peaks, storage=np.round(stored / 1e9, 4).tolist(),
                net=np.round(flux @ signs / 1e3, 3).tolist(), fuel=np.round(obs["fuel_center_K"]-273.15, 2).tolist(),
                vessel=np.round(obs["vessel_K"]-273.15, 2).tolist(), cellResidual=residual, closure=closure,
                crossAirH=cross_air_h, energyError=balance["energy_error_J"],
                sampledMaxPressureMPa=float(np.max(obs["pressure_Pa"])/1e6),
                ventedKg=float(obs["vented_kg"][-1]), counts=[len(names), len(edges_a), len(upstream)])


def build(directory):
    ref_file = directory / "MHTGR-350_S2_피크시각_벤치마크.json"
    reference = json.loads(ref_file.read_text(encoding="utf-8")) if ref_file.exists() else None
    runs = [collect(directory, case, label, reference) for case, label in CASES
            if case in ("s2", "s2-reflector-combined") or (directory / (case + ".npz")).exists()]
    assert all(run["times"] == runs[0]["times"] for run in runs)
    grouping = lambda run: [l["key"] for l in run["layers"] if l["key"] in ("inner", "middle", "outer", "average")]
    if any(grouping(run) != grouping(runs[0]) for run in runs):
        raise ValueError("Cannot compare archives with different fuel groupings")
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    data = json.dumps(runs, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    page = directory / "MHTGR-350_S2_반사체_보완_3D.html"
    note = ("Average / Hot channel 모델입니다. Fuel annulus의 색은 Average block 온도이며, Hot block은 표에서 확인합니다."
            if grouping(runs[0]) == ["average"] else "내측·중간·외측 연료 링(201 / 202 / 203)의 계산 기록입니다.")
    page.write_text(template.replace("<!--CASE_DATA-->", data).replace("<!--FUEL_GROUPING-->", note), encoding="utf-8")
    for run in runs:
        print(run["case"], run["peaks"], "closure J", round(run["closure"], 4), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=Path("output"))
    build(parser.parse_args().directory)

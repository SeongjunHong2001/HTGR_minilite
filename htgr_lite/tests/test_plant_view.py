import json
from io import StringIO

import numpy as np
import pytest

from htgr_lite.__main__ import write_geometry
from htgr_lite.minilite.deck import Deck
from htgr_lite.minilite.sim import Simulation
from htgr_lite.plant_view import cutaway_sections, pipe_spans, plant_scene, temperature_series
from htgr_lite.plot_results import sampled_system_history


def test_both_representations_cover_the_model_and_preserve_pipe_length():
    deck = Deck()
    deck.cards["case"]["s1b"]["fuel_rings"] = True
    sim = Simulation(deck, "s1b")
    stream = StringIO()
    write_geometry(stream, sim)
    g = json.loads(stream.getvalue())
    scene = plant_scene(g, g["core_axial_materials"], sim.state_names)
    cells = scene["cells"]
    assert cells.keys() == {k.removeprefix("T_K.") for k in sim.state_names}
    assert scene["devices"].keys() == {"100", "410", "420"}
    parts = cells.keys() | scene["devices"].keys()
    assert {k for a, b, _ in scene["links"] for k in (a, b)} == parts
    for node in ("120", "140", "240", "310", "320", "340", "400"):
        path = [cells[k] for k in scene["byNode"][node]]
        spans = np.array([c["span"] for c in path])
        np.testing.assert_allclose(np.linalg.norm(spans[:, 1] - spans[:, 0], axis=1), g["hydraulic_nodes"][node]["length"])
        np.testing.assert_allclose([c["point"][2] for c in path], g["hydraulic_nodes"][node]["z"])
    for hot, cold in zip(scene["byNode"]["240"], reversed(scene["byNode"]["120"]), strict=True):
        np.testing.assert_allclose(cells[hot]["span"], cells[cold]["span"])
        assert (cells[hot]["inletEnd"], cells[cold]["inletEnd"]) == (0, 1)
        assert cells[cold]["radii"][0] > cells[hot]["radii"][1]
    sections = cutaway_sections(scene)
    for k, cell in cells.items():
        if cell["group"] == "core":
            assert all(0 <= start < end <= 180 for start, end in sections[k])
        if cell["path"] in {"120", "240"} or k.startswith("HS-11."):
            assert sections[k] == [[0, 180]]
    # The assembled SG exposes the two sides of the tube bundle on either side
    # of its primary helium cells and opens the enclosing annulus and wall.
    for i, gas in enumerate(scene["byNode"]["310"] + scene["byNode"]["320"], 1):
        wall, secondary = f"HS-12.{i}", f"500.{i}"
        assert cells[wall]["span"] == cells[gas]["span"] == cells[secondary]["span"]
        assert [sections[k] for k in (wall, gas, secondary)] == [[[0, 40]], [[40, 140]], [[140, 180]]]
    for k, cell in cells.items():
        if cell["path"] == "340" or k.startswith("HS-13."):
            assert sections[k] == [[0, 180]]
    # At a fuelled elevation, each radius has one continuous, non-overlapping
    # half-section, even where the common bypass crosses all three fuel rings.
    z = cells["core.inner.fuel.1"]["point"][2]
    for r in (.4, 1., 1.3, 1.6, 2., 2.6):
        arcs = sorted((lo, hi) for k, cell in cells.items()
                      if k in sections and cell["radii"][0] < r < cell["radii"][1]
                      and cell["span"][0][2] < z < cell["span"][1][2]
                      for lo, hi in sections[k])
        assert arcs[0][0] == 0 and arcs[-1][1] == 180
        np.testing.assert_allclose([a[1] for a in arcs[:-1]], [a[0] for a in arcs[1:]])
    assert sections["core.inner.fuel.1"][0][0] == 0
    assert sections["core.outer.block.4"][-1][1] == 180
    np.testing.assert_allclose(g["component_dimensions"]["slabs"]["HS-10"]["thickness_m"], [.02,.05,.05,.0665,.0665])


def test_unequal_inclined_cells_preserve_length_and_signed_elevation():
    node = dict(label="inclined", faces=[2., 5., 5., 1.], length=[5., 2., 4.])
    spans = np.array(pipe_spans(node, 7., -1))
    np.testing.assert_allclose(spans[:, 0], [[7,0,2], [3,0,5], [1,0,5]])
    np.testing.assert_allclose(spans[-1, 1], [1,0,1])
    np.testing.assert_allclose(np.linalg.norm(spans[:, 1] - spans[:, 0], axis=1), node["length"])
    with pytest.raises(ValueError, match="shorter"):
        pipe_spans(dict(node, length=[2., 2., 4.]), 7.)


def test_endpoint_temperature_frames_keep_their_own_times_and_state_order():
    time = np.array([0., 1., 2., 10.])
    fields = {k: 100.+time for k in ("power_W", "rccs_W", "fuel_center_K", "vessel_K", "pressure_Pa")}
    values = {"T_K.240.2": np.array([300.15, 310.15]), "T_K.240.1": np.array([310.15, 300.15])}
    series = temperature_series("one", time[[0,-1]], values, [0,1], time, fields)
    assert series["names"] == ["240.2", "240.1"]
    assert series["times"] == [0., 10.]
    assert series["cases"]["one"]["cells"] == [[270,370],[370,270]]
    assert series["cases"]["one"]["metrics"] == [[100.]*5, [110.]*5]


@pytest.mark.parametrize("order", ["C", "F"])
def test_sampled_archive_matches_saved_frames_in_both_storage_orders(tmp_path, order):
    times = np.array([0., .2, 1., 3., 9.])
    values = np.array(np.arange(15).reshape(5, 3) + 300., order=order)
    names = ["T_K.a", "T_K.b", "T_K.c"]
    np.savez_compressed(tmp_path / "cell_history.npz", time_s=times, names=names, temperature_K=values)
    history = tmp_path / "history.csv"
    history.write_text("time_s,power_W,rccs_W,fuel_center_K,vessel_K,pressure_Pa\n"
                       + "".join(f"{t},10,0,500,400,200000\n" for t in times))
    rows, temperatures, legacy = sampled_system_history(tmp_path, 3)
    assert not legacy
    np.testing.assert_array_equal(rows["time_s"], times[[0,2,4]])
    np.testing.assert_array_equal(np.stack([temperatures[k] for k in names], axis=1), values[[0,2,4]])
    history.write_text(history.read_text().replace("0.2,", "0.3,"))
    with pytest.raises(ValueError, match="different time axes"):
        sampled_system_history(tmp_path, 3)

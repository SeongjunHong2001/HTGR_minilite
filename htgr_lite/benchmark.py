"""Input conversion and acceptance criteria for the vessel-only S-core case."""
from pathlib import Path

import numpy as np

from .minilite.deck import Deck, Signal


DECK = Path(__file__).with_name("mhtgr350_inl_pcc.inp")


def configure_fuel_rings(deck):
    # INL §8.1.1: three fuel rings. Only the middle ring wets the core gap.
    rings = deck.cards["fuel_ring"]
    rings["201"]["columns"] = (6, 12)
    deck.cards["fuel_ring"] = {"201": rings["201"],
                               "202": dict(rings["203"], role="middle"),
                               "203": rings["203"]}
    deck.cards["bypass_path"]["fuel_gap"]["fuel_ring"] = "middle"


def configure_proxy_decay(deck, card, decay, *, early_end=10, extend_tail=True):
    # Independent sensitivity. The first plot is scaled HTTF (time x2,
    # power x32); the last three points are from the MHTGR curve.
    # INL/EXT-12-24701 Figs. 6-38 and 6-37, respectively.
    points = ((26, 1.74117), (36, 1.57578), (42, 1.50322), (60, 1.34230),
              (77, 1.23375), (84, 1.19835), (90, 1.17000), (120, 1.05382), (150, .96627))
    name = card["shutdown"]
    table = deck.cards["signal"][name]
    # Proxy: join the last PSID knot before 20 h to the first legible
    # scaled point at 26 h. Leave 20 h as interpolation, not a source datum.
    early = [(t, v) for t, v in zip(table["t_s"], table["values"], strict=True) if t <= early_end * 3600]
    rated = deck.one("plant")["power_W"]
    if decay == "extrapolated-decay":
        # Replay the 20 h audit at every 30 s integration endpoint.
        # Preserve the state at 4 h, join the extrapolated curve on
        # the next step, then rejoin the published knots at 26 h.
        start = 4 * 3600.
        first = start + 30.
        (h1, q1), (h2, q2) = points[:2]
        slope = np.log(q2 / q1) / np.log(h2 / h1)
        early = [(t, v) for t, v in early if t < start]
        early.extend([(start, deck.signals[name].at(start)),
                      (first, q1 * (first / (3600 * h1))**slope * 1e6 / rated)])
    values = early + [(h * 3600, mw * 1e6 / rated) for h, mw in points]
    if extend_tail:
        # Continue with the PSID log slopes beyond the observed time range.
        end_time = 166 * 3600.
        end_fraction = .92771e6 / rated
        values.append((end_time, end_fraction))
        tail_scale = end_fraction / deck.signals[name].at(end_time)
        values.extend((t, v * tail_scale) for t, v in zip(table["t_s"], table["values"], strict=True)
                      if t > end_time)
    table["t_s"], table["values"] = zip(*values)
    deck.signals[name] = Signal.read(table)


def s_core_deck(decay="inl-proxy", source=DECK, *, split_central_reflector=False):
    """Use the vessel-only PCC thermal boundaries for the fuel acceptance case."""
    deck = Deck(source)
    card = deck.case("pcc-42-24")
    configure_fuel_rings(deck)
    if decay in ("inl-proxy", "extrapolated-decay"):
        configure_proxy_decay(deck, card, decay)
    elif decay != "deck":
        raise ValueError(f"Unknown S-core decay input {decay}")
    deck.cards["case"]["s-core"] = dict(card, he_enclosure_convection=True, cavity_enclosure_convection=True,
                                        plenum_floor_convection=True, description="S-core: INL PCC fuel peak assessment",
                                        permanent_radial_nodes=3, grid_s=(0., 60., 300., 3600.),
                                        dt_s=(.05, .5, 5., 30.))
    if split_central_reflector:
        deck.cards["case"]["s-core"]["split_central_reflector"] = True
    return deck


def s_core_assessment(summary, decay):
    result = assessment(summary)
    fuel = {k: v for k, v in result["checks"].items() if k.startswith("fuel_")}
    passed = all(check["passed"] for check in fuel.values()) if result["complete_transient"] else None
    return dict(scenario="S-core", decay=decay, reference=result["reference"],
                duration_s=summary["duration_s"], complete_transient=result["complete_transient"],
                fuel_checks=fuel, core_passed=passed)


def assessment(summary):
    complete = summary["duration_s"] >= 150 * 3600
    checks = {}

    def compare(name, value, reference, tolerance):
        delta = None if value is None else value - reference
        checks[name] = dict(value=value, reference=reference, tolerance=tolerance, delta=delta,
                            passed=None if delta is None else abs(delta) <= tolerance + 1e-10)

    compare("rated_rccs_MW", summary["initial"]["rccs_W"] / 1e6, .690, .690 * .05)
    for key, label, temp, hour in (("fuel_center_K", "fuel", 844., 42.), ("vessel_K", "vessel", 310., 84.)):
        peak = summary["peaks"][key]
        compare(label + "_peak_C", peak["value"] - 273.15 if complete else None, temp, 10.)
        compare(label + "_peak_h", peak["time_s"] / 3600 if complete else None, hour, 5.)
    return dict(reference="INL/EXT-10-19803, Table 8-1 and section 8.1.2; 350 MW base PCC",
                duration_s=summary["duration_s"], complete_transient=complete,
                primary_expansion_ready=all(c["passed"] is True for c in checks.values()), checks=checks)

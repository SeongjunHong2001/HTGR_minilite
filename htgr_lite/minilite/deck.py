"""Read minilite cards and the time histories used by the HTGR cases."""

from copy import copy
from dataclasses import dataclass
from math import cos, isfinite, pi
from pathlib import Path
import hashlib
import json
import re
import shlex

import numpy as np


DEFAULT_DECK = Path(__file__).resolve().parents[1] / "mhtgr350.inp"
CARD_TYPES = {
    "plant", "volume", "pipe", "channel", "bypass_path", "stagnant", "junction", "pump", "device", "loss",
    "core", "fuel", "fuel_ring", "ring", "vessel", "wall", "layer", "sg", "rccs", "scs",
    "release", "signal", "case",
}


def _value(text):
    if text in ("true", "false"):
        return text == "true"
    try:
        if ":" in text:
            return tuple(float(part) for part in text.split(":"))
        return float(text)
    except ValueError:
        return text


def read_deck(path):
    """Read one `kind name key=value ...` card per line, like the SFR example."""
    with Path(path).open(encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, 1):
            if line.lstrip().startswith("*"):
                continue
            try:
                words = shlex.split(line, comments=True)
                if not words:
                    continue
                if len(words) < 2 or words[0] not in CARD_TYPES:
                    raise ValueError("Expected a supported card type and a name")
                kind, name, *assignments = words
                fields = {}
                for assignment in assignments:
                    key, equal, value = assignment.partition("=")
                    if not key or not equal or not value or key in fields:
                        raise ValueError(f"Invalid or duplicate field {assignment!r}")
                    fields[key] = _value(value)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            yield kind, name, fields


@dataclass(frozen=True)
class Signal:
    times: tuple
    values: tuple
    mode: str

    @classmethod
    def read(cls, fields):
        times, values = np.atleast_1d(fields["t_s"]), np.atleast_1d(fields["values"])
        mode = fields.get("mode", "linear")
        if (times[0] != 0 or len(times) != len(values) or np.any(np.diff(times) <= 0)
                or not np.all(np.isfinite([times, values])) or mode not in ("linear", "step", "cosine", "loglog")):
            raise ValueError("Signals require increasing finite times from zero and one value per time")
        if mode == "loglog" and np.any(values[1:] <= 0):
            raise ValueError("Log-log signals require positive values at positive times")
        return cls(tuple(times), tuple(values), mode)

    def at(self, time, *, start=None):
        if self.mode == "step":
            # A step beginning at a discontinuity uses the new value.
            sample = time if start is None else start
            index = np.searchsorted(self.times, sample, side="right") - 1
            return self.values[max(0, index)]
        if self.mode == "cosine" and self.times[0] < time < self.times[-1]:
            i = np.searchsorted(self.times, time, side="right") - 1
            fraction = (time - self.times[i]) / (self.times[i + 1] - self.times[i])
            blend = (1 - cos(pi * fraction)) / 2
            return self.values[i] + blend * (self.values[i + 1] - self.values[i])
        # The ramp from zero time to the first positive-time point stays linear.
        if self.mode == "loglog" and len(self.times) > 1 and self.times[1] < time < self.times[-1]:
            log_value = np.interp(np.log(time), np.log(self.times[1:]), np.log(self.values[1:]))
            return float(np.exp(log_value))
        return float(np.interp(time, self.times, self.values))


class Deck:
    def __init__(self, path=DEFAULT_DECK):
        self.path = Path(path)
        self.cards = {kind: {} for kind in CARD_TYPES}
        self.order = []
        for kind, name, fields in read_deck(self.path):
            if name in self.cards[kind]:
                raise ValueError(f"{self.path}: duplicate {kind} card {name}")
            self.cards[kind][name] = fields
            self.order.append((kind, name))
        self.signals = {name: Signal.read(fields) for name, fields in self.cards["signal"].items()}

    def model_input_sha256(self, case):
        """Identify model cards independently of the pressure solver and output paths."""
        cards = {kind: list(group.items()) for kind, group in self.cards.items()
                 if kind not in ("case", "signal") and group}
        if case.get("fuel_rings") is False:
            cards["fuel_grouping"] = "average_hot"
        for key in ("he_enclosure_convection", "cavity_enclosure_convection", "plenum_floor_convection",
                    "rated_bypass_at_core_dp", "local_barrel_film", "barrel_gap_faces", "asymmetric_barrel_film",
                    "split_central_reflector"):
            if case.get(key):
                cards[key] = True
        if case.get("resolved_bypass_geometry"):
            cards["resolved_bypass_geometry"] = {
                key: case.get(key) for key in ("hot_neighbors", "reflector_barrel_gap_m",
                                               "shared_barrel_faces", "outer_reflector_rows", "fuel_rings")}
        if case.get("permanent_radial_nodes", 1) != 1:
            cards["permanent_radial_nodes"] = case["permanent_radial_nodes"]
        cards["signal"] = {case[k]: self.cards["signal"][case[k]]
                           for k in ("power", "flow", "pressure", "shutdown", "break", "scs") if k in case}
        encoded = json.dumps(cards, sort_keys=True, separators=(",", ":"), allow_nan=False,
                             default=lambda value: np.asarray(value).tolist())
        return hashlib.sha256(encoded.encode()).hexdigest()

    def one(self, kind):
        if len(self.cards[kind]) != 1:
            raise ValueError(f"Expected exactly one {kind} card")
        return next(iter(self.cards[kind].values()))

    def with_resolved_bypass_geometry(self, case):
        """Use the same physical openings for hydraulic and thermal inventories."""
        resolved = copy(self)
        resolved.cards = dict(self.cards)
        paths = resolved.cards["bypass_path"] = dict(self.cards["bypass_path"])
        rings = resolved.cards["ring"] = dict(self.cards["ring"])
        core = self.one("core")
        barrel = paths["barrel_gap"]
        ro = rings["core_barrel"]["ri"]
        if not np.isclose(barrel["A"][0], barrel["A"][1]):
            raise ValueError("A cylindrical barrel gap requires a constant area")
        ri = (ro - case["reflector_barrel_gap_m"] if "reflector_barrel_gap_m" in case
              else np.sqrt(ro**2 - barrel["A"][0] / pi))
        if not rings["permanent_reflector"]["ri"] < ri < ro:
            raise ValueError("Invalid permanent reflector or barrel-gap width")
        rings["permanent_reflector"] = dict(rings["permanent_reflector"], ro=ri)
        area, perimeter = pi * (ro**2 - ri**2), 2 * pi * (ro + ri)
        paths["barrel_gap"] = dict(barrel, A=(area, area), P=(perimeter, perimeter))
        if "reflector_barrel_gap_m" in case:
            channels = resolved.cards["channel"] = dict(self.cards["channel"])
            bypass, = (name for name, card in channels.items() if card["role"] == "bypass")
            parent = channels[bypass]
            channels[bypass] = dict(parent, A=np.asarray(parent["A"]) + (area - barrel["A"][0]))
        if not case.get("fuel_rings"):
            gap = paths["fuel_gap"]
            # Six faces of the representative interior hot column. Each gap has
            # one hot wall and one average wall. The remaining walls are average.
            faces = case.get("hot_neighbors", 6)
            if faces:
                if not 0 < faces <= 6 or faces != int(faces):
                    raise ValueError("Hot-column interface count must be an integer in [1, 6]")
                contact = 2 * faces * core["block_pitch"] / np.sqrt(3.)
                fraction = contact / np.asarray(gap["P"])
                if np.any(fraction >= 1):
                    raise ValueError("Hot-column perimeter exceeds available fuel gap")
                for name, weight, wall in (("fuel_gap", 1 - fraction, "average_gap"),
                                           ("hot_interface", fraction, "hot_interface")):
                    paths[name] = dict(gap, wall=wall, A=weight * gap["A"], P=weight * gap["P"])
                resolved.order = [*self.order, ("bypass_path", "hot_interface")]
        return resolved

    def with_outer_reflector_rows(self):
        """Partition the existing graphite annulus and its bypass inventory."""
        resolved = copy(self)
        resolved.cards = self.cards.copy()
        rings = resolved.cards["ring"] = self.cards["ring"].copy()
        paths = resolved.cards["bypass_path"] = self.cards["bypass_path"].copy()
        outer = rings["outer_reflector"]
        core = self.one("core")
        # Equivalent cylindrical first row, one block pitch thick. The balance
        # represents the incomplete second row in the hexagonal loading.
        middle = outer["ri"] + core["block_pitch"]
        inner_face = middle - core["block_gap"] / 2
        outer_face = middle + core["block_gap"] / 2
        if not outer["ri"] < inner_face < outer_face < outer["ro"]:
            raise ValueError("Outer reflector rows require two positive graphite widths")
        rings["outer_reflector"] = dict(outer, ro=inner_face)
        rings["outer_reflector_2"] = dict(outer, ri=outer_face, share=0.)
        gap = paths.pop("outer_gap")
        area = np.pi * (outer_face**2 - inner_face**2)
        perimeter = 2 * np.pi * (inner_face + outer_face)
        remaining_area = np.asarray(gap["A"]) - area
        remaining_perimeter = np.asarray(gap["P"]) - perimeter
        if np.any(remaining_area <= 0) or np.any(remaining_perimeter <= 0):
            raise ValueError("Interface exceeds the specified outer bypass inventory")
        inner_area = inner_face**2 - outer["ri"]**2
        fraction = inner_area / (inner_area + outer["ro"]**2 - outer_face**2)
        paths["outer_interface"] = dict(gap, wall="outer_interface", A=(area, area),
                                        P=(perimeter, perimeter))
        for name, wall, weight in (("outer_gap_1", "outer_reflector", fraction),
                                   ("outer_gap_2", "outer_reflector_2", 1 - fraction)):
            paths[name] = dict(gap, wall=wall, A=weight * remaining_area,
                               P=weight * remaining_perimeter)
        resolved.order = [(kind, name) for kind, name in self.order if (kind, name) != ("bypass_path", "outer_gap")]
        resolved.order.extend(("bypass_path", name) for name in ("outer_interface", "outer_gap_1", "outer_gap_2"))
        resolved.order.append(("ring", "outer_reflector_2"))
        # All outer control-rod holes belong to the first replaceable row.
        return resolved

    def with_fuel_rings(self):
        """Resolve the two source channel inventories into disjoint radial fuel paths."""
        channels = self.cards["channel"]
        template = {c["role"]: name for name, c in channels.items()}
        average, hot = template["average"], template["hot"]
        parents = (average, hot)
        rings = self.cards["fuel_ring"]  # Ordered from the central reflector outwards.
        counts = np.asarray([r["columns"] for r in rings.values()], dtype=float)
        inventory = np.asarray([channels[n]["columns"] for n in parents], dtype=float)
        if (counts.ndim != 2 or counts.shape[1] != 2 or not np.isfinite(counts).all()
                or (counts < 0).any() or (counts != np.floor(counts)).any() or (counts.sum(axis=1) == 0).any()
                or not np.array_equal(counts.sum(axis=0), inventory.sum(axis=0))):
            raise ValueError("Fuel rings must partition the standard and RSC column inventories exactly")
        occupied = channels.keys() | self.cards["volume"].keys() | self.cards["pipe"].keys() | self.cards["device"].keys()
        if not all(node_id(float(n)) == n and n not in occupied for n in rings):
            raise ValueError("Fuel rings require distinct new numeric channel IDs")
        roles = [r["role"] for r in rings.values()]
        if len(set(roles)) != len(roles) or set(roles).intersection(template):
            raise ValueError("Fuel rings require distinct role names")
        # Area and wetted perimeter are extensive. Recover each block type from
        # the two independent source inventories at every elevation, then regroup.
        area = np.asarray([channels[n]["A"] for n in parents])
        perimeter = 4 * area / np.asarray([channels[n]["D"] for n in parents])
        if np.linalg.matrix_rank(inventory) < len(parents):
            raise ValueError("Channel cards must distinguish standard and RSC hydraulic geometry")
        ring_area = counts @ np.linalg.solve(inventory, area)
        ring_perimeter = counts @ np.linalg.solve(inventory, perimeter)
        if np.any(ring_area <= 0) or np.any(ring_perimeter <= 0):
            raise ValueError("Fuel ring coolant area and wetted perimeter must be positive")
        total_share = sum(channels[n]["share"] for n in parents)
        weights = counts.sum(axis=1) * [number(c, "relative_density") for c in rings.values()]
        weight_sum = weights.sum()
        if not np.isfinite(weight_sum) or weight_sum <= 0:
            raise ValueError("Fuel rings require a positive integrated power")
        resolved = copy(self)
        resolved.cards = self.cards.copy()
        resolved.cards["channel"] = {n: c for n, c in channels.items() if n not in parents}
        bypass = self.cards["bypass_path"]
        split_paths = {}
        resolved.cards["bypass_path"] = dict(bypass)
        for name, card in bypass.items():
            if not card.get("per_fuel_ring"):
                continue
            if card["wall"] != "fuel":
                raise ValueError(f"{name}: per_fuel_ring requires a fuel block gap")
            del resolved.cards["bypass_path"][name]
            split_paths[name] = []
            for role, fraction in zip(roles, counts.sum(axis=1) / counts.sum(), strict=True):
                key = f"{name}_{role}"
                if key in bypass or key in resolved.cards["bypass_path"]:
                    raise ValueError(f"{name}: duplicate resolved bypass path {key}")
                split_paths[name].append(key)
                resolved.cards["bypass_path"][key] = dict(
                    card, fuel_ring=role, A=np.asarray(card["A"]) * fraction, P=np.asarray(card["P"]) * fraction)
        for i, (n, c) in enumerate(rings.items()):
            resolved.cards["channel"][n] = dict(
                c, A=ring_area[i], D=4 * ring_area[i] / ring_perimeter[i],
                share=float(total_share * ring_area[i, 0] / area[:, 0].sum()), power=float(weights[i] / weight_sum))

        new_ids = {average: tuple(map(float, rings)), hot: ()}

        def expand_nodes(ids):
            return tuple(v for n in ids for v in new_ids.get(node_id(n), (n,)))

        core_name, = self.cards["core"]
        core = self.one("core")
        resolved.cards["core"] = {core_name: dict(core, open_nodes=expand_nodes(core["open_nodes"]))}
        resolved.cards["loss"] = {n: dict(c) for n, c in self.cards["loss"].items()}
        for c in resolved.cards["loss"].values():
            if node_id(c["ref"]) in parents:
                # A common-plenum pressure drop uses the first common downstream volume.
                c["ref"] = core["open_nodes"][-1]
            if "cells" in c:
                c["cells"] = expand_nodes(np.atleast_1d(c["cells"]).tolist())
        resolved.cards["junction"] = {}
        resolved.order = []
        # Both source paths must have the same ports and form-loss data before
        # replacing them by disjoint parallel paths between the same plenums.
        def ports(node):
            signatures = []
            for card in self.cards["junction"].values():
                for side in ("from", "to"):
                    if node_id(card[side]) == node:
                        signatures.append(tuple(sorted({**card, side: "fuel"}.items())))
            return sorted(signatures, key=repr)

        if ports(hot) != ports(average):
            raise ValueError("Fuel ring expansion requires matching endpoints and loss data for the source channels")
        for kind, n in self.order:
            if kind == "bypass_path" and n in split_paths:
                resolved.order.extend((kind, key) for key in split_paths[n])
                continue
            if kind == "channel" and n in parents:
                if n == average:
                    resolved.order.extend(("channel", r) for r in rings)
                continue
            if kind == "junction":
                c = self.cards[kind][n]
                sides = {node_id(c[side]): side for side in ("from", "to")}
                if hot in sides:
                    continue
                if average in sides:
                    for r in rings:
                        name = f"{n}.{r}"
                        resolved.cards[kind][name] = {**c, sides[average]: float(r)}
                        resolved.order.append((kind, name))
                    continue
                resolved.cards[kind][n] = c
            resolved.order.append((kind, n))
        return resolved

    def case(self, name, parents=()):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or name not in self.cards["case"]:
            raise ValueError(f"Unknown case {name!r}. Available: {', '.join(self.cards['case'])}")
        if name in parents:
            raise ValueError(f"Circular case inheritance at {name}")
        fields = self.cards["case"][name].copy()
        parent = fields.pop("extends", None)
        if parent:
            fields = {**self.case(parent, (*parents, name)), **fields}
        return fields


def number(fields, key, *, default=None, minimum=0.0, strict=False):
    value = fields.get(key, default)
    if type(value) not in (int, float) or not isfinite(value) or value < minimum or (
        strict and value == minimum
    ):
        relation = ">" if strict else ">="
        raise ValueError(f"{key} must be a finite number {relation} {minimum:g}")
    return value


def node_id(value):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0 or int(value) != value:
        raise ValueError(f"Invalid node ID {value!r}")
    return str(int(value))


def grid(fields):
    starts = tuple(np.atleast_1d(fields.get("grid_s", 0.0)))
    steps = tuple(np.atleast_1d(fields.get("dt_s", 0.1)))
    if (starts[0] != 0 or len(starts) != len(steps) or not np.all(np.isfinite([starts, steps]))
            or any(a >= b for a, b in zip(starts, starts[1:])) or min(steps) <= 0):
        raise ValueError("grid_s must increase from zero with one positive dt_s per interval")
    return starts, steps


def grid_index(time, interval):
    """Return the integer tick on a uniform time grid."""
    if not isfinite(time) or not isfinite(interval) or interval <= 0 or time < 0:
        raise ValueError("Time must be nonnegative and the interval positive and finite")
    tick = round(time / interval)
    if (time > 0 and tick == 0) or abs(time - tick * interval) > 4 * np.spacing(max(time, interval)):
        raise ValueError(f"{time:g} s is off the {interval:g} s time grid")
    return tick

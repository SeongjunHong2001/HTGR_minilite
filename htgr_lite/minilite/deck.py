"""Read minilite cards and the time histories used by the HTGR cases."""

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
    "core", "fuel", "ring", "vessel", "wall", "layer", "sg", "rccs", "scs",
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
        cards["signal"] = {case[k]: self.cards["signal"][case[k]]
                           for k in ("power", "flow", "pressure", "shutdown", "break", "scs") if k in case}
        encoded = json.dumps(cards, sort_keys=True, separators=(",", ":"), allow_nan=False,
                             default=lambda value: np.asarray(value).tolist())
        return hashlib.sha256(encoded.encode()).hexdigest()

    def one(self, kind):
        if len(self.cards[kind]) != 1:
            raise ValueError(f"Expected exactly one {kind} card")
        return next(iter(self.cards[kind].values()))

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
    steps = tuple(np.atleast_1d(fields.get("dt_s", 1.0)))
    if (starts[0] != 0 or len(starts) != len(steps) or not np.all(np.isfinite([starts, steps]))
            or any(a >= b for a, b in zip(starts, starts[1:])) or min(steps) <= 0):
        raise ValueError("grid_s must increase from zero with one positive dt_s per interval")
    return starts, steps

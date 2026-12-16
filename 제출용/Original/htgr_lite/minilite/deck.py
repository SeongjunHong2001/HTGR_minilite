"""Combine a minilite plant deck with independent scenario files."""

import configparser
from copy import copy
from dataclasses import dataclass
from math import cos, isfinite, pi
from pathlib import Path
import hashlib
import json
import re
import shlex

import numpy as np


INPUT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DECK = INPUT_DIR / "mhtgr350.inp"
SCENARIO_DIR = INPUT_DIR / "scenarios"
SIGNALS_FILE = INPUT_DIR / "signals.txt"
CARD_TYPES = {
    "plant", "volume", "pipe", "channel", "bypass_path", "stagnant", "junction", "pump", "device", "loss",
    "core", "fuel", "fuel_ring", "ring", "vessel", "wall", "layer", "sg", "rccs", "scs",
    "release", "signal", "model", "case", "check",
}

RETIRED_CASES = frozenset({"s1u"})
SIGNAL_FIELDS = ("power", "flow", "pressure", "shutdown", "break", "scs")
EVENT_FIELDS = {
    "power", "flow", "shutdown", "scram_s", "trip_s", "scram_below_kg_s", "scram_delay_s",
    "isolate_s", "scs", "scs_start_s", "scs_stop_s", "scs_fail_s", "break", "break_node", "break_cd", "break_back_Pa",
}
RUN_FIELDS = {"description", "end_s", "dt_s", "grid_s", "fuel_limit_K", "vessel_limit_K"}


def _value(text):
    if text in ("true", "false"):
        return text == "true"
    try:
        # 콜론으로 이은 숫자는 순서를 보존한다.
        # t_s에서는 시간 순서이고, 우회유로의 A에서는 상부·하부 단면적 순서다.
        if ":" in text:
            return tuple(float(part) for part in text.split(":"))
        return float(text)
    except ValueError:
        # 재료 이름처럼 숫자로 변환할 수 없는 값은 문자열로 둔다.
        # 층별 재료 목록도 나중에 원래 순서로 풀어 쓴다.
        return text


def read_deck(path):
    """Read one `kind name key=value ...` card per line, like the SFR example."""
    # 플랜트 파일의 한 줄은 장치 하나 또는 공통 모델 설정을 설명한다.
    with Path(path).open(encoding="utf-8-sig") as file:
        # 첫 줄을 1번으로 세어 어느 입력 줄에서 오류가 났는지 추적한다.
        for line_number, line in enumerate(file, 1):
            # 줄 맨 앞의 *는 덱 형식의 설명 줄을 뜻한다.
            if line.lstrip().startswith("*"):
                # 이 줄은 장치나 조건으로 등록하지 않고 다음 줄을 읽는다.
                continue
            # Parse one card at a time so errors can be traced to the source line.
            try:
                # 따옴표 안의 설명은 한 항목으로 묶고 # 뒤의 주석은 제외한다.
                words = shlex.split(line, comments=True)
                # 주석을 제외하고 남은 단어가 있는지 본다.
                if not words:
                    # 빈 줄에서는 반환할 카드가 없다.
                    continue
                # 첫 두 단어가 장치 종류와 이름인지 확인한다.
                if len(words) < 2 or words[0] not in CARD_TYPES:
                    # 어느 종류의 장치인지 정할 수 없는 입력은 이 줄에서 중단한다.
                    raise ValueError("Expected a supported card type and a name")
                # 앞의 두 단어를 꺼내고 나머지를 이 카드의 key=value 목록으로 둔다.
                kind, name, *assignments = words
                # 이번 카드의 필드만 담을 공간을 만든다.
                fields = {}
                # 같은 카드의 필드를 하나씩 읽는다.
                # 같은 키가 두 번 나오면 어느 입력을 쓸지 모호해지므로 그 줄에서 멈춘다.
                for assignment in assignments:
                    # 첫 등호를 기준으로 필드 이름과 오른쪽 값을 가른다.
                    key, equal, value = assignment.partition("=")
                    # 이름·등호·값 중 하나가 빠졌거나 이미 나온 필드인지 검사한다.
                    if not key or not equal or not value or key in fields:
                        # 문제가 된 원래 입력 항목을 오류에 남긴다.
                        raise ValueError(f"Invalid or duplicate field {assignment!r}")
                    # 숫자·배열·참거짓 등으로 변환한 값을 해당 필드에 저장한다.
                    fields[key] = _value(value)
            # Catch parsing errors while the offending line number is still available.
            except ValueError as error:
                # 실제 덱에서 수정할 줄을 찾도록 경로와 줄 번호를 붙인다.
                raise ValueError(f"{path}:{line_number}: {error}") from error
            # 완성된 카드 하나를 Deck에 넘긴 뒤 다음 줄로 진행한다.
            yield kind, name, fields


def _text_sections(path):
    path = Path(path)
    if path.suffix.lower() != ".txt":
        raise ValueError(f"{path}: 시나리오와 신호는 .txt 파일로 지정하세요.")
    parser = configparser.ConfigParser(delimiters=("=",), interpolation=None,
                                       inline_comment_prefixes=("#",), empty_lines_in_values=False)
    parser.optionxform = str  # Preserve units such as K and Pa in field names.
    try:
        with path.open(encoding="utf-8-sig") as file:
            parser.read_file(file)
    except configparser.Error as error:
        raise ValueError(f"{path}: {error}") from error
    if parser.defaults():
        raise ValueError(f"{path}: [DEFAULT] 대신 각 항목을 해당 구역에 직접 적으세요.")
    return {section: dict(parser[section]) for section in parser.sections()}


def _text_number(path, key, text):
    try:
        value = float(text)
        if isfinite(value):
            return value
    except ValueError:
        pass
    raise ValueError(f"{path}: {key}에 유한한 수를 입력하세요 ({text!r}).")


def _signal_tables(path, sections):
    signals = {}
    for section, rows in sections.items():
        match = re.fullmatch(r"signal ([a-zA-Z0-9_-]+)", section)
        if not match:
            raise ValueError(f"{path}: 알 수 없는 구역 [{section}]")
        mode = rows.pop("mode", None)
        if not rows:
            raise ValueError(f"{path}: [{section}]에 시각 = 값 형식의 이력이 필요합니다.")
        times = tuple(_text_number(path, section, t) for t in rows)
        values = tuple(_text_number(path, section, v) for v in rows.values())
        signal = {"t_s": times, "values": values}
        if mode is not None:
            signal["mode"] = mode
        signals[match[1]] = signal
    return signals


def read_signals(path):
    return _signal_tables(path, _text_sections(path))


def read_scenario(path):
    """Return the case identifier, run/event fields and any local time histories."""
    sections = _text_sections(path)
    if "scenario" not in sections:
        raise ValueError(f"{path}: [scenario] 구역이 필요합니다.")
    run = sections.pop("scenario")
    events = sections.pop("events", {})
    name = run.pop("name", Path(path).stem).lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
        raise ValueError(f"{path}: name에 영문, 숫자, 하이픈, 밑줄을 사용하세요.")
    if name in RETIRED_CASES:
        raise ValueError(f"{path}: 폐기된 시나리오입니다 ({name}).")
    for section, fields, allowed in (("scenario", run, RUN_FIELDS), ("events", events, EVENT_FIELDS)):
        unknown = fields.keys() - allowed
        if unknown:
            raise ValueError(f"{path}: [{section}]에서 사용할 수 없는 항목 {', '.join(sorted(unknown))}")
    if not run.get("description") or "end_s" not in run:
        raise ValueError(f"{path}: [scenario]에 description과 end_s가 필요합니다.")
    fields = {}
    for key, text in (run | events).items():
        if key == "description" or key in SIGNAL_FIELDS:
            fields[key] = text
        elif key in ("grid_s", "dt_s") and "," in text:
            fields[key] = tuple(_text_number(path, key, v) for v in text.split(","))
        else:
            fields[key] = _text_number(path, key, text)
    return name, fields, _signal_tables(path, sections)


@dataclass(frozen=True)
class Signal:
    times: tuple
    values: tuple
    mode: str

    @classmethod
    def read(cls, fields):
        times, values = np.atleast_1d(fields["t_s"]), np.atleast_1d(fields["values"])
        mode = fields.get("mode", "linear")
        # 모든 신호의 시간축은 0초에서 시작한다.
        # 스크램 후 출력표의 0초는 정지 신호가 들어온 순간이다.
        if (times[0] != 0 or len(times) != len(values) or np.any(np.diff(times) <= 0)
                or not np.all(np.isfinite([times, values])) or mode not in ("linear", "step", "cosine", "loglog")):
            raise ValueError("Signals require increasing finite times from zero and one value per time")
        if mode == "loglog" and np.any(values[1:] <= 0):
            raise ValueError("Log-log signals require positive values at positive times")
        return cls(tuple(times), tuple(values), mode)

    def at(self, time, *, start=None):
        # Sample the signal between tabulated times. A step signal holds its value until the next breakpoint.
        # Linear interpolation joins adjacent values, including those in the post-scram power table.
        if self.mode == "step":
            # 계단 입력은 스텝 시작 시각으로 읽는다. 시작점이 절점과 같으면 그 절점의 새 값을 쓴다.
            sample = time if start is None else start
            # Select the last breakpoint at or before the sampling time.
            index = np.searchsorted(self.times, sample, side="right") - 1
            # 첫 절점 이전이면 첫 값을 쓰고, 그 뒤에는 찾은 구간의 값을 유지한다.
            return self.values[max(0, index)]
        # 코사인 모드이고 표의 양 끝 사이에 있을 때 구간별로 부드럽게 잇는다.
        if self.mode == "cosine" and self.times[0] < time < self.times[-1]:
            # 현재 시각을 둘러싼 두 절점 중 왼쪽 절점의 인덱스를 찾는다.
            i = np.searchsorted(self.times, time, side="right") - 1
            # 왼쪽 절점에서 경과한 시간을 구간 길이로 나눠 진행률을 구한다.
            fraction = (time - self.times[i]) / (self.times[i + 1] - self.times[i])
            # fraction이 0에서 1까지 가는 동안 코사인 반주기를 써서 구간 양끝의 변화율을 0으로 만든다.
            blend = (1 - cos(pi * fraction)) / 2
            # 두 절점 값의 차에 코사인 가중치를 곱해 왼쪽 절점 값에 더한다.
            return self.values[i] + blend * (self.values[i + 1] - self.values[i])
        # 로그 보간은 양수인 시간·값 사이에서 멱함수를 잇는다.
        # log(0)을 피하려고 첫 구간은 선형으로 잇는다.
        if self.mode == "loglog" and len(self.times) > 1 and self.times[1] < time < self.times[-1]:
            # Interpolate log(value) against log(time) using the positive-time entries.
            log_value = np.interp(np.log(time), np.log(self.times[1:]), np.log(self.values[1:]))
            # 보간한 로그값에 지수함수를 적용해 원래 신호 단위로 되돌린다.
            return float(np.exp(log_value))
        # 나머지 경우에는 선형으로 보간하고 표 바깥의 시각에는 가까운 끝값을 쓴다.
        return float(np.interp(time, self.times, self.values))


class Deck:
    def __init__(self, path=DEFAULT_DECK, *, scenario=None):
        # 읽을 입력 덱의 경로를 보관한다.
        self.path = Path(path)
        # 장치·신호·사례 등 카드 종류마다 이름으로 조회할 저장소를 만든다.
        self.cards = {kind: {} for kind in CARD_TYPES}
        # 카드가 입력된 순서는 별도로 기록해 나중에 형상을 다시 구성할 때 쓴다.
        self.order = []
        self.scenario_files = {}
        self._local_signal_cards = {}
        self._local_signals = {}
        self._load_plant()
        # 통합 덱에 실행할 사례가 있으면 기본 시나리오를 추가하지 않는다.
        plant_only = bool(self.cards["model"]) and not self.cards["case"] and not self.cards["check"]
        if not plant_only and self.path.resolve() == DEFAULT_DECK.resolve():
            raise ValueError(f"{self.path}: 공통 플랜트에는 장치와 model을 두고 시나리오는 별도 .txt 파일에 작성하세요.")
        if scenario is not None and not plant_only:
            raise ValueError("A separate scenario requires a plant deck with a model and no cases or checks")
        if plant_only:
            if self.cards["signal"]:
                raise ValueError(f"{self.path}: 플랜트의 신호는 signals.txt 또는 개별 시나리오에 작성하세요.")
            self.cards["signal"] = read_signals(SIGNALS_FILE)
            files = [Path(scenario)] if scenario is not None else sorted(SCENARIO_DIR.glob("*.txt"))
            for file in files:
                self._load_scenario(file)
        self.signals = self._parse_signals(SIGNALS_FILE if plant_only else self.path, self.cards["signal"])
        # 공통 model 카드가 있으면 사례와 검증 설정이 그 모델과 호환되는지 확인한다.
        if self.cards["model"]:
            # 공통 모델 카드 한 장의 필드를 가져온다.
            model = self.one("model")
            # 공통 모델에 사건 시각·실행 조건이나 상속 지정이 섞였는지 확인한다.
            if model.keys() & (EVENT_FIELDS | RUN_FIELDS | {"extends"}):
                # 사건과 계산 시간은 시나리오 파일에 둔다.
                raise ValueError("Put event and run settings in a scenario .txt file, outside the common model")
            # 같은 이름이 case와 check 양쪽에 쓰였는지 확인한다.
            if self.cards["case"].keys() & self.cards["check"].keys():
                # 이름으로 둘을 구별할 수 없으면 덱을 읽는 단계에서 오류를 낸다.
                raise ValueError("A scenario and a model check cannot share a name")
            # 덱에 선언된 모든 사례와 검증 항목의 이름을 차례로 꺼낸다.
            for name in (*self.cards["case"], *self.cards["check"]):
                # Resolve each inheritance chain to catch missing parents and invalid overrides when the deck loads.
                self.case(name)

    def _load_plant(self):
        path = self.path
        retired = None
        for kind, name, fields in read_deck(path):
            # 과거 통합 덱에서는 폐기된 사례만 빼고 나머지 입력을 유지한다.
            if kind == "case" and name.casefold() in RETIRED_CASES:
                retired = name
                continue
            if name in self.cards[kind]:
                raise ValueError(f"{path}: duplicate {kind} card {name}")
            self.cards[kind][name] = fields
            self.order.append((kind, name))
        if retired and not self.cards["case"]:
            raise ValueError(f"{path}: 폐기된 시나리오입니다 ({retired}).")

    @staticmethod
    def _parse_signals(path, signals):
        parsed = {}
        for label, data in signals.items():
            try:
                parsed[label] = Signal.read(data)
            except ValueError as error:
                raise ValueError(f"{path}: [signal {label}] {error}") from error
        return parsed

    def _load_scenario(self, path):
        name, fields, signals = read_scenario(path)
        if name in self.scenario_files:
            raise ValueError(f"{path}: 중복된 시나리오 이름 {name} ({self.scenario_files[name]})")
        try:
            number(fields, "end_s")
            grid(fields)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        # 목록을 불러올 때도 다른 시나리오에서 정의한 신호를 참조하지 않는다.
        available = self.cards["signal"].keys() | signals.keys()
        for key in SIGNAL_FIELDS:
            if key in fields and fields[key] not in available:
                raise ValueError(f"{path}: 정의되지 않은 신호 {key}={fields[key]}")
        self._local_signal_cards[name] = signals
        self._local_signals[name] = self._parse_signals(path, signals)
        self.cards["case"][name] = fields
        self.scenario_files[name] = path

    def signals_for(self, name):
        """A local table overrides a shared name only within its own scenario."""
        return self.signals | self._local_signals.get(name, {})

    def _equipment_cards(self):
        return {kind: list(group.items()) for kind, group in self.cards.items()
                if kind not in ("model", "case", "check", "signal") and group}

    @staticmethod
    def _digest(cards):
        encoded = json.dumps(cards, sort_keys=True, separators=(",", ":"), allow_nan=False,
                             default=lambda value: np.asarray(value).tolist())
        return hashlib.sha256(encoded.encode()).hexdigest()

    def plant_sha256(self, case):
        # Hash equipment, properties and initial conditions. Changing only the break time gives the same plant hash.
        settings = {k: v for k, v in case.items() if k not in EVENT_FIELDS and k not in RUN_FIELDS}
        return self._digest({"equipment": self._equipment_cards(), "settings": settings})

    def model_input_sha256(self, name):
        """Keep the historical fingerprint for comparing previously saved results."""
        case = self.case(name)
        cards = self._equipment_cards()
        if case.get("fuel_rings") is False:
            cards["fuel_grouping"] = "average_hot"
        # Reproduce the legacy input hash from equipment cards, selected model options and referenced signals.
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
        signals = self.cards["signal"] | self._local_signal_cards.get(name, {})
        cards["signal"] = {case[k]: signals[case[k]] for k in SIGNAL_FIELDS if k in case}
        return self._digest(cards)

    def one(self, kind):
        if len(self.cards[kind]) != 1:
            raise ValueError(f"Expected exactly one {kind} card")
        return next(iter(self.cards[kind].values()))

    def with_resolved_bypass_geometry(self, case):
        """Use the same physical openings for hydraulic and thermal inventories."""
        # 이 사례에 쓸 형상을 원본 덱에서 복사한다.
        resolved = copy(self)
        # 바뀐 카드 묶음을 복사본에만 넣도록 카드 사전을 분리한다.
        resolved.cards = dict(self.cards)
        # 간극 폭이 바뀌면 우회유로의 단면적과 젖은 둘레도 바뀐다.
        paths = resolved.cards["bypass_path"] = dict(self.cards["bypass_path"])
        # 같은 간극을 경계로 쓰는 반사체의 반지름도 별도로 갱신한다.
        rings = resolved.cards["ring"] = dict(self.cards["ring"])
        # 육각 블록 접면 길이를 구할 때 쓸 노심 치수를 읽는다.
        core = self.one("core")
        # 배럴 간극 카드에서 원래의 유로 단면을 가져온다.
        barrel = paths["barrel_gap"]
        # 간극의 바깥 경계는 강재 배럴의 안쪽 표면이다.
        ro = rings["core_barrel"]["ri"]
        # 원통 간극이므로 위·아래 단면적이 같은지 확인한다.
        if not np.isclose(barrel["A"][0], barrel["A"][1]):
            # 두 단면이 다르면 하나의 안쪽 반지름을 정할 수 없다.
            raise ValueError("A cylindrical barrel gap requires a constant area")
        # ro는 배럴 안쪽 반지름이다.
        # 간극 폭이 주어지면 그 폭을 빼고, 면적 A만 있으면 A = π(ro² − ri²)에서 ri를 구한다.
        ri = (ro - case["reflector_barrel_gap_m"] if "reflector_barrel_gap_m" in case
              else np.sqrt(ro**2 - barrel["A"][0] / pi))
        # 간극을 빼고도 영구 반사체 두께와 간극 폭이 모두 양수인지 확인한다.
        if not rings["permanent_reflector"]["ri"] < ri < ro:
            # 반사체 또는 간극이 사라지는 형상은 제외한다.
            raise ValueError("Invalid permanent reflector or barrel-gap width")
        # 영구 반사체의 바깥면을 구한 간극의 안쪽면에 맞춘다.
        rings["permanent_reflector"] = dict(rings["permanent_reflector"], ro=ri)
        # 헬륨은 간극 양쪽 벽에 닿는다. 그래서 젖은 둘레 P는 안쪽과 바깥쪽 원둘레의 합이다.
        area, perimeter = pi * (ro**2 - ri**2), 2 * pi * (ro + ri)
        # 높이에 따라 일정한 면적과 둘레를 상부·하부 양쪽에 기록한다.
        paths["barrel_gap"] = dict(barrel, A=(area, area), P=(perimeter, perimeter))
        # 간극 폭을 직접 지정했으면 총 우회 단면적도 함께 조정한다.
        if "reflector_barrel_gap_m" in case:
            # Copy the channel table before changing the total bypass flow area for this case.
            channels = resolved.cards["channel"] = dict(self.cards["channel"])
            # 우회 역할을 맡는 단일 채널의 번호를 찾는다.
            bypass, = (name for name, card in channels.items() if card["role"] == "bypass")
            # Read the aggregate bypass channel before applying the change in barrel-gap area.
            parent = channels[bypass]
            # Add the change in barrel-gap area to the total bypass area.
            channels[bypass] = dict(parent, A=np.asarray(parent["A"]) + (area - barrel["A"][0]))
        # 평균·고온 기둥 모형에서는 고온 기둥 옆 틈을 따로 구분한다.
        if not case.get("fuel_rings"):
            # 분할할 전체 연료 블록 간극의 면적과 둘레를 읽는다.
            gap = paths["fuel_gap"]
            # 육각 고온 기둥에는 맞닿을 수 있는 면이 최대 6개다.
            # 한 변은 피치/√3이고, 각 틈은 양쪽 벽이 젖으므로 2를 곱한다.
            faces = case.get("hot_neighbors", 6)
            # 접촉면 수가 0이면 따로 떼어 낼 고온 간극이 없다.
            if faces:
                # 육각 기둥의 접촉면 수가 1~6의 정수인지 본다.
                if not 0 < faces <= 6 or faces != int(faces):
                    # A hexagonal column can share only one to six faces with its neighbors here.
                    raise ValueError("Hot-column interface count must be an integer in [1, 6]")
                # Each shared face contributes two wetted edges, each one block side long [m].
                contact = 2 * faces * core["block_pitch"] / np.sqrt(3.)
                # 고온 기둥에 접한 틈의 둘레가 전체 젖은 둘레에서 차지하는 몫이다.
                fraction = contact / np.asarray(gap["P"])
                # Check that some of the original gap perimeter remains for the average columns.
                if np.any(fraction >= 1):
                    # Reject a contact perimeter that would leave no gap for the average columns.
                    raise ValueError("Hot-column perimeter exceeds available fuel gap")
                # 고온 기둥에 접한 틈과 나머지 틈에 A와 P를 같은 비율로 나눈다.
                # 두 경로를 합하면 원래의 A와 P가 된다.
                for name, weight, wall in (("fuel_gap", 1 - fraction, "average_gap"),
                                           ("hot_interface", fraction, "hot_interface")):
                    # 각 경로에 배분한 A와 P, 실제로 접한 벽 이름을 한 카드로 저장한다.
                    paths[name] = dict(gap, wall=wall, A=weight * gap["A"], P=weight * gap["P"])
                # Add the new hot-interface path to the deck order so the geometry builder includes it.
                resolved.order = [*self.order, ("bypass_path", "hot_interface")]
        # Return the deck with matching solid boundaries and bypass dimensions.
        return resolved

    def with_outer_reflector_rows(self):
        """Partition the existing graphite annulus and its bypass inventory."""
        # 외측 반사체를 두 줄로 표현할 덱 사본을 만든다.
        resolved = copy(self)
        # 수정할 카드 묶음을 원본과 분리한다.
        resolved.cards = self.cards.copy()
        # 한 반사체의 경계를 두 쌍의 반지름으로 바꿀 표다.
        rings = resolved.cards["ring"] = self.cards["ring"].copy()
        # 두 줄 사이의 접면 유로를 추가할 우회유로 표다.
        paths = resolved.cards["bypass_path"] = self.cards["bypass_path"].copy()
        # 나누기 전 외측 반사체의 안팎 경계를 읽는다.
        outer = rings["outer_reflector"]
        # 첫 줄의 두께와 줄 사이 간극을 정할 블록 치수를 읽는다.
        core = self.one("core")
        # 외측 반사체의 첫 줄을 블록 피치 두께의 원통으로 근사한다.
        # 두 줄의 경계에서 간극 폭의 절반씩을 양쪽으로 떼어 낸다.
        middle = outer["ri"] + core["block_pitch"]
        # 간극 중심에서 폭의 절반만큼 안으로 가면 첫 줄의 바깥면이다.
        inner_face = middle - core["block_gap"] / 2
        # 간극 중심에서 폭의 절반만큼 밖으로 가면 둘째 줄의 안쪽면이다.
        outer_face = middle + core["block_gap"] / 2
        # 원래 반사체 안에 두 줄과 간극이 순서대로 들어가는지 본다.
        if not outer["ri"] < inner_face < outer_face < outer["ro"]:
            # 흑연 두께가 0 이하인 줄이 생기면 분할할 수 없다.
            raise ValueError("Outer reflector rows require two positive graphite widths")
        # 첫 줄은 원래 안쪽 경계에서 간극의 안쪽면까지로 줄인다.
        rings["outer_reflector"] = dict(outer, ro=inner_face)
        # The second row extends from the gap to the original outer radius. It gets no share of the lumped bypass.
        rings["outer_reflector_2"] = dict(outer, ri=outer_face, share=0.)
        # 기존 단일 간극을 꺼내 그 면적과 둘레를 새 경로에 나눠 쓴다.
        gap = paths.pop("outer_gap")
        # 두 줄 사이에 실제로 들어갈 환형 헬륨 단면적 [m²]이다.
        area = np.pi * (outer_face**2 - inner_face**2)
        # 헬륨이 닿는 두 흑연 표면의 원둘레를 합한다 [m].
        perimeter = 2 * np.pi * (inner_face + outer_face)
        # 기존 면적에서 새 접면이 차지한 면적을 뺀다.
        remaining_area = np.asarray(gap["A"]) - area
        # 기존 젖은 둘레에서도 새 접면 양쪽 둘레를 뺀다.
        remaining_perimeter = np.asarray(gap["P"]) - perimeter
        # 나머지 유로에 배분할 단면적과 둘레가 남아야 한다.
        if np.any(remaining_area <= 0) or np.any(remaining_perimeter <= 0):
            # 입력된 외측 간극보다 큰 접면은 만들 수 없다.
            raise ValueError("Interface exceeds the specified outer bypass inventory")
        # 줄 사이에 새로 만든 간극을 먼저 제외하고, 남은 유로 면적과 젖은 둘레를 두 흑연 줄의 단면적 비율로 나눈다.
        inner_area = inner_face**2 - outer["ri"]**2
        # 두 흑연 줄의 단면적 합 중 첫 줄의 비율을 구한다. 공통 인자 π는 약분된다.
        fraction = inner_area / (inner_area + outer["ro"]**2 - outer_face**2)
        # 줄 사이 원통 간극을 양쪽 표면과 접촉하는 별도 유로로 등록한다.
        paths["outer_interface"] = dict(gap, wall="outer_interface", A=(area, area),
                                        P=(perimeter, perimeter))
        # 첫 줄에는 fraction을, 둘째 줄에는 남은 몫을 배정한다.
        for name, wall, weight in (("outer_gap_1", "outer_reflector", fraction),
                                   ("outer_gap_2", "outer_reflector_2", 1 - fraction)):
            # 각 줄에 남는 틈의 면적과 둘레에 같은 가중치를 곱한다.
            paths[name] = dict(gap, wall=wall, A=weight * remaining_area,
                               P=weight * remaining_perimeter)
        # 이후 덱을 순회할 목록에서 분할 전 간극을 뺀다.
        resolved.order = [(kind, name) for kind, name in self.order if (kind, name) != ("bypass_path", "outer_gap")]
        # 그 자리를 대신할 세 우회유로를 순회 목록에 추가한다.
        resolved.order.extend(("bypass_path", name) for name in ("outer_interface", "outer_gap_1", "outer_gap_2"))
        # 두 번째 반사체 줄도 고체 링으로 등록한다.
        resolved.order.append(("ring", "outer_reflector_2"))
        # 바깥 제어봉공은 기존 outer_reflector에 연결되어 첫 줄에 속한다.
        return resolved

    def with_fuel_rings(self):
        """Resolve the two source channel inventories into disjoint radial fuel paths."""
        # 원래 표에 적힌 두 종류의 기둥을 반지름별로 다시 묶는다.
        # 기본 사례에서는 안쪽 18개, 가운데 24개, 바깥쪽 24개이며, 묶기 전후 기둥 총수는 같아야 한다.
        channels = self.cards["channel"]
        # 역할 이름으로 원래 채널 번호를 찾는 표를 만든다.
        template = {c["role"]: name for name, c in channels.items()}
        # Use the average and hot channels as the two reference geometries for the new rings.
        average, hot = template["average"], template["hot"]
        # 이후 기둥 수·면적을 읽을 때 두 유로의 순서를 고정한다.
        parents = (average, hot)
        rings = self.cards["fuel_ring"]  # Ordered from the central reflector outwards.
        # 각 새 링에 들어갈 표준형·RSC형 기둥 수를 행별로 담는다.
        counts = np.asarray([r["columns"] for r in rings.values()], dtype=float)
        # The original channel counts give the total number of columns of each block type.
        inventory = np.asarray([channels[n]["columns"] for n in parents], dtype=float)
        # counts의 각 행은 연료 링 하나, 두 열은 표준 기둥과 예비정지계통(RSC) 기둥이다.
        # 각 종류의 총수가 입력과 맞아야 한다.
        if (counts.ndim != 2 or counts.shape[1] != 2 or not np.isfinite(counts).all()
                # 음수·소수 기둥 수와 기둥이 하나도 없는 링을 검출한다.
                or (counts < 0).any() or (counts != np.floor(counts)).any() or (counts.sum(axis=1) == 0).any()
                # 링별 수를 합했을 때 표준형과 RSC형이 각각 보존되는지 확인한다.
                or not np.array_equal(counts.sum(axis=0), inventory.sum(axis=0))):
            # 실제 기둥 수로 구성할 수 없는 링 분할을 거부한다.
            raise ValueError("Fuel rings must partition the standard and RSC column inventories exactly")
        # 이미 사용 중인 유로·체적·배관·장치 번호를 모은다.
        occupied = channels.keys() | self.cards["volume"].keys() | self.cards["pipe"].keys() | self.cards["device"].keys()
        # 각 링에 유효한 새 숫자 채널 번호를 배정할 수 있어야 한다.
        if not all(node_id(float(n)) == n and n not in occupied for n in rings):
            # 같은 번호로 두 장치가 참조되는 입력을 거른다.
            raise ValueError("Fuel rings require distinct new numeric channel IDs")
        # Read the role that identifies each ring to the rest of the model.
        roles = [r["role"] for r in rings.values()]
        # 링끼리, 또는 원래 채널과 역할 이름이 겹치는지 검사한다.
        if len(set(roles)) != len(roles) or set(roles).intersection(template):
            # A reused role would make the wall-to-channel mapping ambiguous.
            raise ValueError("Fuel rings require distinct role names")
        # 수력직경 D = 4A/P에서 젖은 둘레 P를 복원한다.
        # 평균·고온 유로의 기둥 수와 A, P로 블록 종류별 값을 역산해 새 링별로 합친다.
        area = np.asarray([channels[n]["A"] for n in parents])
        # Recover the wetted perimeter at each elevation from the original channel area and hydraulic diameter.
        perimeter = 4 * area / np.asarray([channels[n]["D"] for n in parents])
        # 두 원래 기둥 조합으로 두 블록 종류의 형상을 각각 결정할 수 있는지 본다.
        if np.linalg.matrix_rank(inventory) < len(parents):
            # 두 조합이 독립적이지 않으면 블록 종류별 면적을 역산할 수 없다.
            raise ValueError("Channel cards must distinguish standard and RSC hydraulic geometry")
        # 블록 한 기둥당 면적을 역산하고 새 링의 기둥 수를 곱해 링별 면적을 구한다.
        ring_area = counts @ np.linalg.solve(inventory, area)
        # 같은 방식으로 단위 기둥의 젖은 둘레를 복원해 링별로 합한다.
        ring_perimeter = counts @ np.linalg.solve(inventory, perimeter)
        # Every ring needs a positive flow area and wetted perimeter at each elevation.
        if np.any(ring_area <= 0) or np.any(ring_perimeter <= 0):
            # 물리적으로 성립하지 않는 유로 단면을 제외한다.
            raise ValueError("Fuel ring coolant area and wetted perimeter must be positive")
        # 원래 두 연료 유로에 배정됐던 정격 유량 몫을 합친다.
        total_share = sum(channels[n]["share"] for n in parents)
        # 링의 출력 몫은 기둥 수와 상대 출력밀도의 곱에 비례한다.
        # 아래에서 전체 가중치 합으로 나누면 출력 몫의 합이 1이 된다.
        weights = counts.sum(axis=1) * [number(c, "relative_density") for c in rings.values()]
        # Sum the ring weights to normalize their power fractions.
        weight_sum = weights.sum()
        # 분모가 유한한 양수여야 총출력을 나눌 수 있다.
        if not np.isfinite(weight_sum) or weight_sum <= 0:
            # A zero or nonfinite total weight leaves the ring power fractions undefined.
            raise ValueError("Fuel rings require a positive integrated power")
        # 새 링 구성은 이 복사본에 적용한다.
        resolved = copy(self)
        # 복사본이 새로 구성한 장치 표를 가리키도록 한다.
        resolved.cards = self.cards.copy()
        # 대체할 평균·고온 채널을 빼고 나머지 채널은 가져온다.
        resolved.cards["channel"] = {n: c for n, c in channels.items() if n not in parents}
        # 분할 여부를 판단할 원래 우회유로 목록을 읽는다.
        bypass = self.cards["bypass_path"]
        # 원래 간극 하나를 어떤 새 유로들이 대체하는지 기록할 표다.
        split_paths = {}
        # 원본을 순회하는 동안 새 유로는 별도 사전에 등록한다.
        resolved.cards["bypass_path"] = dict(bypass)
        # 링별로 나누도록 지정된 연료 간극만 각 링의 기둥 수 비율로 분할한다.
        # 한 링 전용으로 지정된 간극은 그대로 쓴다.
        for name, card in bypass.items():
            # 현재 간극에 링별 분할이 지정됐는지 확인한다.
            if not card.get("per_fuel_ring"):
                # 미지정 간극은 이미 복사했으므로 다음 경로로 간다.
                continue
            # 링별로 나눌 수 있는 연료 블록 간극인지 확인한다.
            if card["wall"] != "fuel":
                # 반사체 등 다른 벽을 연료 링에 연결하는 입력을 거른다.
                raise ValueError(f"{name}: per_fuel_ring requires a fuel block gap")
            # 분할 전 유로를 빼 같은 간극이 두 번 계산되는 것을 막는다.
            del resolved.cards["bypass_path"][name]
            # 이 간극을 대체할 새 유로 이름들을 순서대로 모은다.
            split_paths[name] = []
            # Pair each ring with its fraction of the total column count.
            for role, fraction in zip(roles, counts.sum(axis=1) / counts.sum(), strict=True):
                # 같은 종류의 간극도 링에 따라 구별되도록 이름을 만든다.
                key = f"{name}_{role}"
                # 기존 경로와 앞서 만든 경로 모두에서 이름 충돌을 확인한다.
                if key in bypass or key in resolved.cards["bypass_path"]:
                    # 중복 이름으로 다른 링의 유로가 덮이는 것을 막는다.
                    raise ValueError(f"{name}: duplicate resolved bypass path {key}")
                # 새 유로를 원래 간극의 대체 목록에 추가한다.
                split_paths[name].append(key)
                # 각 새 카드에 접촉하는 링과 분할한 수력 형상을 함께 넣는다.
                resolved.cards["bypass_path"][key] = dict(
                    # 단면적과 둘레에 같은 몫을 곱하므로 이 분할에서 수력직경은 보존된다.
                    card, fuel_ring=role, A=np.asarray(card["A"]) * fraction, P=np.asarray(card["P"]) * fraction)
        # 각 링의 초기 유량 몫은 입구 단면적에 비례한다.
        # 출력 몫에는 위에서 구한 출력밀도 가중치를 쓴다.
        for i, (n, c) in enumerate(rings.items()):
            # 새 채널 번호에 링 카드와 복원한 유로 형상을 연결한다.
            resolved.cards["channel"][n] = dict(
                # 링의 면적과 둘레로 그 링의 수력직경을 다시 구한다.
                c, A=ring_area[i], D=4 * ring_area[i] / ring_perimeter[i],
                # Apportion flow by inlet area and power by the normalized ring weight.
                share=float(total_share * ring_area[i, 0] / area[:, 0].sum()), power=float(weights[i] / weight_sum))

        # Insert the new ring IDs once wherever the original fuel channels are listed.
        # Expand the average-channel entry into all ring IDs and drop the hot-channel entry.
        new_ids = {average: tuple(map(float, rings)), hot: ()}

        # 원래 채널 번호들이 등장하는 목록을 새 링 번호 목록으로 바꾸는 함수다.
        def expand_nodes(ids):
            # Replace the original channel IDs in place, preserving the order of all other nodes.
            return tuple(v for n in ids for v in new_ids.get(node_id(n), (n,)))

        # 갱신할 노심 카드의 이름을 찾는다.
        core_name, = self.cards["core"]
        # 그 카드에서 노심을 통과하는 원래 노드 목록을 읽는다.
        core = self.one("core")
        # Substitute the new ring IDs in the core's open_nodes list.
        resolved.cards["core"] = {core_name: dict(core, open_nodes=expand_nodes(core["open_nodes"]))}
        # 압력손실 카드의 기준 노드와 적용 셀을 바꿀 복사본을 만든다.
        resolved.cards["loss"] = {n: dict(c) for n, c in self.cards["loss"].items()}
        # 압력손실 구간마다 새 유로 번호와 일치하도록 참조를 갱신한다.
        for c in resolved.cards["loss"].values():
            # 손실 기준점이 사라진 평균·고온 유로에 놓여 있었는지 본다.
            if node_id(c["ref"]) in parents:
                # 병렬 연료 유로들이 공유하는 압력손실의 기준점은 이들이 다시 합쳐지는 하류 플레넘이다.
                c["ref"] = core["open_nodes"][-1]
            # 셀 목록으로 정의된 손실 구간도 새 번호를 참조해야 한다.
            if "cells" in c:
                # 단일 노드와 여러 노드를 같은 목록 형태로 받아 링 번호를 펼친다.
                c["cells"] = expand_nodes(np.atleast_1d(c["cells"]).tolist())
        # 새 연료 유로와 플레넘 사이의 접합부를 다시 구성할 표다.
        resolved.cards["junction"] = {}
        # Rebuild the equipment and junction order as the new cards are inserted.
        resolved.order = []
        # 평균·고온 유로가 같은 두 플레넘과 연결되고 접합 손실도 같아야 한쪽의 접합부를 새 링마다 복제할 수 있다.
        def ports(node):
            # 이 유로에 연결된 포트와 손실 조건을 모을 목록이다.
            signatures = []
            # 모든 접합부에서 이 유로가 쓰인 곳을 찾는다.
            for card in self.cards["junction"].values():
                # 유로가 출발점인지 도착점인지 양쪽 모두 검사한다.
                for side in ("from", "to"):
                    # Look for this fuel channel at the current end of the junction.
                    if node_id(card[side]) == node:
                        # Use the same placeholder for both fuel channels when comparing their neighbors and loss data.
                        signatures.append(tuple(sorted({**card, side: "fuel"}.items())))
            # 덱에 나열된 순서가 달라도 같은 접합 조건끼리 비교되도록 정렬한다.
            return sorted(signatures, key=repr)

        # 두 원래 유로의 양끝과 손실 조건이 일치하는지 확인한다.
        if ports(hot) != ports(average):
            # 조건이 다르면 한쪽 접합부를 모든 링에 복제할 수 없다.
            raise ValueError("Fuel ring expansion requires matching endpoints and loss data for the source channels")
        # 카드 순서를 따라 채널과 접합부를 함께 교체한다.
        # 각 링에는 원래 플레넘으로 통하는 입구·출구가 한 쌍씩 생긴다.
        for kind, n in self.order:
            # 링별로 나뉜 우회유로 카드가 있던 위치를 찾는다.
            if kind == "bypass_path" and n in split_paths:
                # 그 위치에 원래 카드 대신 새 간극들의 순서를 넣는다.
                resolved.order.extend((kind, key) for key in split_paths[n])
                # 이미 대체한 간극 카드를 아래에서 다시 넣지 않는다.
                continue
            # 원래 두 연료 채널 중 어느 하나가 등장한 위치인지 확인한다.
            if kind == "channel" and n in parents:
                # 평균 채널 위치를 새 링들을 넣을 대표 위치로 쓴다.
                if n == average:
                    # 중앙 반사체에서 바깥쪽 순서로 새 연료 채널을 등록한다.
                    resolved.order.extend(("channel", r) for r in rings)
                # 두 원래 연료 채널은 새 목록에서 제외한다.
                continue
            # 접합부라면 양끝 번호도 새 채널에 맞게 바꿔야 한다.
            if kind == "junction":
                # 원래 접합부의 끝점과 손실 자료를 읽는다.
                c = self.cards[kind][n]
                # Map each endpoint ID to its field name, either from or to.
                sides = {node_id(c[side]): side for side in ("from", "to")}
                # 고온 유로 접합은 평균 유로 쪽과 같음을 앞에서 확인했다.
                if hot in sides:
                    # 같은 접합을 두 벌 만들지 않도록 이 카드를 건너뛴다.
                    continue
                # 평균 유로의 접합을 각 새 링에 하나씩 만들어 준다.
                if average in sides:
                    # 같은 플레넘에 연결될 모든 연료 링을 순서대로 돈다.
                    for r in rings:
                        # 원래 접합 이름과 링 번호를 조합해 새 접합을 식별한다.
                        name = f"{n}.{r}"
                        # 평균 유로 쪽 끝점만 새 링 번호로 바꾸고 나머지 조건은 가져온다.
                        resolved.cards[kind][name] = {**c, sides[average]: float(r)}
                        # Add the new ring junction to the deck order so it is included when the flow network is built.
                        resolved.order.append((kind, name))
                    # 링별 접합을 모두 만들었으므로 원본 접합은 제외한다.
                    continue
                # 연료 링과 무관한 접합은 원래 두 끝점을 유지한다.
                resolved.cards[kind][n] = c
            # 그 밖의 카드도 기존 순서대로 새 덱에 포함한다.
            resolved.order.append((kind, n))
        # 채널·우회유로·접합부·손실 참조를 함께 바꾼 덱을 반환한다.
        return resolved

    def case(self, name, parents=()):
        # 시나리오 카드와 모델 검증 카드를 각각 이름으로 찾을 수 있게 가져온다.
        cases, checks = self.cards["case"], self.cards["check"]
        # 이름 형식이 맞고 둘 중 한 종류에 등록돼 있는지 확인한다.
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name) or (name not in cases and name not in checks):
            # 조회할 수 없는 이름이면 덱에서 선택할 수 있는 이름을 함께 표시한다.
            raise ValueError(f"Unknown case or check {name!r}. Available: {', '.join((*cases, *checks))}")
        # 현재 이름이 이미 거쳐 온 부모 목록에 있는지 살핀다.
        if name in parents:
            # 같은 카드를 다시 만나면 상속이 순환하므로 계산을 중단한다.
            raise ValueError(f"Circular case inheritance at {name}")
        # 선택한 카드의 필드를 복사해 원본을 보존한다.
        fields = (cases if name in cases else checks)[name].copy()
        # 부모 이름을 따로 꺼내 실제 모델 설정과 구분한다.
        parent = fields.pop("extends", None)
        # 공통 모델을 쓰는 시나리오에는 사건·실행 설정만 덮어쓸 수 있다.
        if self.cards["model"] and name in cases:
            # 이번 카드에서 허용된 사건·실행 필드를 빼고 남는 필드를 찾는다.
            overrides = fields.keys() - EVENT_FIELDS - RUN_FIELDS
            # 허용 범위를 벗어난 필드가 있거나 모델 검증 카드를 부모로 삼았는지 검사한다.
            if overrides or parent in checks:
                # 이 경우 모델이나 장치를 바꾸는 설정은 check 카드에서 지정하도록 오류를 낸다.
                raise ValueError(f"{name}: equipment and model changes belong in a check: {sorted(overrides) or parent}")
        # 부모를 지정했으면 그 부모의 설정부터 완성한다.
        if parent:
            # 이전 형식의 통합 덱은 상위 사례에서 조건을 이어받을 수 있다.
            base = self.case(parent, (*parents, name))
        # 상속할 부모가 없으면 공통 모델에서 시작한다.
        else:
            # 공통 모델 카드가 있는 덱은 그 필드를, 없는 덱은 빈 설정을 기초로 쓴다.
            base = self.one("model") if self.cards["model"] else {}
        # 부모 또는 공통 모델의 필드 위에 현재 카드의 필드를 덮어써 반환한다.
        return {**base, **fields}


def number(fields, key, *, default=None, minimum=0.0, strict=False):
    # 면적·시간 간격처럼 양수여야 하는 필드는 strict로 하한 자체를 제외한다.
    # 유량처럼 0이 가능한 필드는 하한을 포함한다.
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
    # grid_s는 시간 간격을 바꾸는 시각이고 dt_s는 그때부터 계산을 몇 초씩 진행할지 나타낸다.
    starts = tuple(np.atleast_1d(fields.get("grid_s", 0.0)))
    # 별도 지정이 없으면 0초부터 0.1초 간격으로 적분한다.
    steps = tuple(np.atleast_1d(fields.get("dt_s", 0.1)))
    if (starts[0] != 0 or len(starts) != len(steps) or not np.all(np.isfinite([starts, steps]))
            or any(a >= b for a, b in zip(starts, starts[1:])) or min(steps) <= 0):
        raise ValueError("grid_s must increase from zero with one positive dt_s per interval")
    return starts, steps


def grid_index(time, interval):
    """Return the integer tick on a uniform time grid."""
    if not isfinite(time) or not isfinite(interval) or interval <= 0 or time < 0:
        raise ValueError("Time must be nonnegative and the interval positive and finite")
    # 시각을 정수 스텝 번호로 환산한다.
    # 4 × spacing은 부동소수점 반올림을 허용하는 폭이며 단위는 초다.
    tick = round(time / interval)
    if (time > 0 and tick == 0) or abs(time - tick * interval) > 4 * np.spacing(max(time, interval)):
        raise ValueError(f"{time:g} s is off the {interval:g} s time grid")
    return tick

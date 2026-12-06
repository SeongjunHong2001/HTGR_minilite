"""Compare full-curve PCC runs and paired 10–60 h interventions on the benchmark grid."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .minilite.deck import Signal


def compare(root):
    def read(path):
        return json.loads(path.read_text(encoding="utf-8"))

    cases = {"nominal": "inl-proxy", "low": "extrapolated-decay", "psid": "deck",
             "low-window": "extrapolated-decay", "psid-window": "deck"}
    results, profiles = {}, {}
    base_summary = read(root / "nominal" / "summary.json")
    base_report = read(root / "nominal" / "benchmark.json")
    with np.load(root / "nominal" / "cell_history.npz") as archive:
        names = archive["names"]
        initial = archive["temperature_K"][0]
    rated = base_summary["initial"]["power_W"]
    dt = 30.
    time = np.arange(4*3600. + dt, 150*3600. + dt, dt)
    peak_keys = ("fuel_peak_C", "fuel_peak_h", "vessel_peak_C", "vessel_peak_h")
    for case, decay in cases.items():
        directory = root / case
        summary = read(directory / "summary.json")
        report = read(directory / "benchmark.json")
        if (report["decay"] != decay or report.get("decay_window_only", False) != case.endswith("-window")
                or not report["complete_transient"] or summary["duration_s"] != 150*3600.
                or summary["input"] != base_summary["input"] or summary["solver"] != base_summary["solver"]
                or summary["input"]["dt_s"][-1] != dt or summary["conservation"]["step_retries"] != 0
                or report["rated_structure_C"] != base_report["rated_structure_C"]):
            raise ValueError(f"{case}: incompatible scenario, grid, rated state, or duration")
        with np.load(directory / "cell_history.npz") as archive:
            np.testing.assert_array_equal(archive["names"], names)
            np.testing.assert_array_equal(archive["temperature_K"][0], initial)
        signal = Signal.read(report["shutdown_signal"])
        if any(t % dt for t in signal.times if time[0] <= t <= time[-1]):
            raise ValueError(f"{case}: an input knot subdivides the 30 s integration grid")
        power = np.array([rated * signal.at(t) for t in time])
        with (directory / "history.csv").open(encoding="utf-8", newline="") as stream:
            rows = [r for r in csv.DictReader(stream) if float(r["time_s"]) >= time[0]]
        saved = np.array([float(r["time_s"]) for r in rows])
        indices = np.searchsorted(time, saved)
        np.testing.assert_array_equal(time[indices], saved)
        np.testing.assert_allclose(power[indices], [float(r["power_W"]) for r in rows], rtol=1e-10, atol=1e-6)
        profiles[case] = power
        energy = {f"{a}_{b}h": float(power[(a*3600 < time) & (time <= b*3600)].sum()*dt/1e9)
                  for a, b in ((4,10), (10,26), (26,60), (10,60), (60,150))}
        checks = report["checks"]
        results[case] = dict(energy_GJ=energy, peak={k: checks[k]["value"] for k in peak_keys},
                             delta_from_INL={k: checks[k]["delta"] for k in peak_keys},
                             core_passed=checks["fuel_peak_C"]["passed"] and checks["fuel_peak_h"]["passed"],
                             primary_expansion_ready=report["primary_expansion_ready"],
                             rccs_decay_crossing_h=report["transient_diagnostics"]["interpolated_first_rccs_decay_crossing_h"])
    mask = (10*3600 < time) & (time <= 60*3600)
    for case in ("low", "psid"):
        np.testing.assert_allclose(profiles[case+"-window"], np.where(mask, profiles[case], profiles["nominal"]),
                                   rtol=1e-12)
    base = results["nominal"]
    for values in results.values():
        values["energy_delta_10_60_GJ"] = values["energy_GJ"]["10_60h"] - base["energy_GJ"]["10_60h"]
        values["peak_shift_from_nominal"] = {k: values["peak"][k] - base["peak"][k] for k in peak_keys}
        values["abs_INL_error_reduction_pct"] = {
            k: 100*(1 - abs(values["delta_from_INL"][k] / base["delta_from_INL"][k]))
            if base["delta_from_INL"][k] else None for k in peak_keys}
    output = dict(method="BDF1 right-endpoint source power times accepted 30 s steps, (start,end]",
                  reference=base_report["reference"], rated_rccs_MW=base_report["checks"]["rated_rccs_MW"],
                  cases=results)
    (root / "comparison.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    compare(parser.parse_args().root)

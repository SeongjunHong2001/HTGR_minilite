"""Reference values and acceptance criteria for the three-ring vessel-only S-core check."""


def s_core_assessment(summary, decay):
    # S-core의 최종 판정은 연료가 얼마나 뜨거웠는지와 언제 그 온도에 도달했는지 두 가지를 모두 본다.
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
        # tolerance는 이 프로젝트가 정한 벤치마크 허용편차다. 연료나 용기의 손상 한계와는 용도가 다르다.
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

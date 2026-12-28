"""Paired evaluation and selection. Only matching fixed scene and initial-state grids are comparable."""

import json
from statistics import median

from simulation.eval_gait_v3 import cases


def read_grid(path, holdout=False):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if [x["case"] for x in rows] != json.loads(json.dumps(list(cases(holdout)))):
        raise ValueError(f"Unexpected or incomplete evaluation grid: {path}")
    if len({x["model"] for x in rows}) != 1:
        raise ValueError("Mixed policies")
    return rows


def compare(base, candidate, holdout=False):
    pairs = list(zip(base, candidate, strict=True))
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("case", "xml", "mujoco")):
            raise ValueError("Evaluation inputs differ")
    flat = [(a, b) for a, b in pairs if not a["case"][3]]
    stairs = [(a, b) for a, b in pairs if a["case"][3] in (12, 16)]
    stop = [(a, b) for a, b in flat if a["case"][1] < 1 and "brake_m" in a]
    stand = [(a, b) for a, b in flat if a["case"][1] < 1 and a["case"][0] == "stand"]
    common = [(a, b) for a, b in stairs if all(r["success"] and r["hit_s"] is not None for r in (a, b))]

    def med(group, key):
        out = []
        for i in (0, 1):
            vals = [r[i][key] for r in group]
            out.append(None if any(v is None for v in vals) else median(vals))
        return out

    def count(group, key):
        return [sum(r[i][key] for r in group) for i in (0, 1)]

    drift, new = med(stop, "drift")
    slip, new_slip = med(stand, "slip")
    passed, now = count(stairs, "success")
    pitch = med(common, "peak_pitch_rate") if common else [None, None]
    pitch_ok = (
        len(common) >= (5 if holdout else 3)
        and pitch[0] > 0
        and pitch[1] <= pitch[0] * (0.85 if holdout else 0.90)
    )
    severe = any(b["fell"] and not a["fell"] for a, b in flat) or now < passed - 3
    benefit = (
        (drift is not None and new is not None and drift > 0 and new <= 0.85 * drift)
        or now >= passed + 2
        or (now >= passed and pitch_ok)
    )
    gates = {
        "drift": drift is not None and new is not None and drift > 0 and new <= 0.70 * drift,
        "slip": slip is not None and new_slip is not None and slip > 0 and new_slip <= 0.70 * slip,
        "pitch": pitch_ok,
        "flat": not severe,
    }
    for name in ("forward", "lateral", "turn"):
        group = [(a, b) for a, b in flat if a["case"][0] == name]
        v0, v1 = med(group, "axis_speed")
        severe |= v1 < 0.8 * v0
        old, err = med(group, "error")
        gates[name] = err <= old + 0.10
    for key, group in (
        ("speed", stop),
        ("yaw", stop),
        ("shear_p95", stand),
        ("drift", [(a, b) for a, b in flat if a["case"][0] == "push"]),
    ):
        old, val = med(group, key)
        gates["push" if key == "drift" else key] = old is not None and val is not None and val <= old
    for axle in (0, 1):
        old, val = [median(pair[i]["span_ptp"][axle] for pair in stand) for i in (0, 1)]
        gates[f"span{axle}"] = val <= old
    groups = {}
    for h in (12, 16, 20):
        for mu in (0.4, 0.6, 1.0):
            subset = [(a, b) for a, b in pairs if a["case"][3] == h and a["case"][1] == mu]
            if not subset:
                continue
            k = f"{h}cm_mu{mu}"
            stats = {field: count(subset, field) for field in ("success", "fell", "lateral_exit")}
            groups[k] = dict(n=len(subset), **stats)
            if h < 20:
                gates[k] = all(v[1] >= v[0] if f == "success" else v[1] <= v[0] for f, v in stats.items())
    return {
        "benefit": benefit,
        "severe": severe,
        "passes": [passed, now],
        "common": len(common),
        "pitch": pitch,
        "drift": [drift, new],
        "slip": [slip, new_slip],
        "groups": groups,
        "eligible": holdout and not severe and all(gates.values()),
        "gates": gates,
        "rank": [-now, new if new is not None else 1e9, new_slip if new_slip is not None else 1e9],
    }


def _v4_expected_cases(mode="dev"):
    from simulation.eval_gait_v4 import eval_cases

    return json.loads(json.dumps(list(eval_cases(mode))))


def read_v4_grid(path_or_rows, *, mode="dev", expected_map_mode="normal"):
    """Load and strictly validate a complete 255-case V4 evaluation grid."""
    if isinstance(path_or_rows, (str, bytes)) or hasattr(path_or_rows, "read_text"):
        from pathlib import Path

        path = Path(path_or_rows)
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        label = str(path)
    else:
        rows = list(path_or_rows)
        label = "<rows>"
    expected = _v4_expected_cases(mode)
    if [r.get("case") for r in rows] != expected:
        raise ValueError(f"Unexpected, duplicate, or incomplete V4 {mode} evaluation grid: {label}")
    models = {r.get("model") for r in rows}
    if len(models) != 1 or None in models:
        raise ValueError(f"Mixed or missing model digests in V4 grid: {label}")
    if any(not isinstance(r.get("blind"), bool) for r in rows):
        raise ValueError(f"Missing or non-boolean 'blind' role flag in V4 grid: {label}")
    if len({r["blind"] for r in rows}) != 1:
        raise ValueError(f"Mixed 'blind' role flags in V4 grid: {label}")
    if any(r.get("map_mode") != expected_map_mode for r in rows):
        raise ValueError(f"Unexpected map_mode in V4 grid (expected {expected_map_mode!r}): {label}")
    if len({r.get("checkpoint_iter") for r in rows}) != 1:
        raise ValueError(f"Mixed checkpoint_iter values in V4 grid: {label}")
    eval_modes = {r.get("eval_mode") for r in rows if "eval_mode" in r and r["eval_mode"] is not None}
    if eval_modes and eval_modes != {mode}:
        raise ValueError(f"eval_mode mismatch in V4 grid (expected {mode!r}, got {eval_modes}): {label}")
    return rows


def summarize_v4(rows):
    """Aggregate V4 dev/sealed rows by direction, stair height, outcome and retreat P90."""
    import numpy as np

    out = {"total": len(rows), "groups": {}}
    for direction in ("fwd", "rev"):
        for h in (12, 16, 20):
            subset = [r for r in rows if r["case"][1] == direction and r["case"][4] == h]
            if not subset:
                continue
            outcomes = {}
            for r in subset:
                outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
            retreats = [r["retreat_ptv_m"] for r in subset if r.get("geom_window_complete") and r.get("retreat_ptv_m") is not None]
            out["groups"][f"{direction}_{h}cm"] = {
                "n": len(subset),
                "success": sum(bool(r["success"]) for r in subset),
                "fell": sum(bool(r["fell"]) for r in subset),
                "lateral_exit": sum(bool(r["lateral_exit"]) for r in subset),
                "contactless_pass": outcomes.get("contactless_pass", 0),
                "outcomes": outcomes,
                "retreat_p90_m": float(np.percentile(retreats, 90)) if retreats else None,
            }
    stop = [r for r in rows if r["case"][4] == 0 and r["case"][2] < 1 and "brake_m" in r]
    lat = [r for r in rows if r["case"][4] == 0 and r["case"][0] == "lateral"]
    out["low_mu_drift_median"] = median(r["drift"] for r in stop) if stop else None
    out["lateral_error_median"] = median(r["error"] for r in lat) if lat else None
    return out


def compare_v4_pair(blind_rows, perceptive_rows, *, mode="dev", require_same_step=True):
    """Compare Group A (blind) vs Group B (perceptive) per consensus §4.2 & §8.3."""
    import numpy as np

    a_rows = read_v4_grid(blind_rows, mode=mode, expected_map_mode="normal")
    b_rows = read_v4_grid(perceptive_rows, mode=mode, expected_map_mode="normal")
    if a_rows[0]["blind"] is not True:
        raise ValueError("Group A rows must have blind=True")
    if b_rows[0]["blind"] is not False:
        raise ValueError("Group B rows must have blind=False")
    iter_a = a_rows[0].get("checkpoint_iter")
    iter_b = b_rows[0].get("checkpoint_iter")
    if require_same_step and (iter_a is None or iter_b is None or iter_a != iter_b):
        raise ValueError(f"Same-step comparison requires matching non-null checkpoint_iter, got {iter_a!r} vs {iter_b!r}")

    pairs = list(zip(a_rows, b_rows, strict=True))
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("case", "xml", "mujoco")):
            raise ValueError("Paired V4 evaluation inputs differ")
    s20_a = sum(bool(a["success"]) for a, _ in pairs if a["case"][4] == 20)
    s20_b = sum(bool(b["success"]) for _, b in pairs if b["case"][4] == 20)
    f20_a = sum(bool(a["fell"]) for a, _ in pairs if a["case"][4] == 20)
    f20_b = sum(bool(b["fell"]) for _, b in pairs if b["case"][4] == 20)
    cl_a = sum(a.get("outcome") == "contactless_pass" for a, _ in pairs if a["case"][4] in (12, 16, 20))
    cl_b = sum(b.get("outcome") == "contactless_pass" for _, b in pairs if b["case"][4] in (12, 16, 20))
    common_geom = [
        (a, b)
        for a, b in pairs
        if a["case"][4] in (12, 16, 20)
        and a["success"]
        and b["success"]
        and a.get("geom_window_complete")
        and b.get("geom_window_complete")
        and a.get("retreat_ptv_m") is not None
        and b.get("retreat_ptv_m") is not None
    ]
    p90_a = float(np.percentile([a["retreat_ptv_m"] for a, _ in common_geom], 90)) if common_geom else None
    p90_b = float(np.percentile([b["retreat_ptv_m"] for _, b in common_geom], 90)) if common_geom else None
    tot_a = sum(bool(a["success"]) for a, _ in pairs if a["case"][4] in (12, 16, 20))
    tot_b = sum(bool(b["success"]) for _, b in pairs if b["case"][4] in (12, 16, 20))
    gain_20 = (s20_b - s20_a >= 3) and (f20_b <= f20_a)
    gain_retreat = (
        len(common_geom) >= 20
        and p90_a is not None
        and p90_a >= 0.01
        and p90_b <= 0.80 * p90_a
        and tot_b >= tot_a
    )
    return {
        "mode": mode,
        "require_same_step": require_same_step,
        "checkpoint_iters": [iter_a, iter_b],
        "passes_20cm": [s20_a, s20_b],
        "falls_20cm": [f20_a, f20_b],
        "total_stair_passes": [tot_a, tot_b],
        "contactless_passes": [cl_a, cl_b],
        "common_geom_n": len(common_geom),
        "retreat_p90_m": [p90_a, p90_b],
        "gain_20cm": gain_20,
        "gain_retreat": gain_retreat,
        "perception_gain": bool(gain_20 or gain_retreat),
    }


def check_v4_retention(perceptive_rows, baseline_9000_rows, *, mode="dev"):
    """Verify V4 candidate retains frozen V3.1 model_9000 baseline capabilities (§4.2)."""
    cand_rows = read_v4_grid(perceptive_rows, mode=mode, expected_map_mode="normal")
    base_rows = read_v4_grid(baseline_9000_rows, mode=mode, expected_map_mode="normal")
    cand = summarize_v4(cand_rows)
    base = summarize_v4(base_rows)
    cg = cand["groups"]
    fwd_12 = cg["fwd_12cm"]
    fwd_16 = cg["fwd_16cm"]
    rev_12 = cg["rev_12cm"]
    rev_16 = cg["rev_16cm"]
    c_drift = cand["low_mu_drift_median"]
    b_drift = base["low_mu_drift_median"]
    c_lat = cand["lateral_error_median"]
    b_lat = base["lateral_error_median"]
    gates = {
        "fwd_12_16": (fwd_12["success"] + fwd_16["success"]) >= 59,
        "fwd_falls": (fwd_12["fell"] + fwd_16["fell"]) == 0,
        "fwd_exits": (fwd_12["lateral_exit"] + fwd_16["lateral_exit"]) == 0,
        "rev_12": rev_12["success"] >= 20,
        "rev_16": rev_16["success"] >= 8,
        "low_mu_drift": c_drift is not None and b_drift is not None and c_drift <= b_drift,
        "lateral_error": c_lat is not None and b_lat is not None and c_lat <= b_lat,
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "candidate": cand,
        "baseline": base,
    }


def rank_v4_dev(rows, it, *, mode="dev"):
    """Deterministic dev checkpoint ranking tuple (lower is better)."""
    validated = read_v4_grid(rows, mode=mode, expected_map_mode="normal")
    s = summarize_v4(validated)
    g = s["groups"]
    fwd_12_16 = g["fwd_12cm"]["success"] + g["fwd_16cm"]["success"]
    fwd_bad = (g["fwd_12cm"]["fell"] + g["fwd_16cm"]["fell"]) + (
        g["fwd_12cm"]["lateral_exit"] + g["fwd_16cm"]["lateral_exit"]
    )
    rev_12_16 = g["rev_12cm"]["success"] + g["rev_16cm"]["success"]
    total_20 = g["fwd_20cm"]["success"] + g["rev_20cm"]["success"]
    drift = s["low_mu_drift_median"] if s["low_mu_drift_median"] is not None else 1e9
    return (-fwd_12_16, fwd_bad, -rev_12_16, -total_20, float(drift), int(it))

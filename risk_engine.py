"""Engineering condition, consequence, deterioration, urgency, overrides, priority."""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg
from feature_engine import scaled_100


def _wmean(parts: dict[str, pd.Series], weights: dict[str, float], index) -> pd.Series:
    num = pd.Series(0.0, index=index)
    den = pd.Series(0.0, index=index)
    any_val = pd.Series(False, index=index)
    for name, series in parts.items():
        if series is None:
            continue
        s = pd.to_numeric(series, errors="coerce").reindex(index)
        w = float(weights[name])
        ok = s.notna()
        num = num + s.fillna(0.0) * w * ok.astype(float)
        den = den + w * ok.astype(float)
        any_val = any_val | ok
    out = num / den.replace(0.0, np.nan)
    return out.where(any_val)


def _clip(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").clip(0.0, 100.0)


def _col(df: pd.DataFrame, name: str) -> pd.Series:
    if name in df.columns:
        return pd.to_numeric(df[name], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def engineering_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    idx = d.index

    load_pct = scaled_100(_col(d, "peak_load_pct"), cfg.LOAD_PCT_START, cfg.LOAD_PCT_SEVERE)
    hours = scaled_100(
        _col(d, "hours_above_nameplate_30d"), 0.0, cfg.HOURS_ABOVE_NAMEPLATE_SEVERE
    )
    d["load_stress"] = _clip(_wmean({"a": load_pct, "b": hours}, {"a": 0.65, "b": 0.35}, idx))

    oil = scaled_100(_col(d, "oil_temperature_c"), cfg.OIL_TEMP_START_C, cfg.OIL_TEMP_SEVERE_C)
    wind = scaled_100(
        _col(d, "winding_temperature_c"),
        cfg.OIL_TEMP_START_C + 5.0,
        cfg.OIL_TEMP_SEVERE_C + 10.0,
    )
    d["thermal_stress"] = _clip(_wmean({"a": oil, "b": wind}, {"a": 0.7, "b": 0.3}, idx))

    fail_3y = scaled_100(_col(d, "failure_count_3y"), 0.0, cfg.FAILURE_COUNT_3Y_SEVERE)
    fail_90 = scaled_100(_col(d, "failure_count_90d"), 0.0, cfg.FAILURE_90D_SEVERE)
    recency = scaled_100(
        _col(d, "days_since_last_failure"),
        cfg.RECENT_FAILURE_DAYS,
        cfg.OLD_FAILURE_DAYS,
        invert=True,
    )
    has_fail = _col(d, "failure_count_3y").fillna(0) > 0
    recency = recency.where(has_fail, 0.0)
    recency = recency.where(_col(d, "failure_count_3y").notna(), np.nan)
    d["failure_history"] = _clip(
        _wmean({"a": fail_3y, "b": fail_90, "c": recency}, {"a": 0.45, "b": 0.35, "c": 0.20}, idx)
    )

    out_1y = scaled_100(_col(d, "outage_count_1y"), 0.0, cfg.OUTAGE_1Y_SEVERE)
    out_90 = scaled_100(_col(d, "outage_count_90d"), 0.0, cfg.OUTAGE_90D_SEVERE)
    d["outage_history"] = _clip(_wmean({"a": out_1y, "b": out_90}, {"a": 0.65, "b": 0.35}, idx))
    d["reliability_history"] = _clip(
        _wmean(
            {"f": d["failure_history"], "o": d["outage_history"]},
            {"f": cfg.FAILURE_SHARE_IN_RELIABILITY, "o": cfg.OUTAGE_SHARE_IN_RELIABILITY},
            idx,
        )
    )

    d["age_degradation"] = _clip(
        scaled_100(_col(d, "asset_age_years"), cfg.AGE_START_YEARS, cfg.AGE_SEVERE_YEARS)
    )

    overdue = scaled_100(
        _col(d, "maintenance_overdue_days"), 0.0, cfg.MAINT_OVERDUE_SEVERE_DAYS
    )
    overdue = overdue.where(_col(d, "maintenance_overdue_days") > 0, 0.0)
    overdue = overdue.where(_col(d, "maintenance_overdue_days").notna(), np.nan)
    last_m = scaled_100(
        _col(d, "last_maintenance_days_ago"), 180.0, cfg.LAST_MAINT_SEVERE_DAYS
    )
    d["maintenance_score"] = _clip(_wmean({"a": overdue, "b": last_m}, {"a": 0.6, "b": 0.4}, idx))

    d["power_quality"] = _clip(
        scaled_100(
            _col(d, "voltage_deviation_pct"),
            cfg.VOLTAGE_DEV_START_PCT,
            cfg.VOLTAGE_DEV_SEVERE_PCT,
        )
    )

    dga = scaled_100(_col(d, "dga_tdcg_ppm"), cfg.DGA_TDCG_START_PPM, cfg.DGA_TDCG_SEVERE_PPM)
    moist = scaled_100(
        _col(d, "oil_moisture_ppm"), cfg.MOISTURE_START_PPM, cfg.MOISTURE_SEVERE_PPM
    )
    d["condition_monitoring"] = _clip(_wmean({"a": dga, "b": moist}, {"a": 0.65, "b": 0.35}, idx))

    d["engineering_condition_score"] = _clip(
        _wmean(
            {
                "load_stress": d["load_stress"],
                "thermal_stress": d["thermal_stress"],
                "reliability_history": d["reliability_history"],
                "age_degradation": d["age_degradation"],
                "maintenance": d["maintenance_score"],
                "power_quality": d["power_quality"],
                "condition_monitoring": d["condition_monitoring"],
            },
            cfg.ENGINEERING_WEIGHTS,
            idx,
        )
    ).round(1)

    for col in (
        "load_stress",
        "thermal_stress",
        "failure_history",
        "outage_history",
        "reliability_history",
        "age_degradation",
        "maintenance_score",
        "power_quality",
        "condition_monitoring",
    ):
        d[col] = _clip(d[col]).round(1)
    return d


def consequence_score(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    idx = d.index
    cons = scaled_100(_col(d, "connected_consumers"), 0.0, cfg.CONSUMERS_SEVERE)
    crit = scaled_100(_col(d, "critical_consumers"), 0.0, cfg.CRITICAL_CONSUMERS_SEVERE)
    ess = pd.to_numeric(_col(d, "essential_service"), errors="coerce") * 100.0
    cap = scaled_100(_col(d, "rated_capacity_kva"), 25.0, cfg.CAPACITY_SEVERE_KVA)
    feed = scaled_100(_col(d, "feeder_importance"), 1.0, cfg.FEEDER_IMPORTANCE_SEVERE)
    ss = scaled_100(_col(d, "substation_importance"), 1.0, cfg.SS_IMPORTANCE_SEVERE)

    d["consequence_connected"] = _clip(cons).round(1)
    d["consequence_critical"] = _clip(crit).round(1)
    d["consequence_essential"] = _clip(ess).round(1)
    d["consequence_capacity"] = _clip(cap).round(1)
    d["consequence_feeder"] = _clip(feed).round(1)
    d["consequence_substation"] = _clip(ss).round(1)
    d["consequence_score"] = _clip(
        _wmean(
            {
                "connected_consumers": cons,
                "critical_consumers": crit,
                "essential_service": ess,
                "capacity": cap,
                "feeder_importance": feed,
                "substation_importance": ss,
            },
            cfg.CONSEQUENCE_WEIGHTS,
            idx,
        )
    ).round(1)
    return d


def _trend_score(
    slope: pd.Series,
    delta: pd.Series | None,
    severe_slope: float,
) -> pd.Series:
    """Convert deterioration slope/recent-change signals to 0-100.

    A positive trend means deterioration is increasing, so it receives a
    higher score.  Some historical features (currently DGA) expose only a
    slope and not a recent-delta feature.  In that case we score the slope
    alone instead of accidentally feeding the slope in twice.
    """
    s = scaled_100(slope, -abs(severe_slope), abs(severe_slope))
    parts = [s]

    if delta is not None:
        dd = scaled_100(
            delta,
            -abs(severe_slope) * 6.0,
            abs(severe_slope) * 6.0,
        )
        parts.append(dd)

    return _clip(pd.concat(parts, axis=1).mean(axis=1, skipna=True))


def deterioration_score(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    idx = d.index
    load_t = _trend_score(_col(d, "load_slope"), _col(d, "load_recent_delta"), 1.2)
    oil_t = _trend_score(_col(d, "oil_slope"), _col(d, "oil_recent_delta"), 0.8)
    # feature_engine currently provides DGA slope but no DGA recent-delta.
    # Score that slope once; do NOT pass the same slope as both slope and delta.
    dga_t = _trend_score(_col(d, "dga_slope"), None, 8.0)
    thermal_t = _wmean(
        {"oil": oil_t, "dga": dga_t},
        {"oil": 0.7, "dga": 0.3},
        idx,
    )

    has_hist = pd.to_numeric(_col(d, "history_months"), errors="coerce").fillna(0) >= 4
    fail_delta = _col(d, "failure_events_recent_half").fillna(0) - _col(
        d, "failure_events_early_half"
    ).fillna(0)
    out_delta = _col(d, "outage_events_recent_half").fillna(0) - _col(
        d, "outage_events_early_half"
    ).fillna(0)
    fail_t = scaled_100(fail_delta, -1.0, 3.0).where(has_hist, np.nan)
    out_t = scaled_100(out_delta, -2.0, 5.0).where(has_hist, np.nan)
    maint_t = scaled_100(_col(d, "maint_slope"), -2.0, 6.0)

    d["deterioration_load"] = load_t.round(1)
    d["deterioration_thermal"] = _clip(thermal_t).round(1)
    d["deterioration_failure"] = _clip(fail_t).round(1)
    d["deterioration_outage"] = _clip(out_t).round(1)
    d["deterioration_maintenance"] = _clip(maint_t).round(1)
    d["deterioration_score"] = _clip(
        _wmean(
            {
                "load_trend": load_t,
                "failure_trend": fail_t,
                "outage_trend": out_t,
                "thermal_trend": thermal_t,
                "maintenance_trend": maint_t,
            },
            cfg.DETERIORATION_WEIGHTS,
            idx,
        )
    ).round(1)

    score = d["deterioration_score"]
    label = np.full(len(d), "UNKNOWN", dtype=object)
    known = score.notna().to_numpy()
    val = score.fillna(-1).to_numpy()
    label[known & (val <= cfg.DET_IMPROVING_MAX)] = "IMPROVING"
    label[known & (val > cfg.DET_IMPROVING_MAX) & (val <= cfg.DET_STABLE_MAX)] = "STABLE"
    label[known & (val > cfg.DET_STABLE_MAX) & (val <= cfg.DET_DETERIORATING_MAX)] = (
        "DETERIORATING"
    )
    label[known & (val > cfg.DET_DETERIORATING_MAX)] = "RAPIDLY DETERIORATING"
    d["deterioration_class"] = label
    return d


def urgency_score(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    idx = d.index
    recent_f = scaled_100(_col(d, "failure_count_90d"), 0.0, cfg.FAILURE_90D_SEVERE)
    overload = scaled_100(
        _col(d, "peak_load_pct"), 110.0, cfg.OVERRIDE_SUSTAINED_OVERLOAD_PCT
    )
    overdue = scaled_100(
        _col(d, "maintenance_overdue_days"), 0.0, cfg.MAINT_OVERDUE_SEVERE_DAYS
    )
    overdue = overdue.where(_col(d, "maintenance_overdue_days") > 0, 0.0)
    overdue = overdue.where(_col(d, "maintenance_overdue_days").notna(), np.nan)
    d["urgency_score"] = _clip(
        _wmean(
            {
                "recent_failures": recent_f,
                "overload": overload,
                "maintenance_overdue": overdue,
                "deterioration": _col(d, "deterioration_score"),
            },
            cfg.URGENCY_WEIGHTS,
            idx,
        )
    ).round(1)
    return d


def safety_overrides(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    reasons = [[] for _ in range(len(d))]

    def add(mask: pd.Series, text: str) -> None:
        for i in np.flatnonzero(mask.fillna(False).to_numpy()):
            reasons[int(i)].append(text)

    load = _col(d, "peak_load_pct")
    hours = _col(d, "hours_above_nameplate_30d")
    add(
        (load >= cfg.OVERRIDE_SUSTAINED_OVERLOAD_PCT)
        & (hours.fillna(0) >= cfg.OVERRIDE_SUSTAINED_OVERLOAD_HOURS),
        f"sustained overload ≥{cfg.OVERRIDE_SUSTAINED_OVERLOAD_PCT:.0f}% "
        f"for ≥{cfg.OVERRIDE_SUSTAINED_OVERLOAD_HOURS:.0f}h / 30d",
    )
    add(
        _col(d, "failure_count_90d") >= cfg.OVERRIDE_RECENT_FAILURES_90D,
        f"≥{cfg.OVERRIDE_RECENT_FAILURES_90D} failures in 90 days",
    )
    add(
        _col(d, "oil_temperature_c") >= cfg.OVERRIDE_OIL_TEMP_C,
        f"oil temperature ≥{cfg.OVERRIDE_OIL_TEMP_C:.0f}°C",
    )
    add(
        _col(d, "dga_tdcg_ppm") >= cfg.OVERRIDE_DGA_TDCG_PPM,
        f"DGA TDCG ≥{cfg.OVERRIDE_DGA_TDCG_PPM:.0f} ppm",
    )
    add(
        _col(d, "oil_moisture_ppm") >= cfg.OVERRIDE_MOISTURE_PPM,
        f"oil moisture ≥{cfg.OVERRIDE_MOISTURE_PPM:.0f} ppm",
    )
    essential = _col(d, "essential_service").fillna(0) >= 1
    crit = _col(d, "critical_consumers").fillna(0) >= 1
    severe = _col(d, "engineering_condition_score") >= cfg.OVERRIDE_CRITICAL_CONDITION_MIN
    add((essential | crit) & severe, "critical/essential service with severe engineering condition")

    d["safety_override_reasons"] = ["; ".join(r) if r else "" for r in reasons]
    d["safety_override"] = d["safety_override_reasons"].ne("")
    return d


def inspection_effort_hours(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    hours = np.full(len(d), cfg.BASE_INSPECTION_HOURS, dtype=float)
    cap = _col(d, "rated_capacity_kva")
    hours = hours + np.where(
        cap.fillna(0) >= cfg.LARGE_KVA_THRESHOLD, cfg.EXTRA_HOURS_LARGE_KVA, 0.0
    )
    has_cm = _col(d, "dga_tdcg_ppm").notna() | _col(d, "oil_moisture_ppm").notna()
    hours = hours + np.where(has_cm.to_numpy(), cfg.EXTRA_HOURS_CONDITION_TEST, 0.0)
    crit = _col(d, "critical_consumers").fillna(0) >= 1
    ess = _col(d, "essential_service").fillna(0) >= 1
    hours = hours + np.where((crit | ess).to_numpy(), cfg.EXTRA_HOURS_CRITICAL, 0.0)
    d["inspection_effort_hours"] = np.clip(
        hours, cfg.MIN_INSPECTION_HOURS, cfg.MAX_INSPECTION_HOURS
    ).round(2)
    return d


def priority_score(df: pd.DataFrame) -> pd.DataFrame:
    """Maintenance decision priority. Not a 55/45 blend of rule and ML."""
    d = df.copy()
    idx = d.index
    conf = (
        d["data_confidence"] if "data_confidence" in d.columns else pd.Series("LOW", index=idx)
    )
    scale = pd.Series(1.0, index=idx)
    scale = scale.mask(conf.eq("MEDIUM"), 0.70)
    scale = scale.mask(conf.eq("LOW"), cfg.LOW_CONFIDENCE_MODEL_SCALE)
    model = _col(d, "model_score") * scale

    d["priority_score"] = _clip(
        _wmean(
            {
                "engineering_condition": _col(d, "engineering_condition_score"),
                "model_score": model,
                "consequence": _col(d, "consequence_score"),
                "urgency": _col(d, "urgency_score"),
                "deterioration": _col(d, "deterioration_score"),
            },
            cfg.PRIORITY_WEIGHTS,
            idx,
        )
    )
    override = d["safety_override"].fillna(False) if "safety_override" in d.columns else False
    d.loc[override, "priority_score"] = np.maximum(
        d.loc[override, "priority_score"].fillna(0.0),
        cfg.OVERRIDE_PRIORITY_FLOOR,
    )
    d["priority_score"] = _clip(d["priority_score"]).round(1)
    return d


def score_assets(df: pd.DataFrame) -> pd.DataFrame:
    d = engineering_dimensions(df)
    d = consequence_score(d)
    d = deterioration_score(d)
    d = urgency_score(d)
    d = safety_overrides(d)
    d = inspection_effort_hours(d)
    d = priority_score(d)
    return d

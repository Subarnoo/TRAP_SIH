"""Input validation and data-confidence. Missing values stay missing."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

import config as cfg
#  added indentifier for fields that directly affect downstream engineering/risk scoring.
REQUIRED_SCORING_FIELDS = list(cfg.IMPORTANT_CONDITION_FIELDS)

def _as_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, errors="coerce", utc=True)


def validate_frame(df: pd.DataFrame, as_of: datetime | None = None) -> pd.DataFrame:
    if df is None or len(df) == 0:
        out = pd.DataFrame()
        out.attrs["global_issues"] = ["No transformer rows provided."]
        return out

    d = df.copy()
    as_of = as_of or datetime.now(timezone.utc)
    if as_of.tzinfo is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    global_issues: list[str] = []
    n = len(d)
    issues = [[] for _ in range(n)]

    if cfg.ID_COL not in d.columns:#handles missing fields
        d[cfg.ID_COL] = [f"UNKNOWN-{i}" for i in range(n)]
        global_issues.append(
            f"Missing {cfg.ID_COL}; temporary IDs assigned for display only."
        )

    missing_required_columns = [
        col for col in REQUIRED_SCORING_FIELDS
        if col not in d.columns
    ]

    if missing_required_columns:
        global_issues.append(
            "Missing required scoring fields: "
            + ", ".join(missing_required_columns)
        )

    d[cfg.ID_COL] = d[cfg.ID_COL].astype(str).str.strip()
    blank = d[cfg.ID_COL].isin(["", "nan", "None"])
    if blank.any():
        d.loc[blank, cfg.ID_COL] = [f"UNKNOWN-{i}" for i in d.index[blank]]
        global_issues.append("Blank transformer IDs replaced with UNKNOWN-* (not usable as keys).")

    dup = d[cfg.ID_COL].duplicated(keep=False)
    d["duplicate_id"] = dup
    if dup.any():
        global_issues.append(
            f"{int(d.loc[dup, cfg.ID_COL].nunique())} transformer ID(s) are duplicated "
            "and will be excluded from ranking."
        )

    for col, (lo, hi) in cfg.FIELD_RANGES.items():
        if col not in d.columns:
            continue
        d[col] = pd.to_numeric(d[col], errors="coerce")
        oor = d[col].notna() & ((d[col] < lo) | (d[col] > hi))
        for i in np.flatnonzero(oor.to_numpy()):
            issues[int(i)].append(f"{col} out of range [{lo}, {hi}]")
        d.loc[oor, col] = np.nan

    if "asset_age_years" in d.columns:
        bad_age = d["asset_age_years"].notna() & (d["asset_age_years"] > cfg.IMPOSSIBLE_AGE_YEARS)
        for i in np.flatnonzero(bad_age.to_numpy()):
            issues[int(i)].append("impossible asset age")
        d.loc[bad_age, "asset_age_years"] = np.nan

    if "critical_consumers" in d.columns and "connected_consumers" in d.columns:
        both = d["critical_consumers"].notna() & d["connected_consumers"].notna()
        worse = both & (d["critical_consumers"] > d["connected_consumers"])
        for i in np.flatnonzero(worse.to_numpy()):
            issues[int(i)].append("critical_consumers exceeds connected_consumers")
        d.loc[worse, "critical_consumers"] = np.nan

    for col in cfg.GEO_FIELDS:
        if col not in d.columns:
            d[col] = np.nan
        else:
            d[col] = pd.to_numeric(d[col], errors="coerce")
    d["missing_coordinates"] = d["latitude"].isna() | d["longitude"].isna()

    if "last_observation_date" in d.columns:#added a check for last_observation_date
        d["last_observation_date"] = _as_utc(d["last_observation_date"])

        as_of_ts = pd.Timestamp(as_of)#made the field timezone safe like utc vs utc
        if as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.tz_localize("UTC")
        else:
            as_of_ts = as_of_ts.tz_convert("UTC")

        future_date = (
            d["last_observation_date"].notna()
            & (d["last_observation_date"] > as_of_ts)
        )

        for i in np.flatnonzero(future_date.to_numpy()):
            issues[int(i)].append("last observation date is in the future")

        d.loc[future_date, "last_observation_date"] = pd.NaT


    d["validation_issues"] = ["; ".join(x) if x else "" for x in issues]
    d["has_invalid_values"] = d["validation_issues"].ne("")
    d.attrs["global_issues"] = global_issues
    d.attrs["as_of"] = as_of
    return d


def _category_ok(row: pd.Series, fields: list[str]) -> bool:
    return any(pd.notna(row.get(f)) for f in fields)


def score_confidence(df: pd.DataFrame, as_of: datetime | None = None) -> pd.DataFrame:
    d = df.copy()
    as_of = as_of or d.attrs.get("as_of") or datetime.now(timezone.utc)
    if getattr(as_of, "tzinfo", None) is None:
        as_of = as_of.replace(tzinfo=timezone.utc)

    tracked = list(
        dict.fromkeys(
            cfg.IMPORTANT_CONDITION_FIELDS
            + cfg.CONSEQUENCE_FIELDS
            + cfg.GEO_FIELDS
            + ["hours_above_nameplate_30d", "oil_temperature_c", "dga_tdcg_ppm"]
        )
    )

    completeness, recency_days, recency_s = [], [], []
    cats, n_cats, miss_imp, conf, notes = [], [], [], [], []

    for _, row in d.iterrows():
        present = 0
        missing = []
        for col in tracked:
            if col in d.columns and pd.notna(row.get(col)):
                present += 1
            elif col in cfg.IMPORTANT_CONDITION_FIELDS:
                missing.append(col)
        total = len(tracked)
        comp = present / total if total else 0.0
        completeness.append(round(comp, 3))
        miss_imp.append(", ".join(missing))

        if "last_observation_date" in d.columns and pd.notna(row.get("last_observation_date")):
            ts = pd.Timestamp(row["last_observation_date"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            age = int((pd.Timestamp(as_of) - ts).days)# negative age calculation recitified

            if age < 0:
                age = np.nan

            recency_days.append(age)

            if pd.isna(age):
                recency_s.append(0.45)
            elif age <= cfg.RECENCY_HIGH_DAYS:
                recency_s.append(1.0)
            elif age <= cfg.RECENCY_MEDIUM_DAYS:
                recency_s.append(0.6)
            else:
                recency_s.append(0.25)
        else:
            recency_days.append(np.nan)
            recency_s.append(0.45)

        present_cats = [
            name for name, fields in cfg.EVIDENCE_CATEGORIES.items() if _category_ok(row, fields)
        ]
        cats.append("|".join(present_cats))
        n_cats.append(len(present_cats))

        rec = recency_s[-1]
        dup = bool(row.get("duplicate_id", False))
        if (
            comp >= cfg.COMPLETENESS_HIGH
            and rec >= 0.6
            and len(present_cats) >= cfg.MIN_EVIDENCE_CATEGORIES_HIGH
            and not missing
            and not dup
        ):
            level = "HIGH"
        elif (
            comp >= cfg.COMPLETENESS_MEDIUM
            and len(present_cats) >= cfg.MIN_EVIDENCE_CATEGORIES_MEDIUM
            and not dup
        ):
            level = "MEDIUM"
        else:
            level = "LOW"

        bits = []
        if missing:
            bits.append("missing important fields: " + ", ".join(missing))
        if row.get("missing_coordinates", False):
            bits.append("coordinates missing; proximity grouping disabled")
        if dup:
            bits.append("duplicate ID; excluded from ranking")
            level = "LOW"
        if pd.isna(row.get("last_observation_date")):
            bits.append("no observation date; recency uncertain")
        notes.append("; ".join(bits))
        conf.append(level)

    d["completeness"] = completeness
    d["recency_days"] = recency_days
    d["recency_score"] = recency_s
    d["evidence_categories"] = cats
    d["evidence_category_count"] = n_cats
    d["missing_important_fields"] = miss_imp

    # Tells code if missing data affects score
    d["downstream_scoring_impact"] = d["missing_important_fields"].ne("")
    d["data_confidence"] = conf
    d["confidence_notes"] = notes
    return d


def eligible_for_ranking(df: pd.DataFrame) -> pd.Series:#fixed a small key error
    if df.empty:
        return pd.Series(dtype=bool)

    duplicate = df.get("duplicate_id", pd.Series(False, index=df.index))
    return ~duplicate.fillna(False)

"""Derived fields and historical trends.

This module derives historical features from transformer observations.

Design rules:
1. Missing measurements remain missing.
2. Historical trends require sufficient valid observations.
3. Observations after ``as_of`` are excluded to prevent leakage.
4. 12-month event counts use a true rolling 12-month window.
5. Trend slopes use actual elapsed time in months, not row number.
6. Current condition and historical deterioration remain separate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg


MIN_TREND_OBSERVATIONS = 4
MONTHS_PER_YEAR = 12.0
DAYS_PER_MONTH = 30.44


def scaled_100(
    series,
    low: float,
    high: float,
    invert: bool = False,
) -> pd.Series:
    """Scale numeric values to 0-100 while preserving missing values."""
    if series is None:
        return pd.Series(dtype=float)

    if not isinstance(series, pd.Series):
        series = pd.Series(series)

    s = pd.to_numeric(series, errors="coerce")
    span = high - low

    if span == 0:
        return pd.Series(np.nan, index=s.index, dtype=float)

    out = ((s - low) / span).clip(0.0, 1.0)

    if invert:
        out = 1.0 - out

    return out * 100.0


def _slope_time(dates: np.ndarray, y: np.ndarray) -> float:
    """Calculate an OLS slope using actual elapsed months as x."""
    y = np.asarray(y, dtype=float)
    dates = pd.to_datetime(pd.Series(dates), errors="coerce")

    mask = np.isfinite(y) & dates.notna().to_numpy()

    if mask.sum() < MIN_TREND_OBSERVATIONS:
        return np.nan

    yy = y[mask]
    dt = dates[mask]

    t0 = dt.min()
    x = np.array(
        [(d - t0).total_seconds() / (30.44 * 24 * 3600) for d in dt],
        dtype=float,
    )

    x_centered = x - x.mean()
    y_centered = yy - yy.mean()

    denominator = float(np.dot(x_centered, x_centered))

    # If all valid observations have the same timestamp, a time slope
    # is undefined. Treat it as unknown rather than inventing a trend.
    if denominator <= 0:
        return np.nan

    return float(np.dot(x_centered, y_centered) / denominator)


def _recent_delta(
    dates: np.ndarray,
    values: np.ndarray,
) -> float:
    """Compare the recent half with the early half of a time series."""
    values = np.asarray(values, dtype=float)
    dates = pd.to_datetime(pd.Series(dates), errors="coerce")

    mask = np.isfinite(values) & dates.notna().to_numpy()

    if mask.sum() < MIN_TREND_OBSERVATIONS:
        return np.nan

    valid_dates = dates[mask].to_numpy()
    valid_values = values[mask]

    order = np.argsort(valid_dates)
    valid_values = valid_values[order]

    split = len(valid_values) // 2
    if split < 1 or len(valid_values) - split < 1:
        return np.nan

    early = valid_values[:split]
    recent = valid_values[split:]

    return float(np.mean(recent) - np.mean(early))


def _event_array(group: pd.DataFrame, column: str) -> np.ndarray:
    """Return event values while preserving missing values.

    A recorded 0 means no event. A missing value remains NaN because
    missing event history is not equivalent to confirmed zero events.
    """
    if column not in group.columns:
        return np.full(len(group), np.nan, dtype=float)

    return pd.to_numeric(group[column], errors="coerce").to_numpy(dtype=float)


def _event_counts(
    arr: np.ndarray,
) -> tuple[float, float, float]:
    """Return total, recent-half and early-half event counts.

    NaN event records are ignored rather than silently converted to zero.
    If no event values are known, the result is NaN.
    """
    if arr is None or len(arr) == 0:
        return np.nan, np.nan, np.nan

    a = np.asarray(arr, dtype=float)

    if not np.isfinite(a).any():
        return np.nan, np.nan, np.nan

    valid = np.isfinite(a)
    total = float(np.sum(a[valid]))

    split = max(len(a) // 2, 1)
    early = a[:split]
    recent = a[split:]

    early_valid = np.isfinite(early)
    recent_valid = np.isfinite(recent)

    early_total = float(np.sum(early[early_valid])) if early_valid.any() else np.nan
    recent_total = float(np.sum(recent[recent_valid])) if recent_valid.any() else np.nan

    return total, recent_total, early_total


def history_trends(
    history: pd.DataFrame,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Calculate historical deterioration features per transformer.

    ``as_of`` is the information cutoff. No observation after it is used.

    Event counts named ``*_12m`` are strictly limited to the preceding
    12 calendar months. Trend slopes use actual elapsed time in months.
    """
    trend_columns = [
        cfg.ID_COL,
        "load_slope",
        "load_recent_delta",
        "oil_slope",
        "oil_recent_delta",
        "failure_events_12m",
        "failure_events_recent_half",
        "failure_events_early_half",
        "outage_events_12m",
        "outage_events_recent_half",
        "outage_events_early_half",
        "maint_slope",
        "dga_slope",
        "history_months",
    ]

    if history is None or history.empty:
        return pd.DataFrame(columns=trend_columns)

    h = history.copy()

    h["observation_date"] = pd.to_datetime(
        h["observation_date"],
        errors="coerce",
    )

    h = h.dropna(
        subset=[cfg.ID_COL, "observation_date"]
    ).copy()

    if h.empty:
        return pd.DataFrame(columns=trend_columns)

    if as_of is not None:
        cutoff = pd.to_datetime(as_of, errors="coerce")

        if pd.isna(cutoff):
            raise ValueError(f"Invalid as_of date: {as_of!r}")

        # Normalize timezone handling so comparisons are safe.
        if getattr(cutoff, "tzinfo", None) is not None:
            cutoff = cutoff.tz_localize(None)

        if getattr(h["observation_date"].dt, "tz", None) is not None:
            h["observation_date"] = h["observation_date"].dt.tz_localize(None)

        h = h.loc[
            h["observation_date"] <= cutoff
        ].copy()

        as_of_ts = cutoff

    else:
        # With no explicit scoring cutoff, use the latest available
        # observation date as the implicit as-of date.
        as_of_ts = h["observation_date"].max()

    if h.empty:
        return pd.DataFrame(columns=trend_columns)

    h = h.sort_values(
        [cfg.ID_COL, "observation_date"]
    )

    window_start = as_of_ts - pd.DateOffset(
        months=getattr(cfg, "HISTORY_MONTHS", 12)
    )

    rows = []

    for transformer_id, group in h.groupby(
        cfg.ID_COL,
        sort=False,
    ):
        g = group.sort_values("observation_date").copy()

        dates = g["observation_date"].to_numpy()

        # Historical files may contain only a subset of measurements.
        # Never call Series methods on DataFrame.get() when the column
        # may be absent: DataFrame.get() returns None/scalar in that case.
        def _numeric_history_array(column):
            # Return one value per history row so downstream date/value
            # arrays always have matching lengths. Missing columns become
            # all-NaN (unknown), not an empty/misaligned array.
            if column not in g.columns:
                return np.full(len(g), np.nan, dtype=float)
            return pd.to_numeric(
                g[column],
                errors="coerce",
            ).to_numpy(dtype=float)

        load = _numeric_history_array("peak_load_pct")
        oil = _numeric_history_array("oil_temperature_c")

        failure = _event_array(g, "failure_event")
        outage = _event_array(g, "outage_event")

        maintenance = _numeric_history_array("maintenance_overdue_days")

        # The supplied historical dataset contains H2 history rather than
        # TDCG history. Use it as the available DGA trend signal; do not
        # relabel it as TDCG.
        if "dga_tdcg_ppm" in g.columns:
            dga = _numeric_history_array("dga_tdcg_ppm")
        elif "dga_h2_ppm" in g.columns:
            dga = _numeric_history_array("dga_h2_ppm")
        else:
            dga = np.array([], dtype=float)

        # True rolling event window: only observations within the
        # configured number of months before/on the as-of date.
        window_mask = (
            (g["observation_date"] >= window_start)
            & (g["observation_date"] <= as_of_ts)
        )

        failure_12m = failure[window_mask.to_numpy()] if len(failure) else np.array([])
        outage_12m = outage[window_mask.to_numpy()] if len(outage) else np.array([])

        failure_12m_total = (
            float(np.sum(failure_12m[np.isfinite(failure_12m)]))
            if np.isfinite(failure_12m).any()
            else np.nan
        )
        outage_12m_total = (
            float(np.sum(outage_12m[np.isfinite(outage_12m)]))
            if np.isfinite(outage_12m).any()
            else np.nan
        )

        failure_total, failure_recent, failure_early = _event_counts(failure)
        outage_total, outage_recent, outage_early = _event_counts(outage)

        # Actual elapsed history duration, not number of rows.
        earliest_date = g["observation_date"].min()
        latest_date = g["observation_date"].max()

        if pd.isna(earliest_date) or pd.isna(latest_date):
            history_months = np.nan
        else:
            history_months = round(
                float(
                    (latest_date - earliest_date).days
                    / DAYS_PER_MONTH
                ),
                2,
            )

        rows.append(
            {
                cfg.ID_COL: transformer_id,

                "load_slope": _slope_time(dates, load),
                "load_recent_delta": _recent_delta(dates, load),

                "oil_slope": (
                    _slope_time(dates, oil)
                    if len(oil)
                    else np.nan
                ),
                "oil_recent_delta": (
                    _recent_delta(dates, oil)
                    if len(oil)
                    else np.nan
                ),

                # True 12-month event counts.
                "failure_events_12m": failure_12m_total,
                "outage_events_12m": outage_12m_total,

                # Full available history is used only for the
                # recent-vs-early deterioration comparison.
                "failure_events_recent_half": failure_recent,
                "failure_events_early_half": failure_early,
                "outage_events_recent_half": outage_recent,
                "outage_events_early_half": outage_early,

                "maint_slope": (
                    _slope_time(dates, maintenance)
                    if len(maintenance)
                    else np.nan
                ),

                "dga_slope": (
                    _slope_time(dates, dga)
                    if len(dga)
                    else np.nan
                ),

                "history_months": history_months,
            }
        )

    return pd.DataFrame(
        rows,
        columns=trend_columns,
    )


def attach_features(
    assets: pd.DataFrame,
    history: pd.DataFrame | None = None,
    as_of: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Attach historical trend features to the current asset table."""
    d = assets.copy()

    trends = history_trends(
        history,
        as_of=as_of,
    )

    trend_cols = [
        "load_slope",
        "load_recent_delta",
        "oil_slope",
        "oil_recent_delta",
        "failure_events_12m",
        "failure_events_recent_half",
        "failure_events_early_half",
        "outage_events_12m",
        "outage_events_recent_half",
        "outage_events_early_half",
        "maint_slope",
        "dga_slope",
        "history_months",
    ]

    if not trends.empty:
        d = d.merge(
            trends,
            on=cfg.ID_COL,
            how="left",
            suffixes=("", "_history"),
        )

        # Prefer freshly calculated historical features without
        # silently destroying an existing asset column.
        for col in trend_cols:
            history_col = f"{col}_history"

            if history_col in d.columns:
                if col in d.columns:
                    d[col] = d[history_col].combine_first(d[col])
                    d = d.drop(columns=[history_col])
                else:
                    d = d.rename(
                        columns={history_col: col}
                    )

    for col in trend_cols:
        if col not in d.columns:
            d[col] = np.nan

    return d

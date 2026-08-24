"""Fast greedy crew-hour selection with feeder/proximity grouping.

This keeps the original TRAP selection logic, but vectorises the expensive
candidate-scoring loop. The previous implementation called DataFrame.iterrows()
for every candidate on every selection round, which becomes very slow for
large fleets.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import config as cfg


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    if any(pd.isna(v) for v in (lat1, lon1, lat2, lon2)):
        return float("inf")
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return float(2 * r * np.arcsin(np.sqrt(a)))


def _value(row: pd.Series, last: pd.Series | None) -> float:
    """Reference scalar version retained for compatibility/tests."""
    base = float(row.get("priority_score") or 0.0)
    effort = max(float(row.get("inspection_effort_hours") or cfg.MIN_INSPECTION_HOURS), 0.5)
    value = base / effort
    if last is not None:
        same_feeder = (
            pd.notna(row.get("feeder_id"))
            and pd.notna(last.get("feeder_id"))
            and str(row.get("feeder_id")) == str(last.get("feeder_id"))
        )
        if same_feeder:
            value *= 1.0 + cfg.SAME_FEEDER_VALUE_BONUS
        dist = haversine_km(
            last.get("latitude"), last.get("longitude"),
            row.get("latitude"), row.get("longitude")
        )
        if dist <= cfg.PROXIMITY_KM:
            value *= 1.0 + cfg.PROXIMITY_VALUE_BONUS
    if row.get("safety_override"):
        value *= 1.25
    return value


def _vector_values(
    priority: np.ndarray,
    effort: np.ndarray,
    feeder: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    safety: np.ndarray,
    candidate: np.ndarray,
    last_feeder,
    last_lat,
    last_lon,
) -> np.ndarray:
    """Vectorised equivalent of _value() for all current candidates."""
    values = np.zeros(len(priority), dtype=float)
    values[candidate] = priority[candidate] / np.maximum(effort[candidate], 0.5)

    if last_feeder is not None:
        same = (
            candidate
            & pd.notna(feeder)
            & pd.notna(last_feeder)
            & (feeder.astype(str) == str(last_feeder))
        )
        values[same] *= 1.0 + cfg.SAME_FEEDER_VALUE_BONUS

        valid_geo = candidate & np.isfinite(lat) & np.isfinite(lon)
        if pd.notna(last_lat) and pd.notna(last_lon):
            r = 6371.0
            p1 = np.radians(lat[valid_geo])
            p2 = np.radians(float(last_lat))
            dphi = np.radians(float(last_lat) - lat[valid_geo])
            dl = np.radians(float(last_lon) - lon[valid_geo])
            a = (
                np.sin(dphi / 2.0) ** 2
                + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
            )
            dist = 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
            geo_idx = np.flatnonzero(valid_geo)
            values[geo_idx[dist <= cfg.PROXIMITY_KM]] *= (
                1.0 + cfg.PROXIMITY_VALUE_BONUS
            )

    values[safety & candidate] *= 1.25
    values[~candidate] = -np.inf
    return values


def select_crew_plan(
    df: pd.DataFrame,
    crew_hours: float,
    n_crews: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returns (selected, not_selected) with explanation columns.

    Safety overrides are packed first if they fit. The normal greedy choice is
    mathematically equivalent to the original implementation, but candidate
    scoring is vectorised for large fleets.
    """
    d = df.copy()
    if "eligible" not in d.columns:
        d["eligible"] = True

    eligible_mask = d["eligible"].fillna(True).astype(bool)
    work = d.loc[eligible_mask].copy()
    skipped_dup = d.loc[~eligible_mask].copy()

    selected_idx: list = []
    remaining = float(max(crew_hours, 0.0))
    last = None
    notes: dict = {}

    def effort(row) -> float:
        value = row.get("inspection_effort_hours")
        if pd.isna(value) or not value:
            value = cfg.MIN_INSPECTION_HOURS
        return max(float(value), 0.5)

    # Pass 1: mandatory overrides that fit.
    if "safety_override" in work.columns:
        overrides = work[work["safety_override"].fillna(False).astype(bool)]
    else:
        overrides = work.iloc[0:0]

    overrides = overrides.sort_values("priority_score", ascending=False)

    for idx, row in overrides.iterrows():
        e = effort(row)
        if e <= remaining + 1e-9:
            selected_idx.append(idx)
            remaining -= e
            last = row
            notes[idx] = "safety override — packed first"
        else:
            notes[idx] = (
                f"safety override but inspection ({e:.1f} h) exceeds remaining crew-hours "
                f"({remaining:.1f} h)"
            )

    pool = work.drop(index=selected_idx, errors="ignore")

    # Vectorise the candidate data once. Each loop now evaluates the whole
    # candidate set with NumPy instead of calling iterrows() for every row.
    if not pool.empty:
        idx_values = pool.index.to_numpy()
        priority = pd.to_numeric(pool.get("priority_score"), errors="coerce").fillna(0.0).to_numpy(float)
        effort_series = pd.to_numeric(
            pool.get("inspection_effort_hours", pd.Series(cfg.MIN_INSPECTION_HOURS, index=pool.index)),
            errors="coerce",
        ).fillna(cfg.MIN_INSPECTION_HOURS)
        effort_arr = np.maximum(effort_series.to_numpy(float), 0.5)

        feeder = pool["feeder_id"].to_numpy(dtype=object) if "feeder_id" in pool.columns else np.full(len(pool), None, dtype=object)
        lat = pd.to_numeric(pool.get("latitude", pd.Series(np.nan, index=pool.index)), errors="coerce").to_numpy(float)
        lon = pd.to_numeric(pool.get("longitude", pd.Series(np.nan, index=pool.index)), errors="coerce").to_numpy(float)
        safety = (
            pool["safety_override"].fillna(False).astype(bool).to_numpy()
            if "safety_override" in pool.columns
            else np.zeros(len(pool), dtype=bool)
        )
        active = np.ones(len(pool), dtype=bool)

        while remaining > 0.05 and active.any():
            candidate = active & (effort_arr <= remaining + 1e-9)
            if not candidate.any():
                for pos in np.flatnonzero(active):
                    idx = idx_values[pos]
                    notes[idx] = (
                        f"not selected: inspection {effort_arr[pos]:.1f} h does not fit remaining "
                        f"{remaining:.1f} crew-hours (higher-value jobs already packed)"
                    )
                break

            last_feeder = last.get("feeder_id") if last is not None else None
            last_lat = last.get("latitude") if last is not None else None
            last_lon = last.get("longitude") if last is not None else None

            values = _vector_values(
                priority, effort_arr, feeder, lat, lon, safety, candidate,
                last_feeder, last_lat, last_lon
            )
            best_pos = int(np.argmax(values))
            best_idx = idx_values[best_pos]
            row = pool.iloc[best_pos]
            e = float(effort_arr[best_pos])
            best_val = float(values[best_pos])

            remaining -= e
            same_feeder = (
                last is not None
                and pd.notna(row.get("feeder_id"))
                and pd.notna(last.get("feeder_id"))
                and str(row.get("feeder_id")) == str(last.get("feeder_id"))
            )
            why = f"greedy value {best_val:.2f} (priority/effort"
            if same_feeder:
                why += ", same feeder"
            why += ")"
            notes[best_idx] = why
            selected_idx.append(best_idx)
            last = row
            active[best_pos] = False

        for pos in np.flatnonzero(active):
            idx = idx_values[pos]
            notes.setdefault(
                idx,
                "not selected: lower priority-per-hour than the packed set, or crew-hours exhausted",
            )

    for idx, row in skipped_dup.iterrows():
        notes[idx] = "excluded: duplicate transformer ID"

    n_crews = max(int(n_crews), 1)
    selected = d.loc[selected_idx].copy() if selected_idx else d.iloc[0:0].copy()

    if not selected.empty:
        bins = np.zeros(n_crews, dtype=float)
        assignments = []
        for _, row in selected.iterrows():
            e = effort(row)
            crew_pos = int(np.argmin(bins))
            bins[crew_pos] += e
            assignments.append(f"Crew {crew_pos + 1}")
        selected["crew_assignment"] = assignments
        selected["selected"] = True
        selected["selection_reason"] = [notes[i] for i in selected.index]
    else:
        selected["crew_assignment"] = pd.Series(dtype=object)
        selected["selected"] = pd.Series(dtype=bool)
        selected["selection_reason"] = pd.Series(dtype=object)

    not_sel = d.drop(index=selected_idx, errors="ignore").copy()
    not_sel["selected"] = False
    not_sel["crew_assignment"] = ""
    not_sel["selection_reason"] = [notes.get(i, "") for i in not_sel.index]

    selected["remaining_crew_hours_after"] = remaining
    return selected, not_sel

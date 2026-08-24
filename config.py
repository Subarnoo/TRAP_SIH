"""Thresholds, weights, and bounds. Change values here, not in engine code."""

from __future__ import annotations

ID_COL = "transformer_id"

GEO_FIELDS = ["latitude", "longitude"]

IMPORTANT_CONDITION_FIELDS = [
    "peak_load_pct",
    "asset_age_years",
    "failure_count_3y",
    "outage_count_1y",
    "maintenance_overdue_days",
]

CONSEQUENCE_FIELDS = [
    "rated_capacity_kva",
    "connected_consumers",
    "critical_consumers",
    "essential_service",
    "feeder_importance",
    "substation_importance",
]

FIELD_RANGES = {
    "latitude": (-90.0, 90.0),
    "longitude": (-180.0, 180.0),
    "rated_capacity_kva": (10.0, 2500.0),
    "peak_load_pct": (0.0, 220.0),
    "hours_above_nameplate_30d": (0.0, 720.0),
    "oil_temperature_c": (0.0, 150.0),
    "winding_temperature_c": (0.0, 180.0),
    "ambient_temperature_c": (-20.0, 55.0),
    "asset_age_years": (0.0, 80.0),
    "expected_life_years": (10.0, 50.0),
    "failure_count_3y": (0.0, 20.0),
    "days_since_last_failure": (0.0, 4000.0),
    "failure_count_90d": (0.0, 10.0),
    "outage_count_1y": (0.0, 80.0),
    "outage_count_90d": (0.0, 30.0),
    "voltage_deviation_pct": (0.0, 40.0),
    "complaint_count_1y": (0.0, 200.0),
    "maintenance_overdue_days": (-3650.0, 3650.0),
    "last_maintenance_days_ago": (0.0, 4000.0),
    "dga_tdcg_ppm": (0.0, 5000.0),
    "oil_moisture_ppm": (0.0, 80.0),
    "connected_consumers": (0.0, 20000.0),
    "critical_consumers": (0.0, 500.0),
    "essential_service": (0.0, 1.0),
    "feeder_importance": (1.0, 5.0),
    "substation_importance": (1.0, 5.0),
}

IMPOSSIBLE_AGE_YEARS = 80.0

RECENCY_HIGH_DAYS = 30
RECENCY_MEDIUM_DAYS = 90
COMPLETENESS_HIGH = 0.85
COMPLETENESS_MEDIUM = 0.60
MIN_EVIDENCE_CATEGORIES_HIGH = 4
MIN_EVIDENCE_CATEGORIES_MEDIUM = 2

EVIDENCE_CATEGORIES = {
    "load": ["peak_load_pct", "hours_above_nameplate_30d"],
    "thermal": ["oil_temperature_c", "winding_temperature_c"],
    "failures": ["failure_count_3y", "failure_count_90d", "days_since_last_failure"],
    "outages": ["outage_count_1y", "outage_count_90d"],
    "age": ["asset_age_years"],
    "maintenance": ["maintenance_overdue_days", "last_maintenance_days_ago"],
    "power_quality": ["voltage_deviation_pct"],
    "condition_monitoring": ["dga_tdcg_ppm", "oil_moisture_ppm"],
    "consequence": CONSEQUENCE_FIELDS,
    "geo": GEO_FIELDS,
}

# Engineering condition (0–100, higher = worse). Not a probability.
LOAD_PCT_START = 70.0
LOAD_PCT_SEVERE = 130.0
HOURS_ABOVE_NAMEPLATE_SEVERE = 80.0
OIL_TEMP_START_C = 65.0
OIL_TEMP_SEVERE_C = 95.0
FAILURE_COUNT_3Y_SEVERE = 4.0
FAILURE_90D_SEVERE = 2.0
RECENT_FAILURE_DAYS = 90.0
OLD_FAILURE_DAYS = 1095.0
OUTAGE_1Y_SEVERE = 18.0
OUTAGE_90D_SEVERE = 6.0
AGE_START_YEARS = 8.0
AGE_SEVERE_YEARS = 35.0
MAINT_OVERDUE_SEVERE_DAYS = 180.0
LAST_MAINT_SEVERE_DAYS = 900.0
VOLTAGE_DEV_START_PCT = 3.0
VOLTAGE_DEV_SEVERE_PCT = 12.0
DGA_TDCG_START_PPM = 300.0
DGA_TDCG_SEVERE_PPM = 1000.0
MOISTURE_START_PPM = 15.0
MOISTURE_SEVERE_PPM = 35.0

ENGINEERING_WEIGHTS = {
    "load_stress": 0.22,
    "thermal_stress": 0.16,
    "reliability_history": 0.20,
    "age_degradation": 0.14,
    "maintenance": 0.12,
    "power_quality": 0.08,
    "condition_monitoring": 0.08,
}

FAILURE_SHARE_IN_RELIABILITY = 0.70
OUTAGE_SHARE_IN_RELIABILITY = 0.30

CONSUMERS_SEVERE = 800.0
CRITICAL_CONSUMERS_SEVERE = 8.0
CAPACITY_SEVERE_KVA = 500.0
FEEDER_IMPORTANCE_SEVERE = 5.0
SS_IMPORTANCE_SEVERE = 5.0

CONSEQUENCE_WEIGHTS = {
    "connected_consumers": 0.28,
    "critical_consumers": 0.24,
    "essential_service": 0.16,
    "capacity": 0.14,
    "feeder_importance": 0.10,
    "substation_importance": 0.08,
}

DETERIORATION_WEIGHTS = {
    "load_trend": 0.28,
    "failure_trend": 0.26,
    "outage_trend": 0.18,
    "thermal_trend": 0.16,
    "maintenance_trend": 0.12,
}

DET_IMPROVING_MAX = 35.0
DET_STABLE_MAX = 55.0
DET_DETERIORATING_MAX = 75.0

HISTORY_MONTHS = 12

URGENCY_WEIGHTS = {
    "recent_failures": 0.35,
    "overload": 0.25,
    "maintenance_overdue": 0.20,
    "deterioration": 0.20,
}

OVERRIDE_SUSTAINED_OVERLOAD_PCT = 140.0
OVERRIDE_SUSTAINED_OVERLOAD_HOURS = 40.0
OVERRIDE_RECENT_FAILURES_90D = 2
OVERRIDE_OIL_TEMP_C = 105.0
OVERRIDE_DGA_TDCG_PPM = 1800.0
OVERRIDE_MOISTURE_PPM = 40.0
OVERRIDE_CRITICAL_CONDITION_MIN = 70.0
OVERRIDE_PRIORITY_FLOOR = 92.0

PRIORITY_WEIGHTS = {
    "engineering_condition": 0.28,
    "model_score": 0.16,
    "consequence": 0.26,
    "urgency": 0.15,
    "deterioration": 0.15,
}

LOW_CONFIDENCE_MODEL_SCALE = 0.35

BASE_INSPECTION_HOURS = 1.6
EXTRA_HOURS_LARGE_KVA = 0.5
LARGE_KVA_THRESHOLD = 250.0
EXTRA_HOURS_CONDITION_TEST = 0.4
EXTRA_HOURS_CRITICAL = 0.3
MIN_INSPECTION_HOURS = 1.0
MAX_INSPECTION_HOURS = 4.0

PROXIMITY_KM = 4.0
PROXIMITY_VALUE_BONUS = 0.12
SAME_FEEDER_VALUE_BONUS = 0.08
DEFAULT_CREW_HOURS = 16.0
HOURS_PER_CREW_SHIFT = 8.0

ML_FEATURES = [
    "peak_load_pct",
    "hours_above_nameplate_30d",
    "oil_temperature_c",
    "asset_age_years",
    "failure_count_3y",
    "failure_count_90d",
    "days_since_last_failure",
    "outage_count_1y",
    "voltage_deviation_pct",
    "maintenance_overdue_days",
    "last_maintenance_days_ago",
    "dga_tdcg_ppm",
    "oil_moisture_ppm",
    "rated_capacity_kva",
]

LEAKAGE_FORBIDDEN = {
    "engineering_condition_score",
    "load_stress",
    "thermal_stress",
    "failure_history",
    "outage_history",
    "reliability_history",
    "age_degradation",
    "maintenance_score",
    "power_quality",
    "condition_monitoring",
    "consequence_score",
    "urgency_score",
    "deterioration_score",
    "priority_score",
    "model_score",
    "failure_likelihood",
    "data_confidence",
    "rule_risk_score",
    "final_risk_score",
}

ML_DISCLAIMER = (
    "Demonstration ML model — trained on synthetic historical data. "
    "Not validated for real-world failure probability."
)

XGB_PARAMS = {
    "n_estimators": 120,
    "max_depth": 4,
    "learning_rate": 0.07,
    "subsample": 0.85,
    "colsample_bytree": 0.85,
    "reg_lambda": 1.2,
    "min_child_weight": 4,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": 2,
}

TRAIN_POPULATION = 900
ML_RANDOM_SEED = 42
HISTORY_MONTHS_DEFAULT = 12

"""
XGBoost model trained on independent synthetic failure labels.

IMPORTANT:
This is a demonstration ML model trained on synthetic data.
It is NOT validated real-world transformer failure probability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

import config as cfg


# ============================================================
# LEAKAGE CHECK
# ============================================================

# ML features must never contain downstream/risk-engine outputs.
_leakage_overlap = (
    set(cfg.ML_FEATURES)
    & set(cfg.LEAKAGE_FORBIDDEN)
)

if _leakage_overlap:
    raise ValueError(
        "ML feature leakage detected. "
        f"Forbidden fields found in ML_FEATURES: "
        f"{sorted(_leakage_overlap)}"
    )


# ============================================================
# HELPER
# ============================================================

def _numeric_series(
    df: pd.DataFrame,
    column: str,
    default: float,
) -> pd.Series:
    """
    Safely obtain a numeric column.

    If the column does not exist, return a Series containing
    the supplied default value.

    This prevents errors when an optional input is missing.
    """

    if column not in df.columns:
        return pd.Series(
            default,
            index=df.index,
            dtype=float,
        )

    return pd.to_numeric(
        df[column],
        errors="coerce",
    ).fillna(default)


# ============================================================
# SYNTHETIC FAILURE PROBABILITY
# ============================================================

def latent_failure_probability(
    df: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.Series:
    """
    Generate an independent synthetic failure probability.

    This function does NOT use:
        engineering_condition_score
        consequence_score
        priority_score
        model_score
        failure_likelihood
        rule_risk_score
        final_risk_score

    Hidden synthetic variables such as moisture and storm
    are used only to generate the synthetic labels.

    They are NOT ML inputs.
    """

    d = df

    # --------------------------------------------------------
    # Peak load / overload
    # --------------------------------------------------------

    peak_load = _numeric_series(
        d,
        "peak_load_pct",
        80.0,
    )

    overload = np.clip(
        peak_load - 95.0,
        0,
        None,
    )

    # --------------------------------------------------------
    # Thermal stress
    # --------------------------------------------------------

    oil_temperature = _numeric_series(
        d,
        "oil_temperature_c",
        55.0,
    )

    thermal = np.clip(
        oil_temperature - 75.0,
        0,
        None,
    )

    # --------------------------------------------------------
    # Age
    # --------------------------------------------------------

    age = _numeric_series(
        d,
        "asset_age_years",
        12.0,
    )

    age_wear = np.power(
        age / 40.0,
        2.2,
    )

    # --------------------------------------------------------
    # Hidden moisture
    # --------------------------------------------------------

    if "_latent_moisture" in d.columns:

        moisture = pd.to_numeric(
            d["_latent_moisture"],
            errors="coerce",
        )

    else:

        moisture = pd.Series(
            np.nan,
            index=d.index,
            dtype=float,
        )

    if moisture.isna().any():

        generated_moisture = pd.Series(
            rng.beta(
                2,
                5,
                len(d),
            ),
            index=d.index,
        )

        moisture = moisture.fillna(
            generated_moisture
        )

    # --------------------------------------------------------
    # Hidden storm exposure
    # --------------------------------------------------------

    if "_latent_storm" in d.columns:

        storm = pd.to_numeric(
            d["_latent_storm"],
            errors="coerce",
        )

    else:

        storm = pd.Series(
            np.nan,
            index=d.index,
            dtype=float,
        )

    if storm.isna().any():

        generated_storm = pd.Series(
            rng.beta(
                2,
                8,
                len(d),
            ),
            index=d.index,
        )

        storm = storm.fillna(
            generated_storm
        )

    # --------------------------------------------------------
    # Maintenance neglect
    # --------------------------------------------------------

    overdue = _numeric_series(
        d,
        "maintenance_overdue_days",
        0.0,
    )

    neglect = (
        overdue > 0
    ).astype(float)

    # --------------------------------------------------------
    # Load × age interaction
    # --------------------------------------------------------

    load_age = (
        peak_load / 100.0
    ) * (
        age / 30.0
    )

    # --------------------------------------------------------
    # Previous failures
    # --------------------------------------------------------

    failures = _numeric_series(
        d,
        "failure_count_3y",
        0.0,
    )

    fails = np.clip(
        failures,
        0,
        4,
    )

    # --------------------------------------------------------
    # Hours above nameplate
    # --------------------------------------------------------

    hours = _numeric_series(
        d,
        "hours_above_nameplate_30d",
        0.0,
    )

    # --------------------------------------------------------
    # DGA
    # --------------------------------------------------------

    dga = _numeric_series(
        d,
        "dga_tdcg_ppm",
        120.0,
    )

    # --------------------------------------------------------
    # Synthetic logit
    # --------------------------------------------------------

    logit = (
        -3.35
        + 0.032
        * np.power(
            overload,
            1.25,
        )
        + 0.040 * thermal
        + 2.05 * age_wear
        + 1.55 * moisture
        + 0.95 * storm
        + 1.05 * neglect
        + 1.45 * load_age
        + 0.28 * fails
        + 0.006 * hours
        + 0.00035
        * np.clip(
            dga - 200,
            0,
            None,
        )
        + rng.normal(
            0,
            0.50,
            len(d),
        )
    )

    # --------------------------------------------------------
    # Logistic function
    # --------------------------------------------------------

    p = 1.0 / (
        1.0
        + np.exp(-logit)
    )

    # Keep synthetic probability in a bounded range.
    p = np.clip(
        p,
        0.015,
        0.88,
    )

    return pd.Series(
        p,
        index=d.index,
    )


# ============================================================
# CREATE SYNTHETIC TRAINING DATA
# ============================================================

def make_training_population(
    n: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """
    Create a synthetic transformer population.

    Hidden moisture/storm variables are used to generate
    synthetic labels but are NOT included in the ML features.
    """

    if n is None:
        n = cfg.TRAIN_POPULATION

    if seed is None:
        seed = cfg.ML_RANDOM_SEED

    rng = np.random.default_rng(
        seed
    )

    # --------------------------------------------------------
    # Age
    # --------------------------------------------------------

    age = np.clip(
        rng.normal(
            14,
            8,
            n,
        ),
        1,
        48,
    )

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    load = np.clip(
        rng.normal(
            88,
            18,
            n,
        ),
        40,
        165,
    )

    # --------------------------------------------------------
    # Hidden moisture
    # --------------------------------------------------------

    moisture = np.clip(
        0.15
        + 0.012 * age
        + rng.normal(
            0,
            0.12,
            n,
        ),
        0.02,
        0.95,
    )

    # --------------------------------------------------------
    # Hidden storm
    # --------------------------------------------------------

    storm = rng.beta(
        2,
        9,
        n,
    )

    # --------------------------------------------------------
    # Oil temperature
    # --------------------------------------------------------

    oil = np.clip(
        48
        + 0.22
        * np.clip(
            load - 70,
            0,
            None,
        )
        + rng.normal(
            0,
            6,
            n,
        ),
        35,
        118,
    )

    # --------------------------------------------------------
    # Hours above nameplate
    # --------------------------------------------------------

    hours = np.clip(
        (load - 100)
        * 1.8
        + rng.normal(
            8,
            12,
            n,
        ),
        0,
        200,
    )

    # --------------------------------------------------------
    # Failure history
    # --------------------------------------------------------

    fail3 = rng.poisson(
        np.clip(
            0.2
            + 0.04 * age
            + 0.015
            * np.clip(
                load - 90,
                0,
                None,
            ),
            0.05,
            4,
        )
    )

    fail90 = (
        rng.random(n)
        < np.clip(
            0.04
            + 0.08
            * (fail3 >= 2),
            0,
            0.45,
        )
    ).astype(int) + (
        rng.random(n)
        < 0.08
    ).astype(int)

    # --------------------------------------------------------
    # Days since last failure
    # --------------------------------------------------------

    days_fail = np.where(
        fail3 > 0,
        rng.integers(
            10,
            1000,
            n,
        ),
        rng.integers(
            400,
            2500,
            n,
        ),
    )

    # --------------------------------------------------------
    # Outages
    # --------------------------------------------------------

    out1 = rng.poisson(
        np.clip(
            1.5
            + 0.6 * fail3
            + 0.8 * storm,
            0.2,
            20,
        )
    )

    # --------------------------------------------------------
    # Maintenance
    # --------------------------------------------------------

    maint = rng.integers(
        -200,
        240,
        n,
    ).astype(float)

    last_m = np.clip(
        120
        + maint
        + rng.normal(
            0,
            80,
            n,
        ),
        10,
        1800,
    )

    # --------------------------------------------------------
    # DGA
    # --------------------------------------------------------

    dga = np.clip(
        80
        + 8 * age
        + 40 * moisture
        + rng.normal(
            0,
            60,
            n,
        ),
        20,
        2500,
    )

    # --------------------------------------------------------
    # Oil moisture
    # --------------------------------------------------------

    oil_m = np.clip(
        8
        + 18 * moisture
        + rng.normal(
            0,
            4,
            n,
        ),
        4,
        55,
    )

    # --------------------------------------------------------
    # Transformer capacity
    # --------------------------------------------------------

    kva = rng.choice(
        [
            25,
            63,
            100,
            160,
            250,
            315,
            500,
        ],
        n,
    )

    # --------------------------------------------------------
    # Build dataframe
    # --------------------------------------------------------

    d = pd.DataFrame(
        {
            "peak_load_pct": load,
            "hours_above_nameplate_30d": hours,
            "oil_temperature_c": oil,
            "asset_age_years": age,
            "failure_count_3y": fail3,
            "failure_count_90d": fail90,
            "days_since_last_failure": days_fail,
            "outage_count_1y": out1,
            "voltage_deviation_pct": np.clip(
                rng.normal(
                    4.0,
                    2.2,
                    n,
                ),
                0,
                18,
            ),
            "maintenance_overdue_days": maint,
            "last_maintenance_days_ago": last_m,
            "dga_tdcg_ppm": dga,
            "oil_moisture_ppm": oil_m,
            "rated_capacity_kva": kva,

            # Hidden variables used ONLY for label generation.
            "_latent_moisture": moisture,
            "_latent_storm": storm,
        }
    )

    # --------------------------------------------------------
    # Generate synthetic target
    # --------------------------------------------------------

    p = latent_failure_probability(
        d,
        rng,
    )

    d["failure_within_12m"] = rng.binomial(
        1,
        p.to_numpy(),
    )

    # Useful for debugging/demo only.
    d["latent_p"] = p

    return d


# ============================================================
# BUILD ML FEATURE MATRIX
# ============================================================

def _x_matrix(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Create the exact feature matrix given to XGBoost.

    ONLY cfg.ML_FEATURES are allowed.

    Missing columns become NaN.

    Risk-engine outputs are never added here.
    """

    x = pd.DataFrame(
        index=df.index
    )

    for col in cfg.ML_FEATURES:

        if col in df.columns:

            x[col] = pd.to_numeric(
                df[col],
                errors="coerce",
            )

        else:

            x[col] = np.nan

    return x


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    n: int | None = None,
    seed: int | None = None,
):
    """
    Train the XGBoost classifier on synthetic data.

    Returns:
        model
        AUC
        synthetic population
    """

    pop = make_training_population(
        n=n,
        seed=seed,
    )

    # Features
    x = _x_matrix(
        pop
    )

    # Target
    y = pop[
        "failure_within_12m"
    ].astype(int)

    # --------------------------------------------------------
    # Safety check
    # --------------------------------------------------------

    if y.nunique() < 2:
        raise ValueError(
            "Synthetic training data contains only one target class. "
            "Increase the training population or change the seed."
        )

    # --------------------------------------------------------
    # Train/test split
    # --------------------------------------------------------

    (
        x_train,
        x_test,
        y_train,
        y_test,
    ) = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=cfg.ML_RANDOM_SEED,
        stratify=y,
    )

    # --------------------------------------------------------
    # Create model
    # --------------------------------------------------------

    model = XGBClassifier(
        **cfg.XGB_PARAMS
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    model.fit(
        x_train,
        y_train,
    )

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    probabilities = model.predict_proba(
        x_test
    )[:, 1]

    auc = float(
        roc_auc_score(
            y_test,
            probabilities,
        )
    )

    return (
        model,
        auc,
        pop,
    )


# ============================================================
# SCORE NEW TRANSFORMERS
# ============================================================

def score_model(
    df: pd.DataFrame,
    model: XGBClassifier,
) -> pd.DataFrame:
    """
    Generate ML scores for transformer data.

    Adds:

        failure_likelihood
        model_score
        ml_data_note

    The output is a synthetic demonstration signal,
    NOT a validated real-world failure probability.
    """

    d = df.copy()

    # Build only permitted features.
    x = _x_matrix(
        d
    )

    # Predict probability of class 1.
    probabilities = model.predict_proba(
        x
    )[:, 1]

    # Store probability.
    d[
        "failure_likelihood"
    ] = np.round(
        probabilities,
        4,
    )

    # Convert probability to 0-100 model score.
    d[
        "model_score"
    ] = np.round(
        probabilities * 100.0,
        1,
    )

    # Explicit limitation.
    d[
        "ml_data_note"
    ] = cfg.ML_DISCLAIMER

    return d


# ============================================================
# MODEL INFORMATION
# ============================================================

def model_metadata() -> dict:
    """
    Return metadata describing the ML model.
    """

    return {
        "model_type": "XGBoost binary classifier",

        "target": (
            "Synthetic failure within 12 months"
        ),

        "training_data": (
            "Synthetic transformer population"
        ),

        "evaluation": (
            "Holdout ROC-AUC on synthetic data"
        ),

        "real_world_validation": False,

        "real_world_probability_claim": False,

        "ml_features": list(
            cfg.ML_FEATURES
        ),

        "forbidden_features": sorted(
            cfg.LEAKAGE_FORBIDDEN
        ),

        "hidden_label_variables": [
            "_latent_moisture",
            "_latent_storm",
        ],

        "missing_value_policy": (
            "Missing numeric inputs remain NaN."
        ),

        "disclaimer": cfg.ML_DISCLAIMER,
    }

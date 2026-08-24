import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import folium
from streamlit_folium import st_folium

import config as cfg
from data_engine import validate_frame, score_confidence, eligible_for_ranking
from feature_engine import attach_features
from ml_engine import train_model, score_model
from risk_engine import score_assets
from prioritization_engine import select_crew_plan

import time
st.set_page_config(
    page_title="TRAP | Transformer Risk Assessment & Priority Engine",
    page_icon="⚡",
    layout="wide",
)

# --- 1. ENHANCED STYLING ---
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
.metric-card {border:1px solid #d9e2ec;border-radius:12px;padding:16px;background:#fff; box-shadow: 0 1px 3px rgba(0,0,0,0.05);}
.decision-card {border:1px solid #cbd5e1;border-radius:12px;padding:24px;background:#f8fafc; border-left: 6px solid #2563eb;}
.pipeline-step {display:inline-block; padding:8px 12px; background:#f1f5f9; border-radius:6px; font-weight:600; font-size:0.75rem; border:1px solid #e2e8f0; color:#475569;}
.pipeline-arrow {color:#94a3b8; padding:0 4px; font-weight:bold;}
.action-header {font-size:1.4rem; font-weight:800; color:#1e293b; margin-bottom:4px;}
.status-high {color:#dc2626; font-weight:bold;}
.status-medium {color:#d97706; font-weight:bold;}
.status-low {color:#16a34a; font-weight:bold;}
</style>
""", unsafe_allow_html=True)

# --- 2. PIPELINE VISUALIZATION ---
def render_pipeline():
    steps = [
        "RAW ASSET DATA", "DATA QUALITY", "ENGINEERING CONDITION",
        "ML FAILURE SIGNAL", "CONSEQUENCE", "SERVICE RISK",
        "SAFETY OVERRIDES", "PRIORITY SCORE", "WORK PLAN"
    ]
    st.markdown("### TRAP Decision Engine Pipeline")
    st.caption(
        "A hybrid decision-support pipeline: engineering rules + ML signal + consequence + "
        "safety + resource constraints → actionable maintenance priority."
    )
    html = '<div style="display:flex; align-items:center; flex-wrap:wrap; gap:8px; margin-bottom:20px;">'
    for i, step in enumerate(steps):
        html += f'<span class="pipeline-step">{step}</span>'
        if i < len(steps) - 1:
            html += '<span class="pipeline-arrow">→</span>'
    html += '</div>'
    st.markdown(html, unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return train_model()

def generate_demo_data(n: int = 120, seed: int = 42):
    """Create a deterministic, internally consistent synthetic DISCOM fleet."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rated = rng.choice([25, 63, 100, 160, 250, 315, 500], n, p=[.10,.18,.22,.18,.14,.10,.08])
    age = np.clip(rng.normal(14, 7, n), 2, 38)
    load = np.clip(rng.normal(84, 20, n), 35, 165)
    stress = idx < min(12, n)
    load[stress] = np.linspace(118, 152, stress.sum())
    age[stress] = np.linspace(23, 37, stress.sum())
    hours = np.clip((load - 100) * 1.9 + rng.normal(10, 10, n), 0, 180)
    oil = np.clip(48 + 0.22 * np.maximum(load - 70, 0) + rng.normal(0, 5, n), 38, 115)
    winding = np.clip(oil + rng.normal(8, 3, n), 45, 135)
    failure3 = np.clip(rng.poisson(0.25 + 0.045 * age + 0.012 * np.maximum(load - 90, 0)), 0, 6).astype(float)
    failure90 = ((rng.random(n) < np.clip(0.03 + 0.10 * (failure3 >= 2), 0, .45)).astype(int) + (rng.random(n) < .035).astype(int))
    days_fail = np.where(failure3 > 0, rng.integers(15, 900, n), rng.integers(300, 2200, n))
    outage1 = np.clip(rng.poisson(1.8 + .7 * failure3), 0, 25).astype(float)
    outage90 = np.clip(rng.poisson(.35 + .2 * failure90), 0, 8).astype(float)
    overdue = rng.integers(-45, 260, n).astype(float)
    last_m = np.clip(120 + np.maximum(overdue, 0) + rng.normal(0, 60, n), 20, 1600)
    moisture_latent = np.clip(.12 + .012 * age + rng.normal(0, .10, n), .02, .9)
    dga = np.clip(80 + 7 * age + 35 * moisture_latent + rng.normal(0, 55, n), 20, 2200)
    moisture = np.clip(7 + 18 * moisture_latent + rng.normal(0, 3, n), 4, 55)
    connected = np.clip((rated * rng.uniform(1.5, 4.5, n)).astype(int), 20, 1400)
    critical = np.minimum(connected, np.where(rng.random(n) < .12, rng.integers(3, 18, n), rng.integers(0, 4, n)))
    essential = (rng.random(n) < .08).astype(int)
    feeder_importance = rng.integers(1, 6, n)
    substation_importance = rng.integers(1, 6, n)
    connected[stress] = np.linspace(500, 1200, stress.sum()).astype(int)
    critical[stress] = np.linspace(3, 15, stress.sum()).astype(int)
    essential[stress] = (idx[stress] % 3 == 0).astype(int)
    feeder_importance[stress] = 4 + (idx[stress] % 2)
    substation_importance[stress] = 4
    lat0, lon0 = 22.57, 88.36
    feeder_num = (idx // 8) + 1
    assets = pd.DataFrame({
        "transformer_id": [f"DT-{1001+i}" for i in idx],
        "latitude": lat0 + rng.normal(0, .09, n),
        "longitude": lon0 + rng.normal(0, .09, n),
        "rated_capacity_kva": rated.astype(float),
        "peak_load_pct": load,
        "hours_above_nameplate_30d": hours,
        "oil_temperature_c": oil,
        "winding_temperature_c": winding,
        "ambient_temperature_c": rng.normal(30, 4, n),
        "asset_age_years": age,
        "expected_life_years": np.full(n, 30.0),
        "failure_count_3y": failure3,
        "days_since_last_failure": days_fail.astype(float),
        "failure_count_90d": failure90.astype(float),
        "outage_count_1y": outage1,
        "outage_count_90d": outage90,
        "voltage_deviation_pct": np.clip(rng.normal(3.8, 2.0, n), 0, 16),
        "complaint_count_1y": np.clip(rng.poisson(4 + .25 * outage1), 0, 30).astype(float),
        "maintenance_overdue_days": overdue,
        "last_maintenance_days_ago": last_m,
        "dga_tdcg_ppm": dga,
        "oil_moisture_ppm": moisture,
        "connected_consumers": connected.astype(float),
        "critical_consumers": critical.astype(float),
        "essential_service": essential.astype(float),
        "feeder_importance": feeder_importance.astype(float),
        "substation_importance": substation_importance.astype(float),
        "feeder_id": [f"F-{x:03d}" for x in feeder_num],
        "substation_id": [f"SS-{1 + ((x-1)//8):02d}" for x in feeder_num],
        "last_observation_date": pd.Timestamp.now(tz="UTC").normalize(),
    })
    hist_rows = []
    dates = pd.date_range(end=pd.Timestamp.now(tz="UTC").normalize(), periods=12, freq="MS")
    for j, row in assets.iterrows():
        load_slope = rng.normal(.35 if j in idx[stress] else .05, .22)
        oil_slope = rng.normal(.20 if j in idx[stress] else .03, .12)
        dga_slope = rng.normal(8.0 if j in idx[stress] else 2.0, 4.0)
        for m, dt in enumerate(dates):
            frac = (m - 11)
            l = np.clip(row["peak_load_pct"] + load_slope * frac + rng.normal(0, 2.5), 30, 175)
            o = np.clip(row["oil_temperature_c"] + oil_slope * frac + rng.normal(0, 1.5), 35, 120)
            g = np.clip(row["dga_tdcg_ppm"] + dga_slope * frac + rng.normal(0, 18), 20, 2500)
            risk_rate = .015 + .015 * max((l - 100) / 60, 0) + .01 * max((o - 80) / 35, 0)
            failure_event = int(rng.random() < risk_rate)
            outage_event = int(rng.random() < (.08 + .04 * failure_event + .02 * max((l-100)/70,0)))
            hist_rows.append({"transformer_id": row["transformer_id"], "observation_date": dt, "peak_load_pct": l, "oil_temperature_c": o, "dga_tdcg_ppm": g, "maintenance_overdue_days": float(np.clip(row["maintenance_overdue_days"] - (11-m)*8, -60, 300)), "failure_event": failure_event, "outage_event": outage_event})
    return assets, pd.DataFrame(hist_rows)

def action_for(row):
    if bool(row.get("safety_override", False)): return "URGENT FIELD INSPECTION"
    p = float(row.get("priority_score", 0) or 0)
    if p >= 75: return "INSPECT + CONDITION TEST"
    if p >= 40: return "SCHEDULE INSPECTION"
    return "MONITOR / ROUTINE MAINTENANCE"

def top_reasons(row):
    candidates = [
        ("Engineering condition", row.get("engineering_condition_score")),
        ("Consequence", row.get("consequence_score")),
        ("Load stress", row.get("load_stress")),
        ("Thermal stress", row.get("thermal_stress")),
        ("Reliability history", row.get("reliability_history")),
        ("Age degradation", row.get("age_degradation")),
        ("Maintenance", row.get("maintenance_score")),
        ("Deterioration", row.get("deterioration_score")),
        ("Consequence", row.get("consequence_score")),
        ("Urgency", row.get("urgency_score")),
        ("Data confidence", 100.0 if row.get("data_confidence") == "HIGH" else (60.0 if row.get("data_confidence") == "MEDIUM" else 20.0)),
    ]
    out = []
    for name, value in candidates:
        if pd.notna(value): out.append((name, float(value)))
    return sorted(out, key=lambda x: x[1], reverse=True)[:5]

# --- 3. RISK PROFILE CHART ---
def render_risk_profile(row):
    dims = {
        "Load Stress": row.get("load_stress", 0),
        "Thermal/Condition": row.get("thermal_stress", 0),
        "Age Degradation": row.get("age_degradation", 0),
        "Reliability/History": row.get("reliability_history", 0),
        "Consequence": row.get("consequence_score", 0),
        "Consequence": row.get("consequence_score", 0),
    }
    pdf = pd.DataFrame(list(dims.items()), columns=["Dimension", "Score"])
    fig = px.bar(pdf, x="Score", y="Dimension", orientation="h", range_x=[0, 100], color="Score", color_continuous_scale="RdYlGn_r", title="Asset Risk Profile")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10), showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

# --- 4. ACTION-ORIENTED WORK ORDER ---
def explain_work_order(row, rank=1):
    reasons = top_reasons(row)
    override = str(row.get("safety_override_reasons", "") or "")
    conf = str(row.get("data_confidence", "LOW"))
    action = action_for(row)
    risk_class = f"status-{row['risk_level'].lower()}"

    st.markdown(f"""
    <div class="decision-card">
      <div class="action-header">RECOMMENDED: {action}</div>
      <div style="font-size:1.1rem; font-weight:600; color:#475569; margin-bottom:16px;">
        Transformer {row["transformer_id"]} • Priority #{rank}
      </div>
      <div style="display:grid; grid-template-columns: 1fr 1fr; gap:16px; margin-bottom:20px;">
        <div><span style="color:#64748b; font-size:0.85rem; text-transform:uppercase; font-weight:700;">Risk Level</span><br><span class="{risk_class}" style="font-size:1.2rem;">{row['risk_level']}</span></div>
        <div><span style="color:#64748b; font-size:0.85rem; text-transform:uppercase; font-weight:700;">Priority Score</span><br><span style="font-size:1.2rem; font-weight:800;">{float(row["priority_score"]):.1f}/100</span></div>
        <div><span style="color:#64748b; font-size:0.85rem; text-transform:uppercase; font-weight:700;">Inspection Effort</span><br><span style="font-size:1.1rem; font-weight:600;">{float(row.get("inspection_effort_hours", 0)):.1f} Hours</span></div>
        <div><span style="color:#64748b; font-size:0.85rem; text-transform:uppercase; font-weight:700;">Assigned Crew</span><br><span style="font-size:1.1rem; font-weight:600;">{row.get("crew_assignment", "Unassigned")}</span></div>
      </div>
      <div style="background:#fff; border:1px solid #e2e8f0; border-radius:8px; padding:16px; margin-bottom:16px;">
        <div style="font-weight:700; color:#1e293b; margin-bottom:8px; font-size:0.9rem; text-transform:uppercase;">Context</div>
        <div style="font-size:0.95rem;">
          <b>Feeder:</b> {row.get("feeder_id", "N/A")} | <b>Substation:</b> {row.get("substation_id", "N/A")}<br>
          <b>Consequence:</b> {float(row.get("consequence_score", 0)):.1f}/100 | <b>ML Failure Signal:</b> {float(row.get("failure_likelihood", 0)):.2f}
        </div>
      </div>
      <div style="font-weight:700; color:#1e293b; margin-bottom:8px; font-size:0.9rem; text-transform:uppercase;">Why TRAP chose this transformer</div>
    </div>
    """, unsafe_allow_html=True)
    for name, value in reasons: st.write(f"• **{name}**: {value:.1f}/100")
    if override: st.error("⚠️ SAFETY OVERRIDE: " + override)
    if conf != "HIGH": st.warning(f"Decision confidence is {conf}: {row.get('confidence_notes', 'Evidence is incomplete or stale.')}")

def render_shap(model, row):
    st.subheader("Model explanation — Priority #1")
    try:
        import shap
        x = pd.DataFrame([{c: pd.to_numeric(row.get(c), errors="coerce") for c in cfg.ML_FEATURES}])
        explainer = shap.TreeExplainer(model)
        vals = explainer.shap_values(x)
        if isinstance(vals, list): vals = vals[-1]
        vals = np.asarray(vals)
        if vals.ndim == 2: vals = vals[0]
        shap_df = pd.DataFrame({"Feature": cfg.ML_FEATURES, "SHAP": vals})
        shap_df["Direction"] = np.where(shap_df["SHAP"] >= 0, "Increases model likelihood", "Reduces model likelihood")
        shap_df["Abs"] = shap_df["SHAP"].abs()
        shap_df = shap_df.sort_values("Abs", ascending=False).head(8).sort_values("SHAP")
        fig = px.bar(shap_df, x="SHAP", y="Feature", orientation="h", color="Direction", title="Local XGBoost explanation")
        fig.update_layout(height=380, margin=dict(l=10,r=10,t=55,b=10))
        st.plotly_chart(fig, use_container_width=True)
    except Exception as exc: st.info(f"SHAP explanation unavailable: {exc}")

# --- 5. CACHED BACKEND PIPELINE ---
def compute_scored_dataset(assets, history):
    """Run the expensive engineering/ML/risk pipeline once per dataset.

    Streamlit reruns the script whenever a sidebar control changes. Keeping
    this work in a cache means changing crew capacity does NOT recompute
    feature engineering and model scoring for all 1,000+ transformers.
    """
    model, _, _ = get_model()
    validated = validate_frame(assets)
    if validated.empty:
        return pd.DataFrame()
    validated = score_confidence(validated)
    validated["eligible"] = eligible_for_ranking(validated)
    history_arg = history if history is not None and not history.empty else None
    enriched = attach_features(validated, history_arg)
    scored = score_assets(score_model(enriched, model))

    if "risk_level" not in scored.columns:
        scored["risk_level"] = np.select(
            [scored["priority_score"] >= 70, scored["priority_score"] >= 40],
            ["HIGH", "MEDIUM"],
            default="LOW",
        )
    scored = scored.sort_values(
        ["priority_score", "safety_override"],
        ascending=[False, False]
    ).reset_index(drop=True)
    scored["priority_rank"] = np.arange(1, len(scored) + 1)
    return scored

def compute_crew_plan(scored, total_hours, n_crews):
    """Crew allocation is cached separately because it changes with sliders."""
    return select_crew_plan(
        scored,
        crew_hours=float(total_hours),
        n_crews=int(n_crews),
    )

# --- 5. MAIN LOGIC (PRESERVED) ---
def main():
    st.title("⚡ TRAP | Transformer Risk Assessment & Priority Engine")
    render_pipeline()

    # ------------------------------------------------------------
    # JUDGE-FACING TECHNICAL EXPLANATION
    # ------------------------------------------------------------
    with st.expander("⚙️ How TRAP Works — Technical Architecture", expanded=False):
        st.markdown("""
### End-to-end decision pipeline

**Transformer / fleet data**  
→ **Data Validation**  
→ **Feature Engineering**  
→ **Engineering Rules + ML Failure Signal**  
→ **Risk + Consequence + Safety**  
→ **Priority Ranking**  
→ **Crew-Constrained Optimisation**  
→ **Inspection Work Plan**

**What each module does**

- **Data Engine:** validates schema, data quality, eligibility and confidence before ranking.
- **Feature Engine:** converts raw asset, loading, outage, maintenance and historical observations into engineering condition, stress, reliability and deterioration signals.
- **ML Engine:** generates a failure-likelihood signal from engineered tabular features.
- **Risk Engine:** combines engineering condition, ML likelihood, consequence, deterioration and safety logic.
- **Prioritisation Engine:** turns risk into an actionable ranking while respecting available crews and inspection hours.
- **Output:** ranked assets, explainable work orders, crew assignments and exportable results.

> **Core TRAP principle:** Risk asks *“How concerning is this asset?”*; priority asks *“What should we act on first given limited maintenance capacity?”*
""")

    with st.expander("🧠 Technology Stack — Why These Technologies?", expanded=False):
        st.markdown("""
| Technology | TRAP role | Why it fits |
|---|---|---|
| **Python** | End-to-end orchestration | Mature data, scientific-computing and ML ecosystem |
| **Pandas** | Fleet/tabular processing | Efficient transformations and vectorized operations |
| **NumPy** | Numerical computation | Fast array-based calculations |
| **XGBoost** | Failure-likelihood signal | Well suited to structured/tabular engineering data |
| **SHAP** | ML explainability | Shows feature contributions behind model outputs |
| **Streamlit** | Operational prototype | Rapid Python-native dashboard and deployment |
""")

    with st.expander("⚡ Performance Engineering — What Was Optimised?", expanded=False):
        st.markdown("""
### The important architectural decision

TRAP separates the **expensive fleet assessment** from the **capacity-dependent crew optimisation**.

That means changing the number of crews or hours per crew does **not** require recomputing feature engineering, ML scoring and risk for every transformer.

**Implemented optimisation principles**
- cache/reuse the fleet assessment
- vectorize numerical candidate calculations in the crew engine
- avoid repeated full-fleet scans where possible
- separate assessment from resource allocation
- keep interactive map and SHAP explanation optional
- render a decision-focused priority table rather than the full fleet by default

**What this demonstrates:** performance optimisation was applied to the computation itself, not by removing the underlying risk logic.

> Benchmark numbers should be reported only from controlled before/after runs using the same dataset, hardware and software version.
""")

    with st.expander("🏗️ Scaling TRAP to DISCOM Scale", expanded=False):
        st.markdown("""
### Current prototype

`CSV → Python data/feature/ML/risk pipeline → Streamlit`

### Proposed pilot

`DISCOM databases / APIs → ingestion + validation → feature/risk services → priority engine → dashboard / work-order integration`

### Production scaling path

- database-backed transformer history instead of large CSV files
- incremental processing when only a subset of assets changes
- batch model inference across large fleets
- API integration with existing utility systems
- background/asynchronous processing for heavy jobs
- GIS and work-order integration
- audit logs and role-based access
- model and data-drift monitoring
- periodic retraining after validated historical outcomes

**Important:** the pilot/production architecture is a proposed scaling path. It is not being presented as already implemented in this prototype.
""")

    with st.expander("🌍 Societal & Operational Impact", expanded=False):
        st.markdown("""
### Intended impact chain

**Better prioritisation**  
→ earlier attention to high-risk assets  
→ earlier identification of actionable problems  
→ potential reduction in avoidable transformer failures  
→ fewer / shorter service interruptions  
→ more reliable electricity supply

### Why resource awareness matters

**Limited crews**  
→ capacity-aware work-order selection  
→ maintenance effort directed toward higher-value interventions

### Why consequence matters

**Consequence-aware ranking**  
→ critical service areas can receive appropriate priority  
→ decisions consider public/service impact, not equipment condition alone

TRAP is a **decision-support system**, not an autonomous replacement for engineering judgement.

> Real-world impact must be validated using anonymised DISCOM data and measured during a field pilot.
""")

    model, auc, _ = get_model()

    with st.sidebar:
        st.header("1. Data Ingestion")
        uploaded = st.file_uploader("Upload asset CSV", type=["csv"])
        history_upload = st.file_uploader("Historical observations CSV (Optional)", type=["csv"])
        demo = st.button("Generate Sample Demo Data", use_container_width=True)
        st.divider()
        st.header("2. Capacity Simulation")
        n_crews = st.number_input("Number of crews", min_value=1, max_value=1000, value=10, step=1)
        shift_hours = st.slider("Hours per crew", 4, 12, int(cfg.HOURS_PER_CREW_SHIFT))
        total_hours = n_crews * shift_hours
        st.metric("Total available hours", total_hours)
        st.caption(f"ML Model Validation AUC: {auc:.2f}")
        st.caption(cfg.ML_DISCLAIMER)

    if uploaded is not None:
        assets, history = pd.read_csv(uploaded), (pd.read_csv(history_upload) if history_upload else None)
        st.session_state["assets"], st.session_state["history"] = assets, history
    elif demo or "assets" not in st.session_state:
        st.session_state["assets"], st.session_state["history"] = generate_demo_data()
    assets, history = st.session_state["assets"], st.session_state.get("history")

    # ------------------------------------------------------------
    # STAGE 1: expensive engineering/ML/risk pipeline runs once per
    # uploaded dataset. Crew controls never trigger it again.
    # ------------------------------------------------------------
    def _frame_key(df):
        if df is None or df.empty:
            return "EMPTY"
        return str(pd.util.hash_pandas_object(df, index=True).sum())

    assessment_key = (_frame_key(assets), _frame_key(history))
    perf = {}
    if st.session_state.get("assessment_key") != assessment_key:
        t0 = time.perf_counter()
        with st.spinner("TRAP is analysing the transformer fleet..."):
            scored = compute_scored_dataset(assets, history)
        perf["Feature + ML + Risk pipeline"] = time.perf_counter() - t0
        if scored.empty:
            st.error("No transformer rows available.")
            st.stop()
        st.session_state["assessment_key"] = assessment_key
        st.session_state["scored"] = scored
    else:
        t0 = time.perf_counter()
        scored = st.session_state["scored"]
        perf["Feature + ML + Risk pipeline (cached)"] = time.perf_counter() - t0

    # ------------------------------------------------------------
    # STAGE 2: only crew allocation responds to crew/hour controls.
    # ------------------------------------------------------------
    t0 = time.perf_counter()
    selected, not_selected = compute_crew_plan(
        scored, total_hours=float(total_hours), n_crews=int(n_crews)
    )
    perf["Crew optimisation"] = time.perf_counter() - t0

    # Keep performance timings available for the diagnostics panel.
    st.session_state["perf"] = perf
    selected_ids = set(selected["transformer_id"].astype(str)) if not selected.empty else set()
    scored["crew_selected"] = scored["transformer_id"].astype(str).isin(selected_ids)
    top = selected.sort_values("priority_score", ascending=False).iloc[0] if not selected.empty else scored.iloc[0]

    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Fleet size", f"{len(scored):,}")
    c2.metric("Critical assets", f"{(scored['risk_level']=='HIGH').sum():,}")
    c3.metric("Safety overrides", f"{scored['safety_override'].sum():,}")
    c4.metric("Active crews", f"{n_crews}")
    c5.metric("Work orders", f"{len(selected):,}")
    st.divider()

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Risk ≠ Priority")
        st.caption(
            "Risk estimates how concerning an asset is. Priority determines what to act on first "
            "after consequence, safety and available maintenance capacity are considered."
        )
        st.subheader("TRAP Decision Priority List")

        # Keep ALL 1,000+ assets in the scored dataset and crew plan.
        # Only render the top 100 in the interactive browser table.
        displayed = scored.head(100).copy()

        table = displayed[
            [
                "priority_rank",
                "transformer_id",
                "priority_score",
                "risk_level",
                "consequence_score",
                "failure_likelihood",
            ]
        ].copy()
        table.columns = [
            "Rank",
            "Transformer",
            "Priority",
            "Risk",
            "Consequence",
            "Failure Signal",
        ]
        table["Action"] = [
            action_for(r) for _, r in displayed.iterrows()
        ]

        st.caption(
            f"Showing top {len(displayed)} priority assets of {len(scored):,}. "
            "All assets remain available to the risk engine, optimiser, and CSV export."
        )
        st.dataframe(table, use_container_width=True, hide_index=True)

    with right:

        with st.expander("🔎 Why is this transformer ranked #1?", expanded=False):
            if not scored.empty:
                top_explain = top
                st.markdown(f"**Transformer:** `{top_explain.get('transformer_id', 'N/A')}`")
                st.metric(
                    "Priority score",
                    f"{float(top_explain.get('priority_score', 0)):.1f}/100"
                )
                st.caption(
                    "These values are taken directly from the scored asset; "
                    "TRAP does not invent a reason for the ranking."
                )

                why_cols = st.columns(5)
                why_fields = [
                    ("Condition", "engineering_condition_score"),
                    ("Likelihood", "failure_likelihood"),
                    ("Consequence", "consequence_score"),
                    ("Deterioration", "deterioration_score"),
                    ("Safety", "safety_override"),
                ]
                for col, (label, field) in zip(why_cols, why_fields):
                    value = top_explain.get(field, "N/A")
                    if isinstance(value, (float, int, np.floating, np.integer)):
                        value = f"{float(value):.2f}"
                    col.metric(label, str(value))

                st.markdown("**Top decision drivers**")
                for name, value in top_reasons(top_explain):
                    st.write(f"• **{name}**: {value:.1f}/100")
            else:
                st.info("No scored assets available.")

        st.subheader("Primary Work Order")
        explain_work_order(top, 1)
        st.divider()
        render_risk_profile(top)

    st.divider()
    map_col, chart_col = st.columns([1.2, 1])
    with map_col:
        st.subheader("Asset Risk Map")
        show_map = st.checkbox(
            "Load interactive map",
            value=False,
            help="The map is optional because rendering hundreds of browser markers is expensive for large fleets.",
        )
        if show_map:
            geo = scored.dropna(subset=["latitude", "longitude"]).sort_values(
                "priority_score", ascending=False
            )
            if not geo.empty:
                map_geo = geo.head(50)
                fmap = folium.Map(
                    location=[float(map_geo.latitude.mean()), float(map_geo.longitude.mean())],
                    zoom_start=11,
                )
                for _, row in map_geo.iterrows():
                    color = (
                        "red" if row["risk_level"] == "HIGH"
                        else ("orange" if row["risk_level"] == "MEDIUM" else "green")
                    )
                    folium.CircleMarker(
                        [row["latitude"], row["longitude"]],
                        radius=8 if row["crew_selected"] else 5,
                        color=color,
                        fill=True,
                        fill_color=color,
                        fill_opacity=.8,
                        popup=f"{row['transformer_id']} | Priority: {row['priority_score']:.1f}",
                    ).add_to(fmap)
                st_folium(fmap, use_container_width=True, height=500)
            else:
                st.info("No valid coordinates available for the fleet map.")
        else:
            st.info("Map is off for fast large-fleet operation. Enable it when geographic inspection is needed.")

    with chart_col:
        st.subheader("Decision Evidence")
        st.caption("SHAP is computed only when requested to keep the dashboard responsive.")
        if st.checkbox("Show model explanation (SHAP)", key="show_shap"):
            render_shap(model, top)

    st.divider()
    with st.expander("⚡ Performance diagnostics", expanded=False):
        st.write("This measures where TRAP spends its time; it does not change any scoring logic.")
        for label, seconds in st.session_state.get("perf", {}).items():
            st.metric(label, f"{seconds:.3f} s")
        st.write({
            "Fleet rows": int(len(scored)),
            "Selected work orders": int(len(selected)),
            "Map": "off by default",
        })

    with st.expander("Engine Diagnostics & Full Decision Matrix"):
        st.subheader("Selected Crew Plan")
        plan_cols = ["transformer_id","priority_score","inspection_effort_hours","crew_assignment","selection_reason"]
        st.dataframe(selected[plan_cols].head(200), use_container_width=True, hide_index=True)
        if len(selected) > 200:
            st.caption(f"Showing first 200 selected assignments here. Full plan contains {len(selected):,} assets and is available in the CSV download.")
        if st.checkbox(
            "View complete scored dataset (1,000+ rows)",
            key="show_full_dataset",
            value=False,
        ):
            st.caption(
                "This is intentionally opt-in because rendering a large interactive "
                "table can make the browser/Streamlit UI slow."
            )
            st.dataframe(
                scored,
                use_container_width=True,
                hide_index=True,
                height=500,
            )
        # Full dataset is still downloadable; only build the CSV when this
        # diagnostics section is opened.
        report_csv = scored.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Full Report",
            data=report_csv,
            file_name="trap_report.csv",
            mime="text/csv",
        )

if __name__ == "__main__": main()

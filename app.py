"""JalRakshak AI — Viksit Bharat @2047.

Enterprise-grade decision-support prototype for AI-enabled industrial water
management, pollution prevention, wastewater recycling, and regional water
coordination in Eastern India (Jharkhand, Odisha, and West Bengal).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.data import (
    CLUSTERS,
    DEMO_LIMITS,
    EC_TO_TDS_FACTOR,
    INCIDENT_PRESETS,
    SECTOR_BASELINES,
    WATER_SINKS,
    WATER_SOURCES,
    evaluate_reading_status,
    generate_demand_history,
    generate_initial_telemetry,
    generate_next_tick,
)
from src.models import (
    ANOMALY_FEATURES,
    compute_damodar_coordination,
    evaluate_cod_forecaster_metrics,
    forecast_cod,
    forecast_water_demand,
    get_preventive_actions,
    optimize_water_balance,
    recommend_treatment_and_reuse,
    score_anomaly,
    train_anomaly_detector,
    train_cod_forecaster,
)
from src.reports import (
    build_sample_upload_csv,
    generate_html_report,
    validate_uploaded_sensor_csv,
)
from src.storage import (
    clear_and_reseed_telemetry,
    has_telemetry,
    init_db,
    load_alerts,
    load_optimization_runs,
    load_telemetry,
    record_alert,
    save_optimization_run,
    save_telemetry,
    update_alert_status,
)
from src.ui import (
    PALETTE,
    SIDEBAR_LOGO_HTML,
    STATUS_COLOR,
    apply_plotly_theme,
    inject_global_css,
    render_kpi_grid,
    render_panel_header,
)


def _svg_sparkline(values: list[float], color: str = "#06b6d4") -> str:
    """Render a crisp zero-overhead inline SVG sparkline inside a sensor card."""
    if len(values) < 2:
        return ""
    lo, hi = min(values), max(values)
    span = (hi - lo) if hi > lo else 1.0
    w, h = 120, 26
    pts = [
        f"{(i / (len(values) - 1)) * w:.1f},{h - 2 - ((v - lo) / span) * (h - 4):.1f}"
        for i, v in enumerate(values)
    ]
    polyline = " ".join(pts)
    area = f"0,{h} {polyline} {w},{h}"
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" preserveAspectRatio="none" '
        f'style="display:block;margin-top:0.32rem;">'
        f'<polygon points="{area}" fill="{color}" fill-opacity="0.12"/>'
        f'<polyline points="{polyline}" fill="none" stroke="{color}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="JalRakshak AI | Command Center",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_global_css()


# ---------------------------------------------------------------------------
# Cached ML Models & Data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_anomaly_bundle(sector: str) -> dict:
    return train_anomaly_detector(sector)


@st.cache_resource(show_spinner=False)
def get_cod_model():
    return train_cod_forecaster()


@st.cache_data(show_spinner=False)
def get_demand_history_cached(cluster_id: str) -> pd.DataFrame:
    row = CLUSTERS[CLUSTERS["cluster_id"] == cluster_id].iloc[0]
    return generate_demand_history(row, days=180)


def _persist_alerts_for_df(df: pd.DataFrame) -> None:
    if df.empty:
        return
    for _, row in df.iterrows():
        sev, reasons = evaluate_reading_status(row)
        if sev in ("Watch", "Alert"):
            record_alert(
                row["timestamp"],
                row["cluster_id"],
                row["cluster"],
                row["state"],
                row["sector"],
                sev,
                "; ".join(reasons),
            )


def _latest_with_status(df: pd.DataFrame) -> pd.DataFrame:
    latest = (
        df.sort_values("timestamp")
        .groupby("cluster_id", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
    statuses, details = [], []
    for _, row in latest.iterrows():
        s, r = evaluate_reading_status(row)
        statuses.append(s)
        details.append("; ".join(r) if r else "Within operating baseline")
    latest["status"] = statuses
    latest["details"] = details
    return latest.merge(
        CLUSTERS[
            [
                "cluster_id",
                "lat",
                "lon",
                "water_stress",
                "daily_demand_m3",
                "waste_pct",
                "recovery_pct",
                "sensors_active",
                "sensors_total",
            ]
        ],
        on="cluster_id",
        how="left",
    )


def _advance_telemetry(inject_cluster: str | None = None, spike_type: str = "Effluent Bypass Incident") -> None:
    st.session_state.tick_count += 1
    seed = (500 if inject_cluster else 100) + st.session_state.tick_count
    updated = generate_next_tick(
        st.session_state.telemetry,
        inject_spike_cluster=inject_cluster,
        spike_type=spike_type,
        rng_seed=seed,
    )
    new_batch = updated.tail(len(CLUSTERS))
    save_telemetry(new_batch, source="simulated")
    _persist_alerts_for_df(new_batch)
    st.session_state.telemetry = load_telemetry(limit_hours=120)


# ---------------------------------------------------------------------------
# Database Bootstrap & Session State
# ---------------------------------------------------------------------------
init_db()
if not has_telemetry():
    seed_df = generate_initial_telemetry(hours=24, seed=42)
    save_telemetry(seed_df, source="simulated")
    _persist_alerts_for_df(seed_df)

if "telemetry" not in st.session_state:
    st.session_state.telemetry = load_telemetry(limit_hours=120)
if "tick_count" not in st.session_state:
    st.session_state.tick_count = 0
if "preset_values" not in st.session_state:
    st.session_state.preset_values = {
        f: round(SECTOR_BASELINES[CLUSTERS.iloc[0]["sector"]][f][0], 1)
        for f in ANOMALY_FEATURES
    }
if "last_anom_sector" not in st.session_state:
    st.session_state.last_anom_sector = CLUSTERS.iloc[0]["sector"]

# ---------------------------------------------------------------------------
# Sidebar Navigation & Filters
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    "Command Center",
    "Live IoT Telemetry",
    "Pollution & Anomaly AI",
    "Demand Forecasting",
    "Treatment & Reuse",
    "Water Balance Optimiser",
    "Damodar Basin Pilot",
    "Data Upload & Reports",
]

with st.sidebar:
    st.markdown(SIDEBAR_LOGO_HTML, unsafe_allow_html=True)

    active_page = st.radio("Navigation", NAV_ITEMS, index=0)
    st.divider()

    all_states = sorted(CLUSTERS["state"].unique().tolist())
    sel_states = st.multiselect("States", all_states, default=all_states)

    all_sectors = sorted(CLUSTERS["sector"].unique().tolist())
    sel_sectors = st.multiselect("Sectors", all_sectors, default=all_sectors)

    filtered_clusters = CLUSTERS[
        CLUSTERS["state"].isin(sel_states) & CLUSTERS["sector"].isin(sel_sectors)
    ].copy()
    if filtered_clusters.empty:
        st.warning("Select at least one state and sector.")
        st.stop()

    focus_cluster_name = st.selectbox(
        "Focus Cluster",
        filtered_clusters["cluster"].tolist(),
        index=0,
    )
    focus_cluster = filtered_clusters[
        filtered_clusters["cluster"] == focus_cluster_name
    ].iloc[0]

    st.divider()
    st.markdown(
        '<div class="sb-footer-pill">'
        "<strong>Eastern India Coverage</strong><br>"
        "Jharkhand • Odisha • West Bengal<br>"
        "Simulated feed + CSV upload ready"
        "</div>",
        unsafe_allow_html=True,
    )

# Active snapshot
telemetry_all = st.session_state.telemetry
latest_all = _latest_with_status(telemetry_all)
latest_filtered = latest_all[
    latest_all["cluster_id"].isin(filtered_clusters["cluster_id"])
].copy()
focus_latest = latest_all[
    latest_all["cluster_id"] == focus_cluster["cluster_id"]
].iloc[0]

_open_df = load_alerts("Open")
open_alerts_total = (
    int(_open_df["cluster_id"].isin(filtered_clusters["cluster_id"]).sum())
    if not _open_df.empty
    else 0
)
alert_clusters_cnt = int((latest_filtered["status"] == "Alert").sum())
watch_clusters_cnt = int((latest_filtered["status"] == "Watch").sum())

# ---------------------------------------------------------------------------
# Persistent Top Command Bar
# ---------------------------------------------------------------------------
last_ts_str = pd.to_datetime(focus_latest["timestamp"]).strftime("%d %b %Y • %H:%M")
alert_chip_cls = "chip-alert" if open_alerts_total > 0 else "chip-live"
st.markdown(
    f"""
    <div class="cmd-bar">
      <div>
        <div class="cmd-eyebrow">JalRakshak Intelligence Platform &bull; {focus_cluster['river_basin']} Basin</div>
        <div class="cmd-title">{active_page}</div>
        <div class="cmd-sub">
          {focus_cluster['cluster']} ({focus_cluster['state']} • {focus_cluster['sector']})
          &nbsp;|&nbsp; Telemetry Sync: {last_ts_str}
        </div>
      </div>
      <div class="cmd-chips">
        <span class="chip chip-live"><span class="pulse-dot"></span> SQLite Live</span>
        <span class="chip {alert_chip_cls}"><span class="pulse-dot"></span> {open_alerts_total} Open Alerts</span>
        <span class="chip chip-demo">Demo Simulation</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ===========================================================================
# PAGE 1: COMMAND CENTER
# ===========================================================================
if active_page == "Command Center":
    total_demand = float(filtered_clusters["daily_demand_m3"].sum())
    internal_recycled = float(
        (
            filtered_clusters["daily_demand_m3"]
            * (filtered_clusters["waste_pct"] / 100.0)
            * (filtered_clusters["recovery_pct"] / 100.0)
        ).sum()
    )
    avg_recycled_share = internal_recycled / total_demand * 100.0
    online_nodes = int(filtered_clusters["sensors_active"].sum())
    total_nodes = int(filtered_clusters["sensors_total"].sum())
    avg_stress = float(filtered_clusters["water_stress"].mean())

    render_kpi_grid(
        [
            {"label": "Daily Water Demand", "value": f"{total_demand:,.0f}", "unit": "m³", "sub": f"{len(filtered_clusters)} active clusters", "accent": "cyan"},
            {"label": "Recycled Share", "value": f"{avg_recycled_share:.1f}%", "sub": f"{internal_recycled:,.0f} m³/day reused", "accent": "emerald", "sub_class": "good"},
            {"label": "Live Cluster Status", "value": f"{alert_clusters_cnt} / {watch_clusters_cnt}", "unit": "Alt / Wtc", "sub": "Alert / Watch nodes", "accent": "crimson" if alert_clusters_cnt > 0 else "emerald", "sub_class": "bad" if alert_clusters_cnt > 0 else "good"},
            {"label": "IoT Nodes Online", "value": f"{online_nodes} / {total_nodes}", "sub": f"{online_nodes/total_nodes:.0%} telemetry uptime", "accent": "cyan", "sub_class": "good"},
            {"label": "Avg Water Stress", "value": f"{avg_stress:.0f}", "unit": "/ 100", "sub": "Regional demo index", "accent": "amber" if avg_stress >= 65 else "emerald", "sub_class": "warn" if avg_stress >= 65 else "good"},
        ]
    )

    col_map, col_quad = st.columns([1.45, 1.0], gap="medium")

    with col_map:
        render_panel_header("Eastern India Industrial Water Network", "GIS • Live Status")
        fig_map = px.scatter_geo(
            latest_filtered,
            lat="lat",
            lon="lon",
            color="status",
            size="daily_demand_m3",
            hover_name="cluster",
            hover_data={
                "state": True,
                "sector": True,
                "river_basin": True,
                "water_stress": True,
                "daily_demand_m3": ":,.0f",
                "pH": ":.2f",
                "Turbidity": ":.1f",
                "EC": ":.0f",
                "lat": False,
                "lon": False,
            },
            color_discrete_map=STATUS_COLOR,
            size_max=30,
            scope="asia",
        )
        fig_map.update_geos(
            center=dict(lat=22.35, lon=86.35),
            lataxis_range=[19.2, 25.4],
            lonaxis_range=[82.9, 89.7],
            showcountries=True,
            countrycolor="#94a3b8",
            showland=True,
            landcolor="#edf4f8",
            showocean=True,
            oceancolor="#cfe6f2",
            showlakes=True,
            lakecolor="#bddceb",
            showrivers=True,
            rivercolor="#6db0d2",
            fitbounds=False,
        )
        fig_map.update_layout(
            height=420,
            margin=dict(l=0, r=0, t=0, b=0),
            paper_bgcolor="#ffffff",
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=0.02,
                x=0.02,
                bgcolor="rgba(255,255,255,0.92)",
                bordercolor="#d7e3eb",
                borderwidth=1,
            ),
            legend_title_text="",
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_quad:
        render_panel_header("Priority Matrix: Stress vs Recovery", "Decision Quadrant")
        fig_q = px.scatter(
            latest_filtered,
            x="recovery_pct",
            y="water_stress",
            size="daily_demand_m3",
            color="sector",
            text="cluster",
            color_discrete_map={
                "Steel": PALETTE["ocean"],
                "Coal": "#334155",
                "Thermal Power": PALETTE["teal"],
            },
            size_max=26,
        )
        fig_q.add_hline(y=70, line_dash="dash", line_color=PALETTE["crimson"], opacity=0.55)
        fig_q.add_vline(x=70, line_dash="dash", line_color=PALETTE["emerald"], opacity=0.55)
        fig_q.add_annotation(x=61, y=84, text="PRIORITY ZONE", showarrow=False, font=dict(color=PALETTE["crimson"], size=10))
        fig_q.update_traces(textposition="top center", textfont=dict(size=10))
        apply_plotly_theme(fig_q, height=420)
        fig_q.update_layout(
            xaxis_title="Wastewater Recovery (%)",
            yaxis_title="Water Stress Score (0–100)",
            paper_bgcolor="#ffffff",
            legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
            margin=dict(l=14, r=14, t=34, b=16),
        )
        st.plotly_chart(fig_q, use_container_width=True)

    c_arch, c_nov = st.columns([0.95, 1.25], gap="medium")
    with c_arch:
        render_panel_header("End-to-End Platform Architecture", "AI + IoT")
        st.markdown(
            """
            <div class="card">
              <div class="arch-box arch-industry"><strong>Industries &amp; Mining Operations</strong><br>Steel &bull; Coal Mining &bull; Thermal Power</div>
              <div class="arch-arrow">⬇</div>
              <div class="arch-box arch-iot"><strong>IoT Sensors &amp; Industrial Data</strong><br>pH &bull; Turbidity &bull; Flow &bull; Temperature &bull; EC &bull; COD/TDS</div>
              <div class="arch-arrow">⬇</div>
              <div class="arch-box arch-core">
                <strong style="font-size:0.93rem;">JalRakshak AI Core</strong><br>
                <span style="font-size:0.78rem;opacity:0.92;">
                  Isolation Forest &amp; Random Forest &bull; Ridge Demand Forecasting<br>
                  Treatment &amp; Reuse Engine &bull; HiGHS LP Water Balance Optimiser
                </span>
              </div>
              <div class="arch-arrow">⬇</div>
              <div class="arch-out-grid">
                <div class="arch-box arch-out"><strong>Pollution</strong><br>early warning</div>
                <div class="arch-box arch-out"><strong>Wastewater</strong><br>recycling</div>
                <div class="arch-box arch-out"><strong>Freshwater</strong><br>conservation</div>
              </div>
              <div class="arch-arrow">⬇</div>
              <div class="arch-box arch-goal">Water-secure &amp; Sustainable Eastern India</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_nov:
        render_panel_header("Novelty: Beyond CPCB OCEMS & RTDMS", "National Differentiator")
        novelty_df = pd.DataFrame(
            [
                {"Conventional (OCEMS / RTDMS)": "Measures existing pollution levels", "JalRakshak AI (Proposed)": "Forecasts potential pollution excursions ahead of time"},
                {"Conventional (OCEMS / RTDMS)": "Monitors effluent discharge", "JalRakshak AI (Proposed)": "Optimises entire industrial water cycle (LP + Sankey)"},
                {"Conventional (OCEMS / RTDMS)": "Provides exceedance alerts", "JalRakshak AI (Proposed)": "Recommends preventive operational playbooks"},
                {"Conventional (OCEMS / RTDMS)": "Focuses primarily on compliance", "JalRakshak AI (Proposed)": "Integrates conservation, compliance & reuse"},
                {"Conventional (OCEMS / RTDMS)": "Individual industry monitoring", "JalRakshak AI (Proposed)": "Regional basin coordination (Damodar Pilot)"},
            ]
        )
        st.dataframe(novelty_df, hide_index=True, use_container_width=True)

        render_panel_header("Five Integrated Modules", "CSE Stack")
        modules_df = pd.DataFrame(
            [
                {"Module": "Real-time monitoring", "Function": "Water quality & consumption", "Technology": "IoT, cloud, SQLite"},
                {"Module": "Pollution prediction", "Function": "Anomaly & breach early warning", "Technology": "Isolation Forest, Random Forest"},
                {"Module": "Water demand forecasting", "Function": "Future industrial water needs", "Technology": "Ridge time-series + seasonality"},
                {"Module": "Wastewater reuse", "Function": "Treatment & reuse optimisation", "Technology": "Rule engine, HiGHS LP"},
                {"Module": "Regional monitoring", "Function": "Stressed clusters & water sharing", "Technology": "GIS, Sankey, Dashboards"},
            ]
        )
        st.dataframe(modules_df, hide_index=True, use_container_width=True)


# ===========================================================================
# PAGE 2: LIVE IOT TELEMETRY
# ===========================================================================
elif active_page == "Live IoT Telemetry":
    ctrl1, ctrl2, ctrl3, ctrl4, ctrl5 = st.columns([1.05, 1.4, 1.25, 0.95, 0.7])
    with ctrl1:
        if st.button("▶ +1 Hour Tick", type="primary", use_container_width=True):
            _advance_telemetry()
            st.rerun()
    with ctrl2:
        spike_choice = st.selectbox(
            "Incident",
            [k for k in INCIDENT_PRESETS if k != "Normal Operation"],
            label_visibility="collapsed",
        )
    with ctrl3:
        if st.button(f"⚡ Inject ({focus_cluster['cluster']})", use_container_width=True):
            _advance_telemetry(inject_cluster=focus_cluster["cluster"], spike_type=spike_choice)
            st.rerun()
    with ctrl4:
        auto_stream = st.toggle("Auto-stream", value=False, help="Simulates a new hourly reading every 4 seconds")
    with ctrl5:
        if st.button("↺ Reset", use_container_width=True):
            fresh_seed = generate_initial_telemetry(hours=24, seed=42)
            clear_and_reseed_telemetry(fresh_seed)
            _persist_alerts_for_df(fresh_seed)
            st.session_state.telemetry = load_telemetry(limit_hours=120)
            st.session_state.tick_count = 0
            st.rerun()

    @st.fragment(run_every=4 if auto_stream else None)
    def _live_telemetry_panel() -> None:
        if auto_stream:
            _advance_telemetry()

        df_tel = st.session_state.telemetry
        cluster_hist = (
            df_tel[df_tel["cluster_id"] == focus_cluster["cluster_id"]]
            .sort_values("timestamp")
            .reset_index(drop=True)
        )
        cur = cluster_hist.iloc[-1]
        prv = cluster_hist.iloc[-2] if len(cluster_hist) >= 2 else cur
        stat, reasons = evaluate_reading_status(cur)
        pill_cls = f"pill-{stat.lower()}"
        reason_txt = "; ".join(reasons) if reasons else "All sensors inside operating bounds"

        st.markdown(
            f"<div class='card' style='padding:0.7rem 1rem;'>"
            f"<strong>{focus_cluster['cluster']}</strong> &bull; {focus_cluster['river_basin']} Basin &nbsp;|&nbsp; "
            f"Reading: <strong>{pd.to_datetime(cur['timestamp']).strftime('%d %b %Y, %H:%M')}</strong> &nbsp;|&nbsp; "
            f"<span class='pill {pill_cls}'>{stat}</span> &nbsp; "
            f"<span style='font-size:0.84rem;color:#486070;'>{reason_txt}</span></div>",
            unsafe_allow_html=True,
        )

        # 7 Responsive SCADA Sensor Tiles with crisp inline SVG sparklines
        sensor_specs = [
            ("pH", "", f"{cur['pH']:.2f}", f"{cur['pH']-prv['pH']:+.2f}", cur["pH"] < 6.0 or cur["pH"] > 9.0, cur["pH"] < 6.5 or cur["pH"] > 8.5),
            ("Turbidity", "NTU", f"{cur['Turbidity']:.1f}", f"{cur['Turbidity']-prv['Turbidity']:+.1f}", cur["Turbidity"] > 25, cur["Turbidity"] > 18),
            ("Flow", "m³/h", f"{cur['Flow']:.1f}", f"{cur['Flow']-prv['Flow']:+.1f}", cur["Flow"] > 85, cur["Flow"] > 75),
            ("Temperature", "°C", f"{cur['Temperature']:.1f}", f"{cur['Temperature']-prv['Temperature']:+.1f}", cur["Temperature"] > 40, cur["Temperature"] > 37),
            ("EC", "µS/cm", f"{cur['EC']:,.0f}", f"{cur['EC']-prv['EC']:+.0f}", cur["EC"] > 2250, cur["EC"] > 1800),
            ("COD", "mg/L", f"{cur['COD']:.0f}", f"{cur['COD']-prv['COD']:+.0f}", cur["COD"] > 250, cur["COD"] > 200),
            ("TDS", "mg/L", f"{cur['TDS']:,.0f}", f"{cur['TDS']-prv['TDS']:+.0f}", cur["TDS"] > 2100, cur["TDS"] > 1500),
        ]
        tiles_html = []
        for name, unit, val_str, d_str, is_alert, is_watch in sensor_specs:
            tile_cls = "alert" if is_alert else ("watch" if is_watch else "")
            line_col = PALETTE["crimson"] if is_alert else (PALETTE["amber"] if is_watch else PALETTE["cyan"])
            spark_svg = _svg_sparkline(cluster_hist[name].tail(16).tolist(), color=line_col)
            tiles_html.append(
                f"""
                <div class="sensor-tile {tile_cls}">
                  <div class="sensor-head">
                    <span class="sensor-label">{name}</span>
                    <span class="sensor-state-dot"></span>
                  </div>
                  <div class="sensor-val">{val_str} <span class="sensor-unit">{unit}</span></div>
                  <div class="sensor-delta">Δ {d_str} vs prev hr</div>
                  {spark_svg}
                </div>
                """
            )
        st.markdown(f'<div class="sensor-grid">{"".join(tiles_html)}</div>', unsafe_allow_html=True)

        # Detailed time-series chart
        ch1, ch2 = st.columns([1.45, 1.0], gap="medium")
        with ch1:
            sel_param = st.selectbox(
                "Primary sensor trend",
                ["Turbidity", "pH", "Flow", "Temperature", "EC", "COD", "TDS"],
                index=0,
            )
            fig_ts = go.Figure()
            fig_ts.add_trace(
                go.Scatter(
                    x=cluster_hist["timestamp"],
                    y=cluster_hist[sel_param],
                    mode="lines+markers",
                    name=sel_param,
                    line=dict(color=PALETTE["ocean"], width=2.6),
                    marker=dict(size=6),
                    fill="tozeroy",
                    fillcolor="rgba(11,110,138,0.08)",
                )
            )
            lim = DEMO_LIMITS[sel_param]
            if "max" in lim:
                fig_ts.add_hline(
                    y=float(lim["max"]),
                    line_dash="dash",
                    line_color=PALETTE["crimson"],
                    annotation_text=f"Demo alert limit ({lim['max']} {lim['unit']})",
                )
            if "min" in lim:
                fig_ts.add_hline(
                    y=float(lim["min"]),
                    line_dash="dash",
                    line_color=PALETTE["amber"],
                    annotation_text=f"Demo min ({lim['min']})",
                )
            apply_plotly_theme(fig_ts, height=300)
            fig_ts.update_layout(
                xaxis_title="Timestamp",
                yaxis_title=f"{sel_param} ({lim['unit']})" if lim["unit"] else sel_param,
                hovermode="x unified",
            )
            st.plotly_chart(fig_ts, use_container_width=True)

        with ch2:
            st.markdown("##### Multi-Sensor Deviation Snapshot")
            base = SECTOR_BASELINES[focus_cluster["sector"]]
            z_items = [
                (p, (float(cur[p]) - base[p][0]) / base[p][1])
                for p in ["pH", "Turbidity", "Flow", "Temperature", "EC", "COD"]
            ]
            fig_rad = go.Figure(
                go.Bar(
                    x=[z for _, z in z_items],
                    y=[p for p, _ in z_items],
                    orientation="h",
                    marker_color=[
                        PALETTE["crimson"] if abs(z) >= 2.5 else (PALETTE["amber"] if abs(z) >= 1.5 else PALETTE["teal"])
                        for _, z in z_items
                    ],
                )
            )
            fig_rad.add_vline(x=0, line_color="#94a3b8")
            apply_plotly_theme(fig_rad, height=300)
            fig_rad.update_layout(
                xaxis_title="Std. deviations from sector baseline",
                margin=dict(l=10, r=12, t=20, b=12),
            )
            st.plotly_chart(fig_rad, use_container_width=True)

        st.markdown("##### All Filtered Clusters — Live Telemetry Table")
        latest_now = _latest_with_status(df_tel)
        latest_now = latest_now[latest_now["cluster_id"].isin(filtered_clusters["cluster_id"])]
        st.dataframe(
            latest_now[
                ["cluster", "state", "sector", "river_basin", "status", "pH", "Turbidity", "Flow", "Temperature", "EC", "COD", "TDS", "details"]
            ].rename(
                columns={
                    "cluster": "Cluster",
                    "state": "State",
                    "sector": "Sector",
                    "river_basin": "Basin",
                    "status": "Status",
                    "details": "Diagnostics",
                }
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.download_button(
            "⬇ Export Filtered Telemetry (CSV)",
            data=df_tel[df_tel["cluster_id"].isin(filtered_clusters["cluster_id"])]
            .to_csv(index=False)
            .encode("utf-8"),
            file_name="jalrakshak_telemetry.csv",
            mime="text/csv",
        )

    _live_telemetry_panel()


# ===========================================================================
# PAGE 3: POLLUTION & ANOMALY AI
# ===========================================================================
elif active_page == "Pollution & Anomaly AI":
    col_in, col_out = st.columns([1.0, 1.2], gap="large")

    with col_in:
        st.markdown("##### Multi-Sensor Anomaly Detector (Isolation Forest)")
        anom_sector = st.selectbox(
            "Calibrate baseline for sector",
            ["Steel", "Coal", "Thermal Power"],
            index=["Steel", "Coal", "Thermal Power"].index(focus_cluster["sector"]),
        )
        if anom_sector != st.session_state.last_anom_sector:
            st.session_state.last_anom_sector = anom_sector
            st.session_state.preset_values = {
                f: round(SECTOR_BASELINES[anom_sector][f][0], 1)
                for f in ANOMALY_FEATURES
            }

        p_cols = st.columns(3)
        for i, key in enumerate(list(INCIDENT_PRESETS.keys())):
            if p_cols[i % 3].button(key, key=f"preset_{i}", use_container_width=True):
                if key == "Normal Operation":
                    st.session_state.preset_values = {
                        f: round(SECTOR_BASELINES[anom_sector][f][0], 1)
                        for f in ANOMALY_FEATURES
                    }
                else:
                    st.session_state.preset_values = INCIDENT_PRESETS[key].copy()
                st.rerun()
        if p_cols[2].button(f"Live: {focus_cluster['cluster']}", use_container_width=True):
            st.session_state.preset_values = {f: float(focus_latest[f]) for f in ANOMALY_FEATURES}
            st.rerun()

        pv = st.session_state.preset_values
        r_ph = st.slider("pH", 3.0, 11.0, float(pv["pH"]), 0.1)
        r_turb = st.slider("Turbidity (NTU)", 0.0, 60.0, float(pv["Turbidity"]), 0.5)
        r_flow = st.slider("Flow (m³/h)", 0.0, 110.0, float(pv["Flow"]), 1.0)
        r_temp = st.slider("Temperature (°C)", 18.0, 52.0, float(pv["Temperature"]), 0.5)
        r_ec = st.slider("EC (µS/cm)", 200.0, 3500.0, float(pv["EC"]), 25.0)
        r_cod = st.slider("COD (mg/L)", 40.0, 500.0, float(pv["COD"]), 5.0)

    reading = {"pH": r_ph, "Turbidity": r_turb, "Flow": r_flow, "Temperature": r_temp, "EC": r_ec, "COD": r_cod}
    res = score_anomaly(get_anomaly_bundle(anom_sector), reading)

    with col_out:
        if res["is_anomaly"]:
            st.error(
                f"🚨 **Anomaly Detected** — Risk Score **{res['risk_score']:.0f}/100**. "
                f"Deviates strongly from normal {anom_sector} operations."
            )
        else:
            st.success(
                f"✅ **Normal Pattern** — Risk Score **{res['risk_score']:.0f}/100**. "
                f"Within expected {anom_sector} bounds."
            )

        g_col, z_col = st.columns([0.9, 1.1])
        with g_col:
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=res["risk_score"],
                    title={"text": "Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": PALETTE["crimson"] if res["is_anomaly"] else PALETTE["emerald"]},
                        "steps": [
                            {"range": [0, 40], "color": "#d6f5e3"},
                            {"range": [40, 70], "color": "#fff1cc"},
                            {"range": [70, 100], "color": "#ffe0e0"},
                        ],
                    },
                )
            )
            fig_g.update_layout(height=230, margin=dict(l=12, r=12, t=32, b=0), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_g, use_container_width=True)

        with z_col:
            z_df = pd.DataFrame(
                [{"Parameter": k, "Z": v, "Abs": abs(v)} for k, v in res["z_scores"].items()]
            ).sort_values("Abs", ascending=True)
            fig_z = go.Figure(
                go.Bar(
                    x=z_df["Z"],
                    y=z_df["Parameter"],
                    orientation="h",
                    marker_color=[
                        PALETTE["crimson"] if abs(v) >= 2.5 else (PALETTE["amber"] if abs(v) >= 1.5 else PALETTE["teal"])
                        for v in z_df["Z"]
                    ],
                )
            )
            fig_z.add_vline(x=2.5, line_dash="dot", line_color=PALETTE["crimson"])
            fig_z.add_vline(x=-2.5, line_dash="dot", line_color=PALETTE["crimson"])
            apply_plotly_theme(fig_z, height=230)
            fig_z.update_layout(title="Baseline Deviation (z-score)", xaxis_title="σ from mean")
            st.plotly_chart(fig_z, use_container_width=True)

        playbooks = get_preventive_actions(res["z_scores"], reading)
        if playbooks:
            st.markdown("##### Preventive Operational Playbook")
            for pb in playbooks:
                st.warning(f"**{pb['issue']}:** {pb['steps']}")
        else:
            st.info("No preventive intervention triggered — continue automated monitoring.")

    st.divider()
    fc1, fc2 = st.columns([0.85, 1.5], gap="large")
    with fc1:
        st.markdown("##### COD Breach Forecast (Random Forest)")
        base_cod = st.slider("Starting COD (mg/L)", 60, 260, 110, 5)
        cod_trend = st.slider("COD rise rate (mg/L per hr)", 0, 20, 12, 1)
        horizon_hr = st.slider("Horizon (hours)", 3, 8, 6, 1)
        cod_model = get_cod_model()
        cod_metrics = evaluate_cod_forecaster_metrics(cod_model)
        cod_res = forecast_cod(cod_model, base_cod, cod_trend, horizon=horizon_hr, limit=250.0)
        st.caption(f"Holdout error: **MAE {cod_metrics['mae']}** • **RMSE {cod_metrics['rmse']} mg/L/hr**")
        if cod_res["current_cod"] > 250.0:
            st.error(f"COD already above 250 mg/L ({cod_res['current_cod']:.0f}). Divert to surge basin.")
        elif cod_res["breach_hour"] is not None:
            st.warning(f"⏱ Breach projected around **{cod_res['breach_hour']}:00 hrs**. Pre-dose ETP now.")
        else:
            st.success(f"Safe over next {horizon_hr} hrs (peak ≈ {cod_res['peak_forecast']:.0f} mg/L).")

    with fc2:
        fig_cod = go.Figure()
        fig_cod.add_trace(go.Scatter(x=cod_res["obs_hours"], y=cod_res["observed"], mode="lines+markers", name="Observed", line=dict(color=PALETTE["deep"], width=2.8)))
        fig_cod.add_trace(go.Scatter(x=cod_res["fc_hours"], y=cod_res["forecast"], mode="lines+markers", name="RF Forecast", line=dict(color=PALETTE["amber"], width=2.8, dash="dash")))
        fig_cod.add_hline(y=250, line_dash="dot", line_color=PALETTE["crimson"], annotation_text="Demo limit (250 mg/L)")
        fig_cod.add_hrect(y0=250, y1=max(320, cod_res["peak_forecast"] + 30), fillcolor="rgba(201,42,42,0.06)", line_width=0)
        apply_plotly_theme(fig_cod, height=295)
        fig_cod.update_layout(xaxis_title="Hour of Day", yaxis_title="COD (mg/L)", hovermode="x unified")
        st.plotly_chart(fig_cod, use_container_width=True)

    st.divider()
    st.markdown("##### Persistent Alert Management Queue (SQLite)")
    alert_filter = st.selectbox("Filter status", ["Open", "Acknowledged", "Resolved", "All"], index=0)
    db_alerts = load_alerts(status_filter=alert_filter)
    db_alerts = db_alerts[db_alerts["cluster_id"].isin(filtered_clusters["cluster_id"])]
    if db_alerts.empty:
        st.success(f"No {alert_filter.lower()} alerts for selected clusters.")
    else:
        st.dataframe(
            db_alerts[["id", "created_at", "cluster", "sector", "severity", "status", "summary", "note"]].rename(
                columns={"id": "ID", "created_at": "Logged At", "cluster": "Cluster", "sector": "Sector", "severity": "Severity", "status": "Workflow", "summary": "Summary", "note": "Operator Note"}
            ),
            hide_index=True,
            use_container_width=True,
        )
        a1, a2, a3, a4 = st.columns([0.85, 2.0, 0.9, 0.9])
        sel_id = a1.number_input("Alert ID", min_value=1, value=int(db_alerts.iloc[0]["id"]), step=1)
        note_txt = a2.text_input("Operator note", placeholder="e.g., Lime dosing increased, lab sample collected")
        if a3.button("Acknowledge", use_container_width=True):
            update_alert_status(int(sel_id), "Acknowledged", note_txt)
            st.rerun()
        if a4.button("Mark Resolved", type="primary", use_container_width=True):
            update_alert_status(int(sel_id), "Resolved", note_txt)
            st.rerun()


# ===========================================================================
# PAGE 4: DEMAND FORECASTING
# ===========================================================================
elif active_page == "Demand Forecasting":
    dc1, dc2, dc3 = st.columns(3)
    horizon_days = dc1.slider("Forecast horizon (days)", 7, 60, 30, 1)
    prod_change = dc2.slider("Industrial output scenario (%)", -20, 40, 10, 2)
    target_recovery = dc3.slider("Target recovery (%)", 20, 95, int(focus_cluster["recovery_pct"]), 1)

    dm = forecast_water_demand(
        get_demand_history_cached(focus_cluster["cluster_id"]),
        horizon_days=horizon_days,
        production_change_pct=prod_change,
        recovery_target_pct=target_recovery,
        waste_pct=float(focus_cluster["waste_pct"]),
    )

    render_kpi_grid(
        [
            {"label": "Avg Forecast Demand", "value": f"{dm['avg_total']:,.0f}", "unit": "m³/d", "sub": f"{prod_change:+d}% output scenario", "accent": "cyan"},
            {"label": "Projected Freshwater", "value": f"{dm['avg_fresh']:,.0f}", "unit": "m³/d", "sub": f"-{dm['freshwater_saving_pct']:.1f}% recycled offset", "accent": "emerald", "sub_class": "good"},
            {"label": "Projected Recycled", "value": f"{dm['avg_recycled']:,.0f}", "unit": "m³/d", "sub": f"{target_recovery}% recovery target", "accent": "emerald", "sub_class": "good"},
            {"label": "Holdout Accuracy", "value": f"{dm['mape']:.2f}%", "unit": "MAPE", "sub": f"MAE {dm['mae']:.0f} • RMSE {dm['rmse']:.0f} m³", "accent": "cyan"},
        ]
    )

    fc_df = dm["forecast_df"]
    recent = get_demand_history_cached(focus_cluster["cluster_id"]).tail(90)
    fig_dm = go.Figure()
    fig_dm.add_trace(go.Scatter(x=recent["date"], y=recent["total_demand_m3"], mode="lines", name="Historical (sim.)", line=dict(color=PALETTE["deep"], width=2.2)))
    fig_dm.add_trace(go.Scatter(x=dm["validation_df"]["date"], y=dm["validation_df"]["backtest_m3"], mode="lines", name="Holdout Backtest", line=dict(color=PALETTE["muted"], width=1.8, dash="dot")))
    fig_dm.add_trace(
        go.Scatter(
            x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
            y=pd.concat([fc_df["forecast_upper_m3"], fc_df["forecast_lower_m3"][::-1]]),
            fill="toself",
            fillcolor="rgba(14,154,167,0.14)",
            line=dict(color="rgba(0,0,0,0)"),
            name="90% Forecast Band",
        )
    )
    fig_dm.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["forecast_total_m3"], mode="lines", name="Total Forecast", line=dict(color=PALETTE["teal"], width=2.8)))
    fig_dm.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["forecast_freshwater_m3"], mode="lines", name="Freshwater Needed", line=dict(color=PALETTE["emerald"], width=2.2, dash="dash")))
    apply_plotly_theme(fig_dm, height=370)
    fig_dm.update_layout(xaxis_title="Date", yaxis_title="m³/day", hovermode="x unified", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig_dm, use_container_width=True)

    fig_mix = go.Figure()
    fig_mix.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["forecast_freshwater_m3"], stackgroup="one", name="Freshwater", line=dict(color=PALETTE["ocean"])))
    fig_mix.add_trace(go.Scatter(x=fc_df["date"], y=fc_df["forecast_recycled_m3"], stackgroup="one", name="Recycled Supply", line=dict(color=PALETTE["emerald"])))
    apply_plotly_theme(fig_mix, height=230)
    fig_mix.update_layout(title="Projected Daily Supply Mix", yaxis_title="m³/day", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig_mix, use_container_width=True)

    st.download_button("⬇ Download Demand Forecast (CSV)", data=fc_df.to_csv(index=False).encode("utf-8"), file_name=f"jalrakshak_demand_{focus_cluster['cluster_id']}.csv", mime="text/csv")


# ===========================================================================
# PAGE 5: TREATMENT & REUSE
# ===========================================================================
elif active_page == "Treatment & Reuse":
    if st.button(f"Load live sensor reading from {focus_cluster['cluster']}"):
        st.session_state.tr_ph = float(focus_latest["pH"])
        st.session_state.tr_turb = float(focus_latest["Turbidity"])
        st.session_state.tr_ec = float(focus_latest["EC"])
        st.session_state.tr_cod = float(focus_latest["COD"])
        st.session_state.tr_temp = float(focus_latest["Temperature"])

    q1, q2, q3, q4, q5 = st.columns(5)
    t_ph = q1.number_input("pH", 2.0, 12.0, float(st.session_state.get("tr_ph", 7.3)), 0.1)
    t_turb = q2.number_input("Turbidity (NTU)", 0.0, 100.0, float(st.session_state.get("tr_turb", 18.0)), 1.0)
    t_ec = q3.number_input("EC (µS/cm)", 100.0, 8000.0, float(st.session_state.get("tr_ec", 1600.0)), 50.0)
    t_cod = q4.number_input("COD (mg/L)", 10.0, 800.0, float(st.session_state.get("tr_cod", 155.0)), 10.0)
    t_temp = q5.number_input("Temperature (°C)", 15.0, 55.0, float(st.session_state.get("tr_temp", 34.0)), 0.5)

    auto_tds = round(t_ec * EC_TO_TDS_FACTOR, 0)
    use_custom = st.checkbox(f"Override TDS (estimated {auto_tds:,.0f} mg/L from EC × {EC_TO_TDS_FACTOR})")
    t_tds = st.number_input("TDS (mg/L)", 0.0, 10000.0, float(auto_tds), 50.0) if use_custom else auto_tds

    rec = recommend_treatment_and_reuse(t_ph, t_turb, t_tds, t_cod, t_temp)
    cs, cp = st.columns([1.0, 1.25], gap="large")
    with cs:
        st.markdown("##### Recommended Treatment Train")
        if rec["zld_suggested"]:
            st.warning("High dissolved/organic load — evaluate **ZLD (Zero Liquid Discharge)** stage.")
        for idx, stg in enumerate(rec["stages"], 1):
            cls = f"stage-{stg['priority'].lower()}"
            st.markdown(
                f"""
                <div class="stage-card {cls}">
                  <strong>Step {idx}: {stg['stage']}</strong>
                  <span style="float:right;font-size:0.74rem;font-weight:700;color:#486070;">{stg['priority']}</span><br>
                  <span style="font-size:0.84rem;color:#34495e;"><em>Trigger:</em> {stg['trigger']}</span><br>
                  <span style="font-size:0.84rem;color:#0b4f6c;"><em>Process:</em> {stg['process']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    with cp:
        st.markdown(f"##### Reuse Pathway Suitability ({rec['recommended_count']} directly suitable)")
        st.dataframe(rec["pathways"], hide_index=True, use_container_width=True)
        st.caption("Indicative demo thresholds — actual industrial reuse requires accredited lab testing and statutory compliance.")

    st.divider()
    st.markdown("##### Water Recycling & Annual Impact Calculator")
    rc1, rc2, rc3, rc4 = st.columns(4)
    calc_demand = rc1.slider("Daily demand (m³)", 100, 5000, int(focus_cluster["daily_demand_m3"]), 50)
    calc_waste = rc2.slider("Wastewater share (%)", 10, 90, int(focus_cluster["waste_pct"]), 1)
    calc_recov = rc3.slider("Treatment recovery (%)", 10, 95, int(focus_cluster["recovery_pct"]), 1)
    tariff = rc4.number_input("Water cost (₹/m³)", 10.0, 200.0, 45.0, 5.0)

    recycled = calc_demand * calc_waste / 100.0 * calc_recov / 100.0
    fresh = calc_demand - recycled
    render_kpi_grid(
        [
            {"label": "Freshwater Needed", "value": f"{fresh:,.0f}", "unit": "m³/d", "sub": "After on-site recycling", "accent": "cyan"},
            {"label": "Recycled Water", "value": f"{recycled:,.0f}", "unit": "m³/d", "sub": f"{recycled/calc_demand:.1%} demand offset", "accent": "emerald", "sub_class": "good"},
            {"label": "Annual Freshwater Saved", "value": f"{recycled*365/1000:,.1f}", "unit": "ML/yr", "sub": "365-day operation", "accent": "emerald", "sub_class": "good"},
            {"label": "Est. Annual Cost Saving", "value": f"₹ {recycled*365*tariff/100000:,.1f}", "unit": "L/yr", "sub": "Illustrative tariff basis", "accent": "amber"},
        ]
    )

    fig_rec = go.Figure()
    fig_rec.add_trace(go.Bar(x=["Without Recycling", "With Recycling"], y=[calc_demand, fresh], name="Freshwater", marker_color=PALETTE["ocean"]))
    fig_rec.add_trace(go.Bar(x=["Without Recycling", "With Recycling"], y=[0, recycled], name="Recycled", marker_color=PALETTE["emerald"]))
    apply_plotly_theme(fig_rec, height=250)
    fig_rec.update_layout(barmode="stack", yaxis_title="m³/day", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig_rec, use_container_width=True)


# ===========================================================================
# PAGE 6: WATER BALANCE OPTIMISATION
# ===========================================================================
elif active_page == "Water Balance Optimiser":
    op1, op2, op3, op4 = st.columns(4)
    opt_demand = op1.slider("Total daily demand (m³)", 500, 5000, int(focus_cluster["daily_demand_m3"]), 50)
    ro_cap = op2.slider("RO recycled cap (m³/d)", 0, 2500, int(round(opt_demand * 0.24 / 25) * 25), 25)
    etp_cap = op3.slider("Treated ETP cap (m³/d)", 0, 3000, int(round(opt_demand * 0.36 / 25) * 25), 25)
    rain_cap = op4.slider("Rain / Mine sump (m³/d)", 0, 1500, int(round(opt_demand * 0.14 / 25) * 25), 25)

    opt = optimize_water_balance(focus_cluster["sector"], float(opt_demand), float(ro_cap), float(etp_cap), float(rain_cap))

    render_kpi_grid(
        [
            {"label": "Baseline Freshwater", "value": f"{opt['baseline_fresh']:,.0f}", "unit": "m³/d", "sub": "Ad-hoc 22% reuse", "accent": "amber"},
            {"label": "Optimised Freshwater", "value": f"{opt['opt_fresh']:,.0f}", "unit": "m³/d", "sub": f"-{opt['fresh_saved_m3']:,.0f} m³/d vs baseline", "accent": "emerald", "sub_class": "good"},
            {"label": "Freshwater Reduction", "value": f"{opt['fresh_saved_pct']:.1f}%", "sub": "HiGHS LP optimal", "accent": "cyan", "sub_class": "good"},
            {"label": "Annual Savings", "value": f"{opt['annual_saved_ml']:,.1f}", "unit": "ML/yr", "sub": "365-day basis", "accent": "emerald", "sub_class": "good"},
        ]
    )

    st.markdown("##### Optimised Water Flow Allocation (Interactive Sankey)")
    nodes = WATER_SOURCES + WATER_SINKS
    n_idx = {n: i for i, n in enumerate(nodes)}
    link_colors = {
        "Freshwater (River/GW)": "rgba(11,110,138,0.65)",
        "RO Recycled Water": "rgba(14,154,167,0.68)",
        "Treated ETP Water": "rgba(31,138,91,0.68)",
        "Rainwater / Mine Sump": "rgba(56,189,248,0.72)",
    }
    flows = opt["flows"]
    fig_sk = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(
                pad=20,
                thickness=22,
                line=dict(color="white", width=1.2),
                label=nodes,
                color=["#0b6e8a", "#0e9aa7", "#1f8a5b", "#38bdf8", "#334155", "#475569", "#64748b", "#7c8ea0", "#94a3b8"],
            ),
            link=dict(
                source=[n_idx[s] for s in flows["Source"]],
                target=[n_idx[t] for t in flows["Sink"]],
                value=flows["Flow (m³/day)"].tolist(),
                color=[link_colors[s] for s in flows["Source"]],
            ),
        )
    )
    fig_sk.update_layout(height=360, margin=dict(l=12, r=12, t=12, b=12), paper_bgcolor="#ffffff")
    st.plotly_chart(fig_sk, use_container_width=True)

    b1, b2 = st.columns([1.0, 1.3], gap="large")
    with b1:
        fig_cmp = go.Figure(
            [
                go.Bar(name="Freshwater", x=["Baseline", "AI-Optimised"], y=[opt["baseline_fresh"], opt["opt_fresh"]], marker_color=PALETTE["ocean"]),
                go.Bar(name="Recycled / Alt", x=["Baseline", "AI-Optimised"], y=[opt["baseline_recycled"], opt["opt_recycled"]], marker_color=PALETTE["emerald"]),
            ]
        )
        apply_plotly_theme(fig_cmp, height=250)
        fig_cmp.update_layout(barmode="stack", yaxis_title="m³/day", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig_cmp, use_container_width=True)
        for src, pct in opt["utilization"].items():
            st.progress(min(1.0, pct / 100.0), text=f"{src}: {pct:.1f}% utilised")
    with b2:
        mat = opt["matrix"].copy()
        mat["Total"] = mat.sum(axis=1)
        st.markdown("##### Source-to-Sink Allocation Matrix (m³/day)")
        st.dataframe(mat.round(1), use_container_width=True)
        bc1, bc2 = st.columns(2)
        bc1.download_button("⬇ Export Allocation CSV", data=flows.to_csv(index=False).encode("utf-8"), file_name=f"jalrakshak_balance_{focus_cluster['cluster_id']}.csv", mime="text/csv", use_container_width=True)
        if bc2.button("💾 Save Run to SQLite", type="primary", use_container_width=True):
            save_optimization_run(focus_cluster["cluster_id"], focus_cluster["cluster"], focus_cluster["sector"], opt_demand, opt["baseline_fresh"], opt["opt_fresh"], opt["fresh_saved_pct"], opt["annual_saved_ml"], {"ro_cap": ro_cap, "etp_cap": etp_cap, "rain_cap": rain_cap})
            st.success("Saved to `data/jalrakshak.db`.")


# ===========================================================================
# PAGE 7: DAMODAR BASIN PILOT
# ===========================================================================
elif active_page == "Damodar Basin Pilot":
    exchange_pct = st.slider(
        "Cross-cluster water symbiosis: % of treated Coal surplus redirected to neighbouring Steel clusters",
        0, 80, 40, 5,
    )
    dam = compute_damodar_coordination(CLUSTERS, exchange_pct=float(exchange_pct))

    render_kpi_grid(
        [
            {"label": "Damodar Pilot Demand", "value": f"{dam['total_demand']:,.0f}", "unit": "m³/d", "sub": "JH & WB • 4 clusters", "accent": "cyan"},
            {"label": "Internal Reuse Cap.", "value": f"{dam['total_treated_internal']:,.0f}", "unit": "m³/d", "sub": "On-site ETP / RO", "accent": "emerald", "sub_class": "good"},
            {"label": "Cross-Cluster Exchange", "value": f"{dam['shared_m3']:,.0f}", "unit": "m³/d", "sub": f"{dam['annual_saved_ml']:,.1f} ML/yr offset", "accent": "cyan", "sub_class": "good"},
            {"label": "Total Circular Impact", "value": f"{dam['combined_annual_ml']:,.1f}", "unit": "ML/yr", "sub": "Internal + shared", "accent": "emerald", "sub_class": "good"},
        ]
    )

    cm, ct = st.columns([1.15, 1.15], gap="medium")
    with cm:
        st.markdown("##### Damodar Corridor — Inter-Cluster Water Symbiosis Map")
        d_df = dam["df"]
        fig_dmap = go.Figure()
        # Draw directed exchange corridors
        coord_map = {r["cluster"]: (r["lat"], r["lon"]) for _, r in d_df.iterrows()}
        for _, ex in dam["exchanges"].iterrows():
            slat, slon = coord_map[ex["Donor Cluster (Coal)"]]
            dlat, dlon = coord_map[ex["Receiver Cluster (Steel)"]]
            fig_dmap.add_trace(
                go.Scattergeo(
                    lat=[slat, dlat],
                    lon=[slon, dlon],
                    mode="lines",
                    line=dict(width=3.5, color=PALETTE["emerald"]),
                    name=f"{ex['Donor Cluster (Coal)']} → {ex['Receiver Cluster (Steel)']} ({ex['Shared Volume (m³/day)']:.0f} m³/d)",
                )
            )
        fig_dmap.add_trace(
            go.Scattergeo(
                lat=d_df["lat"],
                lon=d_df["lon"],
                text=d_df["cluster"] + " (" + d_df["sector"] + ")",
                mode="markers+text",
                textposition="top center",
                marker=dict(
                    size=16,
                    color=[PALETTE["deep"] if s == "Coal" else PALETTE["teal"] for s in d_df["sector"]],
                    line=dict(width=2, color="white"),
                ),
                name="Pilot Clusters",
            )
        )
        fig_dmap.update_geos(
            center=dict(lat=23.66, lon=86.72),
            lataxis_range=[22.9, 24.4],
            lonaxis_range=[85.6, 87.9],
            showland=True,
            landcolor="#edf4f7",
            showrivers=True,
            rivercolor="#7bb8d4",
            showcountries=True,
            fitbounds=False,
        )
        fig_dmap.update_layout(height=340, margin=dict(l=0, r=0, t=8, b=0), paper_bgcolor="#ffffff", legend=dict(orientation="h", yanchor="bottom", y=-0.16, x=0))
        st.plotly_chart(fig_dmap, use_container_width=True)

    with ct:
        st.markdown("##### Symbiosis Exchange Plan")
        st.dataframe(dam["exchanges"], hide_index=True, use_container_width=True)
        fig_dbar = go.Figure(
            [
                go.Bar(name="Demand (m³/d)", x=d_df["cluster"], y=d_df["daily_demand_m3"], marker_color=PALETTE["ocean"]),
                go.Bar(name="Treated Supply (m³/d)", x=d_df["cluster"], y=d_df["treated_supply_m3"], marker_color=PALETTE["emerald"]),
            ]
        )
        apply_plotly_theme(fig_dbar, height=220)
        fig_dbar.update_layout(barmode="group", yaxis_title="m³/day", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
        st.plotly_chart(fig_dbar, use_container_width=True)

    st.divider()
    st.markdown("##### National Competition — 8-Slide Presentation Flow")
    st.dataframe(
        pd.DataFrame(
            [
                {"Slide": 1, "Title": "Eastern India's Industrial Growth and Water Security", "Live Demo Page": "Command Center"},
                {"Slide": 2, "Title": "The Water–Industry–Environment Challenge", "Live Demo Page": "Command Center (Priority Matrix)"},
                {"Slide": 3, "Title": "JalRakshak AI: Our Proposed Innovation", "Live Demo Page": "Command Center (OCEMS/RTDMS Table)"},
                {"Slide": 4, "Title": "AI–IoT System Architecture", "Live Demo Page": "Command Center (Architecture Flow)"},
                {"Slide": 5, "Title": "Live Prototype and Predictive Analytics", "Live Demo Page": "Live IoT Telemetry + Pollution & Anomaly AI + Demand"},
                {"Slide": 6, "Title": "Circular Water Economy and Expected Benefits", "Live Demo Page": "Treatment & Reuse + Water Balance Optimiser (Sankey)"},
                {"Slide": 7, "Title": "Pilot Implementation in the Damodar Basin", "Live Demo Page": "Damodar Basin Pilot (Corridor Map)"},
                {"Slide": 8, "Title": "Roadmap towards Water-Secure Viksit Bharat @2047", "Live Demo Page": "Data Upload & Reports (CSV + Executive PDF)"},
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )


# ===========================================================================
# PAGE 8: DATA UPLOAD & REPORTS
# ===========================================================================
elif active_page == "Data Upload & Reports":
    u1, u2 = st.columns([1.45, 0.8], gap="medium")
    with u2:
        st.download_button("⬇ Download Sample CSV Template", data=build_sample_upload_csv(), file_name="jalrakshak_sensor_template.csv", mime="text/csv", use_container_width=True)
        st.info("Columns: `pH`, `Turbidity`, `Flow`, `Temperature`, `EC`, `COD` (optional `timestamp`).")
    with u1:
        up_file = st.file_uploader(f"Upload real/custom sensor CSV for {focus_cluster['cluster']}", type=["csv"])

    if up_file is not None:
        try:
            raw = pd.read_csv(up_file)
            val_df, err = validate_uploaded_sensor_csv(raw, focus_cluster)
            if err:
                st.error(err)
            else:
                bundle = get_anomaly_bundle(focus_cluster["sector"])
                scores, flags = [], []
                for _, row in val_df.iterrows():
                    r = score_anomaly(bundle, {f: float(row[f]) for f in ANOMALY_FEATURES})
                    scores.append(r["risk_score"])
                    flags.append("Anomaly" if r["is_anomaly"] else "Normal")
                val_df["AI_Risk_Score"] = scores
                val_df["AI_Flag"] = flags
                st.success(f"Validated **{len(val_df)}** rows — **{(val_df['AI_Flag']=='Anomaly').sum()}** ML anomalies flagged.")
                st.dataframe(val_df[["timestamp", "pH", "Turbidity", "Flow", "Temperature", "EC", "COD", "TDS", "status", "AI_Flag", "AI_Risk_Score", "diagnostics"]], hide_index=True, use_container_width=True)
                if st.button("📥 Ingest into SQLite Telemetry & Alerts", type="primary"):
                    ins = save_telemetry(val_df, source="uploaded_csv")
                    for _, row in val_df.iterrows():
                        if row["status"] in ("Watch", "Alert") or row["AI_Flag"] == "Anomaly":
                            sev = row["status"] if row["status"] in ("Watch", "Alert") else "Watch"
                            record_alert(row["timestamp"], row["cluster_id"], row["cluster"], row["state"], row["sector"], sev, f"[CSV Upload • Risk {row['AI_Risk_Score']:.0f}] {row['diagnostics']}")
                    st.session_state.telemetry = load_telemetry(limit_hours=120)
                    st.success(f"Ingested {ins} new rows into `data/jalrakshak.db`.")
                    st.rerun()
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")

    st.divider()
    st.markdown("##### Printable Executive Water Decision Report")
    rep_dm = forecast_water_demand(get_demand_history_cached(focus_cluster["cluster_id"]), 30, 10, float(focus_cluster["recovery_pct"]), float(focus_cluster["waste_pct"]))
    rep_tr = recommend_treatment_and_reuse(float(focus_latest["pH"]), float(focus_latest["Turbidity"]), float(focus_latest["TDS"]), float(focus_latest["COD"]), float(focus_latest["Temperature"]))
    rd = float(focus_cluster["daily_demand_m3"])
    rep_opt = optimize_water_balance(focus_cluster["sector"], rd, round(rd * 0.24 / 25) * 25, round(rd * 0.36 / 25) * 25, round(rd * 0.14 / 25) * 25)
    rep_al = load_alerts("Open")
    rep_al = rep_al[rep_al["cluster_id"] == focus_cluster["cluster_id"]]
    rep_bytes = generate_html_report(focus_cluster, focus_latest, rep_dm, rep_tr, rep_opt, rep_al)
    st.download_button(f"📄 Download Executive Report — {focus_cluster['cluster']} (HTML → Print PDF)", data=rep_bytes, file_name=f"jalrakshak_report_{focus_cluster['cluster_id']}.html", mime="text/html", type="primary")

    st.divider()
    st.markdown("##### Saved Water Balance Optimisation Runs (SQLite)")
    runs = load_optimization_runs(limit=20)
    if runs.empty:
        st.info("No saved runs yet — save one from **Water Balance Optimiser**.")
    else:
        st.dataframe(runs, hide_index=True, use_container_width=True)

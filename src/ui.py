"""Enterprise SCADA / Palantir-inspired UI system for JalRakshak AI."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "navy": "#071f2e",
    "deep": "#0b3147",
    "ocean": "#0e5a78",
    "cyan": "#06b6d4",
    "teal": "#0d9488",
    "emerald": "#10b981",
    "amber": "#f59e0b",
    "crimson": "#ef4444",
    "ink": "#0f2230",
    "slate": "#475f70",
    "muted": "#6e8494",
    "border": "#d7e3eb",
    "surface": "#ffffff",
    "canvas": "#f1f5f8",
}

STATUS_COLOR = {
    "Normal": PALETTE["emerald"],
    "Watch": PALETTE["amber"],
    "Alert": PALETTE["crimson"],
}

PLOT_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#f8fbfd",
    font=dict(family="Inter, Segoe UI, system-ui, Arial, sans-serif", color="#162c3c", size=12),
    xaxis=dict(gridcolor="#e4edf3", zerolinecolor="#cfdde6", linecolor="#d7e3eb"),
    yaxis=dict(gridcolor="#e4edf3", zerolinecolor="#cfdde6", linecolor="#d7e3eb"),
)

SIDEBAR_LOGO_HTML = """
<div class="sb-brand">
  <div class="sb-logo-wrap">
    <svg viewBox="0 0 36 36" width="32" height="32" fill="none" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <linearGradient id="dropGrad" x1="6" y1="3" x2="30" y2="33" gradientUnits="userSpaceOnUse">
          <stop stop-color="#22d3ee"/>
          <stop offset="1" stop-color="#0284c7"/>
        </linearGradient>
      </defs>
      <path d="M18 3C18 3 7 15.2 7 22.5C7 28.575 11.925 33.5 18 33.5C24.075 33.5 29 28.575 29 22.5C29 15.2 18 3 18 3Z" fill="url(#dropGrad)"/>
      <path d="M13 23.5C13 26.2 15.1 28.5 17.8 28.7" stroke="rgba(255,255,255,0.75)" stroke-width="2" stroke-linecap="round"/>
      <circle cx="18" cy="21" r="2.2" fill="#ffffff" fill-opacity="0.92"/>
    </svg>
  </div>
  <div>
    <div class="sb-title">JalRakshak AI</div>
    <div class="sb-tagline">Viksit Bharat @2047 • SCADA</div>
  </div>
</div>
"""


def inject_global_css() -> None:
    """Inject SCADA/Palantir-inspired responsive CSS with zero horizontal overflow."""
    st.markdown(
        """
        <style>
          /* === Global Box Model & Anti-Overflow Guards === */
          *, *::before, *::after { box-sizing: border-box; }
          html, body, .stApp {
            overflow-x: hidden !important;
            background: #f1f5f8;
          }
          [data-testid="stAppViewContainer"],
          [data-testid="stMain"],
          section.main {
            overflow-x: hidden !important;
            max-width: 100vw !important;
          }
          .block-container {
            padding: 1rem 1.35rem 2.2rem 1.35rem !important;
            max-width: 100% !important;
            width: 100% !important;
            overflow-x: hidden !important;
          }
          /* Ensure Streamlit columns can shrink cleanly instead of overflowing */
          div[data-testid="stHorizontalBlock"] {
            flex-wrap: wrap !important;
            gap: 0.85rem !important;
          }
          div[data-testid="column"],
          div[data-testid="stColumn"] {
            min-width: 0 !important;
          }
          /* Subtle thin header bar so collapse button stays accessible */
          header[data-testid="stHeader"] {
            background: rgba(241,245,248,0.88) !important;
            backdrop-filter: blur(8px);
            height: 2.6rem !important;
          }
          [data-testid="stPlotlyChart"],
          .js-plotly-plot,
          .plot-container {
            max-width: 100% !important;
            overflow: hidden !important;
          }
          [data-testid="stDataFrame"] {
            max-width: 100% !important;
          }

          /* === Fixed Dark Navy / Teal Industrial Sidebar === */
          section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #061b29 0%, #092c40 55%, #0a3c4e 100%) !important;
            border-right: 1px solid rgba(34,211,238,0.18) !important;
            box-shadow: 4px 0 22px rgba(6,27,41,0.14);
          }
          section[data-testid="stSidebar"] > div:first-child {
            padding-top: 0.9rem !important;
          }
          /* Collapse arrow icon visibility */
          [data-testid="stSidebarCollapseButton"] svg,
          [data-testid="collapsedControl"] svg {
            color: #22d3ee !important;
            fill: #22d3ee !important;
          }
          [data-testid="collapsedControl"] {
            background: #072233 !important;
            border-radius: 8px !important;
          }

          /* Brand block */
          .sb-brand {
            display: flex;
            align-items: center;
            gap: 0.7rem;
            padding: 0.2rem 0.1rem 0.9rem 0.1rem;
            margin-bottom: 0.65rem;
            border-bottom: 1px solid rgba(148,197,214,0.18);
          }
          .sb-logo-wrap {
            width: 42px;
            height: 42px;
            border-radius: 10px;
            background: rgba(6,182,212,0.14);
            border: 1px solid rgba(34,211,238,0.34);
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 0 18px rgba(6,182,212,0.22);
          }
          .sb-title {
            font-size: 1.18rem;
            font-weight: 800;
            color: #f8fafc !important;
            letter-spacing: -0.02em;
            line-height: 1.15;
          }
          .sb-tagline {
            font-size: 0.68rem;
            font-weight: 600;
            color: #67e8f9 !important;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            margin-top: 0.15rem;
          }

          /* Force crystal-clear light text on sidebar labels & markdown */
          section[data-testid="stSidebar"] .stMarkdown,
          section[data-testid="stSidebar"] .stMarkdown p,
          section[data-testid="stSidebar"] .stCaption,
          section[data-testid="stSidebar"] .stCaption p,
          section[data-testid="stSidebar"] small {
            color: #cbd5e1 !important;
            font-size: 0.78rem !important;
          }
          section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
          section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
          section[data-testid="stSidebar"] .stRadio > label,
          section[data-testid="stSidebar"] .stRadio > label p,
          section[data-testid="stSidebar"] .stSelectbox > label,
          section[data-testid="stSidebar"] .stSelectbox > label p,
          section[data-testid="stSidebar"] .stMultiSelect > label,
          section[data-testid="stSidebar"] .stMultiSelect > label p {
            color: #94d2e5 !important;
            font-size: 0.7rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.08em !important;
            margin-bottom: 0.35rem !important;
          }

          /* Navigation radio items */
          section[data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 0.34rem !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label {
            position: relative;
            width: 100% !important;
            background: rgba(255,255,255,0.04) !important;
            border: 1px solid rgba(255,255,255,0.07) !important;
            border-left: 3px solid transparent !important;
            border-radius: 9px !important;
            padding: 0.56rem 0.75rem !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: transform 0.16s ease, background 0.16s ease, border-color 0.16s ease !important;
          }
          /* Hide ugly default radio dot ring for sleek nav feel */
          section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label p,
          section[data-testid="stSidebar"] div[role="radiogroup"] > label span,
          section[data-testid="stSidebar"] div[role="radiogroup"] > label div {
            color: #e2e8f0 !important;
            font-size: 0.87rem !important;
            font-weight: 500 !important;
            text-transform: none !important;
            letter-spacing: 0 !important;
            line-height: 1.25 !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(6,182,212,0.16) !important;
            border-color: rgba(34,211,238,0.34) !important;
            border-left-color: #22d3ee !important;
            transform: translateX(3px);
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover p {
            color: #ffffff !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: linear-gradient(90deg, rgba(6,182,212,0.32) 0%, rgba(13,148,136,0.18) 100%) !important;
            border: 1px solid rgba(34,211,238,0.52) !important;
            border-left: 3.5px solid #22d3ee !important;
            box-shadow: 0 2px 12px rgba(6,182,212,0.20);
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #ffffff !important;
            font-weight: 700 !important;
          }

          /* Sidebar select / multiselect crisp contrast */
          section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background: #f8fafc !important;
            border: 1px solid rgba(148,197,214,0.4) !important;
            border-radius: 8px !important;
            color: #0f2230 !important;
          }
          section[data-testid="stSidebar"] div[data-baseweb="select"] input,
          section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
            color: #0f2230 !important;
            fill: #0f2230 !important;
          }
          section[data-testid="stSidebar"] span[data-baseweb="tag"] {
            background: #0e5a78 !important;
            border-radius: 5px !important;
          }
          section[data-testid="stSidebar"] span[data-baseweb="tag"] span,
          section[data-testid="stSidebar"] span[data-baseweb="tag"] svg {
            color: #ffffff !important;
            fill: #ffffff !important;
          }
          section[data-testid="stSidebar"] hr {
            border-color: rgba(148,197,214,0.18) !important;
            margin: 0.9rem 0 !important;
          }
          .sb-footer-pill {
            background: rgba(6,182,212,0.12);
            border: 1px solid rgba(34,211,238,0.28);
            border-radius: 8px;
            padding: 0.55rem 0.7rem;
            font-size: 0.73rem;
            color: #bae6fd !important;
            line-height: 1.4;
          }

          /* === Top Command Header === */
          .cmd-bar {
            background: linear-gradient(120deg, #071f2e 0%, #0b3a54 55%, #0c6278 100%);
            border: 1px solid rgba(34,211,238,0.24);
            border-top: 3px solid #06b6d4;
            color: #ffffff;
            padding: 1rem 1.35rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            box-shadow: 0 8px 26px rgba(7,31,46,0.14);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            width: 100%;
          }
          .cmd-eyebrow {
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #67e8f9;
            margin-bottom: 0.18rem;
          }
          .cmd-title {
            font-size: 1.38rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
            margin: 0;
            line-height: 1.2;
          }
          .cmd-sub {
            font-size: 0.82rem;
            color: rgba(226,232,240,0.86);
            margin-top: 0.22rem;
          }
          .cmd-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
          }
          .chip {
            display: inline-flex;
            align-items: center;
            gap: 0.36rem;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.2);
            color: #f8fafc;
          }
          .chip-live { background: rgba(16,185,129,0.22); border-color: rgba(110,231,183,0.45); color: #d1fae5; }
          .chip-alert { background: rgba(239,68,68,0.28); border-color: rgba(252,165,165,0.55); color: #fee2e2; }
          .chip-demo { background: rgba(245,158,11,0.22); border-color: rgba(253,230,138,0.48); color: #fef3c7; }
          .pulse-dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: currentColor;
            box-shadow: 0 0 0 3px rgba(255,255,255,0.12);
            animation: pulseGlow 2.2s infinite;
          }
          @keyframes pulseGlow {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.5; transform: scale(0.85); }
          }

          /* === Responsive CSS Grid KPI Cards (NEVER overflow) === */
          .kpi-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
            gap: 0.85rem;
            margin-bottom: 1.05rem;
            width: 100%;
          }
          .kpi-card {
            background: #ffffff;
            border: 1px solid #d7e3eb;
            border-top: 3px solid #0e5a78;
            border-radius: 11px;
            padding: 0.88rem 1rem;
            box-shadow: 0 2px 10px rgba(7,31,46,0.045);
            min-width: 0;
            transition: transform 0.14s ease, box-shadow 0.14s ease;
          }
          .kpi-card:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 18px rgba(7,31,46,0.08);
          }
          .kpi-card.cyan { border-top-color: #06b6d4; }
          .kpi-card.emerald { border-top-color: #10b981; }
          .kpi-card.amber { border-top-color: #f59e0b; }
          .kpi-card.crimson { border-top-color: #ef4444; }
          .kpi-label {
            font-size: 0.69rem;
            font-weight: 700;
            color: #5b7282;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
          }
          .kpi-value {
            font-size: clamp(1.18rem, 1.8vw, 1.52rem);
            font-weight: 800;
            color: #0b2232;
            font-variant-numeric: tabular-nums;
            margin: 0.24rem 0 0.2rem 0;
            line-height: 1.15;
            overflow-wrap: anywhere;
          }
          .kpi-unit {
            font-size: 0.78rem;
            font-weight: 600;
            color: #647c8c;
            margin-left: 0.16rem;
          }
          .kpi-sub {
            font-size: 0.74rem;
            font-weight: 600;
            color: #4f6b7d;
          }
          .kpi-sub.good { color: #059669; }
          .kpi-sub.warn { color: #b45309; }
          .kpi-sub.bad { color: #b91c1c; }

          /* Responsive Sensor Tile Grid (Live SCADA Telemetry) */
          .sensor-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(136px, 1fr));
            gap: 0.7rem;
            margin: 0.75rem 0 1rem 0;
            width: 100%;
          }
          .sensor-tile {
            background: #ffffff;
            border: 1px solid #d7e3eb;
            border-left: 4px solid #06b6d4;
            border-radius: 10px;
            padding: 0.68rem 0.8rem;
            box-shadow: 0 2px 8px rgba(7,31,46,0.035);
            min-width: 0;
          }
          .sensor-tile.alert { border-left-color: #ef4444; background: #fff9f9; }
          .sensor-tile.watch { border-left-color: #f59e0b; background: #fffdf5; }
          .sensor-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.3rem;
          }
          .sensor-label {
            font-size: 0.69rem;
            font-weight: 700;
            color: #5b7282;
            text-transform: uppercase;
            letter-spacing: 0.05em;
          }
          .sensor-state-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #10b981;
            flex-shrink: 0;
          }
          .sensor-tile.watch .sensor-state-dot { background: #f59e0b; }
          .sensor-tile.alert .sensor-state-dot { background: #ef4444; }
          .sensor-val {
            font-size: 1.24rem;
            font-weight: 800;
            color: #0b2232;
            font-variant-numeric: tabular-nums;
            margin: 0.22rem 0 0.1rem 0;
            line-height: 1.15;
          }
          .sensor-unit { font-size: 0.7rem; font-weight: 600; color: #6c8291; }
          .sensor-delta { font-size: 0.72rem; color: #5b7282; font-variant-numeric: tabular-nums; }

          /* Panel section headers & white containers */
          .panel-head {
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            border-bottom: 1.5px solid #d7e3eb;
            padding-bottom: 0.35rem;
            margin: 0.35rem 0 0.65rem 0;
          }
          .panel-title {
            font-size: 0.94rem;
            font-weight: 700;
            color: #0b293b;
            letter-spacing: -0.01em;
          }
          .panel-meta {
            font-size: 0.7rem;
            font-weight: 600;
            color: #647c8c;
            text-transform: uppercase;
            letter-spacing: 0.05em;
          }
          .card {
            background: #ffffff;
            border: 1px solid #d7e3eb;
            border-radius: 11px;
            padding: 0.95rem 1.1rem;
            box-shadow: 0 2px 10px rgba(7,31,46,0.035);
            margin-bottom: 0.75rem;
            max-width: 100%;
            overflow: hidden;
          }

          /* Architecture blocks */
          .arch-box {
            border-radius: 9px;
            padding: 0.58rem 0.85rem;
            text-align: center;
            font-size: 0.83rem;
            line-height: 1.35;
          }
          .arch-industry { background: #edf2f5; border: 1px solid #c9d6de; color: #162b38; }
          .arch-iot { background: #e3f4f8; border: 1px solid #a8d8e6; color: #0a4c66; }
          .arch-core {
            background: linear-gradient(125deg, #072233 0%, #0e5a78 100%);
            border-top: 2px solid #22d3ee;
            color: #f8fafc;
            box-shadow: 0 4px 12px rgba(7,34,51,0.18);
          }
          .arch-out-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 0.4rem;
          }
          .arch-out { background: #f8fbfd; border: 1.5px solid #0e7490; color: #0a4c66; font-size: 0.78rem; padding: 0.48rem 0.4rem; }
          .arch-goal { background: #e6f7ef; border: 1px solid #86d6b0; color: #065f46; font-weight: 700; }
          .arch-arrow { text-align: center; color: #647c8c; font-size: 0.9rem; line-height: 1.1; margin: 0.14rem 0; }

          /* Treatment stage cards */
          .stage-card {
            background: #ffffff;
            border: 1px solid #d7e3eb;
            border-left: 4px solid #06b6d4;
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.5rem;
          }
          .stage-high { border-left-color: #ef4444; }
          .stage-medium { border-left-color: #f59e0b; }
          .stage-low { border-left-color: #10b981; }

          /* Streamlit built-in metric safety net for sub-pages */
          div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d7e3eb;
            border-top: 3px solid #0e5a78;
            border-radius: 10px;
            padding: 0.72rem 0.9rem;
            box-shadow: 0 2px 8px rgba(7,31,46,0.035);
            min-width: 0;
          }
          div[data-testid="stMetricLabel"] p {
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            color: #5b7282 !important;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            white-space: normal !important;
          }
          div[data-testid="stMetricValue"] {
            font-size: clamp(1.05rem, 1.5vw, 1.38rem) !important;
            font-weight: 800 !important;
            color: #0b2232 !important;
            font-variant-numeric: tabular-nums;
          }

          /* Status pills */
          .pill {
            display: inline-block;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.02em;
          }
          .pill-normal { background: #d1fae5; color: #065f46; }
          .pill-watch { background: #fef3c7; color: #92400e; }
          .pill-alert { background: #fee2e2; color: #991b1b; }

          /* Buttons polish */
          .stButton > button, .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
            font-size: 0.85rem;
          }
          /* Mobile/small laptop adjustments */
          @media (max-width: 900px) {
            .block-container { padding: 0.75rem 0.85rem 1.8rem 0.85rem !important; }
            .cmd-title { font-size: 1.15rem; }
            .arch-out-grid { grid-template-columns: 1fr; }
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_panel_header(title: str, meta: str = "") -> None:
    """Render a crisp SCADA-style section header bar."""
    meta_html = f'<span class="panel-meta">{meta}</span>' if meta else ""
    st.markdown(
        f'<div class="panel-head"><span class="panel-title">{title}</span>{meta_html}</div>',
        unsafe_allow_html=True,
    )


def render_kpi_grid(cards: list[dict[str, str]]) -> None:
    """Render a responsive auto-fit KPI card grid that never overflows horizontally."""
    items = []
    for c in cards:
        accent = c.get("accent", "cyan")
        sub_cls = c.get("sub_class", "")
        unit_html = f'<span class="kpi-unit">{c["unit"]}</span>' if c.get("unit") else ""
        items.append(
            f"""
            <div class="kpi-card {accent}">
              <div class="kpi-label">{c['label']}</div>
              <div class="kpi-value">{c['value']}{unit_html}</div>
              <div class="kpi-sub {sub_cls}">{c.get('sub', '')}</div>
            </div>
            """
        )
    st.markdown(f'<div class="kpi-grid">{"".join(items)}</div>', unsafe_allow_html=True)


def apply_plotly_theme(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply consistent sleek visual styling to any Plotly figure."""
    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        height=height,
        margin=dict(l=14, r=14, t=30, b=16),
    )
    return fig

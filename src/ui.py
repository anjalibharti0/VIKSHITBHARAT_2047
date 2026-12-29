"""Reusable visual styling and Plotly helpers for JalRakshak AI."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

PALETTE = {
    "deep": "#063347",
    "ocean": "#0b6e8a",
    "teal": "#0e9aa7",
    "emerald": "#1f8a5b",
    "amber": "#d97706",
    "crimson": "#c92a2a",
    "slate": "#486070",
    "muted": "#7b8f9e",
    "border": "#dce7ee",
    "bg_card": "#ffffff",
}

STATUS_COLOR = {
    "Normal": PALETTE["emerald"],
    "Watch": PALETTE["amber"],
    "Alert": PALETTE["crimson"],
}

PLOT_LAYOUT_BASE = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(248,251,253,0.9)",
    font=dict(family="Segoe UI, Inter, Arial, sans-serif", color="#1b3040", size=12),
    xaxis=dict(gridcolor="#e4edf2", zerolinecolor="#d5e2ea"),
    yaxis=dict(gridcolor="#e4edf2", zerolinecolor="#d5e2ea"),
)


def inject_global_css() -> None:
    """Inject cohesive enterprise water-tech command-center CSS."""
    st.markdown(
        """
        <style>
          /* Tighter executive layout */
          .block-container {
            padding-top: 1.1rem;
            padding-bottom: 2rem;
            max-width: 1440px;
          }

          /* Sidebar identity & polish */
          section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #062b3b 0%, #093d54 62%, #0a4d62 100%);
            border-right: 1px solid rgba(255,255,255,0.08);
          }
          section[data-testid="stSidebar"] .stMarkdown,
          section[data-testid="stSidebar"] .stMarkdown p,
          section[data-testid="stSidebar"] .stCaption,
          section[data-testid="stSidebar"] .stCaption p,
          section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
          section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
            color: #eef6fa !important;
          }
          section[data-testid="stSidebar"] .stSelectbox > label,
          section[data-testid="stSidebar"] .stMultiSelect > label,
          section[data-testid="stSidebar"] .stRadio > label,
          section[data-testid="stSidebar"] .stSelectbox > label p,
          section[data-testid="stSidebar"] .stMultiSelect > label p,
          section[data-testid="stSidebar"] .stRadio > label p {
            color: #c2dfeb !important;
            font-size: 0.78rem !important;
            font-weight: 700 !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
          }
          section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
            background: #f4f9fc !important;
            border: 1px solid rgba(255,255,255,0.22) !important;
            color: #102433 !important;
          }
          section[data-testid="stSidebar"] div[data-baseweb="select"] input,
          section[data-testid="stSidebar"] div[data-baseweb="select"] svg {
            color: #102433 !important;
            fill: #102433 !important;
          }
          section[data-testid="stSidebar"] span[data-baseweb="tag"] {
            background: #0b6e8a !important;
            color: #ffffff !important;
            border-radius: 6px !important;
          }
          section[data-testid="stSidebar"] span[data-baseweb="tag"] span,
          section[data-testid="stSidebar"] span[data-baseweb="tag"] svg {
            color: #ffffff !important;
            fill: #ffffff !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background: rgba(255,255,255,0.06);
            border: 1px solid rgba(255,255,255,0.12);
            border-radius: 8px;
            padding: 0.44rem 0.68rem;
            margin-bottom: 0.28rem;
            text-transform: none !important;
            letter-spacing: 0 !important;
            font-size: 0.9rem !important;
            color: #f4f9fc !important;
            transition: all 0.15s ease;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] label p,
          section[data-testid="stSidebar"] div[role="radiogroup"] label span,
          section[data-testid="stSidebar"] div[role="radiogroup"] label div {
            color: #f4f9fc !important;
            font-size: 0.9rem !important;
            text-transform: none !important;
            letter-spacing: 0 !important;
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background: rgba(14,154,167,0.32);
            border-color: rgba(14,154,167,0.55);
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
            background: rgba(14,154,167,0.48);
            border-color: rgba(125,211,252,0.68);
          }
          section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {
            color: #ffffff !important;
            font-weight: 700 !important;
          }
          section[data-testid="stSidebar"] hr {
            border-color: rgba(255,255,255,0.18);
          }
          .stButton > button, .stDownloadButton > button {
            border-radius: 8px;
            font-weight: 600;
          }

          /* Top command bar */
          .cmd-bar {
            background: linear-gradient(125deg, #063347 0%, #0a5872 58%, #0d858c 100%);
            color: #ffffff;
            padding: 1.05rem 1.45rem;
            border-radius: 14px;
            margin-bottom: 0.9rem;
            box-shadow: 0 8px 24px rgba(6, 51, 71, 0.16);
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.8rem;
          }
          .cmd-title {
            font-size: 1.42rem;
            font-weight: 700;
            letter-spacing: -0.015em;
            margin: 0;
          }
          .cmd-sub {
            font-size: 0.85rem;
            color: rgba(255,255,255,0.86);
            margin-top: 0.15rem;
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
            gap: 0.35rem;
            padding: 0.25rem 0.68rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            background: rgba(255,255,255,0.14);
            border: 1px solid rgba(255,255,255,0.22);
            color: #ffffff;
          }
          .chip-live { background: rgba(31,138,91,0.38); border-color: rgba(134,239,172,0.45); }
          .chip-alert { background: rgba(201,42,42,0.42); border-color: rgba(255,168,168,0.5); }
          .chip-demo { background: rgba(217,119,6,0.30); border-color: rgba(253,230,138,0.45); }

          /* Clean SaaS metric cards */
          div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #dce7ee;
            border-radius: 12px;
            padding: 0.8rem 1rem;
            box-shadow: 0 2px 10px rgba(16, 36, 51, 0.04);
          }
          div[data-testid="stMetricLabel"] {
            font-size: 0.78rem;
            font-weight: 600;
            color: #536a7a;
            text-transform: uppercase;
            letter-spacing: 0.03em;
          }
          div[data-testid="stMetricValue"] {
            font-size: 1.5rem;
            font-weight: 700;
            color: #0b2d40;
          }

          /* Section white cards */
          .card {
            background: #ffffff;
            border: 1px solid #dce7ee;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 10px rgba(16, 36, 51, 0.035);
            margin-bottom: 0.8rem;
          }
          .sensor-tile {
            background: #ffffff;
            border: 1px solid #dce7ee;
            border-top: 3px solid #0b6e8a;
            border-radius: 10px;
            padding: 0.65rem 0.75rem;
            box-shadow: 0 2px 8px rgba(16, 36, 51, 0.03);
            text-align: left;
          }
          .sensor-tile.alert { border-top-color: #c92a2a; background: #fff9f9; }
          .sensor-tile.watch { border-top-color: #d97706; background: #fffdf5; }
          .sensor-label { font-size: 0.7rem; font-weight: 700; color: #5b7282; text-transform: uppercase; letter-spacing: 0.04em; }
          .sensor-val { font-size: 1.28rem; font-weight: 700; color: #0b2d40; margin: 0.12rem 0; }
          .sensor-delta { font-size: 0.74rem; color: #5c7484; }

          /* Architecture boxes */
          .arch-box {
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
            text-align: center;
            margin: 0.2rem auto;
            font-size: 0.86rem;
          }
          .arch-industry { background: #edf2f5; border: 1px solid #cbd7df; color: #1a2d3a; }
          .arch-iot { background: #e5f3f7; border: 1px solid #b5d6e2; color: #0b4f6c; }
          .arch-core {
            background: linear-gradient(135deg, #063b52 0%, #0b6682 100%);
            color: #ffffff;
            box-shadow: 0 4px 14px rgba(6, 59, 82, 0.2);
          }
          .arch-out { background: #f8fbfd; border: 1.5px solid #2b86a3; color: #0b4f6c; font-size: 0.82rem; }
          .arch-goal { background: #e6f5ec; border: 1px solid #a2d5b6; color: #175c33; font-weight: 700; }
          .arch-arrow { text-align: center; color: #647c8c; font-size: 1rem; line-height: 1.05; }

          /* Treatment stage cards */
          .stage-card {
            background: #f9fcfe;
            border-left: 4px solid #0e9aa7;
            border-top: 1px solid #dce7ee;
            border-right: 1px solid #dce7ee;
            border-bottom: 1px solid #dce7ee;
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            margin-bottom: 0.5rem;
          }
          .stage-high { border-left-color: #c92a2a; }
          .stage-medium { border-left-color: #d97706; }
          .stage-low { border-left-color: #1f8a5b; }

          /* Status pills */
          .pill {
            display: inline-block;
            padding: 0.16rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 700;
          }
          .pill-normal { background: #d6f5e3; color: #165b33; }
          .pill-watch { background: #fff1cc; color: #854d0e; }
          .pill-alert { background: #ffe0e0; color: #a51111; }

          .dot {
            display: inline-block;
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background: currentColor;
          }
        </style>
        """,
        unsafe_allow_html=True,
    )


def apply_plotly_theme(fig: go.Figure, height: int = 320) -> go.Figure:
    """Apply consistent sleek visual styling to any Plotly figure."""
    fig.update_layout(
        **PLOT_LAYOUT_BASE,
        height=height,
        margin=dict(l=12, r=12, t=28, b=12),
    )
    return fig


def make_sparkline(values: list[float], color: str = "#0b6e8a", height: int = 58) -> go.Figure:
    """Create a sleek borderless Plotly sparkline for sensor KPI tiles."""
    fig = go.Figure(
        go.Scatter(
            y=values,
            mode="lines",
            line=dict(color=color, width=2),
            fill="tozeroy",
            fillcolor="rgba(11,110,138,0.10)" if color == "#0b6e8a" else "rgba(201,42,42,0.10)",
            hoverinfo="y",
        )
    )
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=2, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig

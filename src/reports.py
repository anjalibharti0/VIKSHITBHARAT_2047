"""CSV ingestion helpers and downloadable HTML executive report generator."""

from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

from src.data import EC_TO_TDS_FACTOR, evaluate_reading_status

REQUIRED_SENSOR_COLS = ["pH", "Turbidity", "Flow", "Temperature", "EC", "COD"]


def build_sample_upload_csv() -> bytes:
    """Return a clean sample CSV matching the expected sensor upload schema."""
    sample = pd.DataFrame(
        [
            {"timestamp": "2026-12-29 08:00:00", "pH": 7.3, "Turbidity": 8.4, "Flow": 44.0, "Temperature": 30.8, "EC": 1120, "COD": 135},
            {"timestamp": "2026-12-29 09:00:00", "pH": 7.2, "Turbidity": 9.8, "Flow": 46.5, "Temperature": 31.6, "EC": 1180, "COD": 148},
            {"timestamp": "2026-12-29 10:00:00", "pH": 5.8, "Turbidity": 29.5, "Flow": 58.0, "Temperature": 33.4, "EC": 2340, "COD": 265},
            {"timestamp": "2026-12-29 11:00:00", "pH": 4.9, "Turbidity": 38.2, "Flow": 66.0, "Temperature": 35.1, "EC": 2680, "COD": 310},
            {"timestamp": "2026-12-29 12:00:00", "pH": 6.9, "Turbidity": 14.0, "Flow": 49.0, "Temperature": 32.0, "EC": 1420, "COD": 168},
        ]
    )
    return sample.to_csv(index=False).encode("utf-8")


def validate_uploaded_sensor_csv(
    df: pd.DataFrame,
    cluster_row: pd.Series,
) -> tuple[pd.DataFrame | None, str | None]:
    """Validate uploaded CSV and enrich with cluster metadata, TDS, and status."""
    col_map = {c.strip().lower(): c for c in df.columns}
    rename = {}
    for req in REQUIRED_SENSOR_COLS:
        if req.lower() not in col_map:
            return None, f"Missing required column: `{req}`. Required columns: {', '.join(REQUIRED_SENSOR_COLS)}"
        rename[col_map[req.lower()]] = req

    if "timestamp" in col_map:
        rename[col_map["timestamp"]] = "timestamp"

    out = df.rename(columns=rename).copy()

    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce")
        if out["timestamp"].isna().any():
            return None, "One or more `timestamp` values could not be parsed as dates/times."
    else:
        out["timestamp"] = pd.date_range(
            end=pd.Timestamp.now().floor("h"), periods=len(out), freq="h"
        )

    for req in REQUIRED_SENSOR_COLS:
        out[req] = pd.to_numeric(out[req], errors="coerce")
        if out[req].isna().any():
            return None, f"Column `{req}` contains non-numeric or missing values."

    out["TDS"] = (out["EC"] * EC_TO_TDS_FACTOR).round(0)
    out["cluster_id"] = cluster_row["cluster_id"]
    out["cluster"] = cluster_row["cluster"]
    out["state"] = cluster_row["state"]
    out["sector"] = cluster_row["sector"]
    out["river_basin"] = cluster_row["river_basin"]

    statuses, reasons = [], []
    for _, row in out.iterrows():
        s, r = evaluate_reading_status(row)
        statuses.append(s)
        reasons.append("; ".join(r) if r else "Within demo baseline")
    out["status"] = statuses
    out["diagnostics"] = reasons
    return out.sort_values("timestamp").reset_index(drop=True), None


def generate_html_report(
    cluster: pd.Series,
    latest_reading: pd.Series,
    demand_summary: dict,
    treatment_summary: dict,
    opt_summary: dict,
    open_alerts_df: pd.DataFrame,
) -> bytes:
    """Create a print-ready standalone HTML executive report for the focus cluster."""
    generated_at = datetime.now().strftime("%d %b %Y, %H:%M")

    stages_html = "".join(
        f"<li><strong>{html.escape(s['stage'])}</strong> ({html.escape(s['priority'])} priority) — "
        f"{html.escape(s['process'])} <em>[{html.escape(s['trigger'])}]</em></li>"
        for s in treatment_summary["stages"]
    )

    if open_alerts_df.empty:
        alerts_html = "<p>No open Watch/Alert events recorded for this cluster.</p>"
    else:
        rows = "".join(
            f"<tr><td>{html.escape(str(r['created_at']))}</td>"
            f"<td>{html.escape(str(r['severity']))}</td>"
            f"<td>{html.escape(str(r['status']))}</td>"
            f"<td>{html.escape(str(r['summary']))}</td></tr>"
            for _, r in open_alerts_df.head(15).iterrows()
        )
        alerts_html = (
            "<table><thead><tr><th>Time</th><th>Severity</th><th>Workflow Status</th><th>Summary</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )

    pathways_rows = "".join(
        f"<tr><td>{html.escape(str(r['Reuse Pathway']))}</td>"
        f"<td>{html.escape(str(r['Status']))}</td>"
        f"<td>{html.escape(str(r['Action']))}</td></tr>"
        for _, r in treatment_summary["pathways"].iterrows()
    )

    report = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>JalRakshak AI Report — {html.escape(cluster['cluster'])}</title>
<style>
  body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1a2b38; margin: 2rem auto; max-width: 900px; line-height: 1.5; }}
  .header {{ background: linear-gradient(135deg, #063b52, #0e8a8a); color: white; padding: 1.4rem 1.8rem; border-radius: 10px; }}
  .header h1 {{ margin: 0 0 0.25rem 0; font-size: 1.6rem; }}
  .header p {{ margin: 0; opacity: 0.92; font-size: 0.95rem; }}
  .notice {{ background: #fff9db; border: 1px solid #ffe066; color: #6b5300; padding: 0.5rem 0.9rem; border-radius: 6px; font-size: 0.85rem; margin: 1rem 0; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; margin: 1rem 0; }}
  .card {{ background: #f4f9fb; border: 1px solid #d5e6ee; border-radius: 8px; padding: 0.75rem; }}
  .card .label {{ font-size: 0.78rem; color: #4a6070; }}
  .card .val {{ font-size: 1.25rem; font-weight: 700; color: #063b52; }}
  h2 {{ color: #063b52; border-bottom: 2px solid #d5e6ee; padding-bottom: 0.25rem; margin-top: 1.6rem; font-size: 1.15rem; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 0.5rem; font-size: 0.88rem; }}
  th, td {{ border: 1px solid #d5e6ee; padding: 0.45rem 0.6rem; text-align: left; }}
  th {{ background: #eaf3f7; color: #063b52; }}
  .footer {{ margin-top: 2rem; font-size: 0.8rem; color: #5c7080; text-align: center; }}
</style>
</head>
<body>
  <div class="header">
    <h1>💧 JalRakshak AI — Executive Water Decision Report</h1>
    <p>Viksit Bharat @2047 | Cluster: <strong>{html.escape(cluster['cluster'])}</strong> ({html.escape(cluster['state'])} • {html.escape(cluster['sector'])} • {html.escape(cluster['river_basin'])} Basin) | Generated: {generated_at}</p>
  </div>
  <div class="notice">
    <strong>Prototype Disclaimer:</strong> Generated using JalRakshak AI prototype models. Unless CSV telemetry was uploaded, sensor values, forecasts, and cost savings reflect simulated demonstration data.
  </div>

  <h2>1. Executive Snapshot</h2>
  <div class="grid">
    <div class="card"><div class="label">Latest pH / Turbidity</div><div class="val">{latest_reading['pH']:.2f} / {latest_reading['Turbidity']:.1f} NTU</div></div>
    <div class="card"><div class="label">Forecast Avg Demand</div><div class="val">{demand_summary['avg_total']:,.0f} m³/day</div></div>
    <div class="card"><div class="label">Freshwater Reduction</div><div class="val">{opt_summary['fresh_saved_pct']:.1f}%</div></div>
    <div class="card"><div class="label">Annual Savings (LP)</div><div class="val">{opt_summary['annual_saved_ml']:,.1f} ML/yr</div></div>
  </div>

  <h2>2. Water Balance Optimisation Summary</h2>
  <table>
    <thead><tr><th>Metric</th><th>Baseline (Ad-hoc)</th><th>AI-Optimised (LP HiGHS)</th><th>Improvement</th></tr></thead>
    <tbody>
      <tr><td>Freshwater Withdrawal (m³/day)</td><td>{opt_summary['baseline_fresh']:,.1f}</td><td>{opt_summary['opt_fresh']:,.1f}</td><td>-{opt_summary['fresh_saved_m3']:,.1f} m³/day</td></tr>
      <tr><td>Recycled / Alternative Water (m³/day)</td><td>{opt_summary['baseline_recycled']:,.1f}</td><td>{opt_summary['opt_recycled']:,.1f}</td><td>+{opt_summary['fresh_saved_m3']:,.1f} m³/day</td></tr>
      <tr><td>Demand Forecast Holdout Error (MAPE)</td><td colspan="3">{demand_summary['mape']:.2f}% (MAE: {demand_summary['mae']:.1f} m³/day, RMSE: {demand_summary['rmse']:.1f} m³/day)</td></tr>
    </tbody>
  </table>

  <h2>3. Recommended Treatment Train</h2>
  <ul>{stages_html}</ul>

  <h2>4. Reuse Pathway Assessment</h2>
  <table>
    <thead><tr><th>Reuse Pathway</th><th>Status</th><th>Action</th></tr></thead>
    <tbody>{pathways_rows}</tbody>
  </table>

  <h2>5. Open / Recent Pollution Alerts</h2>
  {alerts_html}

  <div class="footer">JalRakshak AI – Viksit Bharat @2047 • Eastern India Intelligent Industrial Water Management Prototype</div>
</body>
</html>
"""
    return report.encode("utf-8")

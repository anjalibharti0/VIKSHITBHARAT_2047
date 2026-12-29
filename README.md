# 💧 JalRakshak AI — Viksit Bharat @2047

An interactive AI-enabled intelligent water management, pollution prevention, and industrial water recycling decision-support prototype for **Eastern India** (**Jharkhand, Odisha, and West Bengal**) covering **Steel**, **Coal Mining**, and **Thermal Power** clusters.

> **Prototype Disclaimer:** Built-in sensor streams, cluster water stress scores, regulatory-style demo thresholds, and tariff savings are **simulated** for demonstration and academic/hackathon evaluation. You can also upload your own industrial sensor CSV in the **Data Upload & Reports** tab.

---

## Architecture & Modules

```
Industries & Mining (Steel • Coal • Thermal Power)
        ↓
IoT Sensors & Industrial Data (pH • Turbidity • Flow • Temperature • EC + COD/TDS)
        ↓
JalRakshak AI Core
  • Pollution anomaly detection (Isolation Forest + z-score XAI)
  • Short-term COD forecasting (Random Forest Regressor)
  • Water demand forecasting (Ridge regression + seasonality + backtest)
  • Treatment train & reuse recommendations
  • Water balance optimisation (Constrained Linear Programming — HiGHS)
        ↓
Pollution Early Warning  |  Wastewater Recycling  |  Freshwater Conservation
        ↓
Water-secure and Sustainable Eastern India
```

## Key Features

1. **Overview & Map** — Dynamic KPIs, visual system architecture, interactive Eastern India `scatter_geo` cluster map across Damodar, Subarnarekha, Brahmani, and Hooghly basins, and 5-module summary table.
2. **Real-Time Monitoring** — SQLite-backed hourly IoT telemetry stream with interactive `Simulate Next Hour`, `Inject Incident`, and `Reset` controls, sensor trend plots with demo limits, regional snapshot, and CSV download.
3. **Pollution & Anomaly AI** — Sector-calibrated Isolation Forest anomaly detector with quick incident presets, risk gauge, z-score explainability chart, Random Forest COD breach forecaster, and a persistent **Acknowledge / Mark Resolved** alert queue.
4. **Demand Forecasting** — Ridge time-series demand forecaster with 30-day holdout accuracy (`MAE`, `RMSE`, `MAPE`), forecast horizon slider, industrial output growth scenario, and uncertainty band.
5. **Treatment & Reuse** — Multi-parameter treatment chain recommender (with ZLD trigger), ranked reuse suitability pathways, and annual freshwater & cost savings calculator (`ML/yr`, illustrative `₹ Lakhs/yr`).
6. **Water Balance Optimisation** — Linear Program (`scipy.optimize.linprog` / HiGHS) minimizing freshwater withdrawal across 4 sources (`Freshwater`, `RO Recycled`, `Treated ETP`, `Rainwater / Mine Sump`) and 5 sinks while enforcing quality compatibility constraints, visualized with an interactive **Plotly Sankey diagram**. Save runs directly to SQLite.
7. **Data Upload & Reports** — Download a sample CSV template, upload your own IoT CSV for validation & live ML anomaly scoring, ingest it into SQLite (`data/jalrakshak.db`), view saved optimisation runs, and download a print-ready **HTML Executive Report** (`Ctrl+P` → Save as PDF).

## Project Structure

```
.
├── app.py               # Main Streamlit dashboard (8 interactive tabs)
├── requirements.txt     # Python dependencies
├── data/
│   └── jalrakshak.db    # Auto-created SQLite DB (telemetry, alerts, optimisation runs)
└── src/
    ├── __init__.py
    ├── data.py          # Eastern India clusters, baselines, telemetry & demand generators
    ├── models.py        # IsolationForest, RandomForest, Ridge, treatment rules, HiGHS LP
    ├── storage.py       # SQLite persistence & alert workflow CRUD
    └── reports.py       # CSV validation & standalone HTML executive report builder
```

## Quick Start

```powershell
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## CSV Upload Schema

Required columns (case-insensitive): `pH`, `Turbidity`, `Flow`, `Temperature`, `EC`, `COD`.  
Optional column: `timestamp` (e.g., `2026-12-29 08:00:00`).  
A downloadable template is available directly inside the **Data Upload & Reports** tab.

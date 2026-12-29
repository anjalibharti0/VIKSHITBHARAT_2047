"""AI, forecasting, recommendation, and water balance optimization models.

Models in this module run on simulated data for prototype demonstration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from src.data import (
    COMPATIBILITY,
    SECTOR_BASELINES,
    SINK_SHARES,
    WATER_SINKS,
    WATER_SOURCES,
)

ANOMALY_FEATURES = ["pH", "Turbidity", "Flow", "Temperature", "EC", "COD"]


def train_anomaly_detector(sector: str) -> dict:
    """Train a sector-calibrated Isolation Forest anomaly detector."""
    base = SECTOR_BASELINES[sector]
    seed_offset = {"Steel": 11, "Coal": 23, "Thermal Power": 37}.get(sector, 3)
    rng = np.random.default_rng(seed_offset)

    n = 700
    data = {
        feat: rng.normal(base[feat][0], base[feat][1], n)
        for feat in ANOMALY_FEATURES
    }
    df_normal = pd.DataFrame(data)
    df_normal["pH"] = df_normal["pH"].clip(6.2, 8.8)
    for feat in ["Turbidity", "Flow", "Temperature", "EC", "COD"]:
        df_normal[feat] = df_normal[feat].clip(lower=1.0)

    scaler = StandardScaler().fit(df_normal[ANOMALY_FEATURES])
    X_scaled = scaler.transform(df_normal[ANOMALY_FEATURES])
    model = IsolationForest(
        n_estimators=160, contamination=0.03, random_state=42
    ).fit(X_scaled)

    return {
        "model": model,
        "scaler": scaler,
        "baseline": base,
        "feature_means": df_normal[ANOMALY_FEATURES].mean().to_dict(),
        "feature_stds": df_normal[ANOMALY_FEATURES].std().to_dict(),
    }


def score_anomaly(bundle: dict, reading: dict[str, float]) -> dict:
    """Predict anomaly status, severity score (0-100), and per-sensor z-scores."""
    row_df = pd.DataFrame([{f: float(reading[f]) for f in ANOMALY_FEATURES}])
    X_scaled = bundle["scaler"].transform(row_df)
    pred = int(bundle["model"].predict(X_scaled)[0])
    # decision_function: positive = normal, negative = anomalous
    raw_decision = float(bundle["model"].decision_function(X_scaled)[0])
    # Map decision value roughly to a 0-100 risk score
    risk_score = float(np.clip((0.18 - raw_decision) / 0.36 * 100.0, 0.0, 100.0))

    z_scores = {}
    for feat in ANOMALY_FEATURES:
        mu = bundle["feature_means"][feat]
        sd = max(bundle["feature_stds"][feat], 1e-6)
        z_scores[feat] = round((float(reading[feat]) - mu) / sd, 2)

    return {
        "is_anomaly": pred == -1,
        "decision_value": round(raw_decision, 4),
        "risk_score": round(risk_score, 1),
        "z_scores": z_scores,
    }


def train_cod_forecaster() -> RandomForestRegressor:
    """Train a Random Forest model predicting next-step COD delta from last 3 deltas."""
    rng = np.random.default_rng(7)
    X, y = [], []
    for _ in range(420):
        slope = rng.uniform(-3.0, 22.0)
        series = 105.0 + slope * np.arange(14) + rng.normal(0, 4.0, 14)
        diffs = np.diff(series)
        for i in range(3, len(diffs)):
            X.append(diffs[i - 3 : i])
            y.append(diffs[i])
    return RandomForestRegressor(
        n_estimators=100, min_samples_leaf=5, random_state=42
    ).fit(np.array(X), np.array(y))


def forecast_cod(
    model: RandomForestRegressor,
    base_cod: float,
    trend_per_hr: float,
    horizon: int = 6,
    limit: float = 250.0,
) -> dict:
    """Simulate recent 7-hour COD series and forecast next `horizon` hours."""
    rng = np.random.default_rng(19)
    observed = list(
        np.clip(
            base_cod + trend_per_hr * np.arange(7) + rng.normal(0, 3.8, 7),
            20.0,
            600.0,
        )
    )
    path = observed.copy()
    for _ in range(horizon):
        step = float(model.predict([np.diff(path[-4:])])[0])
        path.append(max(20.0, path[-1] + step))

    obs_hours = list(range(8, 15))
    fc_hours = list(range(14, 15 + horizon))
    fc_values = [observed[-1]] + path[7:]

    breach_hour = None
    for h, v in zip(range(15, 15 + horizon), path[7:]):
        if v > limit:
            breach_hour = h
            break

    return {
        "obs_hours": obs_hours,
        "observed": [round(v, 1) for v in observed],
        "fc_hours": fc_hours,
        "forecast": [round(v, 1) for v in fc_values],
        "limit": limit,
        "breach_hour": breach_hour,
        "current_cod": round(observed[-1], 1),
        "peak_forecast": round(max(path[7:]), 1),
    }


def _build_demand_features(dates: pd.Series, day_idx: np.ndarray) -> np.ndarray:
    """Calendar + trend + seasonal Fourier features for demand forecasting."""
    dow = dates.dt.dayofweek.values
    doy = dates.dt.dayofyear.values
    cols = [
        day_idx.astype(float),
        np.sin(2 * np.pi * doy / 365.0),
        np.cos(2 * np.pi * doy / 365.0),
    ]
    for k in range(1, 7):
        cols.append((dow == k).astype(float))
    return np.column_stack(cols)


def forecast_water_demand(
    history: pd.DataFrame,
    horizon_days: int = 30,
    production_change_pct: float = 0.0,
    recovery_target_pct: float = 70.0,
    waste_pct: float = 60.0,
) -> dict:
    """Fit Ridge regression with trend + seasonality, evaluate on 30-day holdout, and forecast."""
    df = history.copy().reset_index(drop=True)
    X_all = _build_demand_features(df["date"], df["day_idx"].values)
    y_all = df["total_demand_m3"].values

    holdout = min(30, len(df) // 4)
    split = len(df) - holdout

    val_model = Ridge(alpha=1.0).fit(X_all[:split], y_all[:split])
    val_pred = val_model.predict(X_all[split:])
    mae = float(mean_absolute_error(y_all[split:], val_pred))
    rmse = float(root_mean_squared_error(y_all[split:], val_pred))
    mape = float(np.mean(np.abs((y_all[split:] - val_pred) / y_all[split:])) * 100.0)

    # Refit on full history for forward projection
    full_model = Ridge(alpha=1.0).fit(X_all, y_all)
    last_date = df["date"].max()
    last_idx = int(df["day_idx"].max())
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=horizon_days, freq="D")
    future_idx = np.arange(last_idx + 1, last_idx + 1 + horizon_days)
    X_fut = _build_demand_features(pd.Series(future_dates), future_idx)

    # Apply economic output / production elasticity (0.75 elasticity to production change)
    scale = 1.0 + 0.75 * (production_change_pct / 100.0)
    pred_total = np.maximum(0.0, full_model.predict(X_fut) * scale)
    recycle_fraction = np.clip((waste_pct / 100.0) * (recovery_target_pct / 100.0), 0.0, 0.88)
    pred_recycled = pred_total * recycle_fraction
    pred_fresh = pred_total - pred_recycled

    # Uncertainty band based on holdout residual std
    band = 1.64 * rmse
    fc_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast_total_m3": np.round(pred_total, 1),
            "forecast_lower_m3": np.round(np.maximum(0.0, pred_total - band), 1),
            "forecast_upper_m3": np.round(pred_total + band, 1),
            "forecast_recycled_m3": np.round(pred_recycled, 1),
            "forecast_freshwater_m3": np.round(pred_fresh, 1),
        }
    )

    val_df = pd.DataFrame(
        {
            "date": df["date"].iloc[split:].values,
            "actual_m3": y_all[split:],
            "backtest_m3": np.round(val_pred, 1),
        }
    )

    return {
        "forecast_df": fc_df,
        "validation_df": val_df,
        "mae": round(mae, 1),
        "rmse": round(rmse, 1),
        "mape": round(mape, 2),
        "avg_total": round(float(pred_total.mean()), 1),
        "avg_fresh": round(float(pred_fresh.mean()), 1),
        "avg_recycled": round(float(pred_recycled.mean()), 1),
        "freshwater_saving_pct": round(float(recycle_fraction * 100.0), 1),
    }


def recommend_treatment_and_reuse(
    ph: float,
    turbidity: float,
    tds: float,
    cod: float,
    temperature: float,
) -> dict:
    """Build recommended treatment train and ranked reuse pathways from water quality."""
    stages: list[dict[str, str]] = []

    if ph < 6.5 or ph > 8.5:
        action = "Lime / alkali dosing" if ph < 6.5 else "Acid / CO₂ dosing"
        stages.append(
            {
                "stage": "Neutralization & pH Equalization",
                "trigger": f"pH = {ph:.1f} (target 6.5–8.5)",
                "process": action,
                "priority": "High",
            }
        )

    if temperature > 35.0:
        stages.append(
            {
                "stage": "Thermal Cooling / Heat Recovery",
                "trigger": f"Temp = {temperature:.1f} °C (> 35 °C)",
                "process": "Cooling tower or plate heat exchanger",
                "priority": "High" if temperature > 40 else "Medium",
            }
        )

    if turbidity > 15.0:
        stages.append(
            {
                "stage": "Coagulation, Flocculation & Clarifier",
                "trigger": f"Turbidity = {turbidity:.1f} NTU (> 15 NTU)",
                "process": "Alum/PAC dosing + lamella sedimentation",
                "priority": "High" if turbidity > 25 else "Medium",
            }
        )

    if cod > 100.0:
        proc = (
            "MBBR / Activated Sludge + Activated Carbon"
            if cod > 200
            else "Dual-media filtration + Granular Activated Carbon"
        )
        stages.append(
            {
                "stage": "Organic Load Removal (COD Reduction)",
                "trigger": f"COD = {cod:.0f} mg/L (> 100 mg/L)",
                "process": proc,
                "priority": "High" if cod > 250 else "Medium",
            }
        )

    if tds > 1500.0:
        proc = (
            "UF + Reverse Osmosis (RO) + MEE/ZLD brine recovery"
            if tds > 3000
            else "Ultrafiltration (UF) + Reverse Osmosis (RO)"
        )
        stages.append(
            {
                "stage": "Desalination / TDS Reduction",
                "trigger": f"TDS = {tds:,.0f} mg/L (> 1,500 mg/L)",
                "process": proc,
                "priority": "High" if tds > 2100 else "Medium",
            }
        )

    if not stages:
        stages.append(
            {
                "stage": "Polishing Filtration & Disinfection",
                "trigger": "All indicators within reuse baseline",
                "process": "Pressure sand filter + UV / chlorination check",
                "priority": "Low",
            }
        )

    # Evaluate reuse pathways before extra advanced treatment
    def _status(ok: bool, cond: bool) -> str:
        if ok:
            return "Recommended"
        if cond:
            return "After Treatment"
        return "Not Suitable"

    pathways = [
        {
            "Reuse Pathway": "Boiler / High-Purity Process",
            "Status": _status(
                tds <= 500 and cod <= 50 and turbidity <= 5 and 6.5 <= ph <= 8.5,
                tds <= 2500 and cod <= 250,
            ),
            "Key Requirement": "TDS ≤ 500 mg/L, COD ≤ 50 mg/L, Turb. ≤ 5 NTU",
            "Action": "Suitable after RO polishing & lab check"
            if tds > 500
            else "Verify silica & hardness before feed",
        },
        {
            "Reuse Pathway": "Cooling Tower Makeup",
            "Status": _status(
                tds <= 1200 and cod <= 120 and turbidity <= 15 and temperature <= 36 and 6.5 <= ph <= 8.5,
                tds <= 2500 and cod <= 250 and temperature <= 42,
            ),
            "Key Requirement": "TDS ≤ 1,200 mg/L, Temp ≤ 36 °C, Turb. ≤ 15 NTU",
            "Action": "Check scaling index & bio-fouling control",
        },
        {
            "Reuse Pathway": "Coal / Ore Washing & Slurry",
            "Status": _status(
                tds <= 2100 and turbidity <= 30 and 6.0 <= ph <= 9.0,
                tds <= 3500,
            ),
            "Key Requirement": "TDS ≤ 2,100 mg/L, pH 6.0–9.0",
            "Action": "Closed-loop settling pond recommended",
        },
        {
            "Reuse Pathway": "Ash Handling / Slag Quenching",
            "Status": _status(
                tds <= 2500 and cod <= 250 and 6.0 <= ph <= 9.0,
                tds <= 4000,
            ),
            "Key Requirement": "TDS ≤ 2,500 mg/L, pH 6.0–9.0",
            "Action": "Recycle supernatant back to ash pond",
        },
        {
            "Reuse Pathway": "Dust Suppression & Green Belt",
            "Status": _status(
                tds <= 2100 and cod <= 200 and turbidity <= 25 and 6.0 <= ph <= 8.5,
                tds <= 3000 and cod <= 300,
            ),
            "Key Requirement": "TDS ≤ 2,100 mg/L, pH 6.0–8.5, COD ≤ 200 mg/L",
            "Action": "Ideal low-cost offset for freshwater",
        },
    ]

    return {
        "stages": stages,
        "pathways": pd.DataFrame(pathways),
        "recommended_count": sum(1 for p in pathways if p["Status"] == "Recommended"),
        "zld_suggested": tds > 3000 or cod > 300,
    }


def optimize_water_balance(
    sector: str,
    total_demand_m3: float,
    ro_capacity_m3: float,
    etp_capacity_m3: float,
    rain_sump_m3: float,
) -> dict:
    """Solve linear program minimizing freshwater withdrawal subject to quality constraints."""
    shares = SINK_SHARES[sector]
    sink_demands = {s: round(total_demand_m3 * shares[s], 1) for s in WATER_SINKS}

    # Source supply caps (freshwater effectively unconstrained up to total demand)
    source_caps = {
        "Freshwater (River/GW)": float(total_demand_m3 * 1.1),
        "RO Recycled Water": float(ro_capacity_m3),
        "Treated ETP Water": float(etp_capacity_m3),
        "Rainwater / Mine Sump": float(rain_sump_m3),
    }

    # Objective weights: strongly penalize freshwater, prefer rainwater/ETP, then RO (energy cost)
    source_cost = {
        "Freshwater (River/GW)": 100.0,
        "RO Recycled Water": 18.0,
        "Treated ETP Water": 8.0,
        "Rainwater / Mine Sump": 3.0,
    }

    # Decision variables x[(i, j)] = flow from source i to sink j
    vars_list: list[tuple[str, str]] = []
    c: list[float] = []
    bounds: list[tuple[float, float | None]] = []

    for src in WATER_SOURCES:
        for sink in WATER_SINKS:
            vars_list.append((src, sink))
            c.append(source_cost[src])
            if COMPATIBILITY[(src, sink)]:
                bounds.append((0.0, None))
            else:
                bounds.append((0.0, 0.0))

    # Equality constraints: meet exact demand of each sink
    A_eq = np.zeros((len(WATER_SINKS), len(vars_list)))
    b_eq = np.array([sink_demands[s] for s in WATER_SINKS])
    for j, sink in enumerate(WATER_SINKS):
        for k, (_, v_sink) in enumerate(vars_list):
            if v_sink == sink:
                A_eq[j, k] = 1.0

    # Inequality constraints: do not exceed capacity of each source
    A_ub = np.zeros((len(WATER_SOURCES), len(vars_list)))
    b_ub = np.array([source_caps[s] for s in WATER_SOURCES])
    for i, src in enumerate(WATER_SOURCES):
        for k, (v_src, _) in enumerate(vars_list):
            if v_src == src:
                A_ub[i, k] = 1.0

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Water balance optimization failed: {res.message}")

    alloc_rows = []
    matrix = pd.DataFrame(0.0, index=WATER_SOURCES, columns=WATER_SINKS)
    for (src, sink), val in zip(vars_list, res.x):
        v = round(float(val), 1)
        matrix.loc[src, sink] = v
        if v > 0.1:
            alloc_rows.append({"Source": src, "Sink": sink, "Flow (m³/day)": v})

    opt_fresh = float(matrix.loc["Freshwater (River/GW)"].sum())
    opt_recycled = float(total_demand_m3 - opt_fresh)

    # Naive baseline assumption: only 22% of total demand met by ad-hoc recycling
    baseline_recycled = min(
        0.22 * total_demand_m3,
        etp_capacity_m3 * 0.5 + ro_capacity_m3 * 0.4 + rain_sump_m3 * 0.25,
    )
    baseline_fresh = max(0.0, total_demand_m3 - baseline_recycled)

    return {
        "matrix": matrix,
        "flows": pd.DataFrame(alloc_rows),
        "sink_demands": sink_demands,
        "source_caps": source_caps,
        "opt_fresh": round(opt_fresh, 1),
        "opt_recycled": round(opt_recycled, 1),
        "baseline_fresh": round(baseline_fresh, 1),
        "baseline_recycled": round(baseline_recycled, 1),
        "fresh_saved_m3": round(max(0.0, baseline_fresh - opt_fresh), 1),
        "fresh_saved_pct": round(
            (max(0.0, baseline_fresh - opt_fresh) / baseline_fresh * 100.0)
            if baseline_fresh > 0
            else 0.0,
            1,
        ),
        "annual_saved_ml": round(max(0.0, baseline_fresh - opt_fresh) * 365.0 / 1000.0, 1),
        "utilization": {
            src: round(
                float(matrix.loc[src].sum()) / source_caps[src] * 100.0
                if source_caps[src] > 0
                else 0.0,
                1,
            )
            for src in WATER_SOURCES
            if src != "Freshwater (River/GW)"
        },
    }


# Preventive operational actions (moving beyond passive OCEMS exceedance alerts)
PREVENTIVE_PLAYBOOKS: dict[str, list[str]] = {
    "Low pH / Acid Mine Drainage": [
        "Throttle outlet valve and divert influent to lime-neutralization equalization tank.",
        "Increase alkali/lime dosing rate until effluent stabilizes between pH 6.8–8.0.",
        "Check upstream coal-mine sump bypass lines and notify downstream basin users.",
    ],
    "High pH / Alkaline Discharge": [
        "Route stream to equalization basin and initiate CO₂ or controlled acid dosing.",
        "Inspect ash slurry / boiler blowdown mixing ratio before further discharge.",
        "Hold reuse feed to cooling/boiler circuits until pH returns below 8.5.",
    ],
    "High Turbidity / Suspended Solids": [
        "Increase coagulant (alum/PAC) and flocculant dosing at the lamella clarifier.",
        "Verify sludge blanket depth and trigger backwash on sand/dual-media filters.",
        "Temporarily redirect high-solids water to closed-loop settling pond.",
    ],
    "Thermal Discharge Spike": [
        "Ramp up cooling tower fan speed and increase blowdown heat-recovery bypass.",
        "Switch outlet routing through cooling pond to bring temperature below 36 °C.",
        "Verify condenser heat-exchanger fouling and inspect make-up flow rate.",
    ],
    "High EC / TDS Load": [
        "Divert high-conductivity stream from cooling tower to UF + RO polishing loop.",
        "Prevent discharge to freshwater receptor; route to dust suppression or ZLD brine line.",
        "Inspect brine rejection valves and membrane differential pressure.",
    ],
    "Elevated COD / Organic Load": [
        "Pre-divert incoming peak load to surge/holding pond before ETP aeration tank.",
        "Increase MBBR/ASP aeration intensity and activated carbon bed contact time.",
        "Schedule immediate lab grab sample and issue downstream early-warning notice.",
    ],
}


def get_preventive_actions(z_scores: dict[str, float], reading: dict[str, float]) -> list[dict[str, str]]:
    """Return concrete preventive operational actions based on reading & deviations."""
    actions: list[dict[str, str]] = []
    if reading["pH"] < 6.5 or z_scores.get("pH", 0) <= -2.0:
        actions.append({"issue": "Low pH / Acid Mine Drainage", "steps": "; ".join(PREVENTIVE_PLAYBOOKS["Low pH / Acid Mine Drainage"])})
    elif reading["pH"] > 8.5 or z_scores.get("pH", 0) >= 2.0:
        actions.append({"issue": "High pH / Alkaline Discharge", "steps": "; ".join(PREVENTIVE_PLAYBOOKS["High pH / Alkaline Discharge"])})
    if reading["Turbidity"] > 20 or z_scores.get("Turbidity", 0) >= 2.0:
        actions.append({"issue": "High Turbidity / Suspended Solids", "steps": "; ".join(PREVENTIVE_PLAYBOOKS["High Turbidity / Suspended Solids"])})
    if reading["Temperature"] > 38 or z_scores.get("Temperature", 0) >= 2.0:
        actions.append({"issue": "Thermal Discharge Spike", "steps": "; ".join(PREVENTIVE_PLAYBOOKS["Thermal Discharge Spike"])})
    if reading["EC"] > 1900 or z_scores.get("EC", 0) >= 2.0:
        actions.append({"issue": "High EC / TDS Load", "steps": "; ".join(PREVENTIVE_PLAYBOOKS["High EC / TDS Load"])})
    if reading["COD"] > 200 or z_scores.get("COD", 0) >= 2.0:
        actions.append({"issue": "Elevated COD / Organic Load", "steps": "; ".join(PREVENTIVE_PLAYBOOKS["Elevated COD / Organic Load"])})
    return actions


def evaluate_cod_forecaster_metrics(model: RandomForestRegressor) -> dict[str, float]:
    """Evaluate Random Forest COD step-delta forecaster on a synthetic unseen holdout."""
    rng = np.random.default_rng(999)
    X_test, y_test = [], []
    for _ in range(120):
        slope = rng.uniform(-2.0, 20.0)
        series = 105.0 + slope * np.arange(14) + rng.normal(0, 4.0, 14)
        diffs = np.diff(series)
        for i in range(3, len(diffs)):
            X_test.append(diffs[i - 3 : i])
            y_test.append(diffs[i])
    X_arr = np.array(X_test)
    y_arr = np.array(y_test)
    preds = model.predict(X_arr)
    return {
        "mae": round(float(mean_absolute_error(y_arr, preds)), 2),
        "rmse": round(float(root_mean_squared_error(y_arr, preds)), 2),
    }


def compute_damodar_coordination(clusters_df: pd.DataFrame, exchange_pct: float = 35.0) -> dict:
    """Estimate regional circular water coordination across Damodar Basin clusters."""
    damodar = clusters_df[clusters_df["river_basin"] == "Damodar"].copy()
    if damodar.empty:
        return {"df": damodar, "exchanges": pd.DataFrame(), "total_demand": 0.0, "shared_m3": 0.0, "annual_saved_ml": 0.0}

    damodar["wastewater_m3"] = (damodar["daily_demand_m3"] * damodar["waste_pct"] / 100.0).round(1)
    damodar["treated_supply_m3"] = (damodar["wastewater_m3"] * damodar["recovery_pct"] / 100.0).round(1)

    # Illustrative inter-industrial water symbiosis links inside the Damodar Basin
    coal_surplus = damodar[damodar["sector"] == "Coal"].copy()
    steel_sinks = damodar[damodar["sector"] == "Steel"].copy()

    exchanges = []
    total_shared = 0.0
    pairs = [
        ("Dhanbad", "Bokaro", "Treated coal-mine sump → Steel cooling tower makeup"),
        ("Asansol–Raniganj", "Durgapur", "Treated washery water → Steel dust suppression & quenching"),
    ]
    for src_name, dst_name, use_case in pairs:
        src_row = coal_surplus[coal_surplus["cluster"] == src_name]
        dst_row = steel_sinks[steel_sinks["cluster"] == dst_name]
        if not src_row.empty and not dst_row.empty:
            transfer = round(float(src_row.iloc[0]["treated_supply_m3"]) * exchange_pct / 100.0, 1)
            transfer = min(transfer, round(float(dst_row.iloc[0]["daily_demand_m3"]) * 0.28, 1))
            total_shared += transfer
            exchanges.append(
                {
                    "Donor Cluster (Coal)": src_name,
                    "Receiver Cluster (Steel)": dst_name,
                    "Shared Volume (m³/day)": transfer,
                    "Annual Freshwater Offset (ML/yr)": round(transfer * 365.0 / 1000.0, 1),
                    "Recommended Use": use_case,
                }
            )

    return {
        "df": damodar,
        "exchanges": pd.DataFrame(exchanges),
        "total_demand": round(float(damodar["daily_demand_m3"].sum()), 1),
        "total_treated_internal": round(float(damodar["treated_supply_m3"].sum()), 1),
        "shared_m3": round(total_shared, 1),
        "annual_saved_ml": round(total_shared * 365.0 / 1000.0, 1),
        "combined_annual_ml": round((float(damodar["treated_supply_m3"].sum()) + total_shared) * 365.0 / 1000.0, 1),
    }

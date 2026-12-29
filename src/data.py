"""Simulated Eastern India industrial water data and cluster registry.

All sensor telemetry, cluster scores, demand histories, and cost figures are
synthetic demo data created for prototype demonstration only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Baseline operating profiles per industrial sector (mean, std)
SECTOR_BASELINES: dict[str, dict[str, tuple[float, float]]] = {
    "Steel": {
        "pH": (7.4, 0.22),
        "Turbidity": (9.0, 2.0),
        "Flow": (48.0, 4.0),
        "Temperature": (31.5, 1.8),
        "EC": (1150.0, 120.0),
        "COD": (145.0, 18.0),
    },
    "Coal": {
        "pH": (6.9, 0.25),
        "Turbidity": (14.0, 2.5),
        "Flow": (36.0, 3.5),
        "Temperature": (28.5, 1.5),
        "EC": (1320.0, 140.0),
        "COD": (125.0, 16.0),
    },
    "Thermal Power": {
        "pH": (7.6, 0.20),
        "Turbidity": (7.5, 1.6),
        "Flow": (68.0, 5.5),
        "Temperature": (34.0, 2.0),
        "EC": (980.0, 110.0),
        "COD": (105.0, 14.0),
    },
}

# Illustrative monitoring thresholds (demo reference limits, not statutory norms)
DEMO_LIMITS: dict[str, dict[str, float | str]] = {
    "pH": {"min": 6.5, "max": 8.5, "unit": ""},
    "Turbidity": {"max": 25.0, "unit": "NTU"},
    "Flow": {"max": 85.0, "unit": "m³/h"},
    "Temperature": {"max": 40.0, "unit": "°C"},
    "EC": {"max": 2250.0, "unit": "µS/cm"},
    "COD": {"max": 250.0, "unit": "mg/L"},
    "TDS": {"max": 2100.0, "unit": "mg/L"},
}

EC_TO_TDS_FACTOR = 0.65

# Representative industrial clusters across Jharkhand, Odisha, and West Bengal
CLUSTERS = pd.DataFrame(
    [
        {
            "cluster_id": "JH-DHN",
            "cluster": "Dhanbad",
            "state": "Jharkhand",
            "sector": "Coal",
            "river_basin": "Damodar",
            "lat": 23.7957,
            "lon": 86.4304,
            "daily_demand_m3": 1450,
            "waste_pct": 62,
            "recovery_pct": 64,
            "water_stress": 81,
            "sensors_active": 18,
            "sensors_total": 18,
        },
        {
            "cluster_id": "JH-BKR",
            "cluster": "Bokaro",
            "state": "Jharkhand",
            "sector": "Steel",
            "river_basin": "Damodar",
            "lat": 23.6693,
            "lon": 86.1511,
            "daily_demand_m3": 2650,
            "waste_pct": 58,
            "recovery_pct": 72,
            "water_stress": 68,
            "sensors_active": 23,
            "sensors_total": 24,
        },
        {
            "cluster_id": "JH-JSR",
            "cluster": "Jamshedpur",
            "state": "Jharkhand",
            "sector": "Steel",
            "river_basin": "Subarnarekha",
            "lat": 22.8046,
            "lon": 86.2029,
            "daily_demand_m3": 2900,
            "waste_pct": 55,
            "recovery_pct": 76,
            "water_stress": 63,
            "sensors_active": 26,
            "sensors_total": 26,
        },
        {
            "cluster_id": "OD-ANG",
            "cluster": "Angul",
            "state": "Odisha",
            "sector": "Thermal Power",
            "river_basin": "Brahmani",
            "lat": 20.8409,
            "lon": 85.1016,
            "daily_demand_m3": 3400,
            "waste_pct": 64,
            "recovery_pct": 66,
            "water_stress": 75,
            "sensors_active": 20,
            "sensors_total": 21,
        },
        {
            "cluster_id": "OD-RKL",
            "cluster": "Rourkela",
            "state": "Odisha",
            "sector": "Steel",
            "river_basin": "Brahmani",
            "lat": 22.2604,
            "lon": 84.8536,
            "daily_demand_m3": 2400,
            "waste_pct": 57,
            "recovery_pct": 74,
            "water_stress": 52,
            "sensors_active": 19,
            "sensors_total": 20,
        },
        {
            "cluster_id": "OD-TLC",
            "cluster": "Talcher",
            "state": "Odisha",
            "sector": "Coal",
            "river_basin": "Brahmani",
            "lat": 20.9502,
            "lon": 85.2286,
            "daily_demand_m3": 1750,
            "waste_pct": 60,
            "recovery_pct": 62,
            "water_stress": 78,
            "sensors_active": 15,
            "sensors_total": 16,
        },
        {
            "cluster_id": "WB-DGP",
            "cluster": "Durgapur",
            "state": "West Bengal",
            "sector": "Steel",
            "river_basin": "Damodar",
            "lat": 23.5204,
            "lon": 87.3119,
            "daily_demand_m3": 2200,
            "waste_pct": 59,
            "recovery_pct": 70,
            "water_stress": 61,
            "sensors_active": 18,
            "sensors_total": 18,
        },
        {
            "cluster_id": "WB-ASN",
            "cluster": "Asansol–Raniganj",
            "state": "West Bengal",
            "sector": "Coal",
            "river_basin": "Damodar",
            "lat": 23.6739,
            "lon": 86.9524,
            "daily_demand_m3": 1600,
            "waste_pct": 63,
            "recovery_pct": 61,
            "water_stress": 73,
            "sensors_active": 16,
            "sensors_total": 17,
        },
        {
            "cluster_id": "WB-HLD",
            "cluster": "Haldia",
            "state": "West Bengal",
            "sector": "Thermal Power",
            "river_basin": "Hooghly",
            "lat": 22.0667,
            "lon": 88.0698,
            "daily_demand_m3": 2850,
            "waste_pct": 61,
            "recovery_pct": 69,
            "water_stress": 56,
            "sensors_active": 21,
            "sensors_total": 22,
        },
    ]
)

# Quick incident presets for the anomaly detector demo
INCIDENT_PRESETS: dict[str, dict[str, float]] = {
    "Normal Operation": {
        "pH": 7.4,
        "Turbidity": 8.5,
        "Flow": 45.0,
        "Temperature": 31.0,
        "EC": 1120.0,
        "COD": 140.0,
    },
    "Acid Mine Drainage": {
        "pH": 4.2,
        "Turbidity": 34.0,
        "Flow": 52.0,
        "Temperature": 29.0,
        "EC": 2650.0,
        "COD": 210.0,
    },
    "Thermal Discharge Spike": {
        "pH": 7.6,
        "Turbidity": 11.0,
        "Flow": 78.0,
        "Temperature": 45.5,
        "EC": 1240.0,
        "COD": 135.0,
    },
    "Ash Slurry / High Turbidity": {
        "pH": 8.9,
        "Turbidity": 48.0,
        "Flow": 64.0,
        "Temperature": 35.0,
        "EC": 2380.0,
        "COD": 245.0,
    },
    "Effluent Bypass Incident": {
        "pH": 5.3,
        "Turbidity": 41.0,
        "Flow": 88.0,
        "Temperature": 38.5,
        "EC": 2950.0,
        "COD": 365.0,
    },
}

# Default water balance configuration per sector (shares of total demand)
SINK_SHARES: dict[str, dict[str, float]] = {
    "Steel": {
        "Process / Boiler": 0.24,
        "Cooling Tower": 0.42,
        "Raw Material Washing": 0.14,
        "Ash / Slag Quenching": 0.10,
        "Dust Supp. & Green Belt": 0.10,
    },
    "Coal": {
        "Process / Boiler": 0.10,
        "Cooling Tower": 0.18,
        "Raw Material Washing": 0.34,
        "Ash / Slag Quenching": 0.08,
        "Dust Supp. & Green Belt": 0.30,
    },
    "Thermal Power": {
        "Process / Boiler": 0.26,
        "Cooling Tower": 0.46,
        "Raw Material Washing": 0.04,
        "Ash / Slag Quenching": 0.18,
        "Dust Supp. & Green Belt": 0.06,
    },
}

# Compatibility matrix: 1 means source is quality-safe for the sink, 0 otherwise
WATER_SOURCES = [
    "Freshwater (River/GW)",
    "RO Recycled Water",
    "Treated ETP Water",
    "Rainwater / Mine Sump",
]

WATER_SINKS = [
    "Process / Boiler",
    "Cooling Tower",
    "Raw Material Washing",
    "Ash / Slag Quenching",
    "Dust Supp. & Green Belt",
]

COMPATIBILITY: dict[tuple[str, str], bool] = {
    # Freshwater can feed everything
    ("Freshwater (River/GW)", "Process / Boiler"): True,
    ("Freshwater (River/GW)", "Cooling Tower"): True,
    ("Freshwater (River/GW)", "Raw Material Washing"): True,
    ("Freshwater (River/GW)", "Ash / Slag Quenching"): True,
    ("Freshwater (River/GW)", "Dust Supp. & Green Belt"): True,
    # RO Recycled can feed everything
    ("RO Recycled Water", "Process / Boiler"): True,
    ("RO Recycled Water", "Cooling Tower"): True,
    ("RO Recycled Water", "Raw Material Washing"): True,
    ("RO Recycled Water", "Ash / Slag Quenching"): True,
    ("RO Recycled Water", "Dust Supp. & Green Belt"): True,
    # Treated ETP: not suitable for high-purity Process/Boiler
    ("Treated ETP Water", "Process / Boiler"): False,
    ("Treated ETP Water", "Cooling Tower"): True,
    ("Treated ETP Water", "Raw Material Washing"): True,
    ("Treated ETP Water", "Ash / Slag Quenching"): True,
    ("Treated ETP Water", "Dust Supp. & Green Belt"): True,
    # Rainwater / Mine Sump: suitable for cooling makeup, washing, ash & dust
    ("Rainwater / Mine Sump", "Process / Boiler"): False,
    ("Rainwater / Mine Sump", "Cooling Tower"): True,
    ("Rainwater / Mine Sump", "Raw Material Washing"): True,
    ("Rainwater / Mine Sump", "Ash / Slag Quenching"): True,
    ("Rainwater / Mine Sump", "Dust Supp. & Green Belt"): True,
}


def generate_initial_telemetry(hours: int = 24, seed: int = 42) -> pd.DataFrame:
    """Generate simulated hourly IoT sensor history for every cluster."""
    rng = np.random.default_rng(seed)
    end_ts = pd.Timestamp.now().floor("h")
    timestamps = pd.date_range(end=end_ts, periods=hours, freq="h")

    rows: list[dict] = []
    for _, cl in CLUSTERS.iterrows():
        base = SECTOR_BASELINES[cl["sector"]]
        # Deterministic realistic drift on two high-stress clusters for demo impact
        for idx, ts in enumerate(timestamps):
            rec = {
                "timestamp": ts,
                "cluster_id": cl["cluster_id"],
                "cluster": cl["cluster"],
                "state": cl["state"],
                "sector": cl["sector"],
                "river_basin": cl["river_basin"],
            }
            for param, (mu, sigma) in base.items():
                val = rng.normal(mu, sigma)
                # Subtle diurnal curve for flow and temperature
                if param == "Temperature":
                    val += 1.6 * np.sin(2 * np.pi * (ts.hour - 9) / 24)
                elif param == "Flow":
                    val += 3.0 * np.sin(2 * np.pi * (ts.hour - 10) / 24)
                rec[param] = val

            # Seed subtle elevated conditions on high-stress clusters in recent hours
            if cl["cluster_id"] == "JH-DHN" and idx >= hours - 3:
                rec["pH"] -= 1.35 + 0.25 * (idx - (hours - 3))
                rec["Turbidity"] += 16.0 + 3.0 * (idx - (hours - 3))
                rec["EC"] += 950.0
                rec["COD"] += 75.0
            elif cl["cluster_id"] == "OD-ANG" and idx >= hours - 2:
                rec["Temperature"] += 7.2
                rec["Flow"] += 12.0
                rec["COD"] += 55.0
            elif cl["cluster_id"] == "WB-ASN" and idx == hours - 1:
                rec["Turbidity"] += 13.5
                rec["EC"] += 680.0

            rec["pH"] = float(np.clip(round(rec["pH"], 2), 2.5, 11.5))
            rec["Turbidity"] = float(max(0.5, round(rec["Turbidity"], 1)))
            rec["Flow"] = float(max(5.0, round(rec["Flow"], 1)))
            rec["Temperature"] = float(np.clip(round(rec["Temperature"], 1), 15.0, 55.0))
            rec["EC"] = float(max(100.0, round(rec["EC"], 0)))
            rec["COD"] = float(max(20.0, round(rec["COD"], 1)))
            rec["TDS"] = float(round(rec["EC"] * EC_TO_TDS_FACTOR, 0))
            rows.append(rec)

    return pd.DataFrame(rows)


def generate_next_tick(
    telemetry: pd.DataFrame,
    inject_spike_cluster: str | None = None,
    spike_type: str = "Effluent Bypass Incident",
    rng_seed: int | None = None,
) -> pd.DataFrame:
    """Append one simulated hourly IoT reading per cluster."""
    rng = np.random.default_rng(rng_seed)
    next_ts = pd.to_datetime(telemetry["timestamp"]).max() + pd.Timedelta(hours=1)
    preset = INCIDENT_PRESETS.get(spike_type, INCIDENT_PRESETS["Effluent Bypass Incident"])

    new_rows: list[dict] = []
    for _, cl in CLUSTERS.iterrows():
        base = SECTOR_BASELINES[cl["sector"]]
        rec = {
            "timestamp": next_ts,
            "cluster_id": cl["cluster_id"],
            "cluster": cl["cluster"],
            "state": cl["state"],
            "sector": cl["sector"],
            "river_basin": cl["river_basin"],
        }
        if inject_spike_cluster and cl["cluster"] == inject_spike_cluster:
            for param in ["pH", "Turbidity", "Flow", "Temperature", "EC", "COD"]:
                jitter = rng.normal(0, 0.04 * max(abs(preset[param]), 1.0))
                rec[param] = preset[param] + jitter
        else:
            for param, (mu, sigma) in base.items():
                val = rng.normal(mu, sigma)
                if param == "Temperature":
                    val += 1.6 * np.sin(2 * np.pi * (next_ts.hour - 9) / 24)
                elif param == "Flow":
                    val += 3.0 * np.sin(2 * np.pi * (next_ts.hour - 10) / 24)
                rec[param] = val

        rec["pH"] = float(np.clip(round(rec["pH"], 2), 2.5, 11.5))
        rec["Turbidity"] = float(max(0.5, round(rec["Turbidity"], 1)))
        rec["Flow"] = float(max(5.0, round(rec["Flow"], 1)))
        rec["Temperature"] = float(np.clip(round(rec["Temperature"], 1), 15.0, 55.0))
        rec["EC"] = float(max(100.0, round(rec["EC"], 0)))
        rec["COD"] = float(max(20.0, round(rec["COD"], 1)))
        rec["TDS"] = float(round(rec["EC"] * EC_TO_TDS_FACTOR, 0))
        new_rows.append(rec)

    combined = pd.concat([telemetry, pd.DataFrame(new_rows)], ignore_index=True)
    # Keep rolling 72-hour window to keep demo responsive
    cutoff = next_ts - pd.Timedelta(hours=72)
    return combined[combined["timestamp"] >= cutoff].reset_index(drop=True)


def generate_demand_history(cluster_row: pd.Series, days: int = 180, seed: int = 5) -> pd.DataFrame:
    """Generate simulated daily water demand history for a cluster."""
    rng = np.random.default_rng(seed + abs(hash(cluster_row["cluster_id"])) % 1000)
    end_date = pd.Timestamp.today().normalize()
    dates = pd.date_range(end=end_date, periods=days, freq="D")
    idx = np.arange(days)

    base = float(cluster_row["daily_demand_m3"])
    trend = 0.0008 * base * idx
    weekly = -0.10 * base * (dates.dayofweek == 6).astype(float) - 0.04 * base * (
        dates.dayofweek == 5
    ).astype(float)
    # Eastern India summer heat increases cooling demand around day-of-year ~140 (May)
    seasonal = 0.07 * base * np.sin(2 * np.pi * (dates.dayofyear - 60) / 365.0)
    noise = rng.normal(0, 0.025 * base, size=days)

    total = np.maximum(0.4 * base, base * 0.90 + trend + weekly + seasonal + noise)
    recycled_share = (
        cluster_row["waste_pct"] / 100.0 * cluster_row["recovery_pct"] / 100.0
    )
    recycled_share_series = np.clip(
        recycled_share + rng.normal(0, 0.015, size=days), 0.05, 0.85
    )
    recycled = total * recycled_share_series
    freshwater = total - recycled

    return pd.DataFrame(
        {
            "date": dates,
            "day_idx": idx,
            "total_demand_m3": np.round(total, 1),
            "recycled_m3": np.round(recycled, 1),
            "freshwater_m3": np.round(freshwater, 1),
        }
    )


def evaluate_reading_status(row: pd.Series | dict) -> tuple[str, list[str]]:
    """Return status ('Normal' | 'Watch' | 'Alert') and list of breach reasons."""
    breaches: list[str] = []
    warnings: list[str] = []

    ph = float(row["pH"])
    if ph < 6.0 or ph > 9.0:
        breaches.append(f"pH {ph:.2f} outside 6.0–9.0")
    elif ph < 6.5 or ph > 8.5:
        warnings.append(f"pH {ph:.2f} near limit (6.5–8.5)")

    checks = [
        ("Turbidity", 25.0, 18.0, "NTU"),
        ("Temperature", 40.0, 37.0, "°C"),
        ("EC", 2250.0, 1800.0, "µS/cm"),
        ("COD", 250.0, 200.0, "mg/L"),
        ("Flow", 85.0, 75.0, "m³/h"),
    ]
    for param, alert_lim, watch_lim, unit in checks:
        val = float(row[param])
        if val > alert_lim:
            breaches.append(f"{param} {val:.0f} {unit} > {alert_lim:.0f}")
        elif val > watch_lim:
            warnings.append(f"{param} {val:.0f} {unit} approaching {alert_lim:.0f}")

    if breaches:
        return "Alert", breaches + warnings
    if warnings:
        return "Watch", warnings
    return "Normal", []

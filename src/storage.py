"""SQLite persistence layer for JalRakshak AI.

Stores simulated or uploaded IoT telemetry readings, pollution early-warning
alerts (with Acknowledge / Resolve lifecycle), and saved optimisation runs so
state survives page reloads.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "jalrakshak.db"


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create database tables if they do not yet exist."""
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                cluster_id TEXT NOT NULL,
                cluster TEXT NOT NULL,
                state TEXT NOT NULL,
                sector TEXT NOT NULL,
                river_basin TEXT NOT NULL,
                pH REAL NOT NULL,
                Turbidity REAL NOT NULL,
                Flow REAL NOT NULL,
                Temperature REAL NOT NULL,
                EC REAL NOT NULL,
                COD REAL NOT NULL,
                TDS REAL NOT NULL,
                source TEXT DEFAULT 'simulated',
                UNIQUE(timestamp, cluster_id)
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                cluster_id TEXT NOT NULL,
                cluster TEXT NOT NULL,
                state TEXT NOT NULL,
                sector TEXT NOT NULL,
                severity TEXT NOT NULL,
                summary TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Open',
                resolved_at TEXT,
                note TEXT DEFAULT '',
                UNIQUE(created_at, cluster_id, severity)
            );

            CREATE TABLE IF NOT EXISTS optimization_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_at TEXT NOT NULL,
                cluster_id TEXT NOT NULL,
                cluster TEXT NOT NULL,
                sector TEXT NOT NULL,
                total_demand_m3 REAL NOT NULL,
                baseline_fresh_m3 REAL NOT NULL,
                opt_fresh_m3 REAL NOT NULL,
                fresh_saved_pct REAL NOT NULL,
                annual_saved_ml REAL NOT NULL,
                params_json TEXT NOT NULL
            );
            """
        )


def has_telemetry() -> bool:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM telemetry").fetchone()
        return bool(row and row["cnt"] > 0)


def save_telemetry(df: pd.DataFrame, source: str = "simulated") -> int:
    """Insert telemetry rows (ignoring duplicate timestamp+cluster pairs)."""
    init_db()
    records = []
    for _, r in df.iterrows():
        ts = pd.to_datetime(r["timestamp"]).strftime("%Y-%m-%d %H:%M:%S")
        records.append(
            (
                ts,
                str(r["cluster_id"]),
                str(r["cluster"]),
                str(r["state"]),
                str(r["sector"]),
                str(r["river_basin"]),
                float(r["pH"]),
                float(r["Turbidity"]),
                float(r["Flow"]),
                float(r["Temperature"]),
                float(r["EC"]),
                float(r["COD"]),
                float(r["TDS"]),
                source,
            )
        )
    with _connect() as conn:
        cur = conn.executemany(
            """
            INSERT OR IGNORE INTO telemetry (
                timestamp, cluster_id, cluster, state, sector, river_basin,
                pH, Turbidity, Flow, Temperature, EC, COD, TDS, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )
        return int(cur.rowcount or 0)


def load_telemetry(limit_hours: int = 120) -> pd.DataFrame:
    """Load recent telemetry ordered by timestamp."""
    init_db()
    with _connect() as conn:
        df = pd.read_sql_query(
            """
            SELECT timestamp, cluster_id, cluster, state, sector, river_basin,
                   pH, Turbidity, Flow, Temperature, EC, COD, TDS, source
            FROM telemetry
            ORDER BY timestamp ASC
            """,
            conn,
        )
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    cutoff = df["timestamp"].max() - pd.Timedelta(hours=limit_hours)
    return df[df["timestamp"] >= cutoff].reset_index(drop=True)


def clear_and_reseed_telemetry(df: pd.DataFrame) -> None:
    """Reset telemetry and alerts tables to the fresh seed dataset."""
    init_db()
    with _connect() as conn:
        conn.execute("DELETE FROM telemetry")
        conn.execute("DELETE FROM alerts")
    save_telemetry(df, source="simulated")


def record_alert(
    created_at: str | pd.Timestamp,
    cluster_id: str,
    cluster: str,
    state: str,
    sector: str,
    severity: str,
    summary: str,
) -> None:
    """Persist a Watch or Alert event if not already recorded."""
    init_db()
    ts = pd.to_datetime(created_at).strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO alerts (
                created_at, cluster_id, cluster, state, sector, severity, summary, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'Open')
            """,
            (ts, cluster_id, cluster, state, sector, severity, summary),
        )


def load_alerts(status_filter: str | None = None) -> pd.DataFrame:
    init_db()
    query = "SELECT * FROM alerts"
    params: tuple = ()
    if status_filter and status_filter != "All":
        query += " WHERE status = ?"
        params = (status_filter,)
    query += " ORDER BY created_at DESC, id DESC"
    with _connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def update_alert_status(alert_id: int, new_status: str, note: str = "") -> None:
    init_db()
    resolved_at = (
        pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
        if new_status == "Resolved"
        else None
    )
    with _connect() as conn:
        conn.execute(
            """
            UPDATE alerts
            SET status = ?, resolved_at = COALESCE(?, resolved_at), note = ?
            WHERE id = ?
            """,
            (new_status, resolved_at, note, int(alert_id)),
        )


def save_optimization_run(
    cluster_id: str,
    cluster: str,
    sector: str,
    total_demand_m3: float,
    baseline_fresh_m3: float,
    opt_fresh_m3: float,
    fresh_saved_pct: float,
    annual_saved_ml: float,
    params: dict,
) -> None:
    init_db()
    run_at = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO optimization_runs (
                run_at, cluster_id, cluster, sector, total_demand_m3,
                baseline_fresh_m3, opt_fresh_m3, fresh_saved_pct, annual_saved_ml, params_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_at,
                cluster_id,
                cluster,
                sector,
                float(total_demand_m3),
                float(baseline_fresh_m3),
                float(opt_fresh_m3),
                float(fresh_saved_pct),
                float(annual_saved_ml),
                json.dumps(params),
            ),
        )


def load_optimization_runs(limit: int = 20) -> pd.DataFrame:
    init_db()
    with _connect() as conn:
        return pd.read_sql_query(
            """
            SELECT id, run_at, cluster, sector, total_demand_m3,
                   baseline_fresh_m3, opt_fresh_m3, fresh_saved_pct, annual_saved_ml
            FROM optimization_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            conn,
            params=(int(limit),),
        )

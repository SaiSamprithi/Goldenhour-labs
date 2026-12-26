from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from region_pool import (
    REGION_POOLS,
    bounding_box_for_radius,
    haversine_km,
)

BASE_DIR = Path(__file__).resolve().parent

MASTER_DB_PATH = Path(os.environ.get("GOLDENHOUR_MASTER_DB", BASE_DIR / "goldenhour.db"))
DB_PATH = MASTER_DB_PATH
RUNTIME_DB_PATH = Path(os.environ.get("GOLDENHOUR_RUNTIME_DB", BASE_DIR / "goldenhour_runtime.db"))

CITY_FALLBACK_WARNING = (
    "Some facilities use city-level fallback coordinates; verify exact facility "
    "location before dispatching."
)


def _connect_runtime() -> sqlite3.Connection:
    RUNTIME_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(RUNTIME_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _connect_master_ro() -> sqlite3.Connection:
    resolved = Path(DB_PATH).resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Master database not found: {resolved}")
    uri = f"{resolved.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, col_def: str) -> None:
    cols = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def}")


def init_db() -> None:
    """Initialize goldenhour_runtime.db schema and seed regional hospitals idempotently."""
    with _connect_runtime() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hospitals (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                icu_beds INTEGER NOT NULL DEFAULT 10,
                er_status TEXT NOT NULL DEFAULT 'Ready',
                capabilities_json TEXT NOT NULL DEFAULT '["ER","ICU"]',
                region_key TEXT NOT NULL DEFAULT 'chennai'
            )
            """
        )
        _ensure_column(conn, "hospitals", "region_key", "TEXT NOT NULL DEFAULT 'chennai'")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS cases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                hospital TEXT NOT NULL,
                conditions TEXT NOT NULL,
                vitals TEXT NOT NULL DEFAULT '',
                eta_min REAL NOT NULL DEFAULT 10.0,
                distance_km REAL NOT NULL DEFAULT 4.0,
                golden_min INTEGER NOT NULL DEFAULT 25,
                green_corridor INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'Waiting',
                diverted_from TEXT NOT NULL DEFAULT 'None',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS road_closures (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                authority TEXT NOT NULL,
                road_name TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                severity TEXT NOT NULL DEFAULT 'MODERATE',
                force_close INTEGER NOT NULL DEFAULT 0,
                road_closed INTEGER NOT NULL DEFAULT 0,
                eta_penalty_min REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL DEFAULT 'Caution (Moderate)',
                hazard_summary TEXT NOT NULL DEFAULT '',
                image_name TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS telemetry_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                crash_lat REAL NOT NULL,
                crash_lon REAL NOT NULL,
                area_label TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS escalation_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                authority TEXT NOT NULL,
                road_name TEXT NOT NULL,
                lat REAL NOT NULL,
                lon REAL NOT NULL,
                severity TEXT NOT NULL,
                eta_penalty_min REAL NOT NULL,
                hazard_summary TEXT NOT NULL,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )

        seed_region_hospitals(conn)

        conn.execute(
            """
            INSERT OR IGNORE INTO telemetry_state (id, crash_lat, crash_lon, area_label)
            VALUES (1, 12.9285, 80.1180, 'Chennai - Tambaram / Chromepet (GST Road)')
            """
        )
        conn.commit()


def seed_region_hospitals(conn: sqlite3.Connection | None = None) -> None:
    """Idempotently seed hospitals for all configured REGION_POOLS into runtime DB."""
    owns_conn = conn is None
    active_conn = conn if conn is not None else _connect_runtime()
    try:
        for region_key, cfg in REGION_POOLS.items():
            for h in cfg.get("seed_hospitals", []):
                caps_json = json.dumps(list(h.get("capabilities") or ["ER", "ICU"]))
                active_conn.execute(
                    """
                    INSERT OR IGNORE INTO hospitals
                        (id, name, lat, lon, icu_beds, er_status, capabilities_json, region_key)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(h["id"]),
                        str(h["name"]),
                        float(h["lat"]),
                        float(h["lon"]),
                        int(h.get("icu_beds", 10)),
                        str(h.get("er_status", "Ready")),
                        caps_json,
                        region_key,
                    ),
                )
        if owns_conn:
            active_conn.commit()
    finally:
        if owns_conn:
            active_conn.close()


def reset_demo_db() -> None:
    with _connect_runtime() as conn:
        conn.execute("DELETE FROM cases")
        conn.execute("DELETE FROM road_closures")
        conn.execute("DELETE FROM escalation_alerts")
        conn.execute("DELETE FROM hospitals")
        conn.execute(
            """
            UPDATE telemetry_state
               SET crash_lat = 12.9285,
                   crash_lon = 80.1180,
                   area_label = 'Chennai - Tambaram / Chromepet (GST Road)',
                   updated_at = CURRENT_TIMESTAMP
             WHERE id = 1
            """
        )
        seed_region_hospitals(conn)
        conn.commit()


def get_telemetry_state(
    default_lat: float = 12.9285, default_lon: float = 80.1180
) -> dict[str, Any]:
    with _connect_runtime() as conn:
        row = conn.execute(
            "SELECT crash_lat, crash_lon, area_label, updated_at FROM telemetry_state WHERE id = 1"
        ).fetchone()
    if row is None:
        return {
            "crash_lat": float(default_lat),
            "crash_lon": float(default_lon),
            "area_label": "Tambaram - Chromepet (GST Road)",
            "updated_at": None,
        }
    return dict(row)


def set_telemetry_state(lat: float, lon: float, area_label: str) -> None:
    with _connect_runtime() as conn:
        conn.execute(
            """
            INSERT INTO telemetry_state (id, crash_lat, crash_lon, area_label, updated_at)
            VALUES (1, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                crash_lat = excluded.crash_lat,
                crash_lon = excluded.crash_lon,
                area_label = excluded.area_label,
                updated_at = CURRENT_TIMESTAMP
            """,
            (float(lat), float(lon), str(area_label)),
        )
        conn.commit()


def get_all_hospitals(region_key: str | None = None) -> list[dict[str, Any]]:
    with _connect_runtime() as conn:
        if region_key:
            rows = conn.execute(
                "SELECT * FROM hospitals WHERE region_key = ? ORDER BY name",
                (region_key,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM hospitals ORDER BY name").fetchall()
    result: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["capabilities"] = json.loads(item.pop("capabilities_json") or '["ER","ICU"]')
        except Exception:
            item["capabilities"] = ["ER", "ICU"]
        result.append(item)
    return result


def update_hospital_facilities(
    hospital_id: int,
    icu_beds: int,
    er_status: str,
    capabilities: list[str],
) -> None:
    with _connect_runtime() as conn:
        conn.execute(
            """
            UPDATE hospitals
               SET icu_beds = ?, er_status = ?, capabilities_json = ?
             WHERE id = ?
            """,
            (int(icu_beds), str(er_status), json.dumps(list(capabilities)), int(hospital_id)),
        )
        conn.commit()


def get_all_cases() -> list[dict[str, Any]]:
    with _connect_runtime() as conn:
        rows = conn.execute("SELECT * FROM cases ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def create_case(payload: dict[str, Any]) -> None:
    with _connect_runtime() as conn:
        conn.execute(
            """
            INSERT INTO cases
                (hospital, conditions, vitals, eta_min, distance_km, golden_min,
                 green_corridor, status, diverted_from)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(payload.get("hospital", "")),
                str(payload.get("conditions", "")),
                str(payload.get("vitals", "")),
                float(payload.get("eta_min", 10.0)),
                float(payload.get("distance_km", 4.0)),
                int(payload.get("golden_min", 25)),
                1 if payload.get("green_corridor") else 0,
                str(payload.get("status", "Waiting")),
                str(payload.get("diverted_from", "None")),
            ),
        )
        conn.commit()


def accept_case(case_id: int, hospital_name: str | None = None) -> None:
    with _connect_runtime() as conn:
        if hospital_name:
            conn.execute(
                "UPDATE cases SET status = 'Accepted', hospital = ? WHERE id = ?",
                (str(hospital_name), int(case_id)),
            )
        else:
            conn.execute(
                "UPDATE cases SET status = 'Accepted' WHERE id = ?",
                (int(case_id),),
            )
        conn.commit()


def reroute_or_escalate_case(
    case_id: int,
    diverted_from: str,
    new_hospital: str | None = None,
) -> None:
    with _connect_runtime() as conn:
        if new_hospital:
            conn.execute(
                """
                UPDATE cases
                   SET status = 'Rerouted', diverted_from = ?, hospital = ?
                 WHERE id = ?
                """,
                (str(diverted_from), str(new_hospital), int(case_id)),
            )
        else:
            conn.execute(
                """
                UPDATE cases
                   SET status = 'Escalated (108)', diverted_from = ?
                 WHERE id = ?
                """,
                (str(diverted_from), int(case_id)),
            )
        conn.commit()


def toggle_green_corridor(case_id: int, enabled: bool) -> None:
    with _connect_runtime() as conn:
        conn.execute(
            "UPDATE cases SET green_corridor = ? WHERE id = ?",
            (1 if enabled else 0, int(case_id)),
        )
        conn.commit()


def get_road_closures(active_only: bool = False) -> list[dict[str, Any]]:
    with _connect_runtime() as conn:
        if active_only:
            rows = conn.execute(
                "SELECT * FROM road_closures WHERE status != 'Reopened' ORDER BY id DESC"
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM road_closures ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def save_incident_and_update_road(
    authority: str,
    road_name: str,
    lat: float,
    lon: float,
    hazard_summary: str,
    image_name: str | None,
    severity: str,
    force_close: bool,
    road_closed: bool,
    eta_penalty_min: float,
    status: str,
) -> None:
    with _connect_runtime() as conn:
        conn.execute(
            """
            INSERT INTO road_closures
                (authority, road_name, lat, lon, severity, force_close, road_closed,
                 eta_penalty_min, status, hazard_summary, image_name)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(authority),
                str(road_name),
                float(lat),
                float(lon),
                str(severity),
                1 if force_close else 0,
                1 if road_closed else 0,
                float(eta_penalty_min),
                str(status),
                str(hazard_summary),
                str(image_name or ""),
            ),
        )
        if str(severity).upper() == "SEVERE" or road_closed:
            conn.execute(
                """
                INSERT INTO escalation_alerts
                    (authority, road_name, lat, lon, severity, eta_penalty_min,
                     hazard_summary, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(authority),
                    str(road_name),
                    float(lat),
                    float(lon),
                    str(severity),
                    float(eta_penalty_min),
                    str(hazard_summary),
                    "ESCALATED_108_IMMEDIATE",
                ),
            )
        conn.commit()


def set_road_closure_status(closure_id: int, status: str) -> None:
    is_closed = 1 if status == "Temporarily Closed" else 0
    penalty = 999.0 if is_closed else 0.0
    with _connect_runtime() as conn:
        conn.execute(
            """
            UPDATE road_closures
               SET status = ?, road_closed = ?, eta_penalty_min = ?
             WHERE id = ?
            """,
            (str(status), is_closed, penalty, int(closure_id)),
        )
        conn.commit()


def get_escalation_alerts() -> list[dict[str, Any]]:
    with _connect_runtime() as conn:
        rows = conn.execute("SELECT * FROM escalation_alerts ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def _detect_master_columns(conn: sqlite3.Connection) -> tuple[str, str, str, str | None]:
    tables = {
        r["name"]
        for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    target_table = "facilities" if "facilities" in tables else "hospitals"
    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({target_table})").fetchall()}
    lat_col = "latitude" if "latitude" in cols else "lat"
    lon_col = "longitude" if "longitude" in cols else "lon"
    geo_col = "geocode_status" if "geocode_status" in cols else None
    return target_table, lat_col, lon_col, geo_col


def query_goldenhour_nearest(
    lat: float,
    lon: float,
    k: int = 8,
    exact_only: bool = False,
    radius_km: float = 55.0,
    strict_radius: bool = True,
) -> list[dict[str, Any]]:
    """
    Read-only nearest-facility lookup from goldenhour.db with SQL bounding-box
    pre-filtering and strict Haversine radius gating (no cross-city fallback).
    """
    max_radius = float(radius_km)
    min_lat, max_lat, min_lon, max_lon = bounding_box_for_radius(lat, lon, max_radius)

    with _connect_master_ro() as conn:
        table, lat_col, lon_col, geo_col = _detect_master_columns(conn)
        where_clauses = [
            f"{lat_col} BETWEEN ? AND ?",
            f"{lon_col} BETWEEN ? AND ?",
        ]
        params: list[Any] = [min_lat, max_lat, min_lon, max_lon]

        if exact_only and geo_col:
            where_clauses.append(f"COALESCE({geo_col}, '') != 'city_fallback'")

        sql = f"SELECT * FROM {table} WHERE {' AND '.join(where_clauses)}"
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]

    scoped: list[dict[str, Any]] = []
    for row in rows:
        r_lat = row.get(lat_col)
        r_lon = row.get(lon_col)
        if r_lat is None or r_lon is None:
            continue
        dist = haversine_km(float(lat), float(lon), float(r_lat), float(r_lon))
        if strict_radius and dist > max_radius:
            continue
        row["distance_km"] = round(dist, 2)
        if geo_col and row.get(geo_col) == "city_fallback":
            row["geocode_warning"] = CITY_FALLBACK_WARNING
        scoped.append(row)

    scoped.sort(key=lambda r: r["distance_km"])
    return scoped[: max(1, int(k))]

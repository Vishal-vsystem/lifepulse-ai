"""
SQLite Persistence Layer for LifePulse-AI (CSA1709 Artificial Intelligence Capstone).
Stores active emergency mission state, 4 Hospital AI Agent states, road traffic states,
multi-agent audit logs, and completed dispatch mission history in lifepulse_ai.db.
"""

import json
import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lifepulse_ai.db")

DEFAULT_HOSPITALS = [
    {
        "id": "SIMATS",
        "name": "Simats Trauma ER",
        "agent_label": "Hospital AI Agent 1",
        "primary_specialty": "Trauma",
        "specialties": ["Trauma", "Respiratory", "General"],
        "total_beds": 24,
        "occupied": 18,
        "ventilators_free": 6,
        "ventilators_total": 8,
        "diversion": 0,
        "color": "#10b981",
    },
    {
        "id": "METRO",
        "name": "Metro Cardiac ICU",
        "agent_label": "Hospital AI Agent 2",
        "primary_specialty": "Cardiac",
        "specialties": ["Cardiac", "General"],
        "total_beds": 18,
        "occupied": 12,
        "ventilators_free": 5,
        "ventilators_total": 6,
        "diversion": 0,
        "color": "#06b6d4",
    },
    {
        "id": "EAST",
        "name": "East Corridor ER",
        "agent_label": "Hospital AI Agent 3",
        "primary_specialty": "Respiratory",
        "specialties": ["Respiratory", "Trauma", "General"],
        "total_beds": 20,
        "occupied": 13,
        "ventilators_free": 7,
        "ventilators_total": 9,
        "diversion": 0,
        "color": "#a855f7",
    },
    {
        "id": "CITY",
        "name": "City General ICU",
        "agent_label": "Hospital AI Agent 4",
        "primary_specialty": "General",
        "specialties": ["General", "Cardiac", "Respiratory", "Trauma"],
        "total_beds": 30,
        "occupied": 21,
        "ventilators_free": 8,
        "ventilators_total": 10,
        "diversion": 0,
        "color": "#f59e0b",
    },
]

DEFAULT_TRAFFIC = {
    "J1-J3": "BLOCKED",
    "J2-J4": "CLEAR",
    "J4-J5": "HEAVY",
}

DEFAULT_ACTIVE_MISSION = {
    "patient_name": "John Doe",
    "age": 54,
    "diagnosis": "Severe Pneumonia",
    "allergies": ["Penicillin"],
    "current_meds": ["None"],
    "vitals": {"spo2": 91, "hr": 114, "sbp": 108, "temp": 39.2},
    "pickup_node": "AMB_BASE",
    "target_hospital": "EAST",
    "auto_sync_swarm": True,
    "weights": {"capacity": 0.40, "specialty": 0.35, "eta": 0.25},
}


def _conn():
    c = sqlite3.connect(DB_PATH, check_same_thread=False)
    c.row_factory = sqlite3.Row
    return c


def init_db():
    with _conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS hospitals (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                agent_label TEXT NOT NULL,
                primary_specialty TEXT NOT NULL,
                specialties TEXT NOT NULL,
                total_beds INTEGER NOT NULL,
                occupied INTEGER NOT NULL,
                ventilators_free INTEGER NOT NULL,
                ventilators_total INTEGER NOT NULL,
                diversion INTEGER NOT NULL DEFAULT 0,
                color TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS road_traffic (
                edge_id TEXT PRIMARY KEY,
                status TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kv_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ai_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                module TEXT NOT NULL,
                level TEXT NOT NULL,
                message TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS missions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                mission_code TEXT NOT NULL,
                created_at TEXT NOT NULL,
                patient_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                diagnosis TEXT NOT NULL,
                allergies TEXT NOT NULL,
                current_meds TEXT NOT NULL,
                vitals TEXT NOT NULL,
                pickup_node TEXT NOT NULL,
                assigned_hospital TEXT NOT NULL,
                assigned_hospital_name TEXT NOT NULL,
                route_path TEXT NOT NULL,
                distance_km REAL NOT NULL,
                eta_min REAL NOT NULL,
                esi_level INTEGER NOT NULL,
                required_specialty TEXT NOT NULL,
                blocked_drugs TEXT NOT NULL,
                approved_protocol TEXT NOT NULL,
                swarm_bid_score REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'DISPATCHED'
            );
            """
        )

        # Seed defaults if empty
        if conn.execute("SELECT COUNT(*) FROM hospitals").fetchone()[0] == 0:
            _seed_defaults(conn)


def _seed_defaults(conn):
    for h in DEFAULT_HOSPITALS:
        conn.execute(
            """
            INSERT OR REPLACE INTO hospitals
            (id, name, agent_label, primary_specialty, specialties, total_beds, occupied,
             ventilators_free, ventilators_total, diversion, color)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                h["id"],
                h["name"],
                h["agent_label"],
                h["primary_specialty"],
                json.dumps(h["specialties"]),
                h["total_beds"],
                h["occupied"],
                h["ventilators_free"],
                h["ventilators_total"],
                h["diversion"],
                h["color"],
            ),
        )
    conn.execute("DELETE FROM road_traffic")
    for eid, st in DEFAULT_TRAFFIC.items():
        conn.execute("INSERT INTO road_traffic (edge_id, status) VALUES (?, ?)", (eid, st))

    conn.execute(
        "INSERT OR REPLACE INTO kv_state (key, value) VALUES (?, ?)",
        ("active_mission", json.dumps(DEFAULT_ACTIVE_MISSION)),
    )

    if conn.execute("SELECT COUNT(*) FROM ai_logs").fetchone()[0] == 0:
        now = datetime.now().strftime("%H:%M:%S")
        seed_logs = [
            (now, "SYS", "info", "LifePulse-AI SQLite database initialized with 4 Hospital AI Agents and 14-node, 27-road city network."),
            (now, "M1", "success", "A* Search Agent computed live traffic-aware routes to all 4 hospitals (blocked J1-J3 avoided)."),
            (now, "M2", "warn", "Expert System matched Penicillin allergy rule -> Blocked Amoxicillin -> Approved Ceftriaxone 1g IV + Azithromycin."),
            (now, "M3", "success", "Swarm Contract-Net Protocol selected East Corridor ER (Respiratory match + 65% ICU load + optimal ETA)."),
        ]
        conn.executemany("INSERT INTO ai_logs (ts, module, level, message) VALUES (?, ?, ?, ?)", seed_logs)


def reset_demo_db():
    with _conn() as conn:
        conn.execute("DELETE FROM hospitals")
        conn.execute("DELETE FROM road_traffic")
        conn.execute("DELETE FROM kv_state")
        conn.execute("DELETE FROM ai_logs")
        conn.execute("DELETE FROM missions")
        _seed_defaults(conn)


def get_hospitals():
    with _conn() as conn:
        rows = conn.execute("SELECT * FROM hospitals ORDER BY id").fetchall()
        order = {"SIMATS": 0, "METRO": 1, "EAST": 2, "CITY": 3}
        out = []
        for r in rows:
            d = dict(r)
            d["specialties"] = json.loads(d["specialties"])
            d["diversion"] = bool(d["diversion"])
            out.append(d)
        out.sort(key=lambda x: order.get(x["id"], 99))
        return out


def update_hospital(hosp_id, occupied=None, diversion=None, ventilators_free=None):
    with _conn() as conn:
        row = conn.execute("SELECT * FROM hospitals WHERE id = ?", (hosp_id,)).fetchone()
        if not row:
            return None
        new_occ = max(0, min(row["total_beds"], occupied if occupied is not None else row["occupied"]))
        new_div = int(diversion) if diversion is not None else row["diversion"]
        new_vent = max(
            0,
            min(
                row["ventilators_total"],
                ventilators_free if ventilators_free is not None else row["ventilators_free"],
            ),
        )
        conn.execute(
            "UPDATE hospitals SET occupied = ?, diversion = ?, ventilators_free = ? WHERE id = ?",
            (new_occ, new_div, new_vent, hosp_id),
        )
    return get_hospitals()


def get_traffic_map():
    with _conn() as conn:
        rows = conn.execute("SELECT edge_id, status FROM road_traffic").fetchall()
        return {r["edge_id"]: r["status"] for r in rows}


def set_road_traffic(edge_id, status):
    with _conn() as conn:
        if status == "CLEAR":
            conn.execute("DELETE FROM road_traffic WHERE edge_id = ?", (edge_id,))
        else:
            conn.execute(
                "INSERT OR REPLACE INTO road_traffic (edge_id, status) VALUES (?, ?)",
                (edge_id, status),
            )
    return get_traffic_map()


def get_active_mission():
    with _conn() as conn:
        row = conn.execute("SELECT value FROM kv_state WHERE key = 'active_mission'").fetchone()
        if not row:
            return dict(DEFAULT_ACTIVE_MISSION)
        return json.loads(row["value"])


def save_active_mission(mission_dict):
    with _conn() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO kv_state (key, value) VALUES (?, ?)",
            ("active_mission", json.dumps(mission_dict)),
        )
    return mission_dict


def add_log(module, level, message):
    ts = datetime.now().strftime("%H:%M:%S")
    with _conn() as conn:
        conn.execute(
            "INSERT INTO ai_logs (ts, module, level, message) VALUES (?, ?, ?, ?)",
            (ts, module, level, message),
        )
        # Keep most recent 60 logs
        conn.execute(
            "DELETE FROM ai_logs WHERE id NOT IN (SELECT id FROM ai_logs ORDER BY id DESC LIMIT 60)"
        )


def get_logs(limit=25, module=None):
    with _conn() as conn:
        if module and module != "ALL":
            rows = conn.execute(
                "SELECT id, ts, module, level, message FROM ai_logs WHERE module = ? ORDER BY id DESC LIMIT ?",
                (module, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, ts, module, level, message FROM ai_logs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]


def record_mission(record):
    with _conn() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM missions").fetchone()[0] + 1
        code = f"LP-2026-{cnt:03d}"
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        conn.execute(
            """
            INSERT INTO missions
            (mission_code, created_at, patient_name, age, diagnosis, allergies, current_meds, vitals,
             pickup_node, assigned_hospital, assigned_hospital_name, route_path, distance_km, eta_min,
             esi_level, required_specialty, blocked_drugs, approved_protocol, swarm_bid_score, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                code,
                created_at,
                record["patient_name"],
                int(record["age"]),
                record["diagnosis"],
                json.dumps(record["allergies"]),
                json.dumps(record["current_meds"]),
                json.dumps(record["vitals"]),
                record["pickup_node"],
                record["assigned_hospital"],
                record["assigned_hospital_name"],
                json.dumps(record["route_path"]),
                float(record["distance_km"]),
                float(record["eta_min"]),
                int(record["esi_level"]),
                record["required_specialty"],
                json.dumps(record["blocked_drugs"]),
                record["approved_protocol"],
                float(record["swarm_bid_score"]),
                record.get("status", "ADMITTED"),
            ),
        )
        return code


def get_missions(search="", limit=30):
    with _conn() as conn:
        if search:
            q = f"%{search.strip()}%"
            rows = conn.execute(
                """
                SELECT * FROM missions
                WHERE patient_name LIKE ? OR diagnosis LIKE ? OR assigned_hospital_name LIKE ? OR mission_code LIKE ?
                ORDER BY id DESC LIMIT ?
                """,
                (q, q, q, q, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM missions ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("allergies", "current_meds", "vitals", "route_path", "blocked_drugs"):
                d[k] = json.loads(d[k])
            out.append(d)
        return out

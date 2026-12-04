"""
LifePulse-AI Multi-Agent Artificial Intelligence Server (CSA1709 Capstone).
Port: 8082

Serves the professional AI SaaS web application and orchestrates all 3 connected AI modules:
  - Module 1: AI Search Agent (Traffic-Aware Multi-Hospital A* Search + BFS/UCS Benchmark)
  - Module 2: AI Expert System (30-Rule Forward-Chaining Medical Safety + ML Vitals ESI Scorer)
  - Module 3: Multi-Agent Swarm AI (4 Autonomous Hospital Agents with Contract-Net Utility Bidding)
Backed by SQLite persistence (lifepulse_ai.db).
"""

import csv
import io
import json
import os
import http.server
import socketserver
from urllib.parse import parse_qs, urlparse

import ai_engine as eng
import db

PORT = 8082
DIRECTORY = os.path.dirname(os.path.abspath(__file__))

LAST_SURGE_REPORT = None


def build_full_state():
    """
    Computes the synchronized closed-loop state across all 3 AI modules:
      1. Module 2 evaluates active patient -> required specialty, ESI acuity, blocked & safe drugs.
      2. Module 1 computes live traffic-aware A* routes to ALL 4 hospitals.
      3. Module 3 runs 4-Hospital Contract-Net Swarm Bidding using M1 ETAs + M2 Specialty/Acuity.
      4. If auto_sync_swarm is enabled, Module 1 locks onto Module 3's winning hospital automatically!
    """
    mission = db.get_active_mission()
    hospitals = db.get_hospitals()
    traffic = db.get_traffic_map()

    pickup = mission.get("pickup_node", "AMB_BASE")
    if pickup not in eng.CITY_NODES:
        pickup = "AMB_BASE"

    # Module 2: Symbolic Forward-Chaining + ML Vitals Acuity
    fol_res = eng.evaluate_expert_system(
        patient_name=mission.get("patient_name", "John Doe"),
        age=mission.get("age", 54),
        diagnosis=mission.get("diagnosis", "Severe Pneumonia"),
        allergies=mission.get("allergies", ["Penicillin"]),
        current_meds=mission.get("current_meds", []),
        vitals=mission.get("vitals", {"spo2": 91, "hr": 114, "sbp": 108, "temp": 39.2}),
    )

    # Module 1: A* routes from pickup to ALL 4 hospitals
    all_routes = eng.compute_all_hospital_routes(pickup, traffic)

    # Module 3: 4 Autonomous Hospital Agents Contract-Net Bidding
    swarm_res = eng.run_swarm_contract_net(
        hospitals=hospitals,
        all_routes=all_routes,
        required_specialty=fol_res["required_specialty"],
        esi_level=fol_res["esi"]["esi_level"],
        needs_ventilator=fol_res["needs_ventilator"],
        weights=mission.get("weights"),
    )

    # Closed-loop synchronization: target hospital follows Swarm winner if auto_sync is on
    auto_sync = bool(mission.get("auto_sync_swarm", True))
    if auto_sync and swarm_res["winner_id"]:
        active_goal = swarm_res["winner_id"]
    else:
        active_goal = mission.get("target_hospital", "EAST")
        if active_goal not in eng.HOSPITAL_NODE_IDS:
            active_goal = swarm_res["winner_id"] or "SIMATS"

    active_astar = all_routes[active_goal]

    blocked_edges = [eid for eid, st in traffic.items() if st == "BLOCKED"]
    congested_edges = [eid for eid, st in traffic.items() if st in ("HEAVY", "GRIDLOCK")]

    return {
        "project": {
            "title": "LifePulse-AI: Multi-Agent Clinical Triage & Emergency Response System",
            "subtitle": "Explainable Search, Clinical Rule-Safety & Cooperative Hospital Swarm Platform",
            "course": "CSA1709 - Artificial Intelligence",
            "institution": "Saveetha Institute of Medical and Technical Sciences (SIMATS)",
            "guide": "Dr. T Herlin",
        },
        "active_mission": {
            **mission,
            "pickup_node": pickup,
            "target_hospital": active_goal,
            "auto_sync_swarm": auto_sync,
        },
        "nodes": eng.CITY_NODES,
        "edges": eng.CITY_EDGES,
        "traffic_map": traffic,
        "blocked_edges": blocked_edges,
        "congested_edges": congested_edges,
        "astar_result": active_astar,
        "all_hospital_routes": all_routes,
        "fol_result": fol_res,
        "swarm_result": swarm_res,
        "swarm_hospitals": swarm_res["hospitals"],
        "last_surge": LAST_SURGE_REPORT,
        "ai_logs": db.get_logs(limit=30),
        "missions_history": db.get_missions(limit=25),
        "presets": eng.EMERGENCY_PRESETS,
        "kb_count": len(eng.KNOWLEDGE_BASE),
    }


class AIHandler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=DIRECTORY, **kwargs)

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format, *args):
        pass

    def _json(self, code, obj):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        p = parsed.path
        qs = parse_qs(parsed.query)

        if p in ("/", "/index.html"):
            with open(os.path.join(DIRECTORY, "index.html"), "rb") as f:
                raw = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if p == "/api/ai/state":
            self._json(200, build_full_state())
            return

        if p == "/api/ai/rules":
            q = (qs.get("q", [""])[0] or "").strip().lower()
            rules = eng.KNOWLEDGE_BASE
            if q:
                rules = [
                    r
                    for r in rules
                    if q in r["id"].lower()
                    or q in r["layer"].lower()
                    or q in r["if_text"].lower()
                    or q in r["then_text"].lower()
                ]
            self._json(200, {"total": len(eng.KNOWLEDGE_BASE), "filtered": len(rules), "rules": rules})
            return

        if p == "/api/ai/history":
            q = (qs.get("q", [""])[0] or "").strip()
            self._json(200, {"missions": db.get_missions(search=q, limit=50)})
            return

        if p == "/api/ai/export":
            fmt = (qs.get("format", ["json"])[0] or "json").lower()
            state = build_full_state()
            if fmt == "csv":
                buf = io.StringIO()
                w = csv.writer(buf)
                w.writerow(
                    [
                        "MissionCode",
                        "Timestamp",
                        "Patient",
                        "Age",
                        "Diagnosis",
                        "ESI",
                        "Specialty",
                        "AssignedHospital",
                        "Route",
                        "DistanceKm",
                        "EtaMin",
                        "SwarmBid",
                        "BlockedDrugs",
                        "ApprovedProtocol",
                    ]
                )
                for m in state["missions_history"]:
                    w.writerow(
                        [
                            m["mission_code"],
                            m["created_at"],
                            m["patient_name"],
                            m["age"],
                            m["diagnosis"],
                            f"ESI-{m['esi_level']}",
                            m["required_specialty"],
                            m["assigned_hospital_name"],
                            " -> ".join(m["route_path"]),
                            m["distance_km"],
                            m["eta_min"],
                            m["swarm_bid_score"],
                            "; ".join(m["blocked_drugs"]) or "None",
                            m["approved_protocol"],
                        ]
                    )
                raw = buf.getvalue().encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="LifePulse_AI_Missions.csv"')
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return

            raw = json.dumps(state, indent=2).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="LifePulse_AI_Clinical_Dossier.json"')
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        return super().do_GET()

    def do_POST(self):
        global LAST_SURGE_REPORT
        p = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8") or "{}") if length else {}
        except Exception:
            self._json(400, {"error": "Invalid JSON payload"})
            return

        # --- MODULE 1: A* Search Agent Actions ---
        if p == "/api/ai/astar":
            mission = db.get_active_mission()
            traffic = db.get_traffic_map()

            if "toggle_edge" in payload and payload["toggle_edge"]:
                eid = payload["toggle_edge"]
                # Normalize edge id to canonical CITY_EDGES id
                canon = eid
                for e in eng.CITY_EDGES:
                    if eid in (f"{e['u']}-{e['v']}", f"{e['v']}-{e['u']}"):
                        canon = e["id"]
                        break
                cur = traffic.get(canon, "CLEAR")
                if "set_status" in payload and payload["set_status"] in eng.TRAFFIC_CYCLE:
                    nxt = payload["set_status"]
                else:
                    nxt = eng.TRAFFIC_CYCLE[(eng.TRAFFIC_CYCLE.index(cur) + 1) % len(eng.TRAFFIC_CYCLE)]
                db.set_road_traffic(canon, nxt)
                db.add_log("M1", "warn" if nxt != "CLEAR" else "info", f"Road {canon} traffic state changed: {cur} -> {nxt}. Re-running A* Search.")

            if "clear_traffic" in payload and payload["clear_traffic"]:
                for e in eng.CITY_EDGES:
                    db.set_road_traffic(e["id"], "CLEAR")
                db.add_log("M1", "info", "Cleared all roadblocks & traffic congestion across 14-node, 27-road city network.")

            if "pickup_node" in payload and payload["pickup_node"] in eng.CITY_NODES:
                mission["pickup_node"] = payload["pickup_node"]
                db.save_active_mission(mission)
                db.add_log("M1", "info", f"Incident pickup location set to {eng.CITY_NODES[mission['pickup_node']]['label']} ({mission['pickup_node']}).")

            if "target_hospital" in payload and payload["target_hospital"] in eng.HOSPITAL_NODE_IDS:
                mission["target_hospital"] = payload["target_hospital"]
                mission["auto_sync_swarm"] = False
                db.save_active_mission(mission)

            if "auto_sync_swarm" in payload:
                mission["auto_sync_swarm"] = bool(payload["auto_sync_swarm"])
                db.save_active_mission(mission)

            st = build_full_state()
            ast = st["astar_result"]
            if ast["reachable"]:
                db.add_log(
                    "M1",
                    "success",
                    f"A* Optimal Route to {ast['goal_label']}: {' -> '.join(ast['path'])} ({ast['distance_km']} km, ETA {ast['eta_min']} min, expanded {ast['expanded_nodes']} nodes vs BFS {ast['benchmark']['bfs_expanded']}).",
                )
            else:
                db.add_log("M1", "danger", f"NO REACHABLE ROUTE to {ast['goal_label']}! Clear a blocked road segment.")
            self._json(200, build_full_state())
            return

        # --- MODULE 2: Expert System Clinical Inference ---
        if p == "/api/ai/fol":
            mission = db.get_active_mission()
            if "patient" in payload or "patient_name" in payload:
                mission["patient_name"] = (payload.get("patient_name") or payload.get("patient") or "Emergency Patient").strip()
            if "age" in payload:
                mission["age"] = max(1, min(115, int(payload["age"])))
            if "diagnosis" in payload:
                mission["diagnosis"] = payload["diagnosis"]
            if "allergies" in payload:
                mission["allergies"] = payload["allergies"]
            elif "allergy" in payload:
                mission["allergies"] = [payload["allergy"]] if payload["allergy"] != "None" else []
            if "current_meds" in payload:
                mission["current_meds"] = payload["current_meds"]
            if "vitals" in payload and isinstance(payload["vitals"], dict):
                mission["vitals"] = {**mission.get("vitals", {}), **payload["vitals"]}
            db.save_active_mission(mission)

            st = build_full_state()
            fol = st["fol_result"]
            db.add_log(
                "M2",
                "warn" if fol["blocked_drugs"] else "success",
                f"Forward-Chaining ({fol['rules_fired_count']} rules fired) for {fol['patient']} [{fol['esi']['esi_label']}]: Blocked [{fol['prohibited']}] -> Approved [{fol['approved']}]. Specialty={fol['required_specialty']}.",
            )
            self._json(200, build_full_state())
            return

        # --- UNIFIED MISSION PRESET / INTAKE ---
        if p == "/api/ai/mission":
            mission = db.get_active_mission()
            preset_id = payload.get("preset_id")
            if preset_id:
                preset = next((pr for pr in eng.EMERGENCY_PRESETS if pr["id"] == preset_id), None)
                if preset:
                    mission.update(
                        {
                            "patient_name": preset["patient_name"],
                            "age": preset["age"],
                            "diagnosis": preset["diagnosis"],
                            "allergies": list(preset["allergies"]),
                            "current_meds": list(preset["current_meds"]),
                            "vitals": dict(preset["vitals"]),
                            "pickup_node": preset["pickup_node"],
                            "auto_sync_swarm": True,
                        }
                    )
                    db.save_active_mission(mission)
                    st = build_full_state()
                    db.add_log(
                        "SYS",
                        "info",
                        f"Loaded Emergency Case: {preset['title']} ({preset['patient_name']}, {preset['age']}y) at {eng.CITY_NODES[preset['pickup_node']]['label']}. All 3 AI Modules synchronized.",
                    )
                    self._json(200, st)
                    return

            for k in ("patient_name", "age", "diagnosis", "allergies", "current_meds", "vitals", "pickup_node", "auto_sync_swarm"):
                if k in payload:
                    mission[k] = payload[k]
            db.save_active_mission(mission)
            db.add_log("SYS", "info", f"Updated Active Emergency Mission for {mission['patient_name']}. Re-evaluated M1, M2, and M3.")
            self._json(200, build_full_state())
            return

        # --- MODULE 3: Multi-Agent Swarm Confirm Admission & Sync ---
        if p == "/api/ai/swarm":
            st = build_full_state()
            winner = st["swarm_result"]["winner"]
            if not winner:
                db.add_log("M3", "danger", "Swarm Admission failed: No eligible hospital available.")
                self._json(200, st)
                return

            # Reserve 1 ICU bed (+ 1 ventilator if required)
            new_vent = winner["ventilators_free"] - 1 if (st["fol_result"]["needs_ventilator"] and winner["ventilators_free"] > 0) else winner["ventilators_free"]
            db.update_hospital(winner["id"], occupied=winner["occupied"] + 1, ventilators_free=new_vent)

            route = st["all_hospital_routes"][winner["id"]]
            fol = st["fol_result"]
            code = db.record_mission(
                {
                    "patient_name": fol["patient"],
                    "age": fol["age"],
                    "diagnosis": fol["diagnosis"],
                    "allergies": fol["allergies"],
                    "current_meds": fol["current_meds"],
                    "vitals": fol["vitals"],
                    "pickup_node": st["active_mission"]["pickup_node"],
                    "assigned_hospital": winner["id"],
                    "assigned_hospital_name": winner["name"],
                    "route_path": route["path"],
                    "distance_km": route["distance_km"],
                    "eta_min": route["eta_min"],
                    "esi_level": fol["esi"]["esi_level"],
                    "required_specialty": fol["required_specialty"],
                    "blocked_drugs": fol["blocked_drugs"],
                    "approved_protocol": fol["approved"],
                    "swarm_bid_score": winner["scores"]["total_bid"],
                    "status": "DISPATCHED & RESERVED",
                }
            )
            db.add_log(
                "M3",
                "success",
                f"Mission {code} Dispatched -> {winner['name']} reserved ICU bed ({winner['occupied']+1}/{winner['total_beds']}) | Bid {winner['scores']['total_bid']}/100 | A* ETA {route['eta_min']} min.",
            )
            self._json(200, build_full_state())
            return

        # --- MODULE 3: Tune Swarm Weights ---
        if p == "/api/ai/swarm/weights":
            mission = db.get_active_mission()
            mission["weights"] = {
                "capacity": float(payload.get("capacity", 0.40)),
                "specialty": float(payload.get("specialty", 0.35)),
                "eta": float(payload.get("eta", 0.25)),
            }
            db.save_active_mission(mission)
            db.add_log(
                "M3",
                "info",
                f"Updated Swarm Bidding Weights -> Capacity: {mission['weights']['capacity']:.0%}, Specialty: {mission['weights']['specialty']:.0%}, ETA: {mission['weights']['eta']:.0%}.",
            )
            self._json(200, build_full_state())
            return

        # --- MODULE 3: Per-Hospital Discharge / Diversion Control ---
        if p == "/api/ai/swarm/hospital":
            hid = payload.get("hospital_id")
            action = payload.get("action")
            hosps = {h["id"]: h for h in db.get_hospitals()}
            if hid in hosps:
                h = hosps[hid]
                if action == "discharge":
                    db.update_hospital(hid, occupied=max(0, h["occupied"] - 1), ventilators_free=min(h["ventilators_total"], h["ventilators_free"] + 1))
                    db.add_log("M3", "info", f"{h['name']} discharged 1 ICU patient -> Free beds increased to {h['total_beds'] - max(0, h['occupied'] - 1)}.")
                elif action == "toggle_diversion":
                    new_div = not h["diversion"]
                    db.update_hospital(hid, diversion=new_div)
                    db.add_log("M3", "warn" if new_div else "success", f"{h['name']} ER Diversion {'ACTIVATED (excluded from Swarm bids)' if new_div else 'CLEARED (rejoined Swarm)'}.")
            self._json(200, build_full_state())
            return

        # --- MODULE 3: Mass-Casualty 4-Patient Surge Simulation ---
        if p == "/api/ai/swarm/surge":
            mission = db.get_active_mission()
            hospitals = db.get_hospitals()
            traffic = db.get_traffic_map()
            surge = eng.simulate_mass_casualty_surge(hospitals, traffic, mission.get("weights"))
            LAST_SURGE_REPORT = surge
            for uh in surge["updated_hospitals"]:
                db.update_hospital(uh["id"], occupied=uh["occupied"])
            sm = surge["summary"]
            db.add_log(
                "M3",
                "success",
                f"4-Patient Mass-Casualty Surge Balanced: Swarm Avg Time-to-Care {sm['swarm_avg_care_min']}m vs Naive {sm['naive_avg_care_min']}m ({sm['wait_reduction_pct']}% faster) | Peak ICU {sm['swarm_peak_occupancy_pct']}% vs {sm['naive_peak_occupancy_pct']}%.",
            )
            self._json(200, build_full_state())
            return

        # --- SYSTEM RESET (Clean Demo Restart) ---
        if p == "/api/ai/reset":
            LAST_SURGE_REPORT = None
            db.reset_demo_db()
            self._json(200, build_full_state())
            return

        self._json(404, {"error": f"Unknown endpoint {p}"})


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


if __name__ == "__main__":
    import sys
    import threading
    import webbrowser

    db.init_db()
    open_browser = "--open" in sys.argv
    chosen_port = int(os.environ.get("PORT", PORT))
    httpd = None
    for candidate in (chosen_port, chosen_port + 1, chosen_port + 2, 0):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", candidate), AIHandler)
            chosen_port = httpd.server_address[1]
            break
        except OSError:
            continue

    url = f"http://localhost:{chosen_port}"
    print("=" * 68)
    print("  LifePulse-AI: Multi-Agent Clinical Triage & Emergency Response")
    print(f"  Server active at : {url}")
    print(f"  ML Engine Mode   : {'scikit-learn DecisionTree' if eng.HAS_SKLEARN else 'Pure-Python CART DecisionTree (Zero-Dependency)'}")
    print("  Press Ctrl+C to stop the server.")
    print("=" * 68)

    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nLifePulse-AI Server stopped cleanly.")
    finally:
        httpd.server_close()

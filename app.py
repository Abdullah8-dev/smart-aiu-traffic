"""
Smart City Traffic & Emergency Response AI System
Flask Backend Entry Point
Run with: python backend/app.py
"""
import time
import uuid
import json
from flask import Flask, request, jsonify, send_from_directory
import os

# Add parent dir to path so imports work
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backend.data.city_graph import CITY_NODES, CITY_EDGES, get_adjacency_list, get_heuristic
from backend.modules.preprocessing import preprocess_request
from backend.modules.router import get_module_pipeline
from backend.modules.ann_priority import predict_priority
from backend.modules.knowledge_base import check_policy
from backend.modules.search_navigation import find_route
from backend.modules.csp_scheduler import schedule_signals
from backend.modules.response import aggregate_response, create_module_status

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(__file__), '..', 'frontend'))

# ─── CORS headers on every response ───────────────────────────────────────────
@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

@app.route('/api/<path:path>', methods=['OPTIONS'])
def options(path):
    return jsonify({}), 200


# ─── Serve frontend ────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/<path:filename>')
def static_files(filename):
    return send_from_directory(app.static_folder, filename)


# ─── API Routes ───────────────────────────────────────────────────────────────
@app.route('/api/health')
def health():
    return jsonify({"status": "healthy", "service": "Smart City AI System"})


@app.route('/api/nodes')
def get_nodes():
    nodes = []
    for node_id, data in CITY_NODES.items():
        nodes.append({
            "id": node_id,
            "name": data["name"],
            "type": data["type"],
            "x": data["x"],
            "y": data["y"]
        })
    return jsonify({"nodes": nodes})


@app.route('/api/edges')
def get_edges():
    edges = []
    for (u, v), data in CITY_EDGES.items():
        edges.append({
            "from": u,
            "to": v,
            "weight": data["weight"],
            "distance": data["distance"]
        })
    return jsonify({"edges": edges})


@app.route('/api/process', methods=['POST'])
def process_request():
    try:
        body = request.get_json()
        if not body:
            return jsonify({"detail": "Missing JSON body"}), 400

        # Build a simple request object
        class Req:
            pass
        req = Req()
        req.vehicle_type = body.get('vehicle_type', 'Civilian')
        req.category = body.get('category', 'Route_Request')
        req.current_location = body.get('current_location', 'A')
        req.destination = body.get('destination', 'B')
        req.severity = int(body.get('severity', 5))
        req.time_sensitivity = int(body.get('time_sensitivity', 5))
        req.traffic_density = float(body.get('traffic_density', 0.5))

        modules_activated = []

        # Step 1: Preprocessing
        t0 = time.time()
        preprocessed = preprocess_request(req)
        preprocess_ms = (time.time() - t0) * 1000
        modules_activated.append(create_module_status(
            "Preprocessing", True, preprocess_ms,
            f"Validated: {preprocessed.is_valid}, Emergency: {preprocessed.is_emergency}"
        ))

        if not preprocessed.is_valid:
            return jsonify({"detail": preprocessed.validation_message}), 400

        pipeline = get_module_pipeline(req.category)

        priority_result = None
        route_result = None
        policy_result = None
        scheduling_result = None

        # Step 2: ANN Priority
        if "ann_priority" in pipeline:
            t0 = time.time()
            priority_result = predict_priority(preprocessed.normalized_features)
            modules_activated.append(create_module_status(
                "ANN Priority", True, (time.time() - t0) * 1000,
                f"Priority: {priority_result.priority_level} ({priority_result.priority_score:.2f})"
            ))

        # Step 3: Knowledge Base
        if "knowledge_base" in pipeline:
            t0 = time.time()
            policy_result = check_policy(
                vehicle_type=preprocessed.vehicle_type,
                category=preprocessed.category,
                destination=preprocessed.destination,
                severity=preprocessed.severity,
                time_sensitivity=preprocessed.time_sensitivity,
                traffic_density=preprocessed.traffic_density
            )
            modules_activated.append(create_module_status(
                "Knowledge Base", True, (time.time() - t0) * 1000,
                f"Rules Applied: {len(policy_result.applicable_rules)}, Authorized: {policy_result.is_authorized}"
            ))

        # Step 4: Search Navigation
        if "search_navigation" in pipeline:
            t0 = time.time()
            algorithm = "a_star"
            if not preprocessed.is_emergency and preprocessed.traffic_density < 0.3:
                algorithm = "bfs"
            route_result = find_route(
                start=preprocessed.current_location,
                goal=preprocessed.destination,
                algorithm=algorithm,
                is_emergency=preprocessed.is_emergency
            )
            modules_activated.append(create_module_status(
                "Search Navigation", True, (time.time() - t0) * 1000,
                f"Algorithm: {route_result.algorithm_used}, Path Length: {len(route_result.path)}"
            ))

        # Step 5: CSP Scheduler
        if "csp_scheduler" in pipeline and route_result and route_result.path:
            t0 = time.time()
            scheduling_result = schedule_signals(
                route=route_result.path,
                is_emergency=preprocessed.is_emergency,
                priority_level=priority_result.priority_level if priority_result else "MEDIUM"
            )
            modules_activated.append(create_module_status(
                "CSP Scheduler", True, (time.time() - t0) * 1000,
                f"Signals Configured: {len(scheduling_result.signal_controls)}"
            ))

        # Step 6: Aggregate response
        t0 = time.time()
        final = aggregate_response(
            category=req.category,
            priority=priority_result,
            route=route_result,
            policy=policy_result,
            scheduling=scheduling_result,
            modules_activated=modules_activated
        )
        modules_activated.append(create_module_status(
            "Response", True, (time.time() - t0) * 1000,
            "Final response generated"
        ))

        # Serialize to dict
        def to_dict(obj):
            if obj is None:
                return None
            if hasattr(obj, '__dict__'):
                return {k: to_dict(v) for k, v in obj.__dict__.items()}
            if isinstance(obj, list):
                return [to_dict(i) for i in obj]
            return obj

        result = {
            "request_id": str(uuid.uuid4())[:8],
            "category": req.category,
            "priority": to_dict(final.priority),
            "route": to_dict(final.route),
            "policy": to_dict(final.policy),
            "scheduling": to_dict(final.scheduling),
            "modules_activated": to_dict(final.modules_activated),
            "final_message": final.final_message,
            "success": final.success
        }
        return jsonify(result)

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"detail": str(e)}), 500


if __name__ == '__main__':
    print("=" * 50)
    print("Smart City AI System - Backend Server")
    print("Open http://localhost:5000 in your browser")
    print("=" * 50)
    app.run(debug=True, port=5000)

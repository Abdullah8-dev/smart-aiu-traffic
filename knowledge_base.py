"""
Knowledge Base Module - Rule-based reasoning with forward chaining
"""
from typing import List, Dict, Any
from backend.models.schemas import PolicyResult, VehicleType, RequestCategory
from backend.data.city_graph import CITY_NODES

EMERGENCY_VEHICLES = [VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK, VehicleType.POLICE_CAR]

TRAFFIC_RULES = {
    "R1": {
        "name": "Emergency Vehicle Priority",
        "condition": lambda d: d["vehicle_type"] in EMERGENCY_VEHICLES,
        "conclusion": "Emergency vehicles have priority access to all routes",
        "grants": ["priority_access", "signal_override"]
    },
    "R2": {
        "name": "High Severity Override",
        "condition": lambda d: d["severity"] >= 8,
        "conclusion": "High severity situations allow emergency protocols",
        "grants": ["emergency_protocol", "route_clearance"]
    },
    "R3": {
        "name": "Hospital Zone Access",
        "condition": lambda d: (
            CITY_NODES.get(d["destination"], {}).get("type") == "hospital" and
            d["vehicle_type"] == VehicleType.AMBULANCE
        ),
        "conclusion": "Ambulances have unrestricted hospital zone access",
        "grants": ["hospital_access", "emergency_parking"]
    },
    "R4": {
        "name": "School Zone Restriction",
        "condition": lambda d: (
            CITY_NODES.get(d["destination"], {}).get("type") == "school" and
            d["vehicle_type"] == VehicleType.CIVILIAN and
            d["time_sensitivity"] < 5
        ),
        "conclusion": "Civilian vehicles must follow school zone speed limits",
        "grants": []
    },
    "R5": {
        "name": "Industrial Zone Access",
        "condition": lambda d: CITY_NODES.get(d["destination"], {}).get("type") == "industrial",
        "conclusion": "Industrial zone accessible with standard routing",
        "grants": ["industrial_access"]
    },
    "R6": {
        "name": "Fire Station Response",
        "condition": lambda d: (
            d["vehicle_type"] == VehicleType.FIRE_TRUCK and
            d["category"] == RequestCategory.EMERGENCY_RESPONSE
        ),
        "conclusion": "Fire trucks on emergency response have full priority",
        "grants": ["full_priority", "signal_override", "route_clearance"]
    },
    "R7": {
        "name": "Police Emergency Response",
        "condition": lambda d: (
            d["vehicle_type"] == VehicleType.POLICE_CAR and d["severity"] >= 6
        ),
        "conclusion": "Police vehicles in emergency situations have priority",
        "grants": ["priority_access", "pursuit_mode"]
    },
    "R8": {
        "name": "Traffic Congestion Rule",
        "condition": lambda d: d["traffic_density"] > 0.7,
        "conclusion": "High traffic density - alternative routes recommended",
        "grants": ["alternate_route_suggestion"]
    },
    "R9": {
        "name": "Time Sensitive Delivery",
        "condition": lambda d: (
            d["time_sensitivity"] >= 8 and d["vehicle_type"] == VehicleType.CIVILIAN
        ),
        "conclusion": "Time-sensitive civilian transport requires optimized routing",
        "grants": ["optimized_routing"]
    },
    "R10": {
        "name": "Integrated Service Authorization",
        "condition": lambda d: d["category"] == RequestCategory.INTEGRATED_SERVICE,
        "conclusion": "Full city service integration authorized",
        "grants": ["full_integration", "cross_department_coordination"]
    },
}


def check_policy(vehicle_type, category, destination, severity, time_sensitivity, traffic_density) -> PolicyResult:
    data = {
        "vehicle_type": vehicle_type,
        "category": category,
        "destination": destination,
        "severity": severity,
        "time_sensitivity": time_sensitivity,
        "traffic_density": traffic_density,
    }

    applicable_rules = []
    policy_messages = []
    special_permissions = set()

    for rule_id, rule in TRAFFIC_RULES.items():
        try:
            if rule["condition"](data):
                applicable_rules.append(f"{rule_id}: {rule['name']}")
                policy_messages.append(rule["conclusion"])
                special_permissions.update(rule["grants"])
        except Exception:
            continue

    if not applicable_rules:
        policy_messages.append("Standard routing and access policies apply")

    return PolicyResult(
        is_authorized=True,
        applicable_rules=applicable_rules,
        policy_messages=policy_messages,
        special_permissions=list(special_permissions)
    )

def get_knowledge_base_info():
    return {"type": "Rule-Based Expert System", "reasoning_method": "Forward Chaining", "total_rules": len(TRAFFIC_RULES)}

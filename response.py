"""
Response Module - Aggregates all module outputs
"""
import uuid
from backend.models.schemas import FinalResponse, PriorityResult, PolicyResult, ModuleStatus


def generate_final_message(category, priority, route, policy, scheduling):
    msgs = [f"Priority Level: {priority.priority_level} (Score: {priority.priority_score:.2f})"]
    if route and route.path:
        msgs.append(f"Recommended Route: {' -> '.join(route.path_names)}")
        msgs.append(f"Estimated Travel Time: {route.total_cost:.1f} minutes")
        msgs.append(f"Algorithm Used: {route.algorithm_used}")
    msgs.append("Authorization: " + ("APPROVED" if policy.is_authorized else "DENIED"))
    if policy.special_permissions:
        msgs.append(f"Special Permissions: {', '.join(policy.special_permissions)}")
    if scheduling and scheduling.signal_controls:
        msgs.append(f"Signal Controls: {len(scheduling.signal_controls)} intersections configured")
        if any(sc.priority_override for sc in scheduling.signal_controls):
            msgs.append("Emergency Signal Override: ACTIVE")
    return "\n".join(msgs)


def aggregate_response(category, priority, route, policy, scheduling, modules_activated) -> FinalResponse:
    if priority is None:
        priority = PriorityResult(0.5, "MEDIUM", 0.5)
    if policy is None:
        policy = PolicyResult(True, [], ["Standard policies apply"], [])

    final_message = generate_final_message(category, priority, route, policy, scheduling)
    success = policy.is_authorized
    if route and not route.path:
        success = False
        final_message = "ERROR: No valid route found between the specified locations."

    return FinalResponse(
        request_id=str(uuid.uuid4())[:8],
        category=category,
        priority=priority,
        route=route,
        policy=policy,
        scheduling=scheduling,
        modules_activated=modules_activated,
        final_message=final_message,
        success=success
    )


def create_module_status(name, activated, ms, summary) -> ModuleStatus:
    return ModuleStatus(name, activated, round(ms, 2), summary)

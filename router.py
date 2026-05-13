"""
Request Router Module
"""
from backend.models.schemas import RequestCategory

PIPELINES = {
    RequestCategory.ROUTE_REQUEST:      ["preprocessing", "ann_priority", "search_navigation", "response"],
    RequestCategory.POLICY_CHECK:       ["preprocessing", "knowledge_base", "response"],
    RequestCategory.CONTROL_ALLOCATION: ["preprocessing", "ann_priority", "csp_scheduler", "response"],
    RequestCategory.EMERGENCY_RESPONSE: ["preprocessing", "ann_priority", "knowledge_base", "search_navigation", "csp_scheduler", "response"],
    RequestCategory.INTEGRATED_SERVICE: ["preprocessing", "ann_priority", "knowledge_base", "search_navigation", "csp_scheduler", "response"],
}

def get_module_pipeline(category: str):
    return PIPELINES.get(category, ["preprocessing", "response"])

def get_category_description(category: str) -> str:
    descriptions = {
        RequestCategory.ROUTE_REQUEST:      "Navigation and route optimization request",
        RequestCategory.POLICY_CHECK:       "Traffic policy verification and authorization",
        RequestCategory.CONTROL_ALLOCATION: "Traffic signal control allocation",
        RequestCategory.EMERGENCY_RESPONSE: "Emergency vehicle response coordination",
        RequestCategory.INTEGRATED_SERVICE: "Full integrated city service request",
    }
    return descriptions.get(category, "Unknown request type")

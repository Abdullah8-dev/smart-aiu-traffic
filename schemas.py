"""
Schemas - using dataclasses (no Pydantic needed)
"""
from dataclasses import dataclass, field
from typing import Optional, List


class VehicleType:
    AMBULANCE  = "Ambulance"
    FIRE_TRUCK = "Fire_Truck"
    POLICE_CAR = "Police_Car"
    CIVILIAN   = "Civilian"


class RequestCategory:
    ROUTE_REQUEST       = "Route_Request"
    POLICY_CHECK        = "Policy_Check"
    CONTROL_ALLOCATION  = "Control_Allocation_Request"
    EMERGENCY_RESPONSE  = "Emergency_Response_Request"
    INTEGRATED_SERVICE  = "Integrated_City_Service_Request"


@dataclass
class PreprocessedData:
    vehicle_type: str
    category: str
    current_location: str
    destination: str
    severity: int
    time_sensitivity: int
    traffic_density: float
    normalized_features: List[float]
    is_emergency: bool
    is_valid: bool
    validation_message: str


@dataclass
class RouteResult:
    algorithm_used: str
    path: List[str]
    path_names: List[str]
    total_cost: float
    nodes_explored: int


@dataclass
class PriorityResult:
    priority_score: float
    priority_level: str
    confidence: float


@dataclass
class PolicyResult:
    is_authorized: bool
    applicable_rules: List[str]
    policy_messages: List[str]
    special_permissions: List[str]


@dataclass
class SignalControl:
    intersection: str
    green_duration: int
    priority_override: bool


@dataclass
class SchedulingResult:
    signal_controls: List[SignalControl]
    constraints_satisfied: bool
    optimization_score: float


@dataclass
class ModuleStatus:
    module_name: str
    activated: bool
    execution_time_ms: float
    output_summary: str


@dataclass
class FinalResponse:
    request_id: str
    category: str
    priority: PriorityResult
    route: Optional[RouteResult]
    policy: PolicyResult
    scheduling: Optional[SchedulingResult]
    modules_activated: List[ModuleStatus]
    final_message: str
    success: bool

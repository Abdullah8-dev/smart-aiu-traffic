"""
Preprocessing Module
Validates and normalizes input data for downstream processing
"""
from backend.models.schemas import PreprocessedData, VehicleType, RequestCategory
from backend.data.city_graph import CITY_NODES


def preprocess_request(request) -> PreprocessedData:
    is_valid = True
    validation_message = "Request validated successfully"

    if request.current_location not in CITY_NODES:
        is_valid = False
        validation_message = f"Invalid current location: {request.current_location}"
    elif request.destination not in CITY_NODES:
        is_valid = False
        validation_message = f"Invalid destination: {request.destination}"
    elif request.current_location == request.destination:
        is_valid = False
        validation_message = "Current location and destination cannot be the same"

    vehicle_encoding = {
        VehicleType.AMBULANCE:  1.0,
        VehicleType.FIRE_TRUCK: 0.9,
        VehicleType.POLICE_CAR: 0.8,
        VehicleType.CIVILIAN:   0.2
    }

    normalized_features = [
        vehicle_encoding.get(request.vehicle_type, 0.5),
        request.severity / 10.0,
        request.time_sensitivity / 10.0,
        request.traffic_density
    ]

    is_emergency = (
        request.vehicle_type in [VehicleType.AMBULANCE, VehicleType.FIRE_TRUCK, VehicleType.POLICE_CAR]
        or request.severity >= 7
        or request.category in [RequestCategory.EMERGENCY_RESPONSE, RequestCategory.INTEGRATED_SERVICE]
    )

    return PreprocessedData(
        vehicle_type=request.vehicle_type,
        category=request.category,
        current_location=request.current_location,
        destination=request.destination,
        severity=request.severity,
        time_sensitivity=request.time_sensitivity,
        traffic_density=request.traffic_density,
        normalized_features=normalized_features,
        is_emergency=is_emergency,
        is_valid=is_valid,
        validation_message=validation_message
    )

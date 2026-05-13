"""
City Graph Data Structure
Represents the city road network with intersections, hospitals, fire stations, etc.
"""

# City nodes with their properties
CITY_NODES = {
    "A": {"name": "Main Square", "type": "intersection", "x": 200, "y": 100},
    "B": {"name": "City Hospital", "type": "hospital", "x": 400, "y": 100},
    "C": {"name": "Fire Station", "type": "fire_station", "x": 100, "y": 200},
    "D": {"name": "Police HQ", "type": "police_station", "x": 300, "y": 200},
    "E": {"name": "North Junction", "type": "intersection", "x": 500, "y": 200},
    "F": {"name": "West Market", "type": "commercial", "x": 100, "y": 350},
    "G": {"name": "Central Park", "type": "park", "x": 300, "y": 350},
    "H": {"name": "East Mall", "type": "commercial", "x": 500, "y": 350},
    "I": {"name": "South Hospital", "type": "hospital", "x": 200, "y": 450},
    "J": {"name": "Industrial Zone", "type": "industrial", "x": 400, "y": 450},
    "K": {"name": "Residential Area", "type": "residential", "x": 600, "y": 300},
    "L": {"name": "School District", "type": "school", "x": 150, "y": 500},
}

# Edges with weights (travel time in minutes under normal conditions)
CITY_EDGES = {
    ("A", "B"): {"weight": 5, "distance": 2.0, "lanes": 4},
    ("A", "C"): {"weight": 4, "distance": 1.5, "lanes": 2},
    ("A", "D"): {"weight": 3, "distance": 1.2, "lanes": 3},
    ("B", "D"): {"weight": 4, "distance": 1.8, "lanes": 3},
    ("B", "E"): {"weight": 3, "distance": 1.3, "lanes": 4},
    ("C", "D"): {"weight": 5, "distance": 2.2, "lanes": 2},
    ("C", "F"): {"weight": 4, "distance": 1.6, "lanes": 2},
    ("D", "E"): {"weight": 4, "distance": 1.7, "lanes": 3},
    ("D", "G"): {"weight": 3, "distance": 1.4, "lanes": 3},
    ("E", "H"): {"weight": 4, "distance": 1.8, "lanes": 4},
    ("E", "K"): {"weight": 5, "distance": 2.1, "lanes": 3},
    ("F", "G"): {"weight": 5, "distance": 2.0, "lanes": 2},
    ("F", "I"): {"weight": 4, "distance": 1.5, "lanes": 2},
    ("G", "H"): {"weight": 4, "distance": 1.6, "lanes": 3},
    ("G", "I"): {"weight": 3, "distance": 1.3, "lanes": 2},
    ("G", "J"): {"weight": 4, "distance": 1.7, "lanes": 3},
    ("H", "J"): {"weight": 5, "distance": 2.0, "lanes": 3},
    ("H", "K"): {"weight": 3, "distance": 1.2, "lanes": 3},
    ("I", "J"): {"weight": 4, "distance": 1.8, "lanes": 2},
    ("I", "L"): {"weight": 3, "distance": 1.1, "lanes": 2},
    ("J", "K"): {"weight": 6, "distance": 2.5, "lanes": 3},
}


def get_adjacency_list():
    """Convert edges to adjacency list for graph algorithms"""
    adj = {node: [] for node in CITY_NODES}
    for (u, v), data in CITY_EDGES.items():
        adj[u].append((v, data["weight"]))
        adj[v].append((u, data["weight"]))  # Undirected graph
    return adj


def get_heuristic(goal: str):
    """
    Generate heuristic function for A* algorithm
    Uses Euclidean distance as admissible heuristic
    """
    goal_x = CITY_NODES[goal]["x"]
    goal_y = CITY_NODES[goal]["y"]
    
    heuristics = {}
    for node, data in CITY_NODES.items():
        dx = data["x"] - goal_x
        dy = data["y"] - goal_y
        # Scale down to approximate travel time
        heuristics[node] = ((dx**2 + dy**2) ** 0.5) / 100
    return heuristics


def get_node_names():
    """Return list of node IDs with their display names"""
    return {node_id: data["name"] for node_id, data in CITY_NODES.items()}

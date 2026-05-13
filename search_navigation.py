"""
Search Navigation Module - BFS, UCS, A* algorithms
"""
import heapq
from collections import deque
from backend.models.schemas import RouteResult
from backend.data.city_graph import get_adjacency_list, get_heuristic, CITY_NODES


def bfs(start, goal):
    adj = get_adjacency_list()
    visited, queue = set(), deque([(start, [start])])
    explored = 0
    while queue:
        cur, path = queue.popleft()
        explored += 1
        if cur == goal:
            return path, explored
        if cur in visited:
            continue
        visited.add(cur)
        for nb, _ in adj.get(cur, []):
            if nb not in visited:
                queue.append((nb, path + [nb]))
    return [], explored


def ucs(start, goal):
    adj = get_adjacency_list()
    pq, visited = [(0, start, [start])], set()
    explored = 0
    while pq:
        cost, cur, path = heapq.heappop(pq)
        explored += 1
        if cur == goal:
            return path, cost, explored
        if cur in visited:
            continue
        visited.add(cur)
        for nb, w in adj.get(cur, []):
            if nb not in visited:
                heapq.heappush(pq, (cost + w, nb, path + [nb]))
    return [], 0.0, explored


def a_star(start, goal):
    adj = get_adjacency_list()
    h = get_heuristic(goal)
    pq = [(h.get(start, 0), 0, start, [start])]
    visited, g_scores = set(), {start: 0}
    explored = 0
    while pq:
        f, g, cur, path = heapq.heappop(pq)
        explored += 1
        if cur == goal:
            return path, g, explored
        if cur in visited:
            continue
        visited.add(cur)
        for nb, w in adj.get(cur, []):
            ng = g + w
            if nb not in g_scores or ng < g_scores[nb]:
                g_scores[nb] = ng
                heapq.heappush(pq, (ng + h.get(nb, 0), ng, nb, path + [nb]))
    return [], 0.0, explored


def find_route(start, goal, algorithm="a_star", is_emergency=False) -> RouteResult:
    if is_emergency:
        algorithm = "a_star"

    def names(path):
        return [CITY_NODES[n]["name"] for n in path]

    if algorithm == "bfs":
        path, explored = bfs(start, goal)
        adj = get_adjacency_list()
        cost = sum(
            next((w for nb, w in adj.get(path[i], []) if nb == path[i+1]), 0)
            for i in range(len(path)-1)
        )
        return RouteResult("BFS (Breadth-First Search)", path, names(path), cost, explored)
    elif algorithm == "ucs":
        path, cost, explored = ucs(start, goal)
        return RouteResult("UCS (Uniform Cost Search / Dijkstra)", path, names(path), cost, explored)
    else:
        path, cost, explored = a_star(start, goal)
        return RouteResult("A* (A-Star Search)", path, names(path), cost, explored)

def get_algorithm_info():
    return {"algorithms": ["BFS", "UCS", "A*"]}

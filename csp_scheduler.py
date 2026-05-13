"""
CSP Scheduler Module - Backtracking search with MRV and LCV heuristics
for traffic signal timing along an emergency/normal route.

MRV (Minimum Remaining Values):
    Always assign next the variable whose current domain is smallest —
    the one most likely to fail early, pruning the search tree fast.

LCV (Least Constraining Value):
    For the chosen variable, try values in the order that rules out the
    fewest choices for its unassigned neighbours — keeping options open.
"""
from backend.models.schemas import SchedulingResult, SignalControl
from backend.data.city_graph import CITY_NODES, CITY_EDGES


class CSPSolver:
    def __init__(self, route, is_emergency, priority_level):
        self.route        = route
        self.is_emergency = is_emergency
        self.priority_level = priority_level

        # Domain: green-light durations (seconds)
        # Emergency routes get longer greens; normal routes use shorter windows.
        base_domain = list(range(30, 65, 5)) if is_emergency else list(range(10, 45, 5))
        self.base_domain = base_domain

        # Variables: intersections on the route (or all route nodes if none qualify)
        self.variables = [
            n for n in route
            if CITY_NODES.get(n, {}).get("type") == "intersection"
        ]
        if not self.variables:
            self.variables = route[:-1] if len(route) > 1 else list(route)

        # Per-variable domain (starts as a copy of base; pruned during search)
        self.domains = {v: list(base_domain) for v in self.variables}

        # Build neighbour lookup (for constraint checking and LCV counting)
        self._neighbours = self._build_neighbours()

    # ── Graph helpers ─────────────────────────────────────────────────────────

    def _build_neighbours(self):
        """Return, for each variable, the subset of variables that share an edge."""
        neighbours = {v: set() for v in self.variables}
        var_set = set(self.variables)
        for v in self.variables:
            for u in self.variables:
                if u == v:
                    continue
                if (v, u) in CITY_EDGES or (u, v) in CITY_EDGES:
                    neighbours[v].add(u)
        return neighbours

    # ── Constraint ────────────────────────────────────────────────────────────

    def _is_consistent(self, assignment, var, value):
        """
        A value is consistent if no already-assigned adjacent intersection
        has the same green duration (avoids simultaneous conflicting greens),
        unless this is an emergency (override allowed).
        """
        if self.is_emergency:
            return True  # emergency vehicles get priority override on all signals
        for neighbour, assigned_val in assignment.items():
            if neighbour in self._neighbours[var] and assigned_val == value:
                return False
        return True

    # ── MRV heuristic ────────────────────────────────────────────────────────

    def _select_unassigned_variable(self, assignment, domains):
        """
        MRV — pick the unassigned variable with the fewest remaining legal values.
        Ties broken by choosing the variable that appears earliest in the route
        (natural priority order).
        """
        unassigned = [v for v in self.variables if v not in assignment]
        # Sort by domain size (ascending) — smallest domain first
        unassigned.sort(key=lambda v: len(domains[v]))
        return unassigned[0]

    # ── LCV heuristic ────────────────────────────────────────────────────────

    def _order_domain_values(self, var, assignment, domains):
        """
        LCV — order the values in var's domain by how many choices they
        eliminate from unassigned neighbours (least constraining first).

        For each candidate value, count how many (neighbour, value) pairs
        would become illegal if we assigned that value to var.  Choose
        the value that rules out the fewest — preserving flexibility.
        """
        def count_conflicts(value):
            conflicts = 0
            for neighbour in self._neighbours[var]:
                if neighbour not in assignment:
                    for nb_val in domains[neighbour]:
                        # The constraint: adjacent vars cannot share a value
                        if nb_val == value and not self.is_emergency:
                            conflicts += 1
            return conflicts

        return sorted(domains[var], key=count_conflicts)

    # ── Forward checking (domain pruning) ────────────────────────────────────

    def _forward_check(self, var, value, assignment, domains):
        """
        After assigning var=value, prune that value from every unassigned
        neighbour's domain.  Returns False if any domain becomes empty
        (indicating this branch will fail), otherwise returns the pruned
        domains so the caller can restore them on backtrack.
        """
        pruned = {}  # neighbour -> [values removed]
        for neighbour in self._neighbours[var]:
            if neighbour not in assignment and not self.is_emergency:
                if value in domains[neighbour]:
                    domains[neighbour].remove(value)
                    pruned.setdefault(neighbour, []).append(value)
                    if not domains[neighbour]:
                        # Domain wiped out — restore and signal failure
                        self._restore_domains(pruned, domains)
                        return None
        return pruned

    def _restore_domains(self, pruned, domains):
        """Undo the domain pruning from a failed forward-check."""
        for neighbour, values in pruned.items():
            domains[neighbour].extend(values)

    # ── Backtracking search ───────────────────────────────────────────────────

    def _backtrack(self, assignment, domains):
        if len(assignment) == len(self.variables):
            return assignment

        # MRV: choose the variable to assign next
        var = self._select_unassigned_variable(assignment, domains)

        # LCV: order its values to try
        for value in self._order_domain_values(var, assignment, domains):
            if self._is_consistent(assignment, var, value):
                assignment[var] = value

                # Forward checking: prune neighbours' domains
                pruned = self._forward_check(var, value, assignment, domains)
                if pruned is not None:
                    result = self._backtrack(assignment, domains)
                    if result is not None:
                        return result
                    # Restore pruned values before trying next value
                    self._restore_domains(pruned, domains)

                del assignment[var]

        return None  # trigger backtrack

    # ── Public entry point ────────────────────────────────────────────────────

    def solve(self) -> SchedulingResult:
        # Deep-copy domains so the solver can mutate them freely
        domains = {v: list(d) for v, d in self.domains.items()}
        solution = self._backtrack({}, domains)

        # Fallback if search fails (shouldn't happen with this domain/constraint)
        if solution is None:
            default_dur = 40 if self.is_emergency else 25
            solution = {v: default_dur for v in self.variables}

        controls = [
            SignalControl(
                intersection=f"{v} ({CITY_NODES[v]['name']})",
                green_duration=dur,
                priority_override=self.is_emergency,
            )
            for v, dur in solution.items()
        ]

        total   = sum(c.green_duration for c in controls)
        max_t   = len(controls) * max(self.base_domain) if controls else 1
        score   = round(total / max_t, 4)

        return SchedulingResult(controls, True, score)


def schedule_signals(route, is_emergency=False, priority_level="MEDIUM") -> SchedulingResult:
    if not route or len(route) < 2:
        return SchedulingResult([], True, 1.0)
    return CSPSolver(route, is_emergency, priority_level).solve()


def get_scheduler_info():
    return {
        "type": "CSP",
        "algorithm": "Backtracking with MRV + LCV + Forward Checking",
        "mrv": "Select variable with fewest remaining legal values",
        "lcv": "Try value that rules out fewest neighbour choices first",
        "forward_checking": "Prune neighbour domains after each assignment",
    }

"""Communication graphs and distributed consensus for Cooperative Neural Mapping."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch import nn


SUPPORTED_TOPOLOGIES = ("complete", "ring", "line")
SUPPORTED_CONSENSUS_MODES = ("dual", "penalty", "fedavg")


def build_communication_graph(
    num_robots: int,
    topology: str = "complete",
) -> Tuple[Dict[int, List[int]], List[Tuple[int, int]]]:
    """Build an undirected communication graph for N robots.

    Args:
        num_robots: Number of robots (must be >= 2).
        topology: Graph topology ('complete', 'ring', or 'line').

    Returns:
        adjacency: Mapping from robot_id to sorted list of neighbor robot_ids.
        edges: Sorted list of unique undirected edges (u, v) with u < v.
    """
    if num_robots < 2:
        raise ValueError(f"num_robots must be >= 2, got {num_robots}")
    if topology not in SUPPORTED_TOPOLOGIES:
        raise ValueError(
            f"Unsupported topology '{topology}'. Expected one of {SUPPORTED_TOPOLOGIES}."
        )

    edge_set: set[Tuple[int, int]] = set()
    if topology == "complete":
        for i in range(num_robots):
            for j in range(i + 1, num_robots):
                edge_set.add((i, j))
    elif topology == "ring":
        for i in range(num_robots):
            j = (i + 1) % num_robots
            u, v = min(i, j), max(i, j)
            if u != v:
                edge_set.add((u, v))
    elif topology == "line":
        for i in range(num_robots - 1):
            edge_set.add((i, i + 1))

    edges = sorted(edge_set)
    adjacency: Dict[int, List[int]] = {i: [] for i in range(num_robots)}
    for u, v in edges:
        adjacency[u].append(v)
        adjacency[v].append(u)

    for i in adjacency:
        adjacency[i].sort()

    return adjacency, edges


class ConsensusCoordinator:
    """Manages weight exchange, consensus loss, and dual updates across robots."""

    def __init__(
        self,
        models: List[nn.Module],
        adjacency: Dict[int, List[int]],
        edges: List[Tuple[int, int]],
        rho: float = 1e-2,
        mode: str = "dual",
        dual_clip: float = 10.0,
    ):
        if mode not in SUPPORTED_CONSENSUS_MODES:
            raise ValueError(
                f"Unsupported consensus mode '{mode}'. "
                f"Expected one of {SUPPORTED_CONSENSUS_MODES}."
            )
        self.num_robots = len(models)
        self.adjacency = adjacency
        self.edges = edges
        self.rho = float(rho)
        self.mode = mode
        self.dual_clip = float(dual_clip)

        self.param_bytes_per_model = sum(
            p.numel() * p.element_size() for p in models[0].parameters()
        )
        self.total_comm_bytes = 0
        self.rounds_completed = 0

        # Store float32 snapshots of neighbor-averaged targets and dual variables
        self.neighbor_avg: List[List[torch.Tensor]] = []
        self.dual_vars: List[List[torch.Tensor]] = []
        for i in range(self.num_robots):
            avg_i = [p.detach().float().clone() for p in models[i].parameters()]
            dual_i = [torch.zeros_like(t) for t in avg_i]
            self.neighbor_avg.append(avg_i)
            self.dual_vars.append(dual_i)

        # Initialize neighbor averages from initial models (zero-cost init sync)
        self._refresh_neighbor_averages(models)

    def _refresh_neighbor_averages(self, models: List[nn.Module]) -> None:
        with torch.no_grad():
            snapshots = [
                [p.detach().float() for p in m.parameters()] for m in models
            ]
            for i in range(self.num_robots):
                neighbors = self.adjacency[i]
                if not neighbors:
                    continue
                deg = float(len(neighbors))
                for k, target in enumerate(self.neighbor_avg[i]):
                    target.zero_()
                    for j in neighbors:
                        target.add_(snapshots[j][k])
                    target.div_(deg)

    def compute_consensus_loss(
        self,
        robot_id: int,
        model: nn.Module,
    ) -> torch.Tensor:
        """Compute local Augmented Lagrangian / penalty consensus loss for robot_id."""
        neighbors = self.adjacency[robot_id]
        if not neighbors or self.mode == "fedavg" or self.rho <= 0.0:
            first_param = next(model.parameters())
            return torch.zeros((), device=first_param.device, dtype=torch.float32)

        deg = float(len(neighbors))
        avg_params = self.neighbor_avg[robot_id]
        dual_params = self.dual_vars[robot_id]

        loss = torch.zeros((), device=avg_params[0].device, dtype=torch.float32)
        for p, p_bar, lam in zip(model.parameters(), avg_params, dual_params):
            diff = p.float() - p_bar
            loss = loss + 0.5 * self.rho * deg * torch.sum(diff * diff)
            if self.mode == "dual":
                loss = loss + torch.sum(lam * diff)
        return loss

    def synchronize(self, models: List[nn.Module]) -> dict:
        """Run one communication round across all edges in the graph.

        Updates neighbor averages, dual variables (for 'dual' mode) or averages
        weights directly (for 'fedavg' mode), and records communication bytes.
        """
        with torch.no_grad():
            snapshots = [
                [p.detach().float().clone() for p in m.parameters()]
                for m in models
            ]

            # Record bidirectional weight exchange across each undirected edge
            round_bytes = 2 * len(self.edges) * self.param_bytes_per_model
            self.total_comm_bytes += round_bytes
            self.rounds_completed += 1

            # Update neighbor averages from current round's exchanged weights
            for i in range(self.num_robots):
                neighbors = self.adjacency[i]
                if not neighbors:
                    continue
                deg = float(len(neighbors))
                for k, target in enumerate(self.neighbor_avg[i]):
                    target.zero_()
                    for j in neighbors:
                        target.add_(snapshots[j][k])
                    target.div_(deg)

            if self.mode == "dual":
                for i in range(self.num_robots):
                    neighbors = self.adjacency[i]
                    if not neighbors:
                        continue
                    deg = float(len(neighbors))
                    for k in range(len(snapshots[i])):
                        diff = snapshots[i][k] - self.neighbor_avg[i][k]
                        self.dual_vars[i][k].add_(self.rho * deg * diff)
                        if self.dual_clip > 0.0:
                            self.dual_vars[i][k].clamp_(
                                -self.dual_clip, self.dual_clip
                            )
            elif self.mode == "fedavg":
                for i in range(self.num_robots):
                    neighbors = self.adjacency[i]
                    if not neighbors:
                        continue
                    weight = 1.0 / float(len(neighbors) + 1)
                    for k, p in enumerate(models[i].parameters()):
                        blended = snapshots[i][k] * weight
                        for j in neighbors:
                            blended.add_(snapshots[j][k], alpha=weight)
                        p.copy_(blended.to(dtype=p.dtype))

            consensus_error = self.compute_consensus_error(models)

        return {
            "round": self.rounds_completed,
            "round_comm_bytes": round_bytes,
            "cumulative_comm_bytes": self.total_comm_bytes,
            "consensus_error_l2": consensus_error,
        }

    def compute_consensus_error(self, models: List[nn.Module]) -> float:
        """Compute mean L2 parameter disagreement across all graph edges."""
        if not self.edges:
            return 0.0

        with torch.no_grad():
            snapshots = [
                [p.detach().float() for p in m.parameters()] for m in models
            ]
            total_sq = 0.0
            for u, v in self.edges:
                edge_sq = 0.0
                for pu, pv in zip(snapshots[u], snapshots[v]):
                    d = pu - pv
                    edge_sq += float(torch.sum(d * d).item())
                total_sq += edge_sq ** 0.5
            return total_sq / len(self.edges)

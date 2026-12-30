"""Communication graphs and C-ADMM distributed consensus for Cooperative Neural Mapping."""

from __future__ import annotations

import copy
from typing import Dict, List, Tuple

import torch
from torch import nn


SUPPORTED_TOPOLOGIES = ("complete", "ring", "line")
TOPOLOGY_ALIASES = {
    "fully_connected": "complete",
    "full": "complete",
    "cycle": "ring",
}

SUPPORTED_CONSENSUS_MODES = ("cadmm", "penalty", "fedavg")
CONSENSUS_MODE_ALIASES = {
    "dual": "cadmm",
    "c-admm": "cadmm",
}


def normalize_topology(topology: str) -> str:
    """Map topology aliases to canonical names and validate membership."""
    key = topology.strip().lower()
    canonical = TOPOLOGY_ALIASES.get(key, key)
    if canonical not in SUPPORTED_TOPOLOGIES:
        raise ValueError(
            f"Unsupported topology '{topology}'. "
            f"Expected one of {SUPPORTED_TOPOLOGIES} (aliases: {tuple(TOPOLOGY_ALIASES)})."
        )
    return canonical


def normalize_consensus_mode(mode: str) -> str:
    """Map consensus mode aliases to canonical names and validate membership."""
    key = mode.strip().lower()
    canonical = CONSENSUS_MODE_ALIASES.get(key, key)
    if canonical not in SUPPORTED_CONSENSUS_MODES:
        raise ValueError(
            f"Unsupported consensus mode '{mode}'. "
            f"Expected one of {SUPPORTED_CONSENSUS_MODES} "
            f"(aliases: {tuple(CONSENSUS_MODE_ALIASES)})."
        )
    return canonical


def sync_initial_weights(models: List[nn.Module]) -> None:
    """Initialize all robot models with identical weights cloned from models[0]."""
    if len(models) < 2:
        return
    base_state = copy.deepcopy(models[0].state_dict())
    for model in models[1:]:
        model.load_state_dict(copy.deepcopy(base_state))


def build_communication_graph(
    num_robots: int,
    topology: str = "complete",
) -> Tuple[Dict[int, List[int]], List[Tuple[int, int]]]:
    """Build an undirected communication graph for N robots.

    Args:
        num_robots: Number of robots (must be >= 2).
        topology: Graph topology ('complete'/'fully_connected', 'ring'/'cycle', or 'line').

    Returns:
        adjacency: Mapping from robot_id to sorted list of neighbor robot_ids.
        edges: Sorted list of unique undirected edges (u, v) with u < v.
    """
    if num_robots < 2:
        raise ValueError(f"num_robots must be >= 2, got {num_robots}")
    canonical = normalize_topology(topology)

    edge_set: set[Tuple[int, int]] = set()
    if canonical == "complete":
        for i in range(num_robots):
            for j in range(i + 1, num_robots):
                edge_set.add((i, j))
    elif canonical == "ring":
        for i in range(num_robots):
            j = (i + 1) % num_robots
            u, v = min(i, j), max(i, j)
            if u != v:
                edge_set.add((u, v))
    elif canonical == "line":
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
    """Manages weight exchange, C-ADMM primal/dual targets, and communication stats.

    Implements the node-based Consensus ADMM (C-ADMM) formulation used in DiNNO
    and Di-NeRF over an undirected communication graph G = (V, E):

        Primal consensus objective for robot i at round k (given theta^k, p_i^k):
            m_i^k = (theta_i^k + mean_{j in N_i} theta_j^k) / 2
            L_i^cons(theta_i) = rho * |N_i| * ||theta_i - m_i^k||^2
                                + <p_i^k, theta_i - m_i^k>

        Dual variable update when round k+1 communicates theta^k:
            p_i^{k+1} = p_i^k + rho * |N_i| * (theta_i^k - mean_{j in N_i} theta_j^k)
                      = p_i^k + rho * sum_{j in N_i} (theta_i^k - theta_j^k)
    """

    def __init__(
        self,
        models: List[nn.Module],
        adjacency: Dict[int, List[int]],
        edges: List[Tuple[int, int]],
        rho: float = 1e-4,
        mode: str = "cadmm",
        dual_clip: float = 10.0,
    ):
        canonical_mode = normalize_consensus_mode(mode)

        self.num_robots = len(models)
        self.adjacency = adjacency
        self.edges = edges
        self.rho = float(rho)
        self.mode = canonical_mode
        self.dual_clip = float(dual_clip)

        self.param_bytes_per_model = sum(
            p.numel() * p.element_size() for p in models[0].parameters()
        )
        self.total_comm_bytes = 0
        self.total_messages_sent = 0
        self.total_broadcast_bytes = 0
        self.rounds_completed = 0

        # Store float32 snapshots of neighbor averages, midpoints, and dual variables
        self.neighbor_avg: List[List[torch.Tensor]] = []
        self.midpoint_target: List[List[torch.Tensor]] = []
        self.dual_vars: List[List[torch.Tensor]] = []
        for i in range(self.num_robots):
            params_i = [p.detach().float().clone() for p in models[i].parameters()]
            self.neighbor_avg.append([t.clone() for t in params_i])
            self.midpoint_target.append([t.clone() for t in params_i])
            self.dual_vars.append([torch.zeros_like(t) for t in params_i])

        # Initialize targets from initial models without charging communication
        self._refresh_targets(models)

    def _refresh_targets(self, models: List[nn.Module]) -> None:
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
                    self.midpoint_target[i][k].copy_(
                        0.5 * (snapshots[i][k] + target)
                    )

    def compute_consensus_loss(
        self,
        robot_id: int,
        model: nn.Module,
    ) -> torch.Tensor:
        """Compute local C-ADMM or quadratic penalty consensus loss for robot_id."""
        neighbors = self.adjacency[robot_id]
        if not neighbors or self.mode == "fedavg" or self.rho <= 0.0:
            first_param = next(model.parameters())
            return torch.zeros((), device=first_param.device, dtype=torch.float32)

        deg = float(len(neighbors))
        mid_params = self.midpoint_target[robot_id]
        dual_params = self.dual_vars[robot_id]

        loss = torch.zeros((), device=mid_params[0].device, dtype=torch.float32)
        if self.mode == "cadmm":
            for p, m_bar, dual in zip(model.parameters(), mid_params, dual_params):
                diff = p.float() - m_bar
                loss = (
                    loss
                    + self.rho * deg * torch.sum(diff * diff)
                    + torch.sum(dual * diff)
                )
        else:  # penalty
            for p, m_bar in zip(model.parameters(), mid_params):
                diff = p.float() - m_bar
                loss = loss + self.rho * deg * torch.sum(diff * diff)
        return loss

    def synchronize(self, models: List[nn.Module], count_comm: bool = True) -> dict:
        """Run one synchronous communication round across all graph edges.

        Refreshes neighbor averages and midpoints, performs dual updates
        (for 'cadmm') or neighbor averaging (for 'fedavg'), and tracks exact
        unicast edge-exchange bytes as well as broadcast-equivalent bytes.
        """
        round_messages = 0
        round_bytes = 0
        round_broadcast_bytes = 0

        with torch.no_grad():
            snapshots = [
                [p.detach().float().clone() for p in m.parameters()]
                for m in models
            ]

            if count_comm:
                round_messages = 2 * len(self.edges)
                round_bytes = round_messages * self.param_bytes_per_model
                round_broadcast_bytes = self.num_robots * self.param_bytes_per_model

                self.total_messages_sent += round_messages
                self.total_comm_bytes += round_bytes
                self.total_broadcast_bytes += round_broadcast_bytes
                self.rounds_completed += 1

            # Update neighbor averages and midpoint targets from exchanged weights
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
                    self.midpoint_target[i][k].copy_(
                        0.5 * (snapshots[i][k] + target)
                    )

            if self.mode == "cadmm":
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
            max_pairwise = self.compute_max_pairwise_error(models)
            dual_norm_mean = self.compute_dual_norm_mean()

        return {
            "round": self.rounds_completed,
            "round_comm_bytes": round_bytes,
            "cumulative_comm_bytes": self.total_comm_bytes,
            "round_messages": round_messages,
            "cumulative_messages": self.total_messages_sent,
            "round_broadcast_bytes": round_broadcast_bytes,
            "cumulative_broadcast_bytes": self.total_broadcast_bytes,
            "consensus_error_l2": consensus_error,
            "max_pairwise_l2": max_pairwise,
            "dual_norm_mean": dual_norm_mean,
        }

    def compute_consensus_error(self, models: List[nn.Module]) -> float:
        """Compute mean L2 parameter disagreement across all graph edges."""
        if not self.edges:
            return 0.0

        with torch.no_grad():
            snapshots = [
                [p.detach().float() for p in m.parameters()] for m in models
            ]
            total_l2 = 0.0
            for u, v in self.edges:
                edge_sq = 0.0
                for pu, pv in zip(snapshots[u], snapshots[v]):
                    d = pu - pv
                    edge_sq += float(torch.sum(d * d).item())
                total_l2 += edge_sq ** 0.5
            return total_l2 / len(self.edges)

    def compute_max_pairwise_error(self, models: List[nn.Module]) -> float:
        """Compute maximum L2 parameter disagreement across all robot pairs."""
        if self.num_robots < 2:
            return 0.0

        with torch.no_grad():
            snapshots = [
                [p.detach().float() for p in m.parameters()] for m in models
            ]
            max_l2 = 0.0
            for i in range(self.num_robots):
                for j in range(i + 1, self.num_robots):
                    pair_sq = 0.0
                    for pi, pj in zip(snapshots[i], snapshots[j]):
                        d = pi - pj
                        pair_sq += float(torch.sum(d * d).item())
                    l2 = pair_sq ** 0.5
                    if l2 > max_l2:
                        max_l2 = l2
            return max_l2

    def compute_dual_norm_mean(self) -> float:
        """Compute mean L2 norm of dual variable vectors across all robots."""
        if not self.dual_vars:
            return 0.0
        total_norm = 0.0
        for dual_i in self.dual_vars:
            sq = 0.0
            for t in dual_i:
                sq += float(torch.sum(t * t).item())
            total_norm += sq ** 0.5
        return total_norm / len(self.dual_vars)

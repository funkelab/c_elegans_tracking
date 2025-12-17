from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Collection, Iterable

import ilpy
import numpy as np
from motile.variables import EdgeSelected, Variable

if TYPE_CHECKING:
    from motile._types import Edge
    from motile.solver import Solver
    from motile.track_graph import TrackGraph

    # Type alias for a triplet of edges (only for type checking)
    EdgeTriplet = tuple[Edge, Edge, Edge]
else:
    EdgeTriplet = tuple


def _build_neighbor_adjacency(
    frame_nodes: list, graph: TrackGraph, pos_attr: str, threshold: float
) -> dict[int, set[int]]:
    """Build adjacency dict of node indices within distance threshold."""
    from scipy.spatial import KDTree

    positions = np.array([graph.nodes[n][pos_attr] for n in frame_nodes])
    tree = KDTree(positions)
    pairs = tree.query_pairs(threshold)

    neighbors: dict[int, set[int]] = {i: set() for i in range(len(frame_nodes))}
    for i, j in pairs:
        neighbors[i].add(j)
        neighbors[j].add(i)
    return neighbors


def _get_edge_triplets_for_node_triplet(
    node_i, node_j, node_k, out_edges_by_node: dict
) -> set[EdgeTriplet]:
    """Generate all valid edge triplets for a triplet of source nodes."""
    triplets: set[EdgeTriplet] = set()

    edges_i = out_edges_by_node[node_i]
    edges_j = out_edges_by_node[node_j]
    edges_k = out_edges_by_node[node_k]

    for ei in edges_i:
        for ej in edges_j:
            for ek in edges_k:
                # Check no shared target nodes
                if len({ei[1], ej[1], ek[1]}) != 3:
                    continue
                triplet: EdgeTriplet = tuple(sorted([ei, ej, ek]))  # type: ignore[assignment]
                triplets.add(triplet)

    return triplets


def _find_triplets_in_frame(
    frame_nodes: list,
    graph: TrackGraph,
    out_edges_by_node: dict,
    pos_attr: str,
    threshold: float,
) -> set[EdgeTriplet]:
    """Find all valid edge triplets for nodes in a single frame."""
    triplets: set[EdgeTriplet] = set()

    if len(frame_nodes) < 3:
        return triplets

    neighbors = _build_neighbor_adjacency(frame_nodes, graph, pos_attr, threshold)

    # For each node, find triplets where all three are mutually within threshold
    for i, i_neighbors in neighbors.items():
        if len(i_neighbors) < 2:
            continue
        # Check pairs of neighbors that are also neighbors of each other
        i_neighbors_list = list(i_neighbors)
        for idx_j, j in enumerate(i_neighbors_list):
            for k in i_neighbors_list[idx_j + 1 :]:
                if k not in neighbors[j]:
                    continue  # j and k not within threshold of each other

                # Found a valid triplet of nodes: (i, j, k)
                node_i, node_j, node_k = (
                    frame_nodes[i],
                    frame_nodes[j],
                    frame_nodes[k],
                )
                triplets.update(
                    _get_edge_triplets_for_node_triplet(
                        node_i, node_j, node_k, out_edges_by_node
                    )
                )

    return triplets


class ParallelEdges(Variable["EdgeTriplet"]):
    """Binary variable indicating whether three parallel edges are all selected.

    Three edges are considered "parallel" if they:
    1. All connect nodes from the same frame t to frame t+1
    2. Do not share any source or target nodes
    3. Have source nodes within a specified distance threshold

    This variable is coupled to edge selection variables: it is 1 if and only if
    all three edges in the triplet are selected.

    Args:
        distance_threshold: Maximum pairwise distance between source nodes for
            a triplet to be considered. Default is 50.0.
        position_attribute: Node attribute containing position coordinates.
            Default is "worm_loc".
    """

    # Class-level configuration (set before solver creation)
    distance_threshold: ClassVar[float] = 50.0
    position_attribute: ClassVar[str] = "worm_loc"

    @staticmethod
    def instantiate(solver: Solver) -> Collection[EdgeTriplet]:
        """Return all valid edge triplets (within distance threshold, no shared nodes).

        Uses KDTree for efficient neighbor finding: for each node, find nearby nodes
        within threshold, then enumerate triplets from those local neighborhoods.
        """
        graph = solver.graph
        pos_attr = ParallelEdges.position_attribute
        threshold = ParallelEdges.distance_threshold

        # Group nodes by frame and build outgoing edge lookup
        nodes_by_frame: dict[int, list] = {}
        out_edges_by_node: dict = {}

        for node, data in graph.nodes.items():
            t = data[graph.frame_attribute]
            if t not in nodes_by_frame:
                nodes_by_frame[t] = []
            nodes_by_frame[t].append(node)
            out_edges_by_node[node] = []

        for edge in graph.edges:
            u, _v = edge
            out_edges_by_node[u].append(edge)

        # For each frame, find valid triplets using KDTree
        all_triplets: set[EdgeTriplet] = set()
        for frame_nodes in nodes_by_frame.values():
            frame_triplets = _find_triplets_in_frame(
                frame_nodes, graph, out_edges_by_node, pos_attr, threshold
            )
            all_triplets.update(frame_triplets)

        return list(all_triplets)

    @staticmethod
    def instantiate_constraints(solver: Solver) -> Iterable[ilpy.Constraint]:
        """Couple parallel edge indicators to edge selection variables.

        Constraints ensure: parallel = 1 iff all 3 edges are selected.

        For 3 edges, we need:
            parallel = 1 <=> sum(edges_selected) == 3
            parallel = 0 <=> sum(edges_selected) < 3

        Linear constraints:
            (1) 3 * parallel - sum(edges_selected) <= 0
                (if parallel=1, need sum >= 3, i.e., all selected)
            (2) 2 * parallel - sum(edges_selected) >= -2
                (if sum < 3, then parallel must be 0)
        """
        parallel_indicators = solver.get_variables(ParallelEdges)
        edge_indicators = solver.get_variables(EdgeSelected)

        for triplet in parallel_indicators:
            e1, e2, e3 = triplet
            parallel_var = parallel_indicators[triplet]

            # Constraint 1: 3 * parallel - sum(edges) <= 0
            # Ensures parallel=1 only if all 3 edges selected
            constraint1 = ilpy.Constraint()
            constraint1.set_coefficient(parallel_var, 3.0)
            constraint1.set_coefficient(edge_indicators[e1], -1.0)
            constraint1.set_coefficient(edge_indicators[e2], -1.0)
            constraint1.set_coefficient(edge_indicators[e3], -1.0)
            constraint1.set_relation(ilpy.Relation.LessEqual)
            constraint1.set_value(0.0)

            # Constraint 2: 2 * parallel - sum(edges) >= -2
            # Ensures parallel=1 if all 3 edges selected
            constraint2 = ilpy.Constraint()
            constraint2.set_coefficient(parallel_var, 2.0)
            constraint2.set_coefficient(edge_indicators[e1], -1.0)
            constraint2.set_coefficient(edge_indicators[e2], -1.0)
            constraint2.set_coefficient(edge_indicators[e3], -1.0)
            constraint2.set_relation(ilpy.Relation.GreaterEqual)
            constraint2.set_value(-2.0)

            yield constraint1
            yield constraint2

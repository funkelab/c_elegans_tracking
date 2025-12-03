"""Untwist ground truth tracks to worm space coordinates.

This module provides functionality to find optimal worm space coordinates for
nodes in a ground truth graph, minimizing pairwise distances between connected
nodes.
"""

import ilpy
import networkx as nx
import numpy as np
from motile import Solver, TrackGraph
from motile.constraints import MaxChildren, MaxParents
from motile.costs import EdgeDistance, NodeSelection

from ..dataset import Dataset
from ..graph_attrs import NodeAttr
from .constraints import SelectExactlyOne, SelectOutEdgeIfNodeSelected
from .worm_space_cache import WormSpaceCache

# Attribute name for storing original GT node ID on candidate nodes
_GT_NODE_ID = "gt_node_id"


def _get_optimal_cand_locations(
    node_id_to_cands: dict[int, list[tuple[tuple[float, float, float], float]]],
    graph: nx.DiGraph,
    surface_weight: float | None = None,
    surface_constant: float = 2.5,
) -> dict[int, tuple]:
    """Choose the optimal coordinates for each node from a set of candidates.

    Minimizes the distance between connected nodes and optionally maximizes
    surface scores.

    Uses motile with Gurobi backend for fast solving.

    Args:
        node_id_to_cands: A dictionary from node id to list of (location, score) tuples
        graph: The graph containing edges between nodes. Only edges where
            both endpoints have candidates will contribute to the objective.
        surface_weight: Weight for surface score cost (negative = prefer higher scores).
            If None, surface score is not used.
        surface_constant: Constant added to surface score cost

    Returns:
        dict[int, tuple]: A dictionary from node id to single locations, selected from
            the candidates
    """
    # Build a candidate graph for motile
    cand_graph = nx.DiGraph()

    # Map from GT node to list of candidate node IDs
    gt_node_to_cand_ids: dict[int, list[int]] = {}
    cand_node_id = 1

    # Create candidate nodes with scores
    for gt_node, candidates in node_id_to_cands.items():
        gt_time = graph.nodes[gt_node].get(NodeAttr.time, 0)
        gt_node_to_cand_ids[gt_node] = []

        for cand_loc, score in candidates:
            cand_graph.add_node(
                cand_node_id,
                **{
                    NodeAttr.worm_space_loc: np.array(cand_loc),
                    NodeAttr.time: gt_time,
                    NodeAttr.surface_score: score,
                    _GT_NODE_ID: gt_node,
                },
            )
            gt_node_to_cand_ids[gt_node].append(cand_node_id)
            cand_node_id += 1

    # Build constraint sets: exactly one candidate per GT node
    select_one_sets = list(gt_node_to_cand_ids.values())

    # Add edges between candidates of connected GT nodes
    for u, v in graph.edges():
        if u not in node_id_to_cands or v not in node_id_to_cands:
            continue
        # Connect all candidates of u to all candidates of v
        for cand_u in gt_node_to_cand_ids[u]:
            for cand_v in gt_node_to_cand_ids[v]:
                cand_graph.add_edge(cand_u, cand_v)

    # Solve with motile
    solver = Solver(TrackGraph(cand_graph, frame_attribute=NodeAttr.time))
    solver.add_constraint(MaxChildren(1))
    solver.add_constraint(MaxParents(1))
    solver.add_constraint(SelectExactlyOne(select_one_sets))
    solver.add_constraint(SelectOutEdgeIfNodeSelected())

    # Minimize distance between connected candidates
    solver.add_cost(
        EdgeDistance(
            position_attribute=NodeAttr.worm_space_loc,
            weight=1.0,
        )
    )

    # Optionally prefer candidates with higher surface scores (closer to worm surface)
    if surface_weight is not None:
        solver.add_cost(
            NodeSelection(
                attribute=NodeAttr.surface_score,
                weight=surface_weight,
                constant=surface_constant,
            )
        )

    solver.solve(backend=ilpy.Preference.Gurobi)

    # Extract solution: map GT node -> selected candidate location
    soln: dict[int, np.ndarray] = {}
    for node in solver.get_selected_subgraph().nodes:
        gt_node = cand_graph.nodes[node][_GT_NODE_ID]
        cand_loc = cand_graph.nodes[node][NodeAttr.worm_space_loc]
        soln[gt_node] = cand_loc

    return soln


def _find_isolated_nodes(
    node_id_to_cands: dict[int, list],
    gt_graph: nx.DiGraph,
) -> tuple[dict[int, tuple], dict[int, list]]:
    """Separate isolated nodes from connected nodes.

    Isolated nodes have no edges to other nodes with candidates. For these nodes,
    we pick the candidate with the highest surface score directly.

    Args:
        node_id_to_cands: Dictionary from node id to list of (location, score) tuples
        gt_graph: The ground truth graph

    Returns:
        Tuple of (isolated_solution, connected_node_cands) where isolated_solution
        maps isolated nodes to their selected locations, and connected_node_cands
        contains only nodes that have edges to other nodes with candidates.
    """
    isolated_solution: dict[int, tuple] = {}
    connected_node_cands: dict[int, list] = {}

    for node, cands in node_id_to_cands.items():
        # Check if this node has any edges to other nodes with candidates
        has_connected_edge = False
        for neighbor in list(gt_graph.predecessors(node)) + list(
            gt_graph.successors(node)
        ):
            if neighbor in node_id_to_cands:
                has_connected_edge = True
                break

        if has_connected_edge:
            connected_node_cands[node] = cands
        else:
            # Isolated node: pick candidate with highest score (closest to surface)
            best_idx = max(range(len(cands)), key=lambda i: cands[i][1])
            isolated_solution[node] = cands[best_idx][0]

    return isolated_solution, connected_node_cands


def untwist_gt_tracks(
    gt_graph: nx.DiGraph,
    dataset: Dataset,
    parameterization: str = "arc_length",
    spacing: float = 1.0,
    surface_weight: float | None = None,
    surface_constant: float = 2.5,
) -> None:
    """Find the optimal worm space coordinates for all nodes in a graph.

    Minimizes the pairwise distance in worm space. Solves all tracks in a single ILP
    for efficiency using motile with Gurobi backend.

    Worm coordinates will be saved in the "worm_loc" attribute on the graph nodes.
    Nodes without any candidate locations will not have this attribute.

    Args:
        gt_graph: The ground truth networkx graph to be annotated
        dataset: The dataset, used for computing the worm spaces for each time
            point to get candidate locations
        parameterization: How to parameterize the worm space AP axis.
            Options:
            - "arc_length": position seam cells by cumulative physical
              distance (default)
            - "uniform": evenly space seam cells with fixed interval
              (set by spacing param)
        spacing: For "uniform" parameterization, the interval between seam cells.
            Default is 1.0 (gives 0, 1, 2, ..., 10)
        surface_weight: Weight for surface score cost (negative = prefer higher scores).
            If None (default), surface score is not used.
        surface_constant: Constant added to surface score cost
    """
    # Build candidate locations for all nodes using cached WormSpace
    worm_space_cache = WormSpaceCache(dataset, parameterization, spacing)
    node_id_to_cands: dict[int, list] = {}

    for node in gt_graph.nodes():
        time = gt_graph.nodes[node][NodeAttr.time]
        pixel_loc = gt_graph.nodes[node][NodeAttr.pixel_loc]

        worm_space = worm_space_cache.get(time)
        candidate_locs = worm_space.get_candidate_locations(pixel_loc, return_scores=True)
        if len(candidate_locs) > 0:
            node_id_to_cands[node] = candidate_locs

    if len(node_id_to_cands) == 0:
        return

    # Handle isolated nodes separately only when there's no surface cost.
    # With surface_weight, NodeSelection cost will pick the best candidate.
    # Without it, isolated nodes have no cost function and would be picked arbitrarily.
    if surface_weight is None:
        isolated_solution, connected_node_cands = _find_isolated_nodes(
            node_id_to_cands, gt_graph
        )
    else:
        isolated_solution = {}
        connected_node_cands = node_id_to_cands

    # Solve connected nodes using motile
    if len(connected_node_cands) > 0:
        solution = _get_optimal_cand_locations(
            connected_node_cands, gt_graph, surface_weight, surface_constant
        )
    else:
        solution = {}

    # Combine solutions
    solution.update(isolated_solution)

    nx.set_node_attributes(gt_graph, values=solution, name=NodeAttr.worm_space_loc)

from typing import Iterable

import ilpy
import networkx as nx
import numpy as np
from motile import Solver, TrackGraph
from motile.constraints import Constraint, MaxChildren, MaxParents
from motile.costs import EdgeDistance, NodeSelection
from motile.variables import EdgeSelected, NodeSelected

from c_elegans_utils import Dataset, NodeAttr
from c_elegans_utils.worm_space.worm_space import WormSpace

# Attribute name for storing original GT node ID on candidate nodes
_GT_NODE_ID = "gt_node_id"


class SelectExactlyOne(Constraint):
    """Ensures that for each given set of nodes exactly one node is selected.

    Similar to ExclusiveNodes but uses == 1 instead of <= 1, forcing selection.

    Args:
        node_sets: A list of sets of nodes where exactly one must be selected.
    """

    def __init__(self, node_sets: Iterable[Iterable]) -> None:
        self.node_sets = node_sets

    def instantiate(self, solver: Solver) -> Iterable[ilpy.Expression]:
        node_indicators = solver.get_variables(NodeSelected)
        for node_set in self.node_sets:
            nodes_list = list(node_set)
            if len(nodes_list) > 0:
                yield sum([node_indicators[n] for n in nodes_list]) == 1


class SelectOutEdgeIfNodeSelected(Constraint):
    """If a node is selected and has out-edges, at least one out-edge must be selected.

    Combined with MaxChildren(1), this forces exactly one out-edge to be selected
    when a node is selected, which then incurs the EdgeDistance cost.
    """

    def instantiate(self, solver: Solver) -> Iterable[ilpy.Expression]:
        node_indicators = solver.get_variables(NodeSelected)
        edge_indicators = solver.get_variables(EdgeSelected)

        for node in solver.graph.nodes:
            out_edges = list(solver.graph.next_edges[node])
            if len(out_edges) > 0:
                # If node is selected, at least one out-edge must be selected
                edge_sum = sum([edge_indicators[e] for e in out_edges])
                yield edge_sum >= node_indicators[node]


def _get_optimal_cand_locations_motile(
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


def convert_graph_to_worm_space(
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
        gt_graph (nx.DiGraph): The ground truth networkx graph to be annotated
        dataset (Dataset): The dataset, used for computing the worm spaces for each time
            point to get candidate locations
        parameterization (str): How to parameterize the worm space AP axis.
            Options:
            - "arc_length": position seam cells by cumulative physical
              distance (default)
            - "uniform": evenly space seam cells with fixed interval
              (set by spacing param)
        spacing (float): For "uniform" parameterization, the interval between seam cells.
            Default is 1.0 (gives 0, 1, 2, ..., 10)
        surface_weight: Weight for surface score cost (negative = prefer higher scores).
            If None (default), surface score is not used.
        surface_constant: Constant added to surface score cost
    """
    # Build candidate locations for all nodes
    # Cache WormSpace per timepoint to avoid redundant creation
    worm_space_cache: dict[int, WormSpace] = {}
    node_id_to_cands: dict[int, list] = {}

    for node in gt_graph.nodes():
        time = gt_graph.nodes[node][NodeAttr.time]
        pixel_loc = gt_graph.nodes[node][NodeAttr.pixel_loc]

        if time not in worm_space_cache:
            lattice_points, names = dataset.lattice_points[time]
            worm_space_cache[time] = WormSpace(
                lattice_points,
                parameterization=parameterization,
                spacing=spacing,
                lattice_point_names=names,
            )
        worm_space = worm_space_cache[time]

        candidate_locs = worm_space.get_candidate_locations(pixel_loc, return_scores=True)
        if len(candidate_locs) > 0:
            node_id_to_cands[node] = candidate_locs

    if len(node_id_to_cands) == 0:
        return

    # Handle isolated nodes separately only when there's no surface cost.
    # With surface_weight, NodeSelection cost will pick the best candidate.
    # Without it, isolated nodes have no cost function and would be picked arbitrarily.
    isolated_solution: dict[int, tuple] = {}
    connected_node_cands: dict[int, list] = {}

    if surface_weight is None:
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
    else:
        connected_node_cands = node_id_to_cands

    # Solve connected nodes using motile
    if len(connected_node_cands) > 0:
        solution = _get_optimal_cand_locations_motile(
            connected_node_cands, gt_graph, surface_weight, surface_constant
        )
    else:
        solution = {}

    # Combine solutions
    solution.update(isolated_solution)

    nx.set_node_attributes(gt_graph, values=solution, name=NodeAttr.worm_space_loc)

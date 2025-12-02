from typing import Iterable

import ilpy
import networkx as nx
import numpy as np

from c_elegans_utils import Dataset, NodeAttr
from c_elegans_utils.worm_space.worm_space import WormSpace


def get_optimal_cand_locations(
    node_id_to_cands: dict[int, list[tuple]],
    graph: nx.DiGraph,
) -> dict[int, tuple]:
    """Choose the optimal coordinates for each node from a set of candidates, by
    minimizing the distance between connected nodes (graph edges).

    Args:
        node_id_to_cands (dict[int, list[tuple]]): A dictionary from node id to candidate
            locations
        graph (nx.DiGraph): The graph containing edges between nodes. Only edges where
            both endpoints have candidates will contribute to the objective.

    Returns:
        dict[int, tuple]: A dictionary from node id to single locations, selected from
            the candidates
    """
    constraints = ilpy.Constraints()
    variable_idx = 0

    # Build mapping from (node, candidate_index) -> (variable, candidate_location)
    node_cand_to_var: dict[tuple[int, int], ilpy.Variable] = {}
    node_cand_to_loc: dict[tuple[int, int], np.ndarray] = {}
    candidate_nodes: list[int] = []
    all_candidates: list[np.ndarray] = []

    for node, candidate_locs in node_id_to_cands.items():
        constraint = ilpy.Constraint()
        for cand_idx, cand_loc in enumerate(candidate_locs):
            variable = ilpy.Variable(f"selection_{node}_{cand_idx}", index=variable_idx)
            node_cand_to_var[(node, cand_idx)] = variable
            node_cand_to_loc[(node, cand_idx)] = np.array(cand_loc)
            constraint.set_coefficient(variable, 1)
            variable_idx += 1

            candidate_nodes.append(node)
            all_candidates.append(np.array(cand_loc))

        # Constraint: exactly one candidate selected per node
        constraint.set_relation(ilpy.Equal)
        constraint.set_value(1)
        constraints.add(constraint)

    # Build objective: only penalize distance between connected nodes (edges)
    objective = ilpy.expressions.Constant(0)
    for u, v in graph.edges():
        if u not in node_id_to_cands or v not in node_id_to_cands:
            continue
        # Add cost for each pair of candidates between connected nodes
        for cand_idx_u in range(len(node_id_to_cands[u])):
            for cand_idx_v in range(len(node_id_to_cands[v])):
                var_u = node_cand_to_var[(u, cand_idx_u)]
                var_v = node_cand_to_var[(v, cand_idx_v)]
                loc_u = node_cand_to_loc[(u, cand_idx_u)]
                loc_v = node_cand_to_loc[(v, cand_idx_v)]
                cost = np.linalg.norm(loc_u - loc_v)
                objective += var_u * var_v * cost

    solver = ilpy.Solver(num_variables=variable_idx, default_variable_type=ilpy.Binary)
    solver.set_objective(objective)
    solver.set_constraints(constraints)
    solution = solver.solve()

    soln = {}
    for idx, value in enumerate(solution):
        node_id = candidate_nodes[idx]
        candidate_loc = all_candidates[idx]
        if value > 0.5:
            assert node_id not in soln, f"node {node_id} has two cand locations selected"
            soln[node_id] = candidate_loc
    return soln


def convert_gt_track_to_worm_space(
    gt_graph: nx.DiGraph,
    nodes: Iterable[int],
    dataset: Dataset,
    parameterization: str = "arc_length",
    spacing: float = 1.0,
):
    """Find the optimal worm space coordinates for a given connected track by minimizing
    the pairwise distance in worm space. Worm coordinates will be saved in the "worm_pos"
    attribute on the graph nodes. Nodes without any candidate locations will not have
    this attribute.

    Args:
        gt_graph (nx.DiGraph): The ground truth networkx graph to be annotated
        nodes (Iterable[int]): The set of nodes contained in the track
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
    """
    node_id_to_cands: dict[int, list] = {}
    for node in nodes:
        time = gt_graph.nodes[node][NodeAttr.time]
        pixel_loc = gt_graph.nodes[node][NodeAttr.pixel_loc]
        lattice_points, names = dataset.lattice_points[time]
        worm_space = WormSpace(
            lattice_points,
            parameterization=parameterization,
            spacing=spacing,
            lattice_point_names=names,
        )
        candidate_locs = worm_space.get_candidate_locations(pixel_loc)
        if len(candidate_locs) > 0:
            node_id_to_cands[node] = candidate_locs

    if len(node_id_to_cands) == 0:
        return

    solution: dict[int, tuple]
    if len(node_id_to_cands) == 1:
        node = next(iter(node_id_to_cands.keys()))
        time = gt_graph.nodes[node][NodeAttr.time]
        pixel_loc = gt_graph.nodes[node][NodeAttr.pixel_loc]
        lattice_points, names = dataset.lattice_points[time]
        worm_space = WormSpace(
            lattice_points,
            parameterization=parameterization,
            spacing=spacing,
            lattice_point_names=names,
        )
        best_loc = worm_space.get_best_candidate(pixel_loc)
        if best_loc is None:
            raise ValueError(
                "Expected gt node to have a candidate location, but found None"
            )
        else:
            solution = {node: best_loc}
    else:
        solution = get_optimal_cand_locations(node_id_to_cands, gt_graph)

    nx.set_node_attributes(gt_graph, values=solution, name=NodeAttr.worm_space_loc)

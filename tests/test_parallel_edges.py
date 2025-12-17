"""Test ParallelEdges variable and NeighborAngle cost."""

import networkx as nx
import numpy as np
from motile import Solver, TrackGraph
from motile.constraints import MaxChildren, MaxParents
from motile.costs import EdgeDistance

from c_elegans_utils.tracking.costs import NeighborAngle
from c_elegans_utils.tracking.variables import ParallelEdges


def test_parallel_edges_selects_similar_angles():
    """Test that the solver selects edges that preserve triangle angles.

    Setup:
    - 3 nodes at t=0 forming a right triangle
    - 4 nodes at t=1: 3 forming the same right triangle (translated),
      1 outlier that would distort angles if selected

    The solver should select the 3 edges that preserve the triangle shape,
    not the edge to the outlier.
    """
    # Create graph
    g = nx.DiGraph()

    # Time 0: right triangle at origin
    # Node 0 at origin, Node 1 along x-axis, Node 2 along y-axis
    g.add_node(0, t=0, pos=np.array([0.0, 0.0, 0.0]))
    g.add_node(1, t=0, pos=np.array([10.0, 0.0, 0.0]))
    g.add_node(2, t=0, pos=np.array([0.0, 10.0, 0.0]))

    # Time 1: same triangle translated by (5, 5, 0)
    g.add_node(3, t=1, pos=np.array([5.0, 5.0, 0.0]))  # corresponds to node 0
    g.add_node(4, t=1, pos=np.array([15.0, 5.0, 0.0]))  # corresponds to node 1
    g.add_node(5, t=1, pos=np.array([5.0, 15.0, 0.0]))  # corresponds to node 2
    g.add_node(6, t=1, pos=np.array([20.0, 20.0, 0.0]))  # outlier - would distort angles

    # Add all possible edges from t=0 to t=1
    for src in [0, 1, 2]:
        for tgt in [3, 4, 5, 6]:
            g.add_edge(src, tgt)

    # Configure ParallelEdges
    ParallelEdges.distance_threshold = 100.0  # Large enough to include all triplets
    ParallelEdges.position_attribute = "pos"

    # Create solver
    track_graph = TrackGraph(g, frame_attribute="t")
    solver = Solver(track_graph)

    # Add constraints
    solver.add_constraint(MaxChildren(1))
    solver.add_constraint(MaxParents(1))

    # Add costs:
    # - Small negative cost for selecting edges (encourage selection)
    # - Angle distortion cost (penalize shape changes)
    # Using EdgeDistance with weight=0 as workaround (EdgeSelection requires attribute)
    solver.add_cost(EdgeDistance(position_attribute="pos", weight=0, constant=-10.0))
    solver.add_cost(NeighborAngle(position_attribute="pos", weight=100.0))

    # Solve
    solution = solver.solve()

    # Extract selected edges
    from motile.variables import EdgeSelected

    edge_indicators = solver.get_variables(EdgeSelected)
    selected_edges = [
        edge for edge, idx in edge_indicators.items() if solution[idx] > 0.5
    ]

    # Verify: should select edges that preserve the triangle
    # Expected: 0->3, 1->4, 2->5 (preserves shape)
    # Not: any edge to node 6 (outlier)
    expected_edges = {(0, 3), (1, 4), (2, 5)}

    assert (
        set(selected_edges) == expected_edges
    ), f"Expected edges {expected_edges}, got {set(selected_edges)}"


def test_parallel_edges_variable_creation():
    """Test that ParallelEdges variable creates correct triplets."""
    g = nx.DiGraph()

    # 3 nodes at t=0, close together
    g.add_node(0, t=0, pos=np.array([0.0, 0.0, 0.0]))
    g.add_node(1, t=0, pos=np.array([1.0, 0.0, 0.0]))
    g.add_node(2, t=0, pos=np.array([0.0, 1.0, 0.0]))

    # 3 nodes at t=1
    g.add_node(3, t=1, pos=np.array([0.0, 0.0, 0.0]))
    g.add_node(4, t=1, pos=np.array([1.0, 0.0, 0.0]))
    g.add_node(5, t=1, pos=np.array([0.0, 1.0, 0.0]))

    # Add edges
    for src in [0, 1, 2]:
        for tgt in [3, 4, 5]:
            g.add_edge(src, tgt)

    ParallelEdges.distance_threshold = 10.0
    ParallelEdges.position_attribute = "pos"

    track_graph = TrackGraph(g, frame_attribute="t")
    solver = Solver(track_graph)

    # Get variables (this triggers instantiation)
    parallel_vars = solver.get_variables(ParallelEdges)

    # With 3 source nodes and 3 target nodes, and all edges present,
    # we should have multiple triplets (permutations of edge assignments)
    # Each triplet is a sorted tuple of 3 edges
    assert len(parallel_vars) > 0, "Should have at least one parallel edge triplet"

    # Verify each triplet has 3 distinct source and target nodes
    for triplet in parallel_vars:
        e1, e2, e3 = triplet
        sources = {e1[0], e2[0], e3[0]}
        targets = {e1[1], e2[1], e3[1]}
        assert len(sources) == 3, f"Triplet {triplet} has shared source nodes"
        assert len(targets) == 3, f"Triplet {triplet} has shared target nodes"

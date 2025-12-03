"""Custom motile constraints for GT track untwisting.

These constraints are specific to the GT untwisting problem where we know the
track structure and need to select exactly one candidate per GT node.
"""

from typing import Iterable

import ilpy
from motile import Solver
from motile.constraints import Constraint
from motile.variables import EdgeSelected, NodeSelected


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

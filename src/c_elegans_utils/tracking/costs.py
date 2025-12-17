from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from motile.costs import Cost
from motile.costs.weight import Weight

from .variables import ParallelEdges

if TYPE_CHECKING:
    from motile.solver import Solver
    from motile.track_graph import TrackGraph


def _compute_triangle_angles(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
) -> np.ndarray:
    """Compute the three internal angles of a triangle defined by three points.

    Returns angles in radians as array [angle_at_p1, angle_at_p2, angle_at_p3].
    """
    # Vectors from each vertex to the other two
    v12 = p2 - p1
    v13 = p3 - p1
    v21 = p1 - p2
    v23 = p3 - p2
    v31 = p1 - p3
    v32 = p2 - p3

    # Compute angles using dot product: cos(angle) = (a·b) / (|a||b|)
    def angle_between(a: np.ndarray, b: np.ndarray) -> float:
        cos_angle = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
        # Clamp to [-1, 1] to handle numerical errors
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        return float(np.arccos(cos_angle))

    angle1 = angle_between(v12, v13)  # Angle at p1
    angle2 = angle_between(v21, v23)  # Angle at p2
    angle3 = angle_between(v31, v32)  # Angle at p3

    return np.array([angle1, angle2, angle3])


class NeighborAngle(Cost):
    """Cost for :class:`ParallelEdges` variables based on triangle angle distortion.

    For each triplet of parallel edges, computes the internal angles of the triangle
    formed by the three source nodes and compares to the triangle formed by the
    three target nodes. The cost is based on the difference in angles.

    Args:
        position_attribute:
            The name of the node attribute that corresponds to the spatial
            position.

        weight:
            The weight to apply to the angle distortion cost. Default is ``1.0``.

        constant:
            A constant cost for each selected parallel edge triplet. Default is ``0.0``.
    """

    def __init__(
        self,
        position_attribute: str,
        weight: float = 1.0,
        constant: float = 0.0,
    ) -> None:
        self.position_attribute = position_attribute
        self.weight = Weight(weight)
        self.constant = Weight(constant)

    def apply(self, solver: Solver) -> None:
        parallel_variables = solver.get_variables(ParallelEdges)

        for triplet, index in parallel_variables.items():
            e1, e2, e3 = triplet

            # Get source and target positions
            src1 = self._get_node_position(solver.graph, e1[0])
            src2 = self._get_node_position(solver.graph, e2[0])
            src3 = self._get_node_position(solver.graph, e3[0])

            tgt1 = self._get_node_position(solver.graph, e1[1])
            tgt2 = self._get_node_position(solver.graph, e2[1])
            tgt3 = self._get_node_position(solver.graph, e3[1])

            # Compute angles for source and target triangles
            src_angles = _compute_triangle_angles(src1, src2, src3)
            tgt_angles = _compute_triangle_angles(tgt1, tgt2, tgt3)

            # Cost is sum of absolute angle differences
            # (angles should be preserved if tracking is correct)
            angle_distortion = float(np.sum(np.abs(src_angles - tgt_angles)))

            solver.add_variable_cost(index, angle_distortion, self.weight)
            solver.add_variable_cost(index, 1.0, self.constant)

    def _get_node_position(self, graph: TrackGraph, node: int) -> np.ndarray:
        return np.array(graph.nodes[node][self.position_attribute])

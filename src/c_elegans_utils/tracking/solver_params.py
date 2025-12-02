from __future__ import annotations

from pydantic import BaseModel, Field


class SolverParams(BaseModel):
    """The set of solver parameters supported in the motile tracker.
    Used to build the UI as well as store parameters for runs.
    """

    edge_selection_cost: float | None = Field(
        -20.0,
        title="Edge Selection",
        description=r"""Cost for selecting an edge. The more negative the value, the more edges will be selected.""",
    )
    appear_cost: float | None = Field(
        30,
        title="Appear",
        description=r"""Cost for starting a new track. A higher value means fewer and longer selected tracks.""",
    )
    disappear_cost: float | None = Field(
        30,
        title="Disappear",
        description=r"""Cost for a track disappearing""",
    )
    distance_cost: float | None = Field(
        1,
        title="Distance",
        description=r"""Use the distance between objects as a feature for selecting edges.
The value is multiplied by the edge distance to create a cost for selecting that edge.""",
    )

    surface_weight: float | None = Field(
        -1,
        title="Surface score weight",
        description=r"""Use the surface score, a sigmoid distance to the surface where being inside yields higher values,
         as a feature for selecting node.
The value is multiplied by the surface score to create a cost for selecting that node.""",
    )
    surface_constant: float | None = Field(
        0,
        title="Surface score constant",
        description=r"""A constant for selecting any node""",
    )

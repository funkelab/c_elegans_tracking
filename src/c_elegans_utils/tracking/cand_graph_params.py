from __future__ import annotations

from pydantic import BaseModel, Field


class CandGraphParams(BaseModel):
    """The set of candidate graph parameters supported in the motile tracker.
    Used to build the UI as well as store parameters for runs.
    """

    max_edge_distance: float = Field(
        50.0,
        title="Max Move Distance",
        description=r"""The maximum distance an object center can move between time frames.  # noqa E501
Objects further than this cannot be matched, but making this value larger will increase solving time.""",  # noqa E501
    )
    area_threshold: float | None = Field(
        500.0,
        title="Volume Threshold",
        description=r"""Cells with volume smaller than this value will be excluded from the optimization and results.""",  # noqa E501
    )
    use_gt: bool = Field(
        False,
        title="Use Ground Truth",
        description=r"""Use ground truth detections instead of cell pose segmentations""",
    )
    steepness: float = Field(
        2.0,
        title="Surface Score Steepness",
        description=r"""Sigmoid steepness (k) for surface score: score = 1/(1 + (d/w)^k).
Higher values give sharper transition at the worm surface boundary.""",
    )
    parameterization: str = Field(
        "arc_length",
        title="WormSpace Parameterization",
        description=r"""AP axis parameterization strategy: 'arc_length' or 'uniform'.
arc_length: seam cells positioned by cumulative physical distance.
uniform: standard seam cells at canonical positions (0-10), virtual cells interpolated.""",  # noqa: E501
    )
    parameterization_spacing: float = Field(
        1.0,
        title="Uniform Spacing",
        description=r"""For 'uniform' parameterization, the interval between seam cells.
Default 1.0 gives positions 0, 1, 2, ..., 10.""",
    )
    distance_threshold_factor: float | None = Field(
        None,
        title="Distance Threshold Factor",
        description=r"""Factor multiplied by max seam width to get candidate threshold.
Candidates further than (factor * seam_width) from center spline are excluded.
Set to None to disable threshold (keep all local minima as candidates).""",
    )

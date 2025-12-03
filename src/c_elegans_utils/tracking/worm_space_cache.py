"""Shared utilities for candidate graph creation and GT track untwisting."""

from ..dataset import Dataset
from ..worm_space import WormSpace


class WormSpaceCache:
    """Cached WormSpace objects per timepoint.

    Both GT track untwisting and tracking candidate graph creation need to create
    WormSpace objects for each timepoint. This class caches them to avoid redundant
    computation.
    """

    def __init__(
        self,
        dataset: Dataset,
        parameterization: str = "arc_length",
        spacing: float = 1.0,
    ):
        """Initialize the cache.

        Args:
            dataset: The dataset containing lattice points
            parameterization: How to parameterize the worm space AP axis.
                Options: "arc_length" (physical distance) or "uniform" (fixed interval)
            spacing: For "uniform" parameterization, the interval between seam cells.
        """
        self._dataset = dataset
        self._parameterization = parameterization
        self._spacing = spacing
        self._cache: dict[int, WormSpace] = {}

    def get(self, time: int) -> WormSpace:
        """Get or create WormSpace for a timepoint.

        Args:
            time: The timepoint to get the WormSpace for

        Returns:
            WormSpace for the given timepoint
        """
        if time not in self._cache:
            lattice_points, names = self._dataset.lattice_points[time]
            self._cache[time] = WormSpace(
                lattice_points,
                parameterization=self._parameterization,
                spacing=self._spacing,
                lattice_point_names=names,
            )
        return self._cache[time]

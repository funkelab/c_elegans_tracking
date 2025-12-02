import numpy as np
import pytest

from c_elegans_utils.worm_space.worm_space import STANDARD_SEAM_CELLS, WormSpace


def create_test_lattice_points(n_points: int) -> np.ndarray:
    """Create simple curved lattice points for testing."""
    t = np.linspace(0, np.pi, n_points)
    right = np.column_stack([t * 100, np.sin(t) * 50, np.zeros(n_points)])
    left = np.column_stack([t * 100, np.sin(t) * 50 + 20, np.zeros(n_points)])
    return np.stack([right, left], axis=1)


def test_uniform_parameterization_standard_cells_only():
    """Test uniform parameterization with only standard seam cells."""
    names = ["a0", "h0", "h1", "h2", "v1", "v2", "v3", "v4", "v5", "v6", "t"]
    lattice_points = create_test_lattice_points(len(names))

    ws = WormSpace(
        lattice_points,
        parameterization="uniform",
        spacing=1.0,
        lattice_point_names=names,
    )

    # internal_range should be (0, 10) for standard cells with spacing=1.0
    assert ws.internal_range == (0, 10)

    # Each standard cell should be at its canonical position
    for i, name in enumerate(names):
        expected_idx = STANDARD_SEAM_CELLS[name.lower()]
        center = (lattice_points[i, 0] + lattice_points[i, 1]) / 2
        interpolated = ws.center_spline.interpolate([expected_idx])[0]
        dist = np.linalg.norm(center - interpolated)
        assert dist < 0.01, f"{name} not at canonical position {expected_idx}"


def test_uniform_parameterization_with_virtual_cells():
    """Test that virtual cells are interpolated between standard cells."""
    # Standard cells + virtual cell between h1 and h2
    names = [
        "a0",
        "h0",
        "h1",
        "virtual_a",
        "h2",
        "v1",
        "v2",
        "v3",
        "v4",
        "v5",
        "v6",
        "t",
    ]
    lattice_points = create_test_lattice_points(len(names))

    ws = WormSpace(
        lattice_points,
        parameterization="uniform",
        spacing=1.0,
        lattice_point_names=names,
    )

    # Standard cells should still be at canonical positions
    for i, name in enumerate(names):
        if name.lower() in STANDARD_SEAM_CELLS:
            expected_idx = STANDARD_SEAM_CELLS[name.lower()]
            center = (lattice_points[i, 0] + lattice_points[i, 1]) / 2
            interpolated = ws.center_spline.interpolate([expected_idx])[0]
            dist = np.linalg.norm(center - interpolated)
            assert dist < 0.01, f"{name} not at canonical position {expected_idx}"

    # virtual_a is at index 3 in the list, between h1 (canonical 2) and h2 (canonical 3)
    # Its position should be between 2 and 3
    virtual_center = (lattice_points[3, 0] + lattice_points[3, 1]) / 2

    # Find where on the spline the virtual cell is by searching for minimum distance
    best_idx = None
    best_dist = float("inf")
    for test_idx in np.linspace(2.0, 3.0, 100):
        interpolated = ws.center_spline.interpolate([test_idx])[0]
        dist = np.linalg.norm(virtual_center - interpolated)
        if dist < best_dist:
            best_dist = dist
            best_idx = test_idx

    # The virtual cell should be found on the spline between h1 and h2
    assert best_dist < 3.0, f"Virtual cell not close to spline (dist={best_dist})"
    assert (
        2.0 < best_idx < 3.0
    ), f"Virtual cell should be between h1 (2) and h2 (3), got {best_idx}"


def test_uniform_parameterization_requires_names():
    """Test that uniform parameterization raises error without names."""
    lattice_points = create_test_lattice_points(11)

    with pytest.raises(ValueError, match="lattice_point_names is required"):
        WormSpace(
            lattice_points,
            parameterization="uniform",
            spacing=1.0,
            lattice_point_names=None,
        )


def test_uniform_parameterization_with_spacing():
    """Test uniform parameterization with custom spacing."""
    names = ["a0", "h0", "h1", "h2", "v1", "v2", "v3", "v4", "v5", "v6", "t"]
    lattice_points = create_test_lattice_points(len(names))

    ws = WormSpace(
        lattice_points,
        parameterization="uniform",
        spacing=150.0,
        lattice_point_names=names,
    )

    # internal_range should be (0, 1500) with spacing=150
    assert ws.internal_range == (0, 1500)

    # Check a0 is at 0 and t is at 1500
    a0_center = (lattice_points[0, 0] + lattice_points[0, 1]) / 2
    t_center = (lattice_points[-1, 0] + lattice_points[-1, 1]) / 2

    a0_interp = ws.center_spline.interpolate([0])[0]
    t_interp = ws.center_spline.interpolate([1500])[0]

    assert np.linalg.norm(a0_center - a0_interp) < 0.01
    assert np.linalg.norm(t_center - t_interp) < 0.01


def test_uniform_parameterization_missing_standard_cell():
    """Test uniform parameterization when a standard cell is missing."""
    # Missing v3 (canonical position 6)
    names = ["a0", "h0", "h1", "h2", "v1", "v2", "v4", "v5", "v6", "t"]
    lattice_points = create_test_lattice_points(len(names))

    ws = WormSpace(
        lattice_points,
        parameterization="uniform",
        spacing=1.0,
        lattice_point_names=names,
    )

    # v2 should still be at 5, v4 should still be at 7
    v2_idx = names.index("v2")
    v4_idx = names.index("v4")

    v2_center = (lattice_points[v2_idx, 0] + lattice_points[v2_idx, 1]) / 2
    v4_center = (lattice_points[v4_idx, 0] + lattice_points[v4_idx, 1]) / 2

    v2_interp = ws.center_spline.interpolate([5])[0]
    v4_interp = ws.center_spline.interpolate([7])[0]

    assert np.linalg.norm(v2_center - v2_interp) < 0.01, "v2 should be at position 5"
    assert np.linalg.norm(v4_center - v4_interp) < 0.01, "v4 should be at position 7"


def test_arc_length_parameterization():
    """Test that arc_length parameterization still works as before."""
    names = ["a0", "h0", "h1", "h2", "v1", "v2", "v3", "v4", "v5", "v6", "t"]
    lattice_points = create_test_lattice_points(len(names))

    ws = WormSpace(
        lattice_points,
        parameterization="arc_length",
        lattice_point_names=names,
    )

    # First point should be at 0
    a0_center = (lattice_points[0, 0] + lattice_points[0, 1]) / 2
    a0_interp = ws.center_spline.interpolate([0])[0]
    assert np.linalg.norm(a0_center - a0_interp) < 0.01

    # internal_range[1] should be the cumulative arc length
    assert ws.internal_range[0] == 0
    assert ws.internal_range[1] > 0

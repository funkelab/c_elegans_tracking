import numpy as np
import pytest

from c_elegans_utils.worm_space.worm_space import WormSpace


def create_test_lattice_points(n_points: int) -> np.ndarray:
    """Create simple curved lattice points for testing."""
    t = np.linspace(0, np.pi, n_points)
    right = np.column_stack([t * 100, np.sin(t) * 50, np.zeros(n_points)])
    left = np.column_stack([t * 100, np.sin(t) * 50 + 20, np.zeros(n_points)])
    return np.stack([right, left], axis=1)


class TestGetSurfaceScore:
    """Tests for get_surface_score method."""

    @pytest.fixture
    def worm_space(self):
        """Create a WormSpace for testing."""
        names = ["a0", "h0", "h1", "h2", "v1", "v2", "v3", "v4", "v5", "v6", "t"]
        lattice_points = create_test_lattice_points(len(names))
        return WormSpace(
            lattice_points,
            parameterization="uniform",
            spacing=1.0,
            lattice_point_names=names,
        )

    def test_score_at_center_is_high(self, worm_space):
        """Points on the center spline should have high scores."""
        ap = 5.0  # middle of worm
        center_point = worm_space.center_spline.interpolate([ap])[0]

        score = worm_space.get_surface_score(center_point, ap)

        # At center, distance_to_center = 0, so score = 1/(1+0) = 1
        assert score == pytest.approx(1.0, abs=0.01)

    def test_score_at_surface_is_moderate(self, worm_space):
        """Points at the seam cell surface should have score ~0.5."""
        ap = 5.0
        # Get a point on the right spline (at the surface)
        right_point = worm_space.right_spline.interpolate([ap])[0]

        score = worm_space.get_surface_score(right_point, ap)

        # At surface, distance = seam_width, so score = 1/(1+1^k) = 0.5 for k=2
        # With steepness=2: score = 1/(1+1) = 0.5
        assert score == pytest.approx(0.5, abs=0.1)

    def test_score_far_outside_is_low(self, worm_space):
        """Points far outside the worm should have low scores."""
        ap = 5.0
        center_point = worm_space.center_spline.interpolate([ap])[0]
        right_point = worm_space.right_spline.interpolate([ap])[0]
        seam_width = np.linalg.norm(center_point - right_point)

        # Point at 3x the seam width from center
        direction = (right_point - center_point) / seam_width
        far_point = center_point + direction * seam_width * 3

        score = worm_space.get_surface_score(far_point, ap)

        # At 3x seam_width: score = 1/(1+3^2) = 1/10 = 0.1
        assert score == pytest.approx(0.1, abs=0.05)

    def test_steepness_affects_falloff(self, worm_space):
        """Higher steepness should cause sharper score falloff."""
        ap = 5.0
        right_point = worm_space.right_spline.interpolate([ap])[0]
        center_point = worm_space.center_spline.interpolate([ap])[0]
        seam_width = np.linalg.norm(center_point - right_point)
        direction = (right_point - center_point) / seam_width
        point_1_5x = center_point + direction * seam_width * 1.5

        score_steep = worm_space.get_surface_score(point_1_5x, ap, steepness=4.0)
        score_gentle = worm_space.get_surface_score(point_1_5x, ap, steepness=1.0)

        # steepness=4: score = 1/(1+1.5^4) = 1/(1+5.0625) ≈ 0.165
        # steepness=1: score = 1/(1+1.5^1) = 1/2.5 = 0.4
        assert score_steep < score_gentle

    def test_score_is_symmetric(self, worm_space):
        """Score should be same distance from center on either side."""
        ap = 5.0
        right_point = worm_space.right_spline.interpolate([ap])[0]
        left_point = worm_space.left_spline.interpolate([ap])[0]

        score_right = worm_space.get_surface_score(right_point, ap)
        score_left = worm_space.get_surface_score(left_point, ap)

        # Both are at the same distance from center (seam_width)
        assert score_right == pytest.approx(score_left, abs=0.05)

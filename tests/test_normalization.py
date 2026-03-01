# -*- coding: utf-8 -*-
"""Tests for sigmoid normalization of LightGlue scores."""
import math

import pytest

from wbia_hybrid.core import sigmoid_normalize


class TestSigmoidNormalize:

    def test_midpoint_is_half(self):
        """sigmoid_normalize(x0) should be exactly 0.5."""
        assert sigmoid_normalize(10.0, k=0.15, x0=10.0) == pytest.approx(0.5)

    def test_zero_score_below_half(self):
        """A raw score of 0 (well below midpoint) should be near 0."""
        result = sigmoid_normalize(0.0, k=0.15, x0=10.0)
        assert result < 0.25

    def test_high_score_near_one(self):
        """A high raw score should map near 1.0."""
        result = sigmoid_normalize(50.0, k=0.15, x0=10.0)
        assert result > 0.99

    def test_output_range(self):
        """Output should always be in [0, 1] for any non-negative input."""
        for score in [0.0, 0.1, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 1000.0]:
            result = sigmoid_normalize(score)
            assert 0.0 <= result <= 1.0

    def test_monotonically_increasing(self):
        """Higher raw scores should produce higher normalized scores."""
        scores = [0.0, 2.0, 5.0, 10.0, 15.0, 20.0, 30.0, 50.0]
        normalized = [sigmoid_normalize(s) for s in scores]
        for i in range(len(normalized) - 1):
            assert normalized[i] < normalized[i + 1]

    def test_steepness_parameter(self):
        """Higher k should make the transition sharper around x0."""
        # At a point slightly above midpoint, steeper k should give higher score
        gentle = sigmoid_normalize(12.0, k=0.1, x0=10.0)
        steep = sigmoid_normalize(12.0, k=0.5, x0=10.0)
        assert steep > gentle

    def test_midpoint_shift(self):
        """Different x0 should shift where 0.5 occurs."""
        assert sigmoid_normalize(5.0, k=0.15, x0=5.0) == pytest.approx(0.5)
        assert sigmoid_normalize(20.0, k=0.15, x0=20.0) == pytest.approx(0.5)

    def test_very_large_score_no_overflow(self):
        """Very large scores should not cause overflow."""
        result = sigmoid_normalize(10000.0, k=0.15, x0=10.0)
        assert result == pytest.approx(1.0, abs=1e-10)

    def test_negative_score_handled(self):
        """Negative scores (shouldn't happen, but shouldn't crash) stay near 0."""
        result = sigmoid_normalize(-100.0, k=0.15, x0=10.0)
        assert result < 0.01

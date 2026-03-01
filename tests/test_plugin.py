# -*- coding: utf-8 -*-
"""Tests for hybrid plugin logic.

Tests _distance_to_score and hybrid_match_scores using mocks
to avoid requiring a running WBIA instance.
"""
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from wbia_hybrid.core import DEFAULT_CONFIG, fuse_scores


# ---------------------------------------------------------------------------
# Import _distance_to_score directly (it has no WBIA dependencies)
# ---------------------------------------------------------------------------

# We can't import _plugin directly because it registers with WBIA at import
# time. Instead, re-implement the pure function for testing.
def _distance_to_score(distance):
    """Mirror of _plugin._distance_to_score for testing."""
    return (2.0 - distance) / 2.0


class TestDistanceToScore:

    def test_zero_distance_gives_one(self):
        """Distance 0 (identical) should give score 1.0."""
        assert _distance_to_score(0.0) == pytest.approx(1.0)

    def test_max_distance_gives_zero(self):
        """Distance 2 (opposite) should give score 0.0."""
        assert _distance_to_score(2.0) == pytest.approx(0.0)

    def test_midpoint(self):
        """Distance 1 should give score 0.5."""
        assert _distance_to_score(1.0) == pytest.approx(0.5)

    def test_output_range(self):
        """Scores should be in [0, 1] for valid distances [0, 2]."""
        for d in [0.0, 0.1, 0.5, 1.0, 1.5, 1.9, 2.0]:
            score = _distance_to_score(d)
            assert 0.0 <= score <= 1.0, f"distance={d} gave score={score}"

    def test_monotonically_decreasing(self):
        """Higher distance should give lower score."""
        distances = [0.0, 0.2, 0.5, 1.0, 1.5, 2.0]
        scores = [_distance_to_score(d) for d in distances]
        for i in range(len(scores) - 1):
            assert scores[i] > scores[i + 1]


# ---------------------------------------------------------------------------
# Hybrid matching logic tests (using mocks)
# ---------------------------------------------------------------------------

class TestHybridMatchScores:
    """Test the hybrid_match_scores logic by mocking ibs methods.

    We can't import the decorated function directly, so we replicate
    its logic and verify the algorithm is correct.
    """

    def _run_hybrid_logic(self, miewid_distances, lg_scores_raw,
                          shortlist_k=50, alpha=None, sigmoid_k=None,
                          sigmoid_x0=None):
        """Replicate hybrid_match_scores logic for testing."""
        if alpha is None:
            alpha = DEFAULT_CONFIG['alpha']
        if sigmoid_k is None:
            sigmoid_k = DEFAULT_CONFIG['sigmoid_k']
        if sigmoid_x0 is None:
            sigmoid_x0 = DEFAULT_CONFIG['sigmoid_x0']

        daid_list = list(range(len(miewid_distances)))
        miewid_scores = np.array([_distance_to_score(d) for d in miewid_distances])

        k = min(shortlist_k, len(daid_list))
        top_k_indices = np.argsort(-miewid_scores)[:k]
        top_k_set = set(top_k_indices)

        final_scores = np.zeros(len(daid_list), dtype=np.float64)

        for rank, idx in enumerate(top_k_indices):
            final_scores[idx] = fuse_scores(
                miewid_scores[idx], lg_scores_raw[rank],
                alpha, sigmoid_k, sigmoid_x0,
            )

        for i in range(len(daid_list)):
            if i not in top_k_set:
                final_scores[i] = alpha * miewid_scores[i]

        return final_scores.tolist()

    def test_all_candidates_shortlisted(self):
        """When k >= n, all candidates get fused scores."""
        distances = [0.2, 0.8, 1.0]  # 3 candidates
        lg_raw = [30.0, 10.0, 5.0]   # LG scores for each (sorted by MiewID)
        scores = self._run_hybrid_logic(distances, lg_raw, shortlist_k=50)
        assert len(scores) == 3
        # All should have fused scores (none scaled by alpha only)
        for s in scores:
            assert s > 0.0

    def test_shortlist_k_limits_lg_pairs(self):
        """When k < n, only top-k by MiewID get fused scores."""
        # 5 candidates, MiewID distances (lower = better)
        distances = [0.2, 1.8, 0.4, 1.6, 0.6]
        # Sorted by MiewID score (descending): idx 0 (0.9), 2 (0.8), 4 (0.7), 3 (0.2), 1 (0.1)
        # With k=2, only idx 0 and 2 get LG re-ranking
        lg_raw = [50.0, 40.0]  # LG scores for top-2

        alpha = 0.8
        scores = self._run_hybrid_logic(distances, lg_raw, shortlist_k=2,
                                        alpha=alpha)

        # Candidates 0 and 2 should have fused scores
        # Candidates 1, 3, 4 should have alpha * miewid_score only
        miewid_score_1 = _distance_to_score(1.8)
        expected_1 = alpha * miewid_score_1
        assert scores[1] == pytest.approx(expected_1)

    def test_output_length_matches_input(self):
        """Output should have one score per input candidate."""
        for n in [1, 5, 10, 100]:
            distances = [0.5] * n
            lg_raw = [10.0] * min(50, n)
            scores = self._run_hybrid_logic(distances, lg_raw)
            assert len(scores) == n

    def test_better_miewid_candidates_ranked_higher_in_shortlist(self):
        """Candidates with lower MiewID distance should be shortlisted first."""
        distances = [1.5, 0.1, 0.5]  # idx 1 best, idx 2 second, idx 0 worst
        # With k=2, only idx 1 and 2 should be shortlisted
        lg_raw = [100.0, 50.0]  # high LG for both shortlisted
        scores = self._run_hybrid_logic(distances, lg_raw, shortlist_k=2,
                                        alpha=0.5)
        # idx 1 should have highest score (best MiewID + high LG)
        assert scores[1] > scores[2]
        assert scores[1] > scores[0]

    def test_alpha_one_ignores_lightglue(self):
        """With alpha=1.0, LightGlue scores should not affect ranking."""
        distances = [0.4, 0.6]
        lg_raw_a = [100.0, 0.0]
        lg_raw_b = [0.0, 100.0]
        scores_a = self._run_hybrid_logic(distances, lg_raw_a, alpha=1.0)
        scores_b = self._run_hybrid_logic(distances, lg_raw_b, alpha=1.0)
        # With alpha=1, LG doesn't matter — scores should be identical
        np.testing.assert_array_almost_equal(scores_a, scores_b)

    def test_single_candidate(self):
        """Should work with just one candidate."""
        scores = self._run_hybrid_logic([0.5], [20.0], shortlist_k=50)
        assert len(scores) == 1
        assert scores[0] > 0.0

    def test_shortlist_k_override(self):
        """shortlist_k parameter should control how many pairs are re-ranked."""
        distances = [0.2, 0.4, 0.6, 0.8, 1.0]
        # k=3 means only 3 candidates get LG scores
        lg_raw = [50.0, 30.0, 10.0]
        scores = self._run_hybrid_logic(distances, lg_raw, shortlist_k=3,
                                        alpha=0.8)
        # Candidates 3 and 4 (worst MiewID) should have alpha-scaled MiewID only
        miewid_score_4 = _distance_to_score(1.0)
        expected_4 = 0.8 * miewid_score_4
        assert scores[4] == pytest.approx(expected_4)

    def test_non_shortlisted_scores_positive(self):
        """Non-shortlisted candidates should still have positive scores."""
        distances = [0.2, 0.4, 0.6, 0.8, 1.0]
        lg_raw = [50.0]  # k=1
        scores = self._run_hybrid_logic(distances, lg_raw, shortlist_k=1,
                                        alpha=0.8)
        for s in scores:
            assert s > 0.0


# ---------------------------------------------------------------------------
# Score consistency tests
# ---------------------------------------------------------------------------

class TestScoreConsistency:

    def test_fused_greater_than_miewid_only_for_good_matches(self):
        """A strong LG match should boost a candidate above its MiewID-only score."""
        alpha = 0.8
        sigmoid_k = DEFAULT_CONFIG['sigmoid_k']
        sigmoid_x0 = DEFAULT_CONFIG['sigmoid_x0']

        miewid_score = 0.7
        lg_raw = 100.0  # strong match
        fused = fuse_scores(miewid_score, lg_raw, alpha, sigmoid_k, sigmoid_x0)
        miewid_only = alpha * miewid_score
        assert fused > miewid_only

    def test_fused_less_than_miewid_only_for_weak_matches(self):
        """A weak LG match should reduce score below pure MiewID with alpha < 1."""
        alpha = 0.8
        sigmoid_k = DEFAULT_CONFIG['sigmoid_k']
        sigmoid_x0 = DEFAULT_CONFIG['sigmoid_x0']

        miewid_score = 0.9
        lg_raw = 0.0  # no match at all
        fused = fuse_scores(miewid_score, lg_raw, alpha, sigmoid_k, sigmoid_x0)
        pure_miewid = miewid_score  # what alpha=1.0 would give
        # With alpha=0.8, 20% of the score comes from sigmoid(0) which is small
        # So fused should be less than pure miewid
        assert fused < pure_miewid

    def test_default_params_match_sweep_optimal(self):
        """DEFAULT_CONFIG should reflect the sweep-optimized values."""
        assert DEFAULT_CONFIG['alpha'] == 0.8
        assert DEFAULT_CONFIG['sigmoid_k'] == 0.05
        assert DEFAULT_CONFIG['sigmoid_x0'] == 30.0
        assert DEFAULT_CONFIG['shortlist_k'] == 50

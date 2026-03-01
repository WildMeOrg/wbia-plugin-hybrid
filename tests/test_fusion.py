# -*- coding: utf-8 -*-
"""Tests for MiewID + LightGlue score fusion."""
import pytest

from wbia_hybrid.core import fuse_scores, sigmoid_normalize


class TestFuseScores:

    def test_alpha_one_pure_miewid(self):
        """alpha=1.0 should return the MiewID score exactly."""
        result = fuse_scores(0.8, 25.0, alpha=1.0)
        assert result == pytest.approx(0.8)

    def test_alpha_zero_pure_lightglue(self):
        """alpha=0.0 should return only the sigmoid-normalized LightGlue score."""
        expected = sigmoid_normalize(25.0, k=0.15, x0=10.0)
        result = fuse_scores(0.8, 25.0, alpha=0.0)
        assert result == pytest.approx(expected)

    def test_alpha_half_weighted_average(self):
        """alpha=0.5 should give equal weight to both scores."""
        miewid = 0.6
        lg_raw = 15.0
        lg_norm = sigmoid_normalize(lg_raw, k=0.15, x0=10.0)
        expected = 0.5 * miewid + 0.5 * lg_norm
        result = fuse_scores(miewid, lg_raw, alpha=0.5)
        assert result == pytest.approx(expected)

    def test_output_in_unit_range(self):
        """Fused score should always be in [0, 1] when inputs are valid."""
        test_cases = [
            (0.0, 0.0, 0.0),
            (1.0, 0.0, 1.0),
            (0.0, 100.0, 0.0),
            (1.0, 100.0, 1.0),
            (0.5, 10.0, 0.5),
            (0.9, 50.0, 0.3),
            (0.1, 1.0, 0.8),
        ]
        for miewid, lg_raw, alpha in test_cases:
            result = fuse_scores(miewid, lg_raw, alpha)
            assert 0.0 <= result <= 1.0, (
                f'fuse_scores({miewid}, {lg_raw}, {alpha}) = {result} not in [0, 1]'
            )

    def test_higher_lightglue_gives_higher_fusion(self):
        """With same MiewID score, higher LightGlue should give higher fusion."""
        low = fuse_scores(0.5, 5.0, alpha=0.5)
        high = fuse_scores(0.5, 20.0, alpha=0.5)
        assert high > low

    def test_higher_miewid_gives_higher_fusion(self):
        """With same LightGlue score, higher MiewID should give higher fusion."""
        low = fuse_scores(0.3, 10.0, alpha=0.5)
        high = fuse_scores(0.9, 10.0, alpha=0.5)
        assert high > low

    def test_zero_scores(self):
        """Both scores at zero should give a small positive value (sigmoid(0) > 0)."""
        result = fuse_scores(0.0, 0.0, alpha=0.5)
        # sigmoid(0, x0=10) is small but positive
        assert result > 0.0
        assert result < 0.2

    def test_custom_sigmoid_params_passed_through(self):
        """Custom k and x0 should affect the result."""
        default = fuse_scores(0.5, 15.0, alpha=0.5, k=0.15, x0=10.0)
        shifted = fuse_scores(0.5, 15.0, alpha=0.5, k=0.15, x0=20.0)
        # With x0=20, a score of 15 is below midpoint, so normalized value is lower
        assert shifted < default


class TestFuseScoresConfig:

    def test_config_defaults_loaded(self):
        """_load_config with no file should return DEFAULT_CONFIG."""
        from wbia_hybrid.core import DEFAULT_CONFIG, _load_config
        config = _load_config(config_path='/nonexistent/path.json')
        for key, value in DEFAULT_CONFIG.items():
            assert config[key] == value

    def test_config_from_json(self, tmp_path):
        """_load_config should merge JSON values over defaults."""
        import json
        from wbia_hybrid.core import _load_config
        config_file = tmp_path / 'config.json'
        config_file.write_text(json.dumps({'alpha': 0.7, 'shortlist_k': 100}))
        config = _load_config(str(config_file))
        assert config['alpha'] == 0.7
        assert config['shortlist_k'] == 100
        # Defaults preserved for keys not in JSON
        assert config['sigmoid_k'] == 0.05

    def test_config_invalid_json_falls_back(self, tmp_path):
        """Invalid JSON should fall back to defaults without crashing."""
        from wbia_hybrid.core import DEFAULT_CONFIG, _load_config
        config_file = tmp_path / 'config.json'
        config_file.write_text('not valid json {{{')
        config = _load_config(str(config_file))
        assert config['alpha'] == DEFAULT_CONFIG['alpha']

# -*- coding: utf-8 -*-
"""Core hybrid utilities — no WBIA dependencies.

Contains configuration, sigmoid normalization, and score fusion logic
that can be tested standalone without WBIA installed.
"""
from __future__ import absolute_import, division, print_function

import json
import math
import os

# ---------------------------------------------------------------------------
# Default configuration
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    'shortlist_k': 50,              # MiewID top-k candidates for LightGlue re-ranking
    'alpha': 0.8,                   # fusion weight: 0=pure LightGlue, 1=pure MiewID
    'sigmoid_k': 0.05,              # sigmoid steepness for LightGlue normalization
    'sigmoid_x0': 30.0,             # sigmoid midpoint for LightGlue normalization
    'lg_config_path': None,         # passed through to LightGlue plugin
    'miewid_config_path': None,     # YAML config for MiewID model (None = use default)
    'miewid_model_path': None,      # .bin weights for MiewID model (None = use default)
}


def _load_config(config_path=None):
    """Load config from JSON file, falling back to defaults."""
    config = DEFAULT_CONFIG.copy()
    if config_path is None:
        config_path = '/v_config/hybrid/config.json'
    if os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                user_config = json.load(f)
            config.update(user_config)
            print('Hybrid config loaded from %s' % config_path)
        except (json.JSONDecodeError, IOError) as e:
            print('Warning: could not load config from %s: %s' % (config_path, e))
    return config


# ---------------------------------------------------------------------------
# Score normalization
# ---------------------------------------------------------------------------

def sigmoid_normalize(raw_score, k=0.05, x0=30.0):
    """Normalize a raw LightGlue score to [0, 1] using a sigmoid function.

    Args:
        raw_score: Raw LightGlue match score (sum of match confidences, >= 0).
        k: Steepness of the sigmoid curve. Higher = sharper transition.
        x0: Midpoint of the sigmoid (score that maps to 0.5).

    Returns:
        Normalized score in [0, 1].
    """
    exponent = -k * (raw_score - x0)
    # Clamp to avoid overflow in exp()
    exponent = max(-500.0, min(500.0, exponent))
    return 1.0 / (1.0 + math.exp(exponent))


# ---------------------------------------------------------------------------
# Score fusion
# ---------------------------------------------------------------------------

def fuse_scores(miewid_score, lightglue_raw, alpha, k=0.05, x0=30.0):
    """Fuse a MiewID score with a raw LightGlue score.

    Args:
        miewid_score: MiewID similarity score in [0, 1].
        lightglue_raw: Raw LightGlue match score (>= 0, unbounded).
        alpha: Fusion weight. 1.0 = pure MiewID, 0.0 = pure LightGlue.
        k: Sigmoid steepness for LightGlue normalization.
        x0: Sigmoid midpoint for LightGlue normalization.

    Returns:
        Fused score in [0, 1].
    """
    lg_normalized = sigmoid_normalize(lightglue_raw, k=k, x0=x0)
    return alpha * miewid_score + (1.0 - alpha) * lg_normalized

# wbia-plugin-hybrid

WBIA plugin for two-stage re-identification: [MiewID](https://github.com/WildMeOrg/wbia-plugin-miew-id) retrieval + [LightGlue](../wbia-plugin-lightglue/) re-ranking. Combines a fast global embedding model with precise local feature matching to improve identification accuracy across species.

## How it works

1. **Stage 1 -- MiewID retrieval.** Score all database annotations against the query using MiewID cosine similarity (~30 ms total). This gives a coarse ranking.
2. **Stage 2 -- LightGlue re-ranking.** Take the top-k candidates from Stage 1 and compute precise local feature matches with ALIKED + LightGlue (~17 ms per pair).
3. **Score fusion.** Combine MiewID and LightGlue scores using a weighted sigmoid formula. Non-shortlisted candidates keep their MiewID-only score.

The fusion formula for shortlisted candidates:

```
fused = alpha * miewid_score + (1 - alpha) * sigmoid(lg_raw, k, x0)
```

Non-shortlisted candidates: `fused = alpha * miewid_score`

Default parameters were optimized via grid search across 6 species datasets (deer, trout, leopard, hyena, whale shark, sea star).

## Directory structure

```
wbia-plugin-hybrid/
├── wbia_hybrid/
│   ├── __init__.py        # Package init; imports _plugin to register with WBIA
│   ├── _plugin.py         # WBIA integration: ibs methods, depc tables, Flask routes,
│   │                      #   custom MiewID model loading, two-stage matching
│   └── core.py            # Standalone utilities: DEFAULT_CONFIG, sigmoid normalization,
│                          #   score fusion, config loading (no WBIA dependencies)
├── tests/
│   ├── conftest.py        # Shared pytest fixtures
│   ├── test_normalization.py  # Sigmoid normalization edge cases
│   ├── test_fusion.py     # Score fusion and config loading
│   └── test_plugin.py     # Two-stage matching logic (mocked ibs)
├── experiments/
│   ├── benchmark_all.py       # Comparative benchmark: MiewID vs LightGlue vs Hybrid
│   ├── sweep_params.py        # Parameter grid search (alpha, sigmoid_k, sigmoid_x0)
│   ├── convert_seastars.py    # Sea-star dataset COCO format converter
│   ├── benchmark_results.json # Benchmark output
│   ├── sweep_results.json     # Sweep output
│   └── sweep_cache/           # Cached score matrices per dataset (.npy files)
│       ├── deer/
│       ├── trout/
│       ├── leopard/
│       ├── hyena/
│       ├── whaleshark/
│       └── seastar/
├── setup.py               # Package metadata and dependencies
├── requirements.txt       # Pin file for dependencies
└── .gitignore
```

## Files created on disk

| Location | What | When |
|----------|------|------|
| `/v_config/hybrid/config.json` | Optional JSON config override | User-created; never written by the plugin |
| WBIA database `_ibsdb/_wbia_cache/` | Depc table `Hybrid` (pairwise scores) | On first query through the depc pipeline |
| `experiments/sweep_cache/` | Cached MiewID/LG score matrices for parameter sweeps | Only when running `sweep_params.py` (not during normal operation) |

**In-memory only (not persisted to disk):**

| Item | Description |
|------|-------------|
| Custom MiewID model cache | Keyed by `(config_path, model_path)` tuple; persists for process lifetime |

Model weights for ALIKED and LightGlue are managed by the [LightGlue plugin](../wbia-plugin-lightglue/). MiewID v4 weights are managed by `wbia-plugin-miew-id`. Custom MiewID weights must be provided by the user.

## Configuration

The plugin reads configuration from a JSON file, falling back to built-in defaults for any missing key. Every parameter can also be overridden per-request via the WBIA HTTP API.

**Config file location:** `/v_config/hybrid/config.json` (override via `config_path` parameter)

**Priority:** Request parameter > Config file > `DEFAULT_CONFIG`

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `shortlist_k` | int | `50` | Number of top MiewID candidates to re-rank with LightGlue |
| `alpha` | float | `0.8` | Fusion weight. `1.0` = pure MiewID, `0.0` = pure LightGlue |
| `sigmoid_k` | float | `0.05` | Sigmoid steepness for LightGlue score normalization |
| `sigmoid_x0` | float | `30.0` | Sigmoid midpoint (raw LG score that maps to 0.5) |
| `lg_config_path` | string | `null` | Config path passed through to the LightGlue plugin |
| `miewid_config_path` | string | `null` | YAML config for a custom MiewID model |
| `miewid_model_path` | string | `null` | `.bin` weights for a custom MiewID model |

### Custom MiewID models

To use a custom MiewID model instead of the default MiewID v4, both `miewid_config_path` and `miewid_model_path` must be set to valid file paths. If either is missing or the file does not exist, the plugin logs a warning and falls back to the default MiewID model.

```json
{
    "miewid_config_path": "/data/models/miewid_beluga/config.yaml",
    "miewid_model_path": "/data/models/miewid_beluga/model.bin"
}
```

### Example config file

```json
{
    "shortlist_k": 100,
    "alpha": 0.7,
    "sigmoid_k": 0.10,
    "sigmoid_x0": 20.0
}
```

### Parameter tuning guidance

| Scenario | Recommendation |
|----------|---------------|
| MiewID is strong for your species | Increase `alpha` toward `1.0` (e.g., `0.9`) |
| MiewID is weak, LightGlue helps a lot | Decrease `alpha` toward `0.5` |
| Large database (5000+ annotations) | Increase `shortlist_k` (e.g., `100`--`200`) |
| Small database (<100 annotations) | `shortlist_k=50` is sufficient |
| LightGlue raw scores are very high (>50) | Increase `sigmoid_x0` to spread the sigmoid |
| LightGlue raw scores are low (<10) | Decrease `sigmoid_x0` |

## WBIA integration

### Registered methods

| Method | Signature | Description |
|--------|-----------|-------------|
| `ibs.hybrid_match_scores` | `(qaid, daid_list, config_path=None, shortlist_k=None, alpha=None, sigmoid_k=None, sigmoid_x0=None, lg_config_path=None, miewid_config_path=None, miewid_model_path=None)` | Two-stage matching returning fused scores |

### Depc tables

| Table | Parents | Columns | Description |
|-------|---------|---------|-------------|
| `Hybrid` | `ANNOTATION`, `ANNOTATION` | `score` | Pairwise fused similarity score |

### Request parameters (via Wildbook HTTP)

All parameters are optional. When omitted, values fall back to the config file (if `config_path` is set) and then to `DEFAULT_CONFIG`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `config_path` | `None` | Path to a JSON config file on the WBIA server |
| `shortlist_k` | `50` | MiewID top-k for LightGlue re-ranking |
| `alpha` | `0.8` | Fusion weight (`1.0` = pure MiewID, `0.0` = pure LightGlue) |
| `sigmoid_k` | `0.05` | Sigmoid steepness for LG normalization |
| `sigmoid_x0` | `30.0` | Sigmoid midpoint for LG normalization |
| `lg_config_path` | `None` | Config path forwarded to the LightGlue plugin |
| `miewid_config_path` | `None` | YAML config for a custom MiewID model |
| `miewid_model_path` | `None` | `.bin` weights for a custom MiewID model |

### Web call examples

**Minimal -- use all defaults:**

```bash
curl -X POST http://WBIA_HOST:5000/api/review/query/chip/best/ \
  -F 'query_annot_uuid_list=["UUID_HERE"]' \
  -F 'database_annot_uuid_list=["UUID1","UUID2","UUID3"]' \
  -F 'pipeline_root=Hybrid'
```

**Full -- override all fusion parameters:**

```bash
curl -X POST http://WBIA_HOST:5000/api/review/query/chip/best/ \
  -F 'query_annot_uuid_list=["UUID_HERE"]' \
  -F 'database_annot_uuid_list=["UUID1","UUID2","UUID3"]' \
  -F 'pipeline_root=Hybrid' \
  -F 'shortlist_k=100' \
  -F 'alpha=0.7' \
  -F 'sigmoid_k=0.10' \
  -F 'sigmoid_x0=20.0'
```

**With a custom MiewID model:**

```bash
curl -X POST http://WBIA_HOST:5000/api/review/query/chip/best/ \
  -F 'query_annot_uuid_list=["UUID_HERE"]' \
  -F 'database_annot_uuid_list=["UUID1","UUID2","UUID3"]' \
  -F 'pipeline_root=Hybrid' \
  -F 'miewid_config_path=/data/models/miewid_beluga/config.yaml' \
  -F 'miewid_model_path=/data/models/miewid_beluga/model.bin'
```

**With a custom config file (server-side JSON):**

```bash
curl -X POST http://WBIA_HOST:5000/api/review/query/chip/best/ \
  -F 'query_annot_uuid_list=["UUID_HERE"]' \
  -F 'database_annot_uuid_list=["UUID1","UUID2","UUID3"]' \
  -F 'pipeline_root=Hybrid' \
  -F 'config_path=/v_config/hybrid/beluga.json'
```

**Internal Python (within WBIA):**

```python
# Direct method call with defaults
scores = ibs.hybrid_match_scores(qaid, daid_list)

# Override fusion parameters
scores = ibs.hybrid_match_scores(
    qaid, daid_list,
    shortlist_k=100,
    alpha=0.7,
    sigmoid_k=0.10,
    sigmoid_x0=20.0,
)

# Use a custom MiewID model
scores = ibs.hybrid_match_scores(
    qaid, daid_list,
    miewid_config_path='/data/models/miewid_beluga/config.yaml',
    miewid_model_path='/data/models/miewid_beluga/model.bin',
)

# Via depc pipeline (results are cached)
cm_list = ibs.depc_annot.request('Hybrid', qaid_list, daid_list)
```

## Installation

### Prerequisites

- Python >= 3.8
- CUDA-capable GPU (strongly recommended)
- A running WBIA instance
- Both upstream plugins installed:
  - `wbia-plugin-miew-id` (MiewID v4 embeddings)
  - `wbia-plugin-lightglue` (ALIKED + LightGlue matching)

### Install

```bash
# 1. Install the upstream LightGlue library
cd /path/to/LightGlue
pip install -e .

# 2. Install the LightGlue WBIA plugin
cd /path/to/wbia-plugin-lightglue
pip install -e .

# 3. Install this plugin
cd /path/to/wbia-plugin-hybrid
pip install -e .
```

WBIA discovers the plugin automatically on import. Verify:

```python
import wbia_hybrid
print(wbia_hybrid.__version__)  # '0.1.0'
```

### Docker / WBIA container

```dockerfile
# Install LightGlue (upstream library)
RUN git clone https://github.com/cvg/LightGlue.git /opt/LightGlue \
    && pip install -e /opt/LightGlue

# Install WBIA LightGlue plugin
COPY wbia-plugin-lightglue /opt/wbia-plugin-lightglue
RUN pip install -e /opt/wbia-plugin-lightglue

# Install WBIA Hybrid plugin
COPY wbia-plugin-hybrid /opt/wbia-plugin-hybrid
RUN pip install -e /opt/wbia-plugin-hybrid
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | >= 2.0.0 | Inference, custom MiewID model loading |
| `numpy` | any | Score arrays, matrix operations |
| `tqdm` | any | Progress bars |
| `wbia-plugin-miew-id` | (peer) | MiewID global embeddings |
| `wbia-plugin-lightglue` | (peer) | ALIKED features + LightGlue matching |

### Running tests

```bash
cd /path/to/wbia-plugin-hybrid
pip install pytest
pytest
```

Tests use mocks and do not require a running WBIA instance, GPU, or the MiewID/LightGlue plugins to be installed. The `core.py` module (config, sigmoid, fusion) is fully testable standalone.

## Performance

| Stage | Time | Notes |
|-------|------|-------|
| MiewID scoring (all candidates) | ~30 ms | Embedding lookup + cosine distance |
| LightGlue re-ranking (per pair) | ~17 ms | ALIKED extraction + LightGlue matching on GPU |
| Score fusion | <1 ms | Pure arithmetic |
| **Total (k=50)** | **~900 ms** | 30 ms + 50 x 17 ms |

Increasing `shortlist_k` scales linearly: k=100 ~1.7 s, k=200 ~3.4 s.

## Experiments

The `experiments/` directory contains benchmarking and parameter optimization scripts. These are research tools and are not needed for production use.

| Script | Purpose |
|--------|---------|
| `benchmark_all.py` | Compare MiewID, LightGlue, and Hybrid on multiple datasets |
| `sweep_params.py` | Grid search over alpha/sigmoid_k/sigmoid_x0 across 6 species |
| `convert_seastars.py` | Convert sea-star directory dataset to COCO JSON format |

The sweep found optimal universal parameters (alpha=0.8, sigmoid_k=0.05, sigmoid_x0=30.0) by averaging Rank-1 accuracy across deer, trout, leopard, hyena, whale shark, and sea star datasets. These are the current defaults.

To re-run the sweep:

```bash
cd experiments

# First run: computes MiewID and LightGlue matrices (hours, needs GPU + datasets)
python sweep_params.py

# Subsequent runs: loads cached matrices, sweeps instantly (seconds)
python sweep_params.py
```

Cached matrices are stored in `experiments/sweep_cache/{dataset}/` and are git-ignored.

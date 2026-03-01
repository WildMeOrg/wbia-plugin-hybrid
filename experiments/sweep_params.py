#!/usr/bin/env python3
"""Parameter sweep for Hybrid MiewID+LightGlue fusion.

Computes MiewID and LightGlue score matrices once per dataset (expensive),
then sweeps alpha/sigmoid parameters instantly (just numpy arithmetic).

Usage:
    python sweep_params.py
    python sweep_params.py --datasets deer trout leopard
    python sweep_params.py --recompute   # ignore cache, recompute matrices
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import torch

# Add parent dir so we can import from benchmark_all
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from benchmark_all import (
    load_coco_annotations,
    crop_annotation,
    clear_crop_cache,
    evaluate_1vsall,
    sigmoid_normalize,
    load_miewid_model,
    compute_miewid_embeddings,
    load_lightglue_models,
    extract_lg_features,
)

# ===================================================================
# Configuration
# ===================================================================

MAX_ANNOTATIONS = 300
N_FILTER_MIN = 2
SHORTLIST_K = 50

SWEEP_CACHE_DIR = "/mnt/c/wbia-plugin-hybrid/sweep_cache"
RESULTS_PATH = "/mnt/c/wbia-plugin-hybrid/sweep_results.json"

DATASETS = {
    "deer": {
        "coco_path": "/mnt/c/claude-skills/datasets/deer-nyala-merged-v2/instances_val.json",
        "images_dir": "/mnt/c/claude-skills/datasets/deer-nyala-merged-v2/images",
        "absolute_paths": False,
        "name_field": "name",
    },
    "trout": {
        "coco_path": "/mnt/c/claude-skills/datasets/combined-6state-trout-grouper/instances_val.json",
        "images_dir": None,
        "absolute_paths": True,
        "name_field": "name",
    },
    "leopard": {
        "coco_path": "/mnt/c/claude-skills/datasets/leopard.coco/annotations/instances_train2022.json",
        "images_dir": "/mnt/c/claude-skills/datasets/leopard.coco/images/train2022",
        "absolute_paths": False,
        "name_field": "name",
    },
    "hyena": {
        "coco_path": "/mnt/c/claude-skills/datasets/hyena.coco/annotations/instances_train2022.json",
        "images_dir": "/mnt/c/claude-skills/datasets/hyena.coco/images/train2022",
        "absolute_paths": False,
        "name_field": "name",
    },
    "whaleshark": {
        "coco_path": "/mnt/c/claude-skills/datasets/whaleshark.coco/annotations/instances_train2020.json",
        "images_dir": "/mnt/c/claude-skills/datasets/whaleshark.coco/images/train2020",
        "absolute_paths": False,
        "name_field": "name",
    },
    "seastar": {
        "coco_path": "/mnt/c/claude-skills/datasets/sea-star-re-id/instances.json",
        "images_dir": "/mnt/c/claude-skills/datasets/sea-star-re-id",
        "absolute_paths": False,
        "name_field": "name",
    },
}

# Parameter grid
ALPHA_VALUES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
SIGMOID_K_VALUES = [0.05, 0.10, 0.15, 0.20, 0.30, 0.50]
SIGMOID_X0_VALUES = [5.0, 10.0, 15.0, 20.0, 30.0]


# ===================================================================
# Matrix computation and caching
# ===================================================================

def build_shortlists(miewid_scores, k):
    """Build per-query shortlists from MiewID score matrix."""
    n = miewid_scores.shape[0]
    k = min(k, n - 1)
    shortlists = []
    for i in range(n):
        row = miewid_scores[i].copy()
        row[i] = -1  # exclude self
        shortlists.append(np.argsort(-row)[:k])
    return shortlists


def match_shortlisted_pairs(matcher, features, shortlists, device):
    """Compute LightGlue raw scores for all shortlisted pairs."""
    from lightglue.utils import rbd

    n = len(features)

    # Collect unique pairs
    pairs = set()
    for i in range(n):
        for j in shortlists[i]:
            pairs.add((min(i, j), max(i, j)))

    total_pairs = len(pairs)
    print(f"    Unique shortlisted pairs: {total_pairs}")

    # Pre-transfer all features to GPU
    gpu_features = []
    for f in features:
        gpu_features.append({
            k: v[None].to(device) if isinstance(v, torch.Tensor) else v
            for k, v in f.items()
        })

    # Warmup
    if device.type == "cuda" and len(gpu_features) >= 2:
        with torch.inference_mode():
            matcher({"image0": gpu_features[0], "image1": gpu_features[1]})
        torch.cuda.synchronize()

    lg_raw = np.zeros((n, n), dtype=np.float64)
    t0 = time.time()
    pairs_done = 0

    with torch.inference_mode():
        for i, j in pairs:
            result = matcher({"image0": gpu_features[i], "image1": gpu_features[j]})
            result = rbd(result)
            match_scores = result["scores"]
            if isinstance(match_scores, torch.Tensor) and match_scores.numel() > 0:
                score = float(match_scores.sum().item())
            else:
                score = 0.0
            lg_raw[i, j] = score
            lg_raw[j, i] = score
            pairs_done += 1

            if pairs_done % 500 == 0:
                elapsed = time.time() - t0
                pps = pairs_done / elapsed
                eta = (total_pairs - pairs_done) / pps if pps > 0 else 0
                print(f"      LG matching: {pairs_done}/{total_pairs} "
                      f"({pps:.0f} p/s, ETA {eta:.0f}s)")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    pps = total_pairs / elapsed if elapsed > 0 else 0
    print(f"      LG matching: {total_pairs} pairs in {elapsed:.1f}s ({pps:.0f} p/s)")

    return lg_raw, elapsed


def compute_matrices(dataset_name, dataset_config, device,
                     miewid_models, lg_models, recompute=False):
    """Compute MiewID + LG matrices for one dataset, caching to disk.

    Returns (miewid_scores, lg_raw_scores, labels).
    """
    ds_cache = os.path.join(SWEEP_CACHE_DIR, dataset_name)
    os.makedirs(ds_cache, exist_ok=True)

    meta_path = os.path.join(ds_cache, "metadata.json")
    miewid_path = os.path.join(ds_cache, "miewid_scores.npy")
    lg_path = os.path.join(ds_cache, "lg_raw_scores.npy")
    labels_path = os.path.join(ds_cache, "labels.npy")

    # Try loading from cache
    if not recompute and all(os.path.exists(p) for p in
                             [meta_path, miewid_path, lg_path, labels_path]):
        with open(meta_path) as f:
            meta = json.load(f)
        if (meta.get("max_annotations") == MAX_ANNOTATIONS
                and meta.get("shortlist_k") == SHORTLIST_K):
            print(f"  Loading cached matrices for {dataset_name}...")
            miewid_scores = np.load(miewid_path)
            lg_raw_scores = np.load(lg_path)
            labels = np.load(labels_path, allow_pickle=True)
            print(f"    {len(labels)} annotations, "
                  f"{len(set(labels))} individuals (from cache)")
            return miewid_scores, lg_raw_scores, labels
        else:
            print(f"  Cache stale for {dataset_name}, recomputing...")

    # Load annotations
    print(f"  Loading annotations for {dataset_name}...")
    annotations = load_coco_annotations(
        dataset_config["coco_path"],
        dataset_config["images_dir"],
        absolute_paths=dataset_config["absolute_paths"],
        name_field=dataset_config["name_field"],
        n_filter_min=N_FILTER_MIN,
        max_annotations=MAX_ANNOTATIONS,
    )

    if len(annotations) < 4:
        print(f"  SKIPPING {dataset_name}: too few annotations ({len(annotations)})")
        return None, None, None

    labels = np.array([a["name"] for a in annotations])
    n = len(labels)
    n_indiv = len(set(labels))
    print(f"    {n} annotations, {n_indiv} individuals")

    # Step 1: MiewID score matrix
    print(f"  Computing MiewID embeddings...")
    model, config = miewid_models
    embeddings, embed_time = compute_miewid_embeddings(
        model, config, annotations, device
    )

    from wbia_miew_id.metrics import compute_distance_matrix
    emb_tensor = torch.from_numpy(embeddings)
    dist_matrix = np.array(
        compute_distance_matrix(emb_tensor, emb_tensor, metric="cosine")
    )
    miewid_scores = (2.0 - dist_matrix) / 2.0
    np.fill_diagonal(miewid_scores, 0.0)

    # Free crop cache between stages to avoid OOM on large-image datasets
    clear_crop_cache()

    # Step 2: LightGlue on shortlisted pairs
    print(f"  Building shortlists (k={SHORTLIST_K})...")
    shortlists = build_shortlists(miewid_scores, SHORTLIST_K)

    print(f"  Extracting ALIKED features...")
    extractor, matcher = lg_models
    features, extract_time = extract_lg_features(extractor, annotations, device)

    # Free crop cache before matching (features already extracted, images no longer needed)
    clear_crop_cache()

    print(f"  Computing LightGlue matches on shortlisted pairs...")
    lg_raw_scores, match_time = match_shortlisted_pairs(
        matcher, features, shortlists, device
    )

    # Save cache
    np.save(miewid_path, miewid_scores)
    np.save(lg_path, lg_raw_scores)
    np.save(labels_path, labels)
    with open(meta_path, "w") as f:
        json.dump({
            "dataset": dataset_name,
            "n_annotations": n,
            "n_individuals": n_indiv,
            "max_annotations": MAX_ANNOTATIONS,
            "shortlist_k": SHORTLIST_K,
            "miewid_embed_time_s": round(embed_time, 2),
            "lg_extract_time_s": round(extract_time, 2),
            "lg_match_time_s": round(match_time, 2),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, f, indent=2)

    print(f"  Matrices cached to {ds_cache}/")

    # Free GPU memory
    del features
    clear_crop_cache()

    return miewid_scores, lg_raw_scores, labels


# ===================================================================
# Score distribution analysis
# ===================================================================

def analyze_score_distributions(miewid_scores, lg_raw_scores, labels, shortlists):
    """Analyze LG raw score distributions: true-match vs false-match."""
    n = len(labels)

    # Build shortlist membership for filtering
    shortlist_pairs = set()
    for i in range(n):
        for j in shortlists[i]:
            shortlist_pairs.add((min(i, j), max(i, j)))

    true_lg = []
    false_lg = []
    true_miewid = []
    false_miewid = []

    for i, j in shortlist_pairs:
        lg_score = lg_raw_scores[i, j]
        mw_score = miewid_scores[i, j]
        if labels[i] == labels[j]:
            true_lg.append(lg_score)
            true_miewid.append(mw_score)
        else:
            false_lg.append(lg_score)
            false_miewid.append(mw_score)

    def stats(arr):
        if len(arr) == 0:
            return {"count": 0}
        a = np.array(arr)
        return {
            "count": len(a),
            "mean": round(float(np.mean(a)), 2),
            "median": round(float(np.median(a)), 2),
            "std": round(float(np.std(a)), 2),
            "min": round(float(np.min(a)), 2),
            "max": round(float(np.max(a)), 2),
            "p25": round(float(np.percentile(a, 25)), 2),
            "p75": round(float(np.percentile(a, 75)), 2),
        }

    return {
        "lg_true_match": stats(true_lg),
        "lg_false_match": stats(false_lg),
        "miewid_true_match": stats(true_miewid),
        "miewid_false_match": stats(false_miewid),
    }


# ===================================================================
# Parameter sweep
# ===================================================================

def sweep_parameters(miewid_scores, lg_raw_scores, labels, shortlists):
    """Sweep all (alpha, sigmoid_k, sigmoid_x0) combinations.

    Returns list of dicts with results for each parameter combination.
    """
    n = len(labels)

    # Pre-build shortlist mask (vectorized fusion)
    shortlist_mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        shortlist_mask[i, shortlists[i]] = True
    np.fill_diagonal(shortlist_mask, False)

    non_self = ~np.eye(n, dtype=bool)

    results = []
    total = len(ALPHA_VALUES) * len(SIGMOID_K_VALUES) * len(SIGMOID_X0_VALUES)
    done = 0

    for sigmoid_k in SIGMOID_K_VALUES:
        for sigmoid_x0 in SIGMOID_X0_VALUES:
            # Normalize LG scores once per (k, x0) pair
            lg_norm = sigmoid_normalize(lg_raw_scores, k=sigmoid_k, x0=sigmoid_x0)

            for alpha in ALPHA_VALUES:
                # Vectorized fusion
                fused = np.where(
                    shortlist_mask,
                    alpha * miewid_scores + (1 - alpha) * lg_norm,
                    alpha * miewid_scores,
                ) * non_self

                cmc, mAP = evaluate_1vsall(fused, labels)

                results.append({
                    "alpha": alpha,
                    "sigmoid_k": sigmoid_k,
                    "sigmoid_x0": sigmoid_x0,
                    "rank1": round(100 * cmc[1], 2),
                    "rank5": round(100 * cmc[5], 2),
                    "rank10": round(100 * cmc[10], 2),
                    "rank20": round(100 * cmc[20], 2),
                    "mAP": round(100 * mAP, 2),
                })
                done += 1

    print(f"    Evaluated {done} parameter combinations")
    return results


# ===================================================================
# Cross-dataset analysis
# ===================================================================

def find_cross_dataset_optimal(all_results):
    """Find parameters that maximize average Rank-1 across all datasets."""
    # Build: (alpha, sigmoid_k, sigmoid_x0) -> {dataset: rank1}
    param_scores = {}

    for ds_name, ds_data in all_results.items():
        for r in ds_data["sweep_results"]:
            key = (r["alpha"], r["sigmoid_k"], r["sigmoid_x0"])
            if key not in param_scores:
                param_scores[key] = {}
            param_scores[key][ds_name] = r

    n_datasets = len(all_results)

    # Find best by average Rank-1
    best_key = None
    best_avg_r1 = -1
    all_combos = []

    for key, ds_scores in param_scores.items():
        if len(ds_scores) != n_datasets:
            continue
        avg_r1 = np.mean([ds_scores[ds]["rank1"] for ds in ds_scores])
        avg_r5 = np.mean([ds_scores[ds]["rank5"] for ds in ds_scores])
        avg_map = np.mean([ds_scores[ds]["mAP"] for ds in ds_scores])
        combo = {
            "alpha": key[0],
            "sigmoid_k": key[1],
            "sigmoid_x0": key[2],
            "avg_rank1": round(float(avg_r1), 2),
            "avg_rank5": round(float(avg_r5), 2),
            "avg_mAP": round(float(avg_map), 2),
            "per_dataset": {
                ds: {"rank1": ds_scores[ds]["rank1"], "mAP": ds_scores[ds]["mAP"]}
                for ds in ds_scores
            },
        }
        all_combos.append(combo)
        if avg_r1 > best_avg_r1:
            best_avg_r1 = avg_r1
            best_key = key

    # Sort by average Rank-1
    all_combos.sort(key=lambda x: -x["avg_rank1"])

    return {
        "best": all_combos[0] if all_combos else None,
        "top_10": all_combos[:10],
    }


# ===================================================================
# Printing
# ===================================================================

def print_score_distributions(ds_name, dist):
    """Print score distribution analysis for one dataset."""
    print(f"\n  LG Score Distribution ({ds_name}):")
    lt = dist["lg_true_match"]
    lf = dist["lg_false_match"]
    if lt["count"] > 0:
        print(f"    True matches:  N={lt['count']:>5}  "
              f"mean={lt['mean']:>6.1f}  median={lt['median']:>6.1f}  "
              f"std={lt['std']:>5.1f}  [p25={lt['p25']:.1f}, p75={lt['p75']:.1f}]")
    if lf["count"] > 0:
        print(f"    False matches: N={lf['count']:>5}  "
              f"mean={lf['mean']:>6.1f}  median={lf['median']:>6.1f}  "
              f"std={lf['std']:>5.1f}  [p25={lf['p25']:.1f}, p75={lf['p75']:.1f}]")

    mt = dist["miewid_true_match"]
    mf = dist["miewid_false_match"]
    print(f"  MiewID Score Distribution ({ds_name}):")
    if mt["count"] > 0:
        print(f"    True matches:  N={mt['count']:>5}  "
              f"mean={mt['mean']:>6.3f}  median={mt['median']:>6.3f}  "
              f"std={mt['std']:>5.3f}")
    if mf["count"] > 0:
        print(f"    False matches: N={mf['count']:>5}  "
              f"mean={mf['mean']:>6.3f}  median={mf['median']:>6.3f}  "
              f"std={mf['std']:>5.3f}")


def print_sweep_results(ds_name, sweep_results, dist):
    """Print sweep results for one dataset."""
    print(f"\n{'='*70}")
    print(f"  SWEEP: {ds_name}")
    print(f"{'='*70}")

    print_score_distributions(ds_name, dist)

    # Find best by Rank-1
    best = max(sweep_results, key=lambda r: r["rank1"])
    # Find default result
    default = next(
        (r for r in sweep_results
         if r["alpha"] == 0.5 and r["sigmoid_k"] == 0.15 and r["sigmoid_x0"] == 10.0),
        None,
    )
    # MiewID-only (alpha=1.0) - pick any sigmoid since it doesn't matter
    miewid_only = next(
        (r for r in sweep_results if r["alpha"] == 1.0),
        None,
    )

    print(f"\n  Best by Rank-1:")
    print(f"    alpha={best['alpha']:.1f}  sigmoid_k={best['sigmoid_k']:.2f}  "
          f"sigmoid_x0={best['sigmoid_x0']:.1f}")
    print(f"    Rank-1={best['rank1']:.1f}%  Rank-5={best['rank5']:.1f}%  "
          f"Rank-10={best['rank10']:.1f}%  Rank-20={best['rank20']:.1f}%  "
          f"mAP={best['mAP']:.1f}%")

    if default:
        print(f"\n  Current default (alpha=0.5, k=0.15, x0=10.0):")
        print(f"    Rank-1={default['rank1']:.1f}%  Rank-5={default['rank5']:.1f}%  "
              f"mAP={default['mAP']:.1f}%")
        delta = best["rank1"] - default["rank1"]
        print(f"    Improvement: {delta:+.1f}% Rank-1")

    if miewid_only:
        print(f"\n  MiewID-only (alpha=1.0):")
        print(f"    Rank-1={miewid_only['rank1']:.1f}%  "
              f"Rank-5={miewid_only['rank5']:.1f}%  "
              f"mAP={miewid_only['mAP']:.1f}%")

    # Top-5
    top5 = sorted(sweep_results, key=lambda r: -r["rank1"])[:5]
    print(f"\n  Top-5 configurations:")
    for i, r in enumerate(top5, 1):
        print(f"    #{i}  alpha={r['alpha']:.1f}  k={r['sigmoid_k']:.2f}  "
              f"x0={r['sigmoid_x0']:>4.1f}  "
              f"R1={r['rank1']:>5.1f}%  R5={r['rank5']:>5.1f}%  "
              f"mAP={r['mAP']:>5.1f}%")


def print_cross_dataset_summary(cross, all_results):
    """Print cross-dataset optimal parameters."""
    print(f"\n{'='*70}")
    print(f"  CROSS-DATASET OPTIMAL PARAMETERS")
    print(f"{'='*70}")

    best = cross["best"]
    if best is None:
        print("  No complete results available.")
        return

    print(f"\n  Best universal parameters (by average Rank-1):")
    print(f"    alpha={best['alpha']:.1f}  sigmoid_k={best['sigmoid_k']:.2f}  "
          f"sigmoid_x0={best['sigmoid_x0']:.1f}")
    print(f"    Average Rank-1: {best['avg_rank1']:.1f}%  "
          f"Average Rank-5: {best['avg_rank5']:.1f}%  "
          f"Average mAP: {best['avg_mAP']:.1f}%")

    # Per-dataset performance with universal params vs best individual
    print(f"\n  Per-dataset performance:")
    print(f"    {'Dataset':<12} {'Universal R1':>14} {'Best R1':>10} "
          f"{'Delta':>8} {'Universal mAP':>14} {'Best mAP':>10}")
    print(f"    {'-'*12} {'-'*14} {'-'*10} {'-'*8} {'-'*14} {'-'*10}")

    for ds_name in sorted(all_results.keys()):
        ds_sweep = all_results[ds_name]["sweep_results"]
        ds_best = max(ds_sweep, key=lambda r: r["rank1"])
        uni_r1 = best["per_dataset"][ds_name]["rank1"]
        uni_map = best["per_dataset"][ds_name]["mAP"]
        delta = uni_r1 - ds_best["rank1"]
        print(f"    {ds_name:<12} {uni_r1:>13.1f}% {ds_best['rank1']:>9.1f}% "
              f"{delta:>+7.1f}% {uni_map:>13.1f}% {ds_best['mAP']:>9.1f}%")

    avg_degradation = np.mean([
        best["per_dataset"][ds]["rank1"] -
        max(all_results[ds]["sweep_results"], key=lambda r: r["rank1"])["rank1"]
        for ds in all_results
    ])
    print(f"    {'Average':<12} {best['avg_rank1']:>13.1f}% {'':>10} "
          f"{avg_degradation:>+7.1f}%")

    # Also show current default comparison
    print(f"\n  Comparison to current defaults (alpha=0.5, k=0.15, x0=10.0):")
    for ds_name in sorted(all_results.keys()):
        ds_sweep = all_results[ds_name]["sweep_results"]
        default = next(
            (r for r in ds_sweep
             if r["alpha"] == 0.5 and r["sigmoid_k"] == 0.15
             and r["sigmoid_x0"] == 10.0),
            None,
        )
        if default:
            uni_r1 = best["per_dataset"][ds_name]["rank1"]
            delta = uni_r1 - default["rank1"]
            print(f"    {ds_name:<12} default={default['rank1']:>5.1f}%  "
                  f"optimal={uni_r1:>5.1f}%  change={delta:>+5.1f}%")

    # Top-10
    print(f"\n  Top-10 universal parameter sets:")
    print(f"    {'#':<4} {'alpha':>6} {'sig_k':>6} {'sig_x0':>7} "
          f"{'Avg R1':>8} {'Avg R5':>8} {'Avg mAP':>8}")
    for i, c in enumerate(cross["top_10"], 1):
        print(f"    {i:<4} {c['alpha']:>6.1f} {c['sigmoid_k']:>6.2f} "
              f"{c['sigmoid_x0']:>7.1f} {c['avg_rank1']:>7.1f}% "
              f"{c['avg_rank5']:>7.1f}% {c['avg_mAP']:>7.1f}%")


# ===================================================================
# Main
# ===================================================================

def main():
    global MAX_ANNOTATIONS

    parser = argparse.ArgumentParser(
        description="Parameter sweep for Hybrid MiewID+LightGlue fusion"
    )
    parser.add_argument(
        "--datasets", nargs="+", default=list(DATASETS.keys()),
        choices=list(DATASETS.keys()),
        help="Datasets to sweep (default: all)",
    )
    parser.add_argument(
        "--recompute", action="store_true",
        help="Ignore cache and recompute all matrices",
    )
    parser.add_argument(
        "--max-annotations", type=int, default=MAX_ANNOTATIONS,
        help="Max annotations per dataset",
    )
    args = parser.parse_args()

    MAX_ANNOTATIONS = args.max_annotations

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Datasets: {args.datasets}")
    print(f"Max annotations: {MAX_ANNOTATIONS}")
    print(f"Shortlist K: {SHORTLIST_K}")
    print(f"Parameter grid: {len(ALPHA_VALUES)} alpha x {len(SIGMOID_K_VALUES)} "
          f"sigmoid_k x {len(SIGMOID_X0_VALUES)} sigmoid_x0 = "
          f"{len(ALPHA_VALUES) * len(SIGMOID_K_VALUES) * len(SIGMOID_X0_VALUES)} combos")

    # Load models once
    print("\nLoading MiewID v4 model...")
    miewid_models = load_miewid_model(device)
    print("MiewID v4 loaded.")

    print("\nLoading ALIKED + LightGlue models...")
    lg_models = load_lightglue_models(device)
    print("LightGlue models loaded.")

    all_results = {}

    for ds_name in args.datasets:
        ds_config = DATASETS[ds_name]

        print(f"\n{'='*70}")
        print(f"  DATASET: {ds_name}")
        print(f"{'='*70}")

        # Phase 1: Compute matrices
        miewid_scores, lg_raw_scores, labels = compute_matrices(
            ds_name, ds_config, device, miewid_models, lg_models,
            recompute=args.recompute,
        )

        if miewid_scores is None:
            print(f"  Skipping {ds_name}")
            continue

        n = len(labels)
        n_indiv = len(set(labels))

        # Build shortlists (needed for analysis and sweep)
        shortlists = build_shortlists(miewid_scores, SHORTLIST_K)

        # Phase 2: Score distribution analysis
        print(f"\n  Analyzing score distributions...")
        distributions = analyze_score_distributions(
            miewid_scores, lg_raw_scores, labels, shortlists
        )
        print_score_distributions(ds_name, distributions)

        # Phase 3: Parameter sweep
        print(f"\n  Running parameter sweep...")
        t0 = time.time()
        sweep_results = sweep_parameters(
            miewid_scores, lg_raw_scores, labels, shortlists
        )
        sweep_time = time.time() - t0
        print(f"    Sweep completed in {sweep_time:.1f}s")

        all_results[ds_name] = {
            "n_annotations": n,
            "n_individuals": n_indiv,
            "score_distributions": distributions,
            "sweep_results": sweep_results,
        }

        # Print per-dataset results
        print_sweep_results(ds_name, sweep_results, distributions)

    # Phase 4: Cross-dataset analysis
    if len(all_results) > 1:
        cross = find_cross_dataset_optimal(all_results)
        print_cross_dataset_summary(cross, all_results)

        # Save full results
        output = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "config": {
                "max_annotations": MAX_ANNOTATIONS,
                "shortlist_k": SHORTLIST_K,
                "alpha_values": ALPHA_VALUES,
                "sigmoid_k_values": SIGMOID_K_VALUES,
                "sigmoid_x0_values": SIGMOID_X0_VALUES,
            },
            "datasets": {
                ds: {
                    "n_annotations": data["n_annotations"],
                    "n_individuals": data["n_individuals"],
                    "score_distributions": data["score_distributions"],
                    "best_by_rank1": max(data["sweep_results"],
                                         key=lambda r: r["rank1"]),
                    "best_by_mAP": max(data["sweep_results"],
                                       key=lambda r: r["mAP"]),
                }
                for ds, data in all_results.items()
            },
            "cross_dataset": cross,
        }

        with open(RESULTS_PATH, "w") as f:
            json.dump(output, f, indent=2, default=str)
        print(f"\nResults saved to {RESULTS_PATH}")
    elif len(all_results) == 1:
        ds_name = list(all_results.keys())[0]
        print(f"\n  Only one dataset ({ds_name}), skipping cross-dataset analysis.")


if __name__ == "__main__":
    main()

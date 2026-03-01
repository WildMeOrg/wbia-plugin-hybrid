"""Benchmark MiewID v4, LightGlue, and Hybrid on multiple wildlife datasets.

Compares 1-vs-all matching accuracy (CMC Rank-1/5/10/20, mAP) and inference
timing for all three methods across deer, trout, brown bear, and leopard.

Large datasets are subsampled to MAX_ANNOTATIONS to keep LightGlue pairwise
matching tractable (~17ms/pair on GPU).

Usage:
    python benchmark_all.py
    python benchmark_all.py --datasets deer trout
    python benchmark_all.py --methods miewid lightglue
"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter
from datetime import datetime

import cv2
import numpy as np
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MAX_ANNOTATIONS = 300       # Subsample large datasets to this size
N_FILTER_MIN = 2            # Minimum annotations per individual
LG_IMAGE_RESIZE = 512
LG_MAX_KEYPOINTS = 2048
HYBRID_SHORTLIST_K = 50
HYBRID_ALPHA = 0.5
HYBRID_SIGMOID_K = 0.15
HYBRID_SIGMOID_X0 = 10.0

MIEWID_CONFIG_PATH = "/mnt/c/claude-skills/models/reference/miew_id.msv4_1_main.yaml"
MIEWID_MODEL_PATH = "/mnt/c/claude-skills/models/reference/miew_id.msv4_1_main.bin"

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
    "brownbear": {
        "coco_path": "/mnt/c/claude-skills/datasets/brownbear-v2/instances.json",
        "images_dir": "/mnt/c/claude-skills/datasets/brownbear/images",
        "absolute_paths": False,
        "name_field": "name",
    },
    "leopard": {
        "coco_path": "/mnt/c/claude-skills/datasets/leopard.coco/annotations/instances_train2022.json",
        "images_dir": "/mnt/c/claude-skills/datasets/leopard.coco/images/train2022",
        "absolute_paths": False,
        "name_field": "name",
    },
}


# ===================================================================
# Data loading
# ===================================================================

def load_coco_annotations(coco_path, images_dir, absolute_paths=False,
                          name_field="name", n_filter_min=2,
                          max_annotations=None, seed=42):
    """Load COCO annotations, filter and optionally subsample."""
    with open(coco_path) as f:
        data = json.load(f)

    id_to_image = {img["id"]: img for img in data["images"]}

    # Count annotations per individual
    name_counts = Counter(str(a[name_field]) for a in data["annotations"])
    valid_names = {n for n, c in name_counts.items() if c >= n_filter_min}

    annotations = []
    for ann in data["annotations"]:
        name = str(ann[name_field])
        if name not in valid_names:
            continue
        img = id_to_image.get(ann["image_id"])
        if img is None:
            continue
        if absolute_paths:
            img_path = img["file_name"]
        else:
            img_path = os.path.join(images_dir, img["file_name"])
        if not os.path.exists(img_path):
            continue
        annotations.append({
            "id": ann["id"],
            "name": name,
            "bbox": ann.get("bbox", [0, 0, 0, 0]),
            "theta": ann.get("theta", 0.0),
            "viewpoint": ann.get("viewpoint", None),
            "image_path": img_path,
        })

    total_loaded = len(annotations)
    n_individuals = len(set(a["name"] for a in annotations))

    # Subsample if too large
    if max_annotations and len(annotations) > max_annotations:
        rng = random.Random(seed)
        # Group by individual
        by_name = {}
        for a in annotations:
            by_name.setdefault(a["name"], []).append(a)
        # Shuffle individuals, greedily add until we hit the cap
        names = list(by_name.keys())
        rng.shuffle(names)
        sampled = []
        for name in names:
            group = by_name[name]
            if len(sampled) + len(group) > max_annotations:
                # Try to fit partial if we have room and individual has >=2
                remaining = max_annotations - len(sampled)
                if remaining >= 2:
                    rng.shuffle(group)
                    sampled.extend(group[:remaining])
                break
            sampled.extend(group)
        annotations = sampled
        n_individuals = len(set(a["name"] for a in annotations))
        print(f"    Subsampled: {total_loaded} -> {len(annotations)} annotations, "
              f"{n_individuals} individuals (max_annotations={max_annotations})")
    else:
        print(f"    Loaded: {len(annotations)} annotations, {n_individuals} individuals "
              f"(from {len(data['annotations'])} total)")

    return annotations


_CROP_CACHE = {}  # keyed by (img_path, tuple(bbox)) -> cropped BGR numpy array
_CROP_MAX_PIXELS = 2_000_000  # Resize crops larger than 2MP before caching


def crop_annotation(img_path, bbox):
    """Crop annotation from image using bbox [x, y, w, h]. Results are cached.

    Crops larger than _CROP_MAX_PIXELS are resized down before caching to
    prevent OOM on datasets with full-resolution images (e.g. 12MP sea-star).
    Both MiewID and ALIKED resize internally, so this does not affect accuracy.
    """
    cache_key = (img_path, tuple(bbox))
    if cache_key in _CROP_CACHE:
        return _CROP_CACHE[cache_key]

    image = cv2.imread(img_path)
    if image is None:
        raise IOError(f"Could not read {img_path}")
    x, y, w, h = [int(v) for v in bbox]
    ih, iw = image.shape[:2]
    # Handle missing/zero bboxes: use full image
    if w <= 0 or h <= 0:
        crop = image
    else:
        x = max(0, x)
        y = max(0, y)
        w = min(w, iw - x)
        h = min(h, ih - y)
        if w <= 0 or h <= 0:
            crop = image
        else:
            crop = image[y: y + h, x: x + w]

    # Resize oversized crops to save memory (models resize internally anyway)
    ch, cw = crop.shape[:2]
    if ch * cw > _CROP_MAX_PIXELS:
        scale = (_CROP_MAX_PIXELS / (ch * cw)) ** 0.5
        new_w = max(1, int(cw * scale))
        new_h = max(1, int(ch * scale))
        crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    _CROP_CACHE[cache_key] = crop
    return crop


def clear_crop_cache():
    """Clear the image crop cache between datasets to free memory."""
    _CROP_CACHE.clear()


# ===================================================================
# Evaluation
# ===================================================================

def evaluate_1vsall(score_matrix, labels, ranks=(1, 5, 10, 20)):
    """Compute CMC Rank-k and mAP using 1-vs-all protocol."""
    n = len(labels)
    n_correct = {r: 0 for r in ranks}
    ap_list = []

    for i in range(n):
        query_label = labels[i]
        order = np.argsort(-score_matrix[i])
        order_no_self = [idx for idx in order if idx != i]
        ordered_labels = labels[order_no_self]

        for r in ranks:
            if query_label in ordered_labels[:r]:
                n_correct[r] += 1

        relevant = (ordered_labels == query_label)
        if relevant.sum() == 0:
            continue
        cumsum = np.cumsum(relevant).astype(float)
        precision_at_k = cumsum / np.arange(1, len(relevant) + 1)
        ap = (precision_at_k * relevant).sum() / relevant.sum()
        ap_list.append(ap)

    cmc = {r: n_correct[r] / n for r in ranks}
    mAP = float(np.mean(ap_list)) if ap_list else 0.0
    return cmc, mAP


def print_results_table(results_dict, dataset_name):
    """Print a comparison table across all methods."""
    methods = list(results_dict.keys())
    ranks = [1, 5, 10, 20]
    metrics = [f"Rank-{r}" for r in ranks] + ["mAP"]

    print(f"\n{'='*70}")
    print(f"  COMPARISON: {dataset_name}")
    print(f"{'='*70}")

    # Header
    header = f"  {'Metric':<10}"
    for m in methods:
        header += f" {m:>12}"
    print(header)
    print(f"  {'-'*(10 + 13*len(methods))}")

    # Rows
    for metric in metrics:
        row = f"  {metric:<10}"
        for m in methods:
            r = results_dict[m]
            val = r["results"].get(metric, r.get("mAP", 0))
            if metric == "mAP":
                val = r["mAP"]
            row += f" {val:>11.1f}%"
        print(row)

    # Timing row
    print(f"  {'-'*(10 + 13*len(methods))}")
    row = f"  {'Time (s)':<10}"
    for m in methods:
        t = results_dict[m]["timing"]["total_s"]
        row += f" {t:>11.1f}s"
    print(row)

    row = f"  {'ms/query':<10}"
    for m in methods:
        t = results_dict[m]["timing"].get("avg_query_ms", 0)
        row += f" {t:>11.1f} "
    print(row)
    print()


# ===================================================================
# MiewID
# ===================================================================

def load_miewid_model(device):
    """Load the MiewID v4 multispecies model from local files."""
    from wbia_miew_id.helpers import get_config
    from wbia_miew_id.models import get_model

    print(f"    Loading MiewID v4 config: {MIEWID_CONFIG_PATH}")
    config = get_config(MIEWID_CONFIG_PATH)
    config.use_gpu = device.type == "cuda"
    config.engine.device = str(device)

    print(f"    Loading MiewID v4 model: {MIEWID_MODEL_PATH}")
    model = get_model(config, MIEWID_MODEL_PATH)
    if device.type == "cuda":
        model = model.cuda()
    model.eval()

    return model, config


def compute_miewid_embeddings(model, config, annotations, device):
    """Compute MiewID embeddings for all annotations."""
    from wbia_miew_id.datasets import PluginDataset, get_test_transforms

    image_size = (config.data.image_size[0], config.data.image_size[1])
    transform = get_test_transforms(image_size)

    # Prepare data: load and crop images
    chips = []
    image_paths = []
    names = []
    bboxes = []
    thetas = []
    viewpoints = []

    for ann in annotations:
        crop = crop_annotation(ann["image_path"], ann["bbox"])
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        chips.append(crop_rgb)
        image_paths.append(ann["image_path"])
        names.append(ann["name"])
        bboxes.append(ann["bbox"])
        thetas.append(ann.get("theta", 0.0))
        viewpoints.append(ann.get("viewpoint", None))

    dataset = PluginDataset(
        chips=chips,
        image_paths=image_paths,
        names=names,
        bboxes=bboxes,
        viewpoints=viewpoints,
        thetas=thetas,
        transform=transform,
        fliplr=False,
        crop_bbox=False,
        use_chips=True,
    )

    dataloader = torch.utils.data.DataLoader(
        dataset, batch_size=32, shuffle=False, num_workers=0
    )

    # Warmup
    if device.type == "cuda":
        dummy = torch.randn(1, 3, image_size[0], image_size[1], device=device)
        with torch.no_grad():
            model(dummy)
        torch.cuda.synchronize()

    embeddings = []
    t0 = time.time()
    for batch_idx, (images, *_) in enumerate(dataloader):
        images = images.to(device)
        with torch.no_grad():
            embs = model(images)
        embs = F.normalize(embs, p=2, dim=1)
        embeddings.append(embs.cpu())
        if (batch_idx + 1) % 10 == 0:
            done = min((batch_idx + 1) * 32, len(annotations))
            elapsed = time.time() - t0
            print(f"      MiewID: {done}/{len(annotations)} embeddings "
                  f"({elapsed:.1f}s, {done/elapsed:.0f} img/s)")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0

    embeddings = torch.cat(embeddings, dim=0)
    print(f"      MiewID embeddings: {len(annotations)} in {elapsed:.1f}s "
          f"({len(annotations)/elapsed:.0f} img/s)")
    return embeddings.numpy(), elapsed


def run_miewid(annotations, labels, device, miewid_models=None):
    """Run MiewID v4 benchmark. Returns results dict."""
    if miewid_models:
        model, config = miewid_models
    else:
        print("\n  [MiewID v4] Loading model...")
        model, config = load_miewid_model(device)

    print("  [MiewID] Computing embeddings...")
    embeddings, embed_time = compute_miewid_embeddings(
        model, config, annotations, device
    )

    print("  [MiewID] Computing distance matrix...")
    t0 = time.time()
    from wbia_miew_id.metrics import compute_distance_matrix
    emb_tensor = torch.from_numpy(embeddings)
    dist_matrix = compute_distance_matrix(emb_tensor, emb_tensor, metric="cosine")
    dist_matrix = np.array(dist_matrix)
    dist_time = time.time() - t0

    # Convert cosine distance [0, 2] to similarity [0, 1]
    score_matrix = (2.0 - dist_matrix) / 2.0
    np.fill_diagonal(score_matrix, 0.0)

    total_time = embed_time + dist_time

    print("  [MiewID] Evaluating...")
    cmc, mAP = evaluate_1vsall(score_matrix, labels)

    n = len(annotations)
    return {
        "method": "MiewID v4",
        "timing": {
            "embedding_s": round(embed_time, 2),
            "distance_matrix_s": round(dist_time, 2),
            "total_s": round(total_time, 2),
            "avg_query_ms": round(total_time / n * 1000, 1),
        },
        "results": {f"Rank-{r}": round(100 * cmc[r], 2) for r in (1, 5, 10, 20)},
        "mAP": round(100 * mAP, 2),
        "score_matrix": score_matrix,
    }


# ===================================================================
# LightGlue
# ===================================================================

def load_lightglue_models(device):
    """Load ALIKED extractor and LightGlue matcher."""
    from lightglue import ALIKED, LightGlue

    extractor = ALIKED(
        model_name="aliked-n16",
        max_num_keypoints=LG_MAX_KEYPOINTS,
        detection_threshold=0.0,
    ).eval().to(device)

    matcher = LightGlue(
        features="aliked",
        depth_confidence=0.95,
        width_confidence=0.99,
        mp=True,
    ).eval().to(device)

    # torch.compile fuses transformer kernels for faster matching
    if device.type == "cuda":
        try:
            matcher.compile()
            print("  LightGlue: torch.compile() enabled")
        except Exception as e:
            print(f"  LightGlue: torch.compile() failed ({e}), using eager mode")

    return extractor, matcher


def extract_lg_features(extractor, annotations, device):
    """Extract ALIKED features for all annotations."""
    from lightglue.utils import numpy_image_to_torch, rbd

    # Warmup
    if device.type == "cuda":
        dummy = torch.randn(1, 3, LG_IMAGE_RESIZE, LG_IMAGE_RESIZE, device=device)
        extractor.extract(dummy, resize=LG_IMAGE_RESIZE)
        torch.cuda.synchronize()

    features = []
    t0 = time.time()
    with torch.inference_mode():
        for i, ann in enumerate(annotations):
            crop = crop_annotation(ann["image_path"], ann["bbox"])
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            img_tensor = numpy_image_to_torch(crop_rgb).to(device)
            feats = extractor.extract(img_tensor, resize=LG_IMAGE_RESIZE)
            feats = rbd(feats)
            features.append({
                "keypoints": feats["keypoints"],
                "descriptors": feats["descriptors"],
                "keypoint_scores": feats["keypoint_scores"],
                "image_size": feats["image_size"],
            })
            if (i + 1) % 50 == 0:
                elapsed = time.time() - t0
                print(f"      LightGlue features: {i+1}/{len(annotations)} "
                      f"({elapsed:.1f}s, {(i+1)/elapsed:.0f} img/s)")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    print(f"      LightGlue features: {len(annotations)} in {elapsed:.1f}s "
          f"({len(annotations)/elapsed:.0f} img/s)")
    return features, elapsed


def match_lg_all_pairs(matcher, features, device):
    """Compute pairwise LightGlue scores. Returns NxN score matrix."""
    from lightglue.utils import rbd

    n = len(features)
    scores = np.zeros((n, n), dtype=np.float64)
    total_pairs = n * (n - 1) // 2

    # Pre-transfer all features to GPU to avoid per-pair PCIe overhead
    gpu_features = []
    for f in features:
        gpu_features.append({
            k: v[None].to(device) if isinstance(v, torch.Tensor) else v
            for k, v in f.items()
        })

    # Warmup with pre-transferred GPU features
    if device.type == "cuda" and n >= 2:
        with torch.inference_mode():
            matcher({"image0": gpu_features[0], "image1": gpu_features[1]})
        torch.cuda.synchronize()

    t0 = time.time()
    pair_count = 0

    with torch.inference_mode():
        for i in range(n):
            for j in range(i + 1, n):
                result = matcher({"image0": gpu_features[i], "image1": gpu_features[j]})
                result = rbd(result)
                match_scores = result["scores"]
                if isinstance(match_scores, torch.Tensor) and match_scores.numel() > 0:
                    score = float(match_scores.sum().item())
                else:
                    score = 0.0
                scores[i, j] = score
                scores[j, i] = score
                pair_count += 1

            if (i + 1) % 10 == 0:
                elapsed = time.time() - t0
                pps = pair_count / elapsed if elapsed > 0 else 0
                eta = (total_pairs - pair_count) / pps if pps > 0 else 0
                print(f"      LightGlue matching: query {i+1}/{n} "
                      f"({pair_count}/{total_pairs} pairs, {pps:.0f} p/s, "
                      f"ETA {eta:.0f}s)")

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t0
    pps = total_pairs / elapsed if elapsed > 0 else 0
    print(f"      LightGlue matching: {total_pairs} pairs in {elapsed:.1f}s "
          f"({pps:.0f} p/s, {elapsed/total_pairs*1000:.1f} ms/pair)")
    return scores, elapsed


def run_lightglue(annotations, labels, device, lg_extractor, lg_matcher,
                   cached_features=None):
    """Run LightGlue benchmark. Returns results dict.

    If cached_features is provided, skips feature extraction.
    """
    if cached_features is not None:
        print("\n  [LightGlue] Reusing cached features...")
        features = cached_features
        extract_time = 0.0
    else:
        print("\n  [LightGlue] Extracting ALIKED features...")
        features, extract_time = extract_lg_features(lg_extractor, annotations, device)

    print("  [LightGlue] Computing pairwise matches...")
    score_matrix, match_time = match_lg_all_pairs(lg_matcher, features, device)

    total_time = extract_time + match_time
    n = len(annotations)
    n_pairs = n * (n - 1) // 2

    print("  [LightGlue] Evaluating...")
    cmc, mAP = evaluate_1vsall(score_matrix, labels)

    return {
        "method": "LightGlue",
        "timing": {
            "feature_extraction_s": round(extract_time, 2),
            "matching_s": round(match_time, 2),
            "total_s": round(total_time, 2),
            "total_pairs": n_pairs,
            "pairs_per_sec": round(n_pairs / match_time, 1) if match_time > 0 else 0,
            "avg_pair_ms": round(match_time / n_pairs * 1000, 1) if n_pairs > 0 else 0,
            "avg_query_ms": round(total_time / n * 1000, 1),
        },
        "results": {f"Rank-{r}": round(100 * cmc[r], 2) for r in (1, 5, 10, 20)},
        "mAP": round(100 * mAP, 2),
        "score_matrix": score_matrix,
        "features": features,
    }


# ===================================================================
# Hybrid
# ===================================================================

def sigmoid_normalize(x, k=0.15, x0=10.0):
    """Sigmoid normalization for LightGlue scores."""
    exponent = -k * (x - x0)
    exponent = np.clip(exponent, -500, 500)
    return 1.0 / (1.0 + np.exp(exponent))


def run_hybrid(annotations, labels, device, miewid_scores, lg_extractor, lg_matcher,
               shortlist_k=HYBRID_SHORTLIST_K, alpha=HYBRID_ALPHA,
               cached_features=None):
    """Run Hybrid benchmark using precomputed MiewID scores.

    Stage 1: Use MiewID score matrix to select top-k candidates per query.
    Stage 2: Run LightGlue on shortlisted pairs only.
    Stage 3: Fuse scores.

    If cached_features is provided, skips feature extraction.
    """
    from lightglue.utils import rbd

    n = len(annotations)
    k = min(shortlist_k, n - 1)

    print(f"\n  [Hybrid] Stage 1: MiewID shortlist (k={k})...")
    # For each query, get top-k by MiewID score (excluding self)
    shortlists = []
    for i in range(n):
        row = miewid_scores[i].copy()
        row[i] = -1  # exclude self
        top_k = np.argsort(-row)[:k]
        shortlists.append(top_k)

    # Collect unique pairs we need to match
    pairs_to_match = set()
    for i in range(n):
        for j in shortlists[i]:
            u, v = (min(i, j), max(i, j))
            pairs_to_match.add((u, v))
    total_pairs = len(pairs_to_match)
    print(f"    Unique pairs to match: {total_pairs} "
          f"(vs {n*(n-1)//2} full pairwise)")

    if cached_features is not None:
        print("  [Hybrid] Reusing cached LightGlue features...")
        features = cached_features
        extract_time = 0.0
    else:
        print("  [Hybrid] Extracting LightGlue features...")
        features, extract_time = extract_lg_features(lg_extractor, annotations, device)

    print(f"  [Hybrid] Stage 2: LightGlue on {total_pairs} shortlisted pairs...")
    lg_raw_scores = np.zeros((n, n), dtype=np.float64)

    # Pre-transfer all features to GPU once
    gpu_features = []
    for f in features:
        gpu_features.append({
            kk: v[None].to(device) if isinstance(v, torch.Tensor) else v
            for kk, v in f.items()
        })

    # Warmup
    if device.type == "cuda" and len(gpu_features) >= 2:
        with torch.inference_mode():
            lg_matcher({"image0": gpu_features[0], "image1": gpu_features[1]})
        torch.cuda.synchronize()

    t0 = time.time()
    pairs_done = 0
    with torch.inference_mode():
        for i, j in pairs_to_match:
            result = lg_matcher({"image0": gpu_features[i], "image1": gpu_features[j]})
            result = rbd(result)
            match_scores = result["scores"]
            if isinstance(match_scores, torch.Tensor) and match_scores.numel() > 0:
                score = float(match_scores.sum().item())
            else:
                score = 0.0
            lg_raw_scores[i, j] = score
            lg_raw_scores[j, i] = score
            pairs_done += 1

            if pairs_done % 500 == 0:
                elapsed = time.time() - t0
                pps = pairs_done / elapsed
                eta = (total_pairs - pairs_done) / pps if pps > 0 else 0
                print(f"      Hybrid matching: {pairs_done}/{total_pairs} "
                      f"({pps:.0f} p/s, ETA {eta:.0f}s)")

    if device.type == "cuda":
        torch.cuda.synchronize()
    match_time = time.time() - t0
    pps = total_pairs / match_time if match_time > 0 else 0
    print(f"      Hybrid matching: {total_pairs} pairs in {match_time:.1f}s "
          f"({pps:.0f} p/s)")

    print("  [Hybrid] Stage 3: Score fusion...")
    # Fuse scores
    lg_normalized = sigmoid_normalize(lg_raw_scores, k=HYBRID_SIGMOID_K,
                                       x0=HYBRID_SIGMOID_X0)
    fused_scores = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        shortlist = set(shortlists[i])
        for j in range(n):
            if i == j:
                fused_scores[i, j] = 0.0
            elif j in shortlist:
                fused_scores[i, j] = (alpha * miewid_scores[i, j] +
                                       (1 - alpha) * lg_normalized[i, j])
            else:
                fused_scores[i, j] = alpha * miewid_scores[i, j]

    total_time = extract_time + match_time

    print("  [Hybrid] Evaluating...")
    cmc, mAP = evaluate_1vsall(fused_scores, labels)

    return {
        "method": "Hybrid",
        "config": {
            "shortlist_k": k,
            "alpha": alpha,
            "sigmoid_k": HYBRID_SIGMOID_K,
            "sigmoid_x0": HYBRID_SIGMOID_X0,
        },
        "timing": {
            "feature_extraction_s": round(extract_time, 2),
            "matching_s": round(match_time, 2),
            "total_s": round(total_time, 2),
            "pairs_matched": total_pairs,
            "pairs_per_sec": round(pps, 1),
            "avg_query_ms": round(total_time / n * 1000, 1),
        },
        "results": {f"Rank-{r}": round(100 * cmc[r], 2) for r in (1, 5, 10, 20)},
        "mAP": round(100 * mAP, 2),
    }


# ===================================================================
# Main
# ===================================================================

def run_dataset(dataset_name, dataset_config, device, methods,
                lg_models=None, miewid_models=None):
    """Run all requested methods on one dataset."""
    print(f"\n{'='*70}")
    print(f"  DATASET: {dataset_name}")
    print(f"{'='*70}")

    print("\n  Loading annotations...")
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
        return None

    labels = np.array([a["name"] for a in annotations])
    n = len(annotations)
    n_individuals = len(set(labels))
    print(f"    Final: {n} annotations, {n_individuals} individuals")

    results = {}

    # MiewID (always run first if requested, since hybrid needs its scores)
    miewid_score_matrix = None
    miewid_total_time = 0.0
    if "miewid" in methods or "hybrid" in methods:
        try:
            r = run_miewid(annotations, labels, device, miewid_models)
            miewid_score_matrix = r.pop("score_matrix")
            miewid_total_time = r["timing"]["total_s"]
            results["MiewID v4"] = r
            for metric in ["Rank-1", "Rank-5", "Rank-10", "Rank-20"]:
                print(f"    {metric}: {r['results'][metric]:.1f}%")
            print(f"    mAP: {r['mAP']:.1f}%")
        except Exception as e:
            print(f"  [MiewID] ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Extract LightGlue features once, shared between LightGlue and Hybrid
    lg_extractor, lg_matcher = lg_models if lg_models else (None, None)
    lg_features = None
    # Extract features once, shared between LightGlue and Hybrid to avoid
    # redundant disk I/O during benchmarking. The extraction time is tracked
    # and added back to each method's reported total for fair comparison
    # (in production, each method would pay this cost independently).
    lg_features = None
    lg_extract_time = 0.0
    if ("lightglue" in methods or "hybrid" in methods) and lg_extractor is not None:
        print("\n  [Shared] Extracting ALIKED features (shared by LightGlue & Hybrid)...")
        lg_features, lg_extract_time = extract_lg_features(
            lg_extractor, annotations, device
        )

    # LightGlue
    if "lightglue" in methods:
        try:
            r = run_lightglue(annotations, labels, device, lg_extractor, lg_matcher,
                              cached_features=lg_features)
            # Add back the shared extraction time for fair reporting
            r["timing"]["feature_extraction_s"] = round(lg_extract_time, 2)
            r["timing"]["total_s"] = round(
                lg_extract_time + r["timing"]["matching_s"], 2
            )
            r["timing"]["avg_query_ms"] = round(
                r["timing"]["total_s"] / n * 1000, 1
            )
            r.pop("score_matrix", None)
            lg_features_from_lg = r.pop("features", None)
            if lg_features is None:
                lg_features = lg_features_from_lg
            results["LightGlue"] = r
            for metric in ["Rank-1", "Rank-5", "Rank-10", "Rank-20"]:
                print(f"    {metric}: {r['results'][metric]:.1f}%")
            print(f"    mAP: {r['mAP']:.1f}%")
        except Exception as e:
            print(f"  [LightGlue] ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Hybrid
    if "hybrid" in methods and miewid_score_matrix is not None:
        try:
            r = run_hybrid(annotations, labels, device, miewid_score_matrix,
                           lg_extractor, lg_matcher,
                           cached_features=lg_features)
            # Add back shared extraction + MiewID time for fair reporting
            # In production, Hybrid must run MiewID + LG extraction + LG matching
            r["timing"]["feature_extraction_s"] = round(lg_extract_time, 2)
            r["timing"]["miewid_s"] = round(miewid_total_time, 2)
            r["timing"]["total_s"] = round(
                miewid_total_time + lg_extract_time + r["timing"]["matching_s"], 2
            )
            r["timing"]["avg_query_ms"] = round(
                r["timing"]["total_s"] / n * 1000, 1
            )
            results["Hybrid"] = r
            for metric in ["Rank-1", "Rank-5", "Rank-10", "Rank-20"]:
                print(f"    {metric}: {r['results'][metric]:.1f}%")
            print(f"    mAP: {r['mAP']:.1f}%")
        except Exception as e:
            print(f"  [Hybrid] ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Clean up shared features and image cache to free memory
    del lg_features
    clear_crop_cache()

    # Print comparison
    if len(results) > 1:
        print_results_table(results, dataset_name)

    return {
        "dataset": dataset_name,
        "n_annotations": n,
        "n_individuals": n_individuals,
        "device": str(device),
        "methods": results,
    }


def main():
    global MAX_ANNOTATIONS, HYBRID_SHORTLIST_K, HYBRID_ALPHA

    parser = argparse.ArgumentParser(description="Benchmark MiewID vs LightGlue vs Hybrid")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()),
                        help="Datasets to benchmark")
    parser.add_argument("--methods", nargs="+", default=["miewid", "lightglue", "hybrid"],
                        choices=["miewid", "lightglue", "hybrid"],
                        help="Methods to benchmark")
    parser.add_argument("--max-annotations", type=int, default=MAX_ANNOTATIONS,
                        help="Max annotations per dataset (subsamples larger ones)")
    parser.add_argument("--shortlist-k", type=int, default=HYBRID_SHORTLIST_K,
                        help="Hybrid: MiewID shortlist size for LightGlue")
    parser.add_argument("--alpha", type=float, default=HYBRID_ALPHA,
                        help="Hybrid: fusion weight (1=pure MiewID, 0=pure LightGlue)")
    args = parser.parse_args()

    MAX_ANNOTATIONS = args.max_annotations
    HYBRID_SHORTLIST_K = args.shortlist_k
    HYBRID_ALPHA = args.alpha

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Datasets: {args.datasets}")
    print(f"Methods: {args.methods}")
    print(f"Max annotations: {MAX_ANNOTATIONS}")
    if "hybrid" in args.methods:
        print(f"Hybrid: shortlist_k={HYBRID_SHORTLIST_K}, alpha={HYBRID_ALPHA}")

    # Load models once
    miewid_models = None
    if "miewid" in args.methods or "hybrid" in args.methods:
        print("\nLoading MiewID v4 multispecies model...")
        miewid_models = load_miewid_model(device)
        print("MiewID v4 loaded.")

    lg_models = None
    if "lightglue" in args.methods or "hybrid" in args.methods:
        print("\nLoading ALIKED + LightGlue models...")
        lg_models = load_lightglue_models(device)
        print("LightGlue models loaded.")

    all_results = {}
    for ds_name in args.datasets:
        ds_config = DATASETS[ds_name]
        result = run_dataset(ds_name, ds_config, device, args.methods,
                             lg_models, miewid_models)
        if result:
            all_results[ds_name] = result

    # Save results (strip score matrices)
    results_path = "/mnt/c/wbia-plugin-hybrid/benchmark_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")

    # Print grand summary
    print(f"\n{'='*70}")
    print(f"  GRAND SUMMARY")
    print(f"{'='*70}")
    for ds_name, ds_result in all_results.items():
        methods = ds_result["methods"]
        n = ds_result["n_annotations"]
        ni = ds_result["n_individuals"]
        print(f"\n  {ds_name} ({n} annots, {ni} individuals):")
        for m_name, m_result in methods.items():
            r1 = m_result["results"].get("Rank-1", 0)
            r5 = m_result["results"].get("Rank-5", 0)
            mAP_val = m_result["mAP"]
            t = m_result["timing"]["total_s"]
            print(f"    {m_name:>10}: Rank-1={r1:5.1f}%  Rank-5={r5:5.1f}%  "
                  f"mAP={mAP_val:5.1f}%  Time={t:.1f}s")


if __name__ == "__main__":
    main()

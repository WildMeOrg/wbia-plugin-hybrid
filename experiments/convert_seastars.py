#!/usr/bin/env python3
"""Convert sea-star directory-based re-ID dataset to COCO format.

Input:  /mnt/c/claude-skills/datasets/sea-star-re-id/{Individual_ID}/{image.jpg}
Output: /mnt/c/claude-skills/datasets/sea-star-re-id/instances.json

Usage:
    python convert_seastars.py
"""
import cv2
import json
import os

INPUT_DIR = "/mnt/c/claude-skills/datasets/sea-star-re-id"
OUTPUT_PATH = os.path.join(INPUT_DIR, "instances.json")


def main():
    images = []
    annotations = []
    img_id = 1
    ann_id = 1

    individuals = sorted(
        d for d in os.listdir(INPUT_DIR)
        if os.path.isdir(os.path.join(INPUT_DIR, d))
    )
    print(f"Found {len(individuals)} individuals")

    for indiv_name in individuals:
        indiv_dir = os.path.join(INPUT_DIR, indiv_name)
        for fname in sorted(os.listdir(indiv_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img_path = os.path.join(indiv_dir, fname)
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: could not read {img_path}")
                continue
            h, w = img.shape[:2]

            rel_path = os.path.join(indiv_name, fname)

            images.append({
                "id": img_id,
                "file_name": rel_path,
                "height": h,
                "width": w,
            })
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": 0,
                "bbox": [0, 0, w, h],
                "area": w * h,
                "iscrowd": 0,
                "name": indiv_name,
                "theta": 0.0,
                "viewpoint": None,
            })
            img_id += 1
            ann_id += 1

    coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{"id": 0, "name": "sea_star"}],
    }

    with open(OUTPUT_PATH, "w") as f:
        json.dump(coco, f, indent=2)

    n_annots = len(annotations)
    n_indiv = len(set(a["name"] for a in annotations))
    print(f"Wrote {n_annots} annotations, {n_indiv} individuals to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

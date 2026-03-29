"""Subsample the SWIM dataset into a balanced binary classification subset."""

import os
import random
import shutil

SEED = 42
RAW_DIR = "data/raw/SWIM_Dataset_1.0.0"
SUBSET_DIR = "data/subset"
POSITIVE_COUNT = 1100
NEGATIVE_COUNT = 400


def main():
    random.seed(SEED)

    pos_src = os.path.join(RAW_DIR, "JPEGImages")
    neg_src = os.path.join(RAW_DIR, "Negative")

    if not os.path.isdir(pos_src):
        raise FileNotFoundError(f"Expected positive images at {pos_src}")
    if not os.path.isdir(neg_src):
        raise FileNotFoundError(f"Expected negative images at {neg_src}")

    pos_images = [f for f in os.listdir(pos_src) if f.lower().endswith((".jpg", ".jpeg"))]
    neg_images = [f for f in os.listdir(neg_src) if f.lower().endswith((".jpg", ".jpeg", ".png"))]

    print(f"Found {len(pos_images)} positive images, {len(neg_images)} negative images")

    pos_sample = random.sample(pos_images, min(POSITIVE_COUNT, len(pos_images)))
    neg_sample = random.sample(neg_images, min(NEGATIVE_COUNT, len(neg_images)))

    wake_dir = os.path.join(SUBSET_DIR, "wake")
    no_wake_dir = os.path.join(SUBSET_DIR, "no_wake")
    os.makedirs(wake_dir, exist_ok=True)
    os.makedirs(no_wake_dir, exist_ok=True)

    for f in pos_sample:
        shutil.copy2(os.path.join(pos_src, f), os.path.join(wake_dir, f))
    print(f"Copied {len(pos_sample)} positive images to {wake_dir}")

    for f in neg_sample:
        shutil.copy2(os.path.join(neg_src, f), os.path.join(no_wake_dir, f))
    print(f"Copied {len(neg_sample)} negative images to {no_wake_dir}")

    # Clean up raw data to reclaim disk space
    shutil.rmtree("data/raw")
    print("Deleted data/raw/ to reclaim disk space")

    # Final counts
    final_wake = len(os.listdir(wake_dir))
    final_no_wake = len(os.listdir(no_wake_dir))
    print(f"\nFinal counts:")
    print(f"  wake:    {final_wake}")
    print(f"  no_wake: {final_no_wake}")
    print(f"  total:   {final_wake + final_no_wake}")


if __name__ == "__main__":
    main()

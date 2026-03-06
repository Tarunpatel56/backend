"""
split_data.py - Arrange & Split Dataset for AgriShield
Merges PlantVillage (color) + Pest datasets into 80/20 train/val split.
"""

import os
import shutil
import random

# ============ CONFIGURATION ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")

# Source datasets
PLANTVILLAGE_DIR = os.path.join(DATA_DIR, "plantvillage dataset", "color")
PEST_DIR = os.path.join(DATA_DIR, "pest")

# Output directory
OUTPUT_DIR = os.path.join(DATA_DIR, "dataset")
TRAIN_DIR = os.path.join(OUTPUT_DIR, "train")
VAL_DIR = os.path.join(OUTPUT_DIR, "val")

# Split ratio
TRAIN_RATIO = 0.80  # 80% train, 20% val

# Random seed for reproducibility
SEED = 42

# Valid image extensions
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


def get_image_files(folder):
    """Get all image files from a folder."""
    files = []
    for f in os.listdir(folder):
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS:
            files.append(os.path.join(folder, f))
    return files


def split_and_copy(class_name, image_files, train_dir, val_dir):
    """Shuffle and split image files into train/val, then copy them."""
    random.shuffle(image_files)
    split_idx = int(len(image_files) * TRAIN_RATIO)
    train_files = image_files[:split_idx]
    val_files = image_files[split_idx:]

    # Create class directories
    train_class_dir = os.path.join(train_dir, class_name)
    val_class_dir = os.path.join(val_dir, class_name)
    os.makedirs(train_class_dir, exist_ok=True)
    os.makedirs(val_class_dir, exist_ok=True)

    # Copy files
    for f in train_files:
        shutil.copy2(f, train_class_dir)
    for f in val_files:
        shutil.copy2(f, val_class_dir)

    return len(train_files), len(val_files)


def process_plantvillage():
    """Process PlantVillage color dataset."""
    print("=" * 60)
    print("Processing PlantVillage Dataset (color)")
    print("=" * 60)

    if not os.path.exists(PLANTVILLAGE_DIR):
        print(f"  [WARNING] PlantVillage directory not found: {PLANTVILLAGE_DIR}")
        return 0, 0, 0

    classes = sorted([
        d for d in os.listdir(PLANTVILLAGE_DIR)
        if os.path.isdir(os.path.join(PLANTVILLAGE_DIR, d))
    ])

    total_train, total_val = 0, 0
    for cls in classes:
        cls_path = os.path.join(PLANTVILLAGE_DIR, cls)
        images = get_image_files(cls_path)
        if len(images) == 0:
            print(f"  [SKIP] {cls}: No images found")
            continue
        n_train, n_val = split_and_copy(cls, images, TRAIN_DIR, VAL_DIR)
        total_train += n_train
        total_val += n_val
        print(f"  {cls}: {len(images)} images -> train={n_train}, val={n_val}")

    print(f"\n  PlantVillage Total: {len(classes)} classes, "
          f"train={total_train}, val={total_val}")
    return len(classes), total_train, total_val


def process_pest():
    """Process Pest dataset (merge train+test, then re-split 80/20)."""
    print("\n" + "=" * 60)
    print("Processing Pest Dataset")
    print("=" * 60)

    if not os.path.exists(PEST_DIR):
        print(f"  [WARNING] Pest directory not found: {PEST_DIR}")
        return 0, 0, 0

    # Collect all pest classes from train and test folders
    pest_train_dir = os.path.join(PEST_DIR, "train")
    pest_test_dir = os.path.join(PEST_DIR, "test")

    # Get unique class names from both train and test
    class_names = set()
    for subdir in [pest_train_dir, pest_test_dir]:
        if os.path.exists(subdir):
            for d in os.listdir(subdir):
                if os.path.isdir(os.path.join(subdir, d)):
                    class_names.add(d)

    classes = sorted(class_names)
    total_train, total_val = 0, 0

    for cls in classes:
        # Merge images from both train and test
        all_images = []
        for subdir in [pest_train_dir, pest_test_dir]:
            cls_path = os.path.join(subdir, cls)
            if os.path.exists(cls_path):
                all_images.extend(get_image_files(cls_path))

        if len(all_images) == 0:
            print(f"  [SKIP] {cls}: No images found")
            continue

        # Add prefix "pest_" to avoid name collision with PlantVillage classes
        output_class_name = f"pest_{cls}"
        n_train, n_val = split_and_copy(output_class_name, all_images, TRAIN_DIR, VAL_DIR)
        total_train += n_train
        total_val += n_val
        print(f"  {output_class_name}: {len(all_images)} images -> train={n_train}, val={n_val}")

    print(f"\n  Pest Total: {len(classes)} classes, "
          f"train={total_train}, val={total_val}")
    return len(classes), total_train, total_val


def main():
    random.seed(SEED)

    print("\n🌾 AgriShield Data Splitter")
    print(f"   Split Ratio: {TRAIN_RATIO:.0%} Train / {1 - TRAIN_RATIO:.0%} Val")
    print(f"   Output: {OUTPUT_DIR}\n")

    # Clean existing output (if any, except README)
    for split_dir in [TRAIN_DIR, VAL_DIR]:
        if os.path.exists(split_dir):
            shutil.rmtree(split_dir)

    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(VAL_DIR, exist_ok=True)

    # Process both datasets
    pv_classes, pv_train, pv_val = process_plantvillage()
    pest_classes, pest_train, pest_val = process_pest()

    # Summary
    total_classes = pv_classes + pest_classes
    total_train = pv_train + pest_train
    total_val = pv_val + pest_val
    total_images = total_train + total_val

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Total Classes : {total_classes}")
    print(f"  Total Images  : {total_images}")
    print(f"  Train Images  : {total_train} ({total_train / total_images * 100:.1f}%)")
    print(f"  Val Images    : {total_val} ({total_val / total_images * 100:.1f}%)")
    print(f"  Train Dir     : {TRAIN_DIR}")
    print(f"  Val Dir       : {VAL_DIR}")
    print("\n✅ Data splitting complete!")


if __name__ == "__main__":
    main()

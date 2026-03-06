"""
train_model.py - Train YOLOv8 Classification Model for AgriShield
Trains on the split dataset (data/dataset/train & data/dataset/val).
"""

import os
from ultralytics import YOLO

# ============ CONFIGURATION ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "dataset")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "models")

# Training parameters
EPOCHS = 25
IMAGE_SIZE = 224
BATCH_SIZE = 32
PRETRAINED_MODEL = "yolov8n-cls.pt"  # Nano classification model (fast + lightweight)


def main():
    print("\n🌾 AgriShield Model Training")
    print("=" * 60)

    # Verify dataset exists
    train_dir = os.path.join(DATA_DIR, "train")
    val_dir = os.path.join(DATA_DIR, "val")

    if not os.path.exists(train_dir):
        print(f"❌ Train directory not found: {train_dir}")
        print("   Please run split_data.py first!")
        return

    if not os.path.exists(val_dir):
        print(f"❌ Val directory not found: {val_dir}")
        print("   Please run split_data.py first!")
        return

    # Count classes
    train_classes = sorted(os.listdir(train_dir))
    val_classes = sorted(os.listdir(val_dir))
    print(f"  Train classes: {len(train_classes)}")
    print(f"  Val classes  : {len(val_classes)}")
    print(f"  Epochs       : {EPOCHS}")
    print(f"  Image Size   : {IMAGE_SIZE}")
    print(f"  Batch Size   : {BATCH_SIZE}")
    print(f"  Model        : {PRETRAINED_MODEL}")
    print("=" * 60)

    # Load pretrained YOLOv8 classification model
    model = YOLO(PRETRAINED_MODEL)

    # Train the model
    results = model.train(
        data=DATA_DIR,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        project=os.path.join(BASE_DIR, "runs"),
        name="agrishield_train",
        exist_ok=True,
        patience=10,       # Early stopping patience
        lr0=0.01,          # Initial learning rate
        lrf=0.001,         # Final learning rate
        workers=4,
        verbose=True,
    )

    # Copy best model to models/ directory
    best_model_path = os.path.join(BASE_DIR, "runs", "agrishield_train", "weights", "best.pt")

    if os.path.exists(best_model_path):
        os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
        dest_path = os.path.join(MODEL_SAVE_DIR, "best.pt")

        import shutil
        shutil.copy2(best_model_path, dest_path)
        print(f"\n✅ Best model saved to: {dest_path}")
    else:
        print("\n⚠️ Best model not found. Check training logs for errors.")

    print("\n🎉 Training complete!")


if __name__ == "__main__":
    main()

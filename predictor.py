# predictor.py - Inference Logic for AgriShield
from ultralytics import YOLO
import os

# Load the trained model
MODEL_PATH = os.path.join("models", "best.pt")
model = YOLO(MODEL_PATH)


def predict_image(image_path: str) -> dict:
    """
    Run inference on the given image and return prediction results.

    Args:
        image_path: Path to the uploaded image file.

    Returns:
        Dictionary containing predicted class, confidence, and details.
    """
    results = model.predict(source=image_path, conf=0.25)

    if results and len(results) > 0:
        result = results[0]

        # Classification result
        if hasattr(result, "probs") and result.probs is not None:
            probs = result.probs
            top1_index = probs.top1
            top1_conf = float(probs.top1conf)
            class_name = result.names[top1_index]

            return {
                "success": True,
                "prediction": class_name,
                "confidence": round(top1_conf * 100, 2),
                "message": f"Detected: {class_name} ({round(top1_conf * 100, 2)}%)"
            }

        # Detection result (if using detection model)
        elif hasattr(result, "boxes") and result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes
            predictions = []
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                class_name = result.names[cls_id]
                predictions.append({
                    "class": class_name,
                    "confidence": round(conf * 100, 2)
                })

            return {
                "success": True,
                "predictions": predictions,
                "message": f"Detected {len(predictions)} object(s)"
            }

    return {
        "success": False,
        "prediction": None,
        "confidence": 0,
        "message": "No prediction could be made."
    }

import tensorflow as tf
import numpy as np
import cv2
import os
import io
import base64

from PIL import Image
from PIL.ExifTags import TAGS

from inference.gradcam import generate_gradcam, overlay_heatmap
from inference.azure_vision import analyze_with_azure


# =================================================
# MODEL LOADING (ONCE)
# =================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "image_model.h5")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

model = tf.keras.models.load_model(MODEL_PATH, compile=False)

# 🔴 CRITICAL: Force build to avoid Sequential input issues
_ = model(tf.zeros((1, 224, 224, 3)))


# =================================================
# IMAGE PREPROCESSING
# =================================================
def preprocess_image(image_bytes):
    img = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(img, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Invalid image")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    return img


# =================================================
# EXIF EXTRACTION
# =================================================
def extract_exif(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes))
        raw = img._getexif()

        if not raw:
            return {}

        exif = {}
        for tag, value in raw.items():
            exif[TAGS.get(tag, tag)] = str(value)

        return exif

    except Exception:
        return {}


def analyze_exif(exif):
    return {
        "camera_detected": any(k in exif for k in ["Make", "Model"]),
        "software": exif.get("Software")
    }


# =================================================
# C2PA HEURISTIC CHECK
# =================================================
def check_c2pa(image_bytes):
    markers = [b"c2pa", b"contentcredentials"]
    data = image_bytes.lower()
    return any(m in data for m in markers)


# =================================================
# EVIDENCE FUSION
# =================================================
def fuse_evidence(prob, exif_info, c2pa_present):

    if prob >= 0.85:
        return "AI-generated (high confidence)", "high"

    if c2pa_present:
        return "AI-generated (provenance metadata detected)", "high"

    if prob >= 0.55:
        return "AI-generated (moderate confidence)", "medium"

    if exif_info["camera_detected"] and prob < 0.40:
        return "Likely real image", "low"

    return "AI suspected / Inconclusive", "low"


# =================================================
# MAIN IMAGE INFERENCE (USED BY FLASK)
# =================================================
def predict_image(image_bytes, explain=False):

    # -------------------------------------------------
    # Visual model inference
    # -------------------------------------------------
    img_tensor = preprocess_image(image_bytes)
    prob = float(model.predict(img_tensor, verbose=0)[0][0])

    # -------------------------------------------------
    # Metadata analysis
    # -------------------------------------------------
    exif = extract_exif(image_bytes)
    exif_info = analyze_exif(exif)
    c2pa_present = check_c2pa(image_bytes)

    # -------------------------------------------------
    # Azure Vision (secondary signal)
    # -------------------------------------------------
    azure = analyze_with_azure(image_bytes)

    # -------------------------------------------------
    # Evidence fusion
    # -------------------------------------------------
    label, confidence = fuse_evidence(prob, exif_info, c2pa_present)

    # -------------------------------------------------
    # Explanation (human-readable)
    # -------------------------------------------------
    explanation = []

    if prob > 0.6:
        explanation.append("Visual patterns resemble AI-generated imagery")

    if not exif_info["camera_detected"]:
        explanation.append("No camera metadata detected")

    if c2pa_present:
        explanation.append("C2PA provenance metadata detected")

    if azure.get("caption"):
        explanation.append(f"Azure Vision: {azure['caption']}")

    if not explanation:
        explanation.append("No strong AI indicators detected")

    # -------------------------------------------------
    # Grad-CAM (optional)
    # -------------------------------------------------
    gradcam_b64 = None

    if explain:
        heatmap = generate_gradcam(model, img_tensor)

        original = cv2.imdecode(
            np.frombuffer(image_bytes, np.uint8),
            cv2.IMREAD_COLOR
        )
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)

        overlay = overlay_heatmap(heatmap, original)

        _, buffer = cv2.imencode(".jpg", overlay)
        gradcam_b64 = base64.b64encode(buffer).decode()

    # -------------------------------------------------
    # Final response
    # -------------------------------------------------
    return {
        "success": True,
        "label": label,
        "ai_probability": round(prob, 4),
        "confidence_level": confidence,

        # Metadata
        "exif_present": bool(exif),
        "camera_detected": exif_info["camera_detected"],
        "software": exif_info["software"],
        "c2pa_present": c2pa_present,

        # Azure Vision
        "azure_caption": azure.get("caption"),
        "azure_tags": azure.get("tags"),
        "azure_objects": azure.get("objects"),

        # Explainability
        "explanation": " • ".join(explanation),
        "gradcam": gradcam_b64
    }

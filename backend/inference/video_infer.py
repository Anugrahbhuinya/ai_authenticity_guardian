import cv2
import numpy as np
import tempfile
import os
import base64

from inference.image_infer import preprocess_image, model
from inference.gradcam import generate_gradcam, overlay_heatmap


# =================================================
# FRAME EXTRACTION
# =================================================
def extract_frames(video_path, every_n_frames=10):
    """
    Extract frames at a fixed interval.
    Returns list of (frame_index, RGB_frame)
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if idx % every_n_frames == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append((idx, frame_rgb))

        idx += 1

    cap.release()
    return frames


# =================================================
# VIDEO INFERENCE (FRAME-WISE + GRAD-CAM)
# =================================================
def predict_video(video_bytes):
    """
    Video analysis using:
    - frame-wise image model inference
    - temporal probability variance
    - Grad-CAM on suspicious frames
    """

    tmp_path = None

    try:
        # -------------------------------------------------
        # Save video temporarily (auto-cleaned later)
        # -------------------------------------------------
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        # -------------------------------------------------
        # Extract frames
        # -------------------------------------------------
        frames = extract_frames(tmp_path, every_n_frames=10)

        if not frames:
            return {
                "success": False,
                "error": "No frames extracted from video"
            }

        frame_scores = []

        # -------------------------------------------------
        # Frame-wise prediction
        # -------------------------------------------------
        for idx, frame in frames:
            try:
                _, buf = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                img_tensor = preprocess_image(buf.tobytes())
                prob = float(model.predict(img_tensor, verbose=0)[0][0])
                frame_scores.append({
                    "index": idx,
                    "prob": prob,
                    "frame": frame
                })
            except Exception:
                continue

        if not frame_scores:
            return {
                "success": False,
                "error": "Frame analysis failed"
            }

        probs = np.array([f["prob"] for f in frame_scores])

        mean_prob = float(probs.mean())
        variance = float(probs.std())

        # -------------------------------------------------
        # Select important frames (for Grad-CAM)
        # -------------------------------------------------
        important_frames = [
            f for f in frame_scores if f["prob"] > 0.6
        ][:5]  # cap to 5 frames max

        explainable_frames = []

        for f in important_frames:
            try:
                img_tensor = preprocess_image(
                    cv2.imencode(".jpg", cv2.cvtColor(f["frame"], cv2.COLOR_RGB2BGR))[1].tobytes()
                )

                heatmap = generate_gradcam(model, img_tensor)
                overlay = overlay_heatmap(heatmap, f["frame"])

                _, buf = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                b64 = base64.b64encode(buf).decode()

                explainable_frames.append({
                    "frame_index": f["index"],
                    "ai_probability": round(f["prob"], 4),
                    "gradcam": b64
                })
            except Exception:
                continue

        # -------------------------------------------------
        # Temporal verdict logic
        # -------------------------------------------------
        if mean_prob > 0.75:
            verdict = "AI-generated video"
            confidence = "high"
        elif mean_prob > 0.45 or variance > 0.35:
            verdict = "Suspicious / manipulated video"
            confidence = "medium"
        else:
            verdict = "Likely real video"
            confidence = "low"

        # -------------------------------------------------
        # Final response
        # -------------------------------------------------
        return {
            "success": True,
            "verdict": verdict,
            "confidence_level": confidence,
            "mean_ai_probability": round(mean_prob, 4),
            "temporal_variance": round(variance, 4),
            "frames_analyzed": len(frame_scores),
            "explainable_frames": explainable_frames
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

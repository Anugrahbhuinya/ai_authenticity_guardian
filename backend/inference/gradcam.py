import tensorflow as tf
import numpy as np
import cv2


# =================================================
# GRAD-CAM (SEQUENTIAL + TRANSFER LEARNING SAFE)
# =================================================
def generate_gradcam(model, img_tensor):
    """
    Generates Grad-CAM heatmap for a Sequential model
    with a CNN backbone (e.g., EfficientNet).

    Args:
        model: tf.keras.Model (Sequential)
        img_tensor: preprocessed image tensor (1, H, W, 3)

    Returns:
        heatmap: numpy array (H, W) normalized [0,1]
    """

    # -------------------------------------------------
    # 1. Extract CNN backbone (EfficientNet, etc.)
    # -------------------------------------------------
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        raise RuntimeError("CNN backbone not found in model")

    # -------------------------------------------------
    # 2. Find last Conv2D layer inside backbone
    # -------------------------------------------------
    last_conv = None
    for layer in reversed(base_model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer
            break

    if last_conv is None:
        raise RuntimeError("No Conv2D layer found for Grad-CAM")

    # -------------------------------------------------
    # 3. Rebuild classifier head manually
    #    (MUST match training architecture)
    # -------------------------------------------------
    x = last_conv.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    # -------------------------------------------------
    # 4. Build Grad-CAM model (single graph only)
    # -------------------------------------------------
    grad_model = tf.keras.models.Model(
        inputs=base_model.input,
        outputs=[last_conv.output, x]
    )

    # -------------------------------------------------
    # 5. Compute gradients
    # -------------------------------------------------
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_tensor)
        loss = preds[:, 0]  # binary classifier output

    grads = tape.gradient(loss, conv_out)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_out = conv_out[0]

    heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)

    # Normalize
    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()


# =================================================
# HEATMAP OVERLAY
# =================================================
def overlay_heatmap(heatmap, original_rgb, alpha=0.4):
    """
    Overlays Grad-CAM heatmap on original image.

    Args:
        heatmap: (H, W) numpy array
        original_rgb: original image in RGB
        alpha: heatmap transparency

    Returns:
        overlay image (RGB)
    """

    heatmap = cv2.resize(
        heatmap,
        (original_rgb.shape[1], original_rgb.shape[0])
    )

    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(
        original_rgb, 1 - alpha,
        heatmap, alpha,
        0
    )

    return overlay

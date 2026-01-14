import tensorflow as tf
import os

MODEL_PATH = os.path.join("models", "new_image_model.h5")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found at {MODEL_PATH}")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

print("MODEL LOADED SUCCESSFULLY")


import tensorflow as tf
import numpy as np
import json
import sys

from pathlib import Path
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "plant_disease_model.keras"
CLASS_PATH = MODEL_DIR / "class_names.json"

IMG_SIZE = (128, 128)

def load_prediction_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found!")

    model = tf.keras.models.load_model(MODEL_PATH)

    with open(CLASS_PATH, "r") as file:
        class_names = json.load(file)

    return model, class_names

def format_label(label):

    parts = label.split("___")

    plant = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ") if len(parts) > 1 else "Unknown"

    return plant, disease

def predict_disease(image_path):

    model, class_names = load_prediction_model()

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError("Image not found!")

    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMG_SIZE)

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)

    # Model handles normalization internally
    predictions = model.predict(image_array, verbose=0)[0]

    top_indices = np.argsort(predictions)[::-1][:3]

    print("\n===== PLANT DISEASE PREDICTION =====")

    print("Image:", image_path.name)

    for rank, index in enumerate(top_indices, start=1):

        label = class_names[index]
        plant, disease = format_label(label)

        confidence = float(predictions[index]) * 100

        print(f"\n{rank}. {plant}")
        print("Condition:", disease)
        print(f"Confidence: {confidence:.2f}%")

    print("\nPrediction completed!")

if __name__ == "__main__":

    if len(sys.argv) < 2:
        print("Usage: python src/predict.py samples/image.jpg")
    else:
        predict_disease(sys.argv[1])

import tensorflow as tf
import numpy as np
import json
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32

# Load trained model
model = tf.keras.models.load_model(
    MODEL_DIR / "tomato_disease_model.keras"
)

# Load class names
with open(MODEL_DIR / "class_names.json", "r") as f:
    class_names = json.load(f)

# Load validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

# Get actual and predicted labels
y_true = np.concatenate([
    labels.numpy() for images, labels in val_ds
])

predictions = model.predict(val_ds)
y_pred = np.argmax(predictions, axis=1)

# Evaluation
print("\n===== MODEL EVALUATION =====")


# Evaluation
print("\n===== MODEL EVALUATION =====")

labels = list(range(len(class_names)))

print("\nClassification Report:\n")
print(classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=class_names,
    zero_division=0
))

print("\nConfusion Matrix:\n")
print(confusion_matrix(
    y_true,
    y_pred,
    labels=labels
))


# Overall accuracy
loss, accuracy = model.evaluate(val_ds)

print("\nFinal Validation Accuracy:", round(accuracy * 100, 2), "%")

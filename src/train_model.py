import tensorflow as tf
from pathlib import Path
import json

# =====================================
# PROJECT CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (128, 128)
BATCH_SIZE = 16
EPOCHS = 8

SEED = 123

# =====================================
# CHECK DATASET
# =====================================

if not DATA_DIR.exists():
    raise FileNotFoundError("Dataset folder not found!")

class_folders = [
    folder for folder in DATA_DIR.iterdir()
    if folder.is_dir() and not folder.name.startswith(".")
]

if len(class_folders) < 2:
    raise ValueError("At least two class folders are required.")

print("\n===== DATASET INFORMATION =====")
print("Total classes:", len(class_folders))

for folder in sorted(class_folders):
    print("-", folder.name)

# =====================================
# LOAD DATASET
# =====================================

print("\nLoading dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="int"
)

class_names = train_ds.class_names
NUM_CLASSES = len(class_names)

print("\nTotal detected classes:", NUM_CLASSES)

# Save class names
with open(MODEL_DIR / "class_names.json", "w") as file:
    json.dump(class_names, file, indent=4)

# =====================================
# OPTIMIZE DATASET
# =====================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# =====================================
# DATA AUGMENTATION
# =====================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.1),
    tf.keras.layers.RandomZoom(0.1)
])

# =====================================
# LOAD MOBILENETV2
# =====================================

print("\nLoading MobileNetV2...")

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(128, 128, 3),
    include_top=False,
    weights="imagenet"
)

# Freeze pretrained layers
base_model.trainable = False

# =====================================
# BUILD MODEL
# =====================================

inputs = tf.keras.Input(shape=(128, 128, 3))

x = data_augmentation(inputs)

# Normalize pixel values to [-1, 1]
x = tf.keras.layers.Rescaling(
    scale=1./127.5,
    offset=-1
)(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dropout(0.3)(x)

outputs = tf.keras.layers.Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = tf.keras.Model(inputs, outputs)

# =====================================
# COMPILE MODEL
# =====================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# =====================================
# CALLBACKS
# =====================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "plant_disease_model.keras"),
        monitor="val_accuracy",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=2,
        min_lr=0.00001
    )
]

# =====================================
# TRAIN MODEL
# =====================================

print("\n===== STARTING MODEL TRAINING =====")

print("Architecture: MobileNetV2")
print("Classes:", NUM_CLASSES)
print("Epochs:", EPOCHS)

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# =====================================
# SAVE FINAL MODEL
# =====================================

model.save(MODEL_DIR / "plant_disease_model.keras")

print("\n===== TRAINING COMPLETED =====")

print("Total classes:", NUM_CLASSES)

print(
    "Final training accuracy:",
    round(history.history["accuracy"][-1] * 100, 2),
    "%"
)

print(
    "Final validation accuracy:",
    round(history.history["val_accuracy"][-1] * 100, 2),
    "%"
)

print("\nModel saved successfully!")
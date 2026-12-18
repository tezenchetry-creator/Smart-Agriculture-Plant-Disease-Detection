
import cv2
import numpy as np
import csv
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = BASE_DIR / "samples"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Find sample image
image_files = []
for ext in ("*.jpg", "*.jpeg", "*.png"):
    image_files.extend(SAMPLE_DIR.glob(ext))

if not image_files:
    raise FileNotFoundError("No sample image found!")

image_path = image_files[0]

# Load image
image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Unable to load image!")

# Convert color spaces
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Extract color features
features = {}

features["Blue_Mean"] = np.mean(image[:, :, 0])
features["Green_Mean"] = np.mean(image[:, :, 1])
features["Red_Mean"] = np.mean(image[:, :, 2])

features["Hue_Mean"] = np.mean(hsv[:, :, 0])
features["Saturation_Mean"] = np.mean(hsv[:, :, 1])
features["Value_Mean"] = np.mean(hsv[:, :, 2])

# Extract texture features
features["Gray_Mean"] = np.mean(gray)
features["Gray_Std"] = np.std(gray)

# Calculate image entropy
hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
probabilities = hist / hist.sum()
probabilities = probabilities[probabilities > 0]

entropy = -np.sum(probabilities * np.log2(probabilities))
features["Entropy"] = entropy

# Extract edge information
laplacian = cv2.Laplacian(gray, cv2.CV_64F)
features["Laplacian_Variance"] = laplacian.var()

# Save features
csv_path = OUTPUT_DIR / "features.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Feature", "Value"])

    for name, value in features.items():
        writer.writerow([name, value])

print("===== FEATURE EXTRACTION =====")
print("Image:", image_path.name)

for name, value in features.items():
    print(f"{name}: {value:.4f}")

print("\nFeature extraction completed!")
print("Features saved to:", csv_path)

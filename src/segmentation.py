import matplotlib.pyplot as plt
import cv2
import numpy as np
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load image
image_path = BASE_DIR / "samples" / "tomato_leaf.jpeg"
image = cv2.imread(str(image_path))

if image is None:
    raise FileNotFoundError("Leaf image not found!")

# Step 1: Convert BGR to HSV
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Step 2: Define green colour range
lower_green = np.array([25, 30, 30])
upper_green = np.array([95, 255, 255])

# Step 3: Create green mask
mask = cv2.inRange(
    hsv,
    lower_green,
    upper_green
)

# Step 4: Extract green regions

# Step 4: Morphological operations

# Create a 5x5 kernel
kernel = np.ones((5, 5), np.uint8)

# Remove small noise
opening = cv2.morphologyEx(
    mask,
    cv2.MORPH_OPEN,
    kernel
)

# Fill small holes
clean_mask = cv2.morphologyEx(
    opening,
    cv2.MORPH_CLOSE,
    kernel
)

# Step 5: Extract green regions
segmented = cv2.bitwise_and(
    image,
    image,
    mask=clean_mask
)


# Display all results in one organised window

plt.figure(figsize=(15, 9))

# 1. Original image
plt.subplot(2, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

# 2. HSV image
plt.subplot(2, 3, 2)
plt.imshow(cv2.cvtColor(hsv, cv2.COLOR_BGR2RGB))
plt.title("HSV Image")
plt.axis("off")

# 3. Original green mask
plt.subplot(2, 3, 3)
plt.imshow(mask, cmap="gray")
plt.title("Original Green Mask")
plt.axis("off")

# 4. Clean mask
plt.subplot(2, 3, 4)
plt.imshow(clean_mask, cmap="gray")
plt.title("Clean Mask")
plt.axis("off")

# 5. Segmented leaf
plt.subplot(2, 3, 5)
plt.imshow(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB))
plt.title("Segmented Leaf")
plt.axis("off")

plt.tight_layout()
plt.show()


# Save results
output_dir = BASE_DIR / "outputs"

cv2.imwrite(str(output_dir / "hsv_image.jpg"), hsv)
cv2.imwrite(str(output_dir / "green_mask.jpg"), mask)
cv2.imwrite(
    str(output_dir / "clean_mask.jpg"),
    clean_mask
)

cv2.imwrite(
    str(output_dir / "segmented_leaf.jpg"),
    segmented
)
cv2.imwrite(str(output_dir / "segmented_leaf.jpg"), segmented)

print("===== HSV SEGMENTATION =====")
print("HSV conversion completed!")
print("Green mask created!")
print("Segmented image saved!")

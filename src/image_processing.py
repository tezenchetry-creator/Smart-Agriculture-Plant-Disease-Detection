
import cv2
import numpy as np
from pathlib import Path

# Find the main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Location of our sample image
image_path = BASE_DIR / "samples" / "tomato_leaf.jpeg"

# Load the image
image = cv2.imread(str(image_path))

# Check whether image loaded successfully
if image is None:
    print("Error: Image not found!")
    print("Please check samples/tomato_leaf.jpg")
    raise SystemExit

# Display image information
print("===== IMAGE INFORMATION =====")

print("Image dimensions:", image.shape)
print("Image height:", image.shape[0])
print("Image width:", image.shape[1])
print("Number of channels:", image.shape[2])

print("Total pixels:", image.shape[0] * image.shape[1])

print("Data type:", image.dtype)

# Read one pixel's BGR values
pixel = image[100, 100]

print("Pixel value at (100, 100):", pixel)

# Convert BGR to RGB
rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Display the original image
cv2.imshow("Original Tomato Leaf", image)

# Save a copy
output_path = BASE_DIR / "outputs" / "original_leaf.jpg"
cv2.imwrite(str(output_path), image)

print("\nImage saved successfully!")

# =====================================
# EXPERIMENT 2: IMAGE RESIZING
# =====================================

# Resize image to 224 x 224
resized_image = cv2.resize(
    image,
    (224, 224)
)

# Display resized image information
print("\n===== RESIZED IMAGE =====")

print("Original shape:", image.shape)
print("Resized shape:", resized_image.shape)

# Display original and resized images
cv2.imshow("Original Image", image)
cv2.imshow("Resized Image", resized_image)

# Save resized image
cv2.imwrite(
    str(BASE_DIR / "outputs" / "resized_leaf.jpg"),
    resized_image
)

print("Resized image saved successfully!")


# Wait until a key is pressed

# =====================================
# EXPERIMENT 3: NOISE REMOVAL
# =====================================

# Apply Gaussian Blur
gaussian = cv2.GaussianBlur(
    image,
    (5, 5),
    0
)

# Apply Median Blur
median = cv2.medianBlur(
    image,
    5
)

# Display all three images
cv2.imshow("Original Image", image)
cv2.imshow("Gaussian Blur", gaussian)
cv2.imshow("Median Blur", median)

# Save filtered images
cv2.imwrite(
    str(BASE_DIR / "outputs" / "gaussian_leaf.jpg"),
    gaussian
)

cv2.imwrite(
    str(BASE_DIR / "outputs" / "median_leaf.jpg"),
    median
)

print("\n===== NOISE REMOVAL COMPLETED =====")
print("Gaussian Blur:", gaussian.shape)
print("Median Blur:", median.shape)

print("Filtered images saved successfully!")

cv2.waitKey(0)

# Close image window
cv2.destroyAllWindows()

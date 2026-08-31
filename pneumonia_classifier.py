from PIL import Image
import numpy as np
import os

print("================================")
print("MEDICAL IMAGE CLASSIFIER")
print("PNEUMONIA DETECTION DEMO")
print("================================")

image_path = input("Enter X-ray image path: ").strip()

if not os.path.exists(image_path):
    print("\nImage not found!")
    exit()

try:
    # Load X-ray
    image = Image.open(image_path).convert("L")

    print("\nImage loaded successfully!")
    print("Original size:", image.size)

    # Preprocessing
    image = image.resize((150, 150))
    image_array = np.array(image)

    print("Image resized to: 150 x 150")
    print("Grayscale preprocessing completed!")

    # Normalize pixel values
    image_array = image_array / 255.0

    print("Pixel normalization completed!")

    print("\n--------------------------------")
    print("IMAGE PROCESSING COMPLETED")
    print("--------------------------------")

    print("Status: X-ray successfully processed.")
    print("Prediction: Requires a trained pneumonia model.")
    print("Note: This demo does not provide a medical diagnosis.")

except Exception as error:
    print("Error:", error)
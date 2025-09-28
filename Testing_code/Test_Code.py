import os
import numpy as np
from PIL import Image
from tensorflow import keras
import argparse

# Paths to your trained models
BEST_MODEL_PATH = "artifacts_digit/digit_cnn.h5"
FINAL_MODEL_PATH = "artifacts_digit/digit_cnn_final.h5"

# Digits classes
DIGIT_CLASSES = [str(i) for i in range(10)]

def preprocess_image(img_path):
    """Load image, convert to grayscale, resize to 28x28, normalize, add batch & channel dims"""
    img = Image.open(img_path).convert("L")      # Convert to grayscale
    img = img.resize((28,28))                    # Resize to 28x28
    img_array = np.array(img).astype("float32") / 255.0
    img_array = np.expand_dims(img_array, axis=(0,-1))  # Shape: (1,28,28,1)
    return img_array

def predict_digit(model, img_array):
    """Predict digit from preprocessed image"""
    prediction = model.predict(img_array)
    digit = np.argmax(prediction)
    return digit

def main(image_paths):
    # Load both models
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"Best model not found at {BEST_MODEL_PATH}")
        return
    if not os.path.exists(FINAL_MODEL_PATH):
        print(f"Final model not found at {FINAL_MODEL_PATH}")
        return
    
    best_model = keras.models.load_model(BEST_MODEL_PATH)
    final_model = keras.models.load_model(FINAL_MODEL_PATH)

    # Predict for each image
    for img_path in image_paths:
        if not os.path.exists(img_path):
            print(f"Image not found: {img_path}")
            continue
        img_array = preprocess_image(img_path)
        best_digit = predict_digit(best_model, img_array)
        final_digit = predict_digit(final_model, img_array)
        print(f"Image: {img_path} -> Best model: {best_digit}, Final model: {final_digit}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict digits from image(s) using both models")
    parser.add_argument("--images", nargs="+", required=True, help="Path(s) to digit image(s)")
    args = parser.parse_args()
    
    main(args.images)

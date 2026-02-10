import tensorflow as tf
import numpy as np
import sys
import os
from tensorflow.keras.preprocessing import image

# CONFIGURATION
# Adjust this path if your model file name is different inside the Models folder
MODEL_PATH = os.path.expanduser('~/Models/Garbage_classifier_Final.keras')
CLASS_NAMES = ['battery', 'biological', 'cardboard', 'clothes', 'glass', 
               'metal', 'paper', 'plastic', 'shoes', 'trash']

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found at {MODEL_PATH}")
    sys.exit()

# Load Model
print("⏳ Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

def run_prediction(img_path):
    if not os.path.exists(img_path):
        print(f"❌ Image not found: {img_path}")
        return

    # Load and preprocess
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_batch, verbose=0)
    score = preds[0]
    
    predicted_class = CLASS_NAMES[np.argmax(score)]
    confidence = 100 * np.max(score)

    print("\n" + "="*30)
    print(f"FILE: {os.path.basename(img_path)}")
    print(f"RESULT: {predicted_class.upper()}")
    print(f"CONFIDENCE: {confidence:.2f}%")
    print("="*30 + "\n")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 predict.py path/to/image.jpg")
    else:
        run_prediction(sys.argv[1])

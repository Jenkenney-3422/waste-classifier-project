import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
import numpy as np
import sys
import os
from tensorflow.keras.preprocessing import image

# CONFIGURATION
MODEL_PATH = os.path.expanduser('~/Models/Garbage_classifier_Final.keras')
CLASS_NAMES = ['battery', 'biological', 'cardboard', 'clothes', 'glass', 
               'metal', 'paper', 'plastic', 'shoes', 'trash']

# Supported image formats
VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

if not os.path.exists(MODEL_PATH):
    print(f"❌ Model not found at {MODEL_PATH}")
    sys.exit()

print("⏳ Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

def process_and_predict(file_path):
    """Loads an image regardless of jpeg/jpg extension and predicts."""
    try:
        # TensorFlow's load_img doesn't care if it's .jpg or .jpeg
        img = image.load_img(file_path, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_batch = np.expand_dims(img_array, axis=0)

        preds = model.predict(img_batch, verbose=0)
        score = preds[0]
        
        predicted_class = CLASS_NAMES[np.argmax(score)]
        confidence = 100 * np.max(score)

        print(f"✅ {os.path.basename(file_path)} -> {predicted_class.upper()} ({confidence:.2f}%)")
    except Exception as e:
        print(f"⚠️ Could not process {file_path}: {e}")

def run_batch(path):
    # Check if the path is a single file or a folder
    if os.path.isfile(path):
        process_and_predict(path)
    
    elif os.path.isdir(path):
        print(f"📂 Scanning folder: {path}")
        files = [f for f in os.listdir(path) if f.lower().endswith(VALID_EXTENSIONS)]
        
        if not files:
            print("No valid images found in folder.")
            return

        print(f"🔎 Found {len(files)} images. Starting prediction...\n")
        for f in files:
            full_path = os.path.join(path, f)
            process_and_predict(full_path)
    else:
        print(f"❌ Error: {path} is not a valid file or directory.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 predict.py <path_to_image_or_folder>")
    else:
        run_batch(sys.argv[1])

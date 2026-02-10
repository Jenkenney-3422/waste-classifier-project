import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' # Clean terminal
import tensorflow as tf
import numpy as np
import time

# 1. Setup Dummy Data (to simulate an image)
print("📦 Preparing benchmark...")
IMG_SIZE = (224, 224)
dummy_img = np.random.uniform(0, 255, (1, 224, 224, 3)).astype(np.float32)
MODEL_PATH = os.path.expanduser('~/Models/Garbage_classifier_Final.keras')

# Load Model
model = tf.keras.models.load_model(MODEL_PATH)
iterations = 100

def run_test(device_name):
    with tf.device(device_name):
        # Warm up (to initialize the hardware)
        model.predict(dummy_img, verbose=0)
        
        start_time = time.time()
        for _ in range(iterations):
            model.predict(dummy_img, verbose=0)
        end_time = time.time()
        
    return end_time - start_time

print(f"🚀 Running benchmark ({iterations} predictions per device)...")

# Test CPU
print("🐌 Testing CPU...")
cpu_time = run_test('/CPU:0')
print(f"CPU Total Time: {cpu_time:.2f} seconds")

# Test GPU
print("⚡ Testing GPU...")
gpu_time = run_test('/GPU:0')
print(f"GPU Total Time: {gpu_time:.2f} seconds")

# Results
improvement = (cpu_time / gpu_time)
print("\n" + "="*30)
print(f"GPU is {improvement:.2f}x FASTER than CPU")
print("="*30)

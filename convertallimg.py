import cv2
import numpy as np
import os
from tqdm import tqdm # Optional: for a progress bar

# --- PATHS ---
SOURCE_DIR = '/mnt/c/MYproj/Data/Newdataset/plastic'
OUTPUT_DIR = '/mnt/c/MYproj/Data/Processed'
IMG_SIZE = (128, 128)

def process_all_images():
    # 1. Create Output directory if it doesn't exist
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 2. Get list of all images in the plastic folder
    valid_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    image_files = [f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(valid_exts)]
    
    if not image_files:
        print(f"❌ No images found in {SOURCE_DIR}")
        return

    print(f"🚀 Found {len(image_files)} images. Starting 4-Phase Conversion...")

    # 3. Loop through every image
    for filename in image_files:
        img_path = os.path.join(SOURCE_DIR, filename)
        
        # Load
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ Skipping {filename}: Could not read file.")
            continue
            
        # Resize to model dimensions
        img = cv2.resize(img, IMG_SIZE)

        # --- 4-PHASE CONVERSION ENGINE ---
        # Phase 1: Grayscale (Luminance)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Phase 2: Contrast Enhancement (Object Isolation)
        enhanced_gray = cv2.equalizeHist(gray)
        
        # Phase 3 & 4: 4-Level Quantization (Reflection Isolation)
        # This maps light intensity into 4 specific buckets: 0, 85, 170, 255
        quantized = np.zeros_like(enhanced_gray)
        quantized[enhanced_gray < 64] = 0
        quantized[(enhanced_gray >= 64) & (enhanced_gray < 128)] = 85
        quantized[(enhanced_gray >= 128) & (enhanced_gray < 192)] = 170
        quantized[enhanced_gray >= 192] = 255

        # 4. Save to Output Directory
        save_path = os.path.join(OUTPUT_DIR, f"4PHASE_{filename}")
        cv2.imwrite(save_path, quantized)

    print(f"\n✅ Success! All {len(image_files)} images converted.")
    print(f"📂 Processed images are ready at: {OUTPUT_DIR}")

if __name__ == "__main__":
    process_all_images()

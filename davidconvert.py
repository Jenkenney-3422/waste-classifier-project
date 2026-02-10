import cv2
import numpy as np
import os

# --- PATHS ---
SOURCE_DIR = '/mnt/c/MYproj/Data/Newdataset/plastic'
OUTPUT_DIR = '/mnt/c/MYproj/Data/Processed' # Separate folder to avoid confusion
IMG_SIZE = (128, 128)

def process_for_david_model():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    valid_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG')
    image_files = [f for f in os.listdir(SOURCE_DIR) if f.lower().endswith(valid_exts)]
    
    if not image_files:
        print(f"❌ No images found in {SOURCE_DIR}")
        return

    print(f"🚀 Found {len(image_files)} images. Preparing for David's Model...")

    for filename in image_files:
        img_path = os.path.join(SOURCE_DIR, filename)
        
        # 1. Load in COLOR (David's model needs 3 channels: R, G, B)
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        # 2. Convert BGR to RGB (OpenCV loads in BGR, but most models expect RGB)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 3. Resize to 128x128
        # We use INTER_CUBIC for smoother downscaling of high-res phone photos
        img_resized = cv2.resize(img_rgb, IMG_SIZE, interpolation=cv2.INTER_CUBIC)

        # 4. Save to Output Directory
        # We save as standard JPG, but the prediction script will handle the /255.0 scaling
        save_path = os.path.join(OUTPUT_DIR, f"DAVID_{filename}")
        
        # Convert back to BGR just for saving with OpenCV
        cv2.imwrite(save_path, cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR))

    print(f"\n✅ Success! Prepared {len(image_files)} images in: {OUTPUT_DIR}")

if __name__ == "__main__":
    process_for_david_model()

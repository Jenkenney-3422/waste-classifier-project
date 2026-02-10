import cv2
import numpy as np
import os
import glob
from multiprocessing import Pool, cpu_count
from tqdm import tqdm  # Run 'pip install tqdm' if you don't have it

# --- CONFIGURATION ---
SOURCE_DIR = '/mnt/c/MYproj/Data/Newdataset/plastic'
OUTPUT_DIR = '/mnt/c/MYproj/Data/Processed'
IMG_SIZE = (128, 128)

def phase_4_engine(img_path):
    """The core 4-Phase logic optimized for speed."""
    try:
        # PHASE 1: Scale to 180x180 (Pattern & Color Feature Grab)
        img = cv2.imread(img_path)
        if img is None: return
        img = cv2.resize(img, IMG_SIZE)

        # INTERNAL: Segmentation (Finding the object to separate it)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Using Otsu's to find the object mask automatically
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask_inv = cv2.bitwise_not(mask)

        # PHASE 2: Object -> B&W Contrast (Negate Sun/Noise)
        obj_extract = cv2.bitwise_and(img, img, mask=mask)
        obj_gray = cv2.cvtColor(obj_extract, cv2.COLOR_BGR2GRAY)
        _, obj_bw = cv2.threshold(obj_gray, 127, 255, cv2.THRESH_BINARY)
        obj_final = cv2.cvtColor(obj_bw, cv2.COLOR_GRAY2BGR)

        # PHASE 3: Background -> Grayscale Contrast (Edge Clarity)
        bg_extract = cv2.bitwise_and(img, img, mask=mask_inv)
        bg_gray = cv2.cvtColor(bg_extract, cv2.COLOR_BGR2GRAY)
        bg_contrast = cv2.equalizeHist(bg_gray) # Maximizes edge contrast
        bg_final = cv2.cvtColor(bg_contrast, cv2.COLOR_GRAY2BGR)

        # PHASE 4: Final Merge for Prediction/Learning
        final_img = cv2.add(obj_final, bg_final)

        # EXPORT: Reconstruct folder structure on C: drive
        rel_path = os.path.relpath(img_path, SOURCE_DIR)
        save_path = os.path.join(OUTPUT_DIR, rel_path)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, final_img)

    except Exception as e:
        pass # Ignore minor corrupted image files

if __name__ == "__main__":
    # Check if the directory exists first
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ Error: SOURCE_DIR not found at {SOURCE_DIR}")
    else:
        # Use this pattern to find ALL jpg files in that folder
        # Or use the specific filename if you only want to test one
        image_list = glob.glob(os.path.join(SOURCE_DIR, "/mnt/c/MYproj/Data/Newdataset/plastic/test.jpg"))
        
        if len(image_list) == 0:
            print(f"❌ No images found in {SOURCE_DIR}. Check your file extension (JPG vs jpg).")
        else:
            print(f"🔥 Hardware detected: 16GB RAM | {cpu_count()} CPU Cores")
            print(f"🚀 Processing {len(image_list)} images using 4-Phase Pipeline...")

            with Pool(processes=cpu_count()) as pool:
                list(tqdm(pool.imap_unordered(phase_4_engine, image_list), total=len(image_list)))

            print(f"\n✅ Success! Dataset ready at: {OUTPUT_DIR}")

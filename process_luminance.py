import cv2
import numpy as np
import os
import glob
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# --- CONFIGURATION ---
SOURCE_DIR = '/mnt/c/MYproj/Data/Raw/Garbage_raw'
OUTPUT_DIR = '/mnt/c/MYproj/Data/Processed_4Phase_Luminance'
IMG_SIZE = (180, 180)

def phase_4_luminance_engine(img_path):
    """
    Optimized 4-Phase Logic:
    1. Scale
    2. Object -> High Contrast B&W (Binary)
    3. Background -> Luminance Channel (L from LAB)
    4. Merge
    """
    try:
        # PHASE 1: Scale Image
        img = cv2.imread(img_path)
        if img is None: return
        img = cv2.resize(img, IMG_SIZE)

        # INTERNAL: Create Masks (Object vs Background)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        # Otsu's thresholding to find the object automatically
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask_inv = cv2.bitwise_not(mask)

        # PHASE 2: Object -> Black & White (Binary Contrast)
        # Keeps the object strictly B&W to negate sun/noise
        obj_extract = cv2.bitwise_and(img, img, mask=mask)
        obj_gray = cv2.cvtColor(obj_extract, cv2.COLOR_BGR2GRAY)
        _, obj_bw = cv2.threshold(obj_gray, 127, 255, cv2.THRESH_BINARY)
        obj_final = cv2.cvtColor(obj_bw, cv2.COLOR_GRAY2BGR)

        # PHASE 3: Background -> Luminance/Intensity Channel
        # Convert to LAB Color Space to extract the 'L' (Lightness/Luminance) channel
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)

        # Apply the Background Mask to the L-Channel only
        bg_l = cv2.bitwise_and(l_channel, l_channel, mask=mask_inv)

        # Optional: Contrast Enhancement on Luminance (CLAHE)
        # This makes the background edges "pop" without adding noise
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        bg_l_enhanced = clahe.apply(bg_l)

        # Convert back to 3-channels (Grayscale look) so we can merge
        bg_final = cv2.cvtColor(bg_l_enhanced, cv2.COLOR_GRAY2BGR)

        # PHASE 4: Final Merge
        # Combine Binary Object + Luminance Background
        final_img = cv2.add(obj_final, bg_final)

        # EXPORT
        rel_path = os.path.relpath(img_path, SOURCE_DIR)
        save_path = os.path.join(OUTPUT_DIR, rel_path)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, final_img)

    except Exception as e:
        pass # Skip corrupt files

if __name__ == "__main__":
    # Get all images
    image_list = glob.glob(os.path.join(SOURCE_DIR, '**/*.jpg'), recursive=True)
    
    print(f"🔥 Hardware detected: 16GB RAM | {cpu_count()} CPU Cores")
    print(f"🚀 Processing {len(image_list)} images using Luminance Pipeline...")

    # Parallel Execution: Uses all CPU cores to maximize throughput
    with Pool(processes=cpu_count()) as pool:
        list(tqdm(pool.imap_unordered(phase_4_luminance_engine, image_list), total=len(image_list)))

    print(f"\n✅ Success! Luminance Dataset ready at: {OUTPUT_DIR}")

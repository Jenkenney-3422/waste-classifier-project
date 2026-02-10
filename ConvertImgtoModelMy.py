import cv2
import numpy as np
import os
from concurrent.futures import ProcessPoolExecutor
import glob

# --- CONFIGURATION ---
SOURCE_DIR = 'C:/MYproj/Data/Raw/NEWDATA'
OUTPUT_DIR = '/mnt/c/MYproj/Data/processed/Processed_PhaseNEW'
IMG_SIZE = (128, 128)
# Use fewer workers if your laptop fans get too loud; 4 is usually safe for an Ideapad
MAX_WORKERS = 4 

def process_single_image(img_path):
    try:
        # PHASE 1: Scale image to descent size (180x180)
        # Helps grab initial patterns and color features
        img = cv2.imread(img_path)
        if img is None: return
        img = cv2.resize(img, IMG_SIZE)

        # SEPARATION STEP: Detect Object vs Background
        # Using Otsu's method to distinguish the object automatically
        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_full, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        mask_inv = cv2.bitwise_not(mask)

        # PHASE 2: Object -> Black and White color contrast
        # Negates sun exposure/noise. Only applied to the masked object.
        obj_area = cv2.bitwise_and(img, img, mask=mask)
        obj_gray = cv2.cvtColor(obj_area, cv2.COLOR_BGR2GRAY)
        # Strict B&W Thresholding for noise negation
        _, obj_bw = cv2.threshold(obj_gray, 127, 255, cv2.THRESH_BINARY)
        obj_final = cv2.cvtColor(obj_bw, cv2.COLOR_GRAY2BGR)

        # PHASE 3: Background -> Grayscale Contrast Conversion
        # Applied only to background (mask_inv) to help edge clarity
        bg_area = cv2.bitwise_and(img, img, mask=mask_inv)
        bg_gray = cv2.cvtColor(bg_area, cv2.COLOR_BGR2GRAY)
        # Increase contrast using Histogram Equalization
        bg_contrast = cv2.equalizeHist(bg_gray)
        bg_final = cv2.cvtColor(bg_contrast, cv2.COLOR_GRAY2BGR)

        # PHASE 4: Final Merged Image for Learning/Prediction
        final_img = cv2.add(obj_final, bg_final)

        # SAVE RESULT
        # Generate the same folder structure in the output directory
        rel_path = os.path.relpath(img_path, SOURCE_DIR)
        save_path = os.path.join(OUTPUT_DIR, rel_path)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, final_img)
        
    except Exception as e:
        print(f"Error processing {img_path}: {e}")

def run_pipeline():
    print(f"🚀 Starting 4-Phase Conversion...")
    image_list = glob.glob(os.path.join(SOURCE_DIR, '**/*.jpg'), recursive=True)
    total_images = len(image_list)
    print(f"Found {total_images} images. Processing on {MAX_WORKERS} CPU cores...")

    # Using ProcessPoolExecutor for high efficiency on multi-core CPUs
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        executor.map(process_single_image, image_list)

    print(f"✅ Finished! Your processed dataset is at: {OUTPUT_DIR}")

if __name__ == "__main__":
    run_pipeline()

import cv2
import numpy as np
import os

# --- PATHS ---
SOURCE_DIR = '/mnt/c/MYproj/Data/Newdataset/plastic'
OUTPUT_DIR = '/mnt/c/MYproj/Data/Processed'
IMG_SIZE = (128, 128) # Matches your model's input

def convert_phone_photo():
    # 1. Find the image (regardless of the name from your phone)
    valid_exts = ('.jpg', '.jpeg', '.png', '.JPG', '.HEIC')
    files = [f for f in os.listdir(SOURCE_DIR) if f.endswith(valid_exts)]
    
    if not files:
        print(f"❌ No phone photo found in {SOURCE_DIR}")
        return

    img_path = os.path.join(SOURCE_DIR, files[0])
    print(f"📸 Processing phone photo: {files[0]}")

    # 2. Load and Initial Resize
    img = cv2.imread(img_path)
    if img is None:
        print("❌ Error: Could not read image.")
        return
    img = cv2.resize(img, IMG_SIZE)

    # --- 4-PHASE CONVERSION LOGIC ---
    
    # PHASE 1: Extract Luminance (Brightness)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # PHASE 2: Isolate Specular Reflections (Sunlight glints)
    # We use a high threshold to find where the sun "bounced" off the plastic
    _, sunlight_glints = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY)
    
    # PHASE 3: Enhance Object Contrast (The 'Texture' Phase)
    # This helps the model see the shape of the plastic bottle/container
    enhanced_gray = cv2.equalizeHist(gray)
    
    # PHASE 4: Final 4-Level Quantization
    # We force the image into 4 specific intensity "bins" 
    # (0=Shadow, 85=Texture, 170=Surface, 255=Reflection)
    quantized = np.zeros_like(enhanced_gray)
    quantized[enhanced_gray < 64] = 0
    quantized[(enhanced_gray >= 64) & (enhanced_gray < 128)] = 85
    quantized[(enhanced_gray >= 128) & (enhanced_gray < 192)] = 170
    quantized[enhanced_gray >= 192] = 255

    # 3. Export to your Processed folder
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    output_path = os.path.join(OUTPUT_DIR, 'PROCESSED_INPUT.jpg')
    cv2.imwrite(output_path, quantized)
    
    print(f"✅ Conversion complete!")
    print(f"🚀 Now run your prediction script on: {output_path}")

if __name__ == "__main__":
    convert_phone_photo()

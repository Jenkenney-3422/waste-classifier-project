import cv2
import numpy as np
import os

def convert_for_my_model(image_path, output_name="NEWTESTIMG.jpg"):
    # 1. Load the image from your phone
    img = cv2.imread("C:/MYproj/Data/Raw/NEWDATA/NEWTESTIMG.jpg")
    
    # 2. Convert to Grayscale
    # This removes color but keeps "shades of gray" (0-255)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 3. Apply Thresholding (The "High Contrast" Step)
    # This turns pixels into ONLY 0 (Black) or 255 (White)
    # cv2.THRESH_OTSU automatically finds the best contrast level
    _, high_contrast = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # 4. Resize to 128x128
    final_img = cv2.resize(high_contrast, (128, 128))
    
    # 5. Save a copy so you can see if it looks right
    cv2.imwrite(output_name, final_img)
    
    # 6. Prepare for Prediction (Add Batch & Channel dimensions)
    # Result shape: (1, 128, 128, 1)
    tensor_ready = final_img.reshape(1, 128, 128, 1) / 255.0
    
    print(f"✅ Success! Image saved as {output_name}")
    return tensor_ready

# To use it:
# my_data = convert_for_my_model("my_phone_photo.jpg")

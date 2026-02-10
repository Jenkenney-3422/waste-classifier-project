import tensorflow as tf
import numpy as np
from PIL import Image

# --- 1. SETTINGS ---
IMG_PATH = "C:/MYproj/Data/Raw/NEWDATA/NEWTESTIMG.jpg"  # Path to your test image
CLASS_NAMES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash'] # Replace with your actual names

# --- 2. LOAD YOUR MODEL (.keras) ---
print("⏳ Loading Your Model...")
your_model = tf.keras.models.load_model('waste_model_2gb_finetuned.keras')

# --- 3. LOAD DAVID'S MODEL (.tflite) ---
print("⏳ Loading David's Model...")
interpreter = tf.lite.Interpreter(model_path="model_mobilenetV2_trash_weights.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# --- 4. PREPROCESS IMAGE ---
# Your model (128x128)
img_y = tf.keras.utils.load_img(IMG_PATH, target_size=(128, 128))
img_y_arr = tf.keras.utils.img_to_array(img_y)
img_y_arr = np.expand_dims(img_y_arr, axis=0) # No /255 because of Rescaling layer

# David's model (Likely 224x224)
h, w = input_details[0]['shape'][1], input_details[0]['shape'][2]
img_d = Image.open(IMG_PATH).resize((w, h))
img_d_arr = np.expand_dims(img_d, axis=0).astype(np.float32)
img_d_arr = (img_d_arr / 127.5) - 1.0 # MobileNet Normalization

# --- 5. RUN PREDICTIONS ---
# Your Prediction
preds_y = your_model.predict(img_y_arr)
# Apply softmax because your model uses 'from_logits=True'
prob_y = tf.nn.softmax(preds_y[0]).numpy()
idx_y = np.argmax(prob_y)

# David's Prediction
interpreter.set_tensor(input_details[0]['index'], img_d_arr)
interpreter.invoke()
prob_d = interpreter.get_tensor(output_details[0]['index'])[0]
idx_d = np.argmax(prob_d)

# --- 6. COMPARE RESULTS ---
print("\n" + "="*40)
print(f"RESULTS FOR: {IMG_PATH}")
print("="*40)
print(f"YOUR MODEL:  {CLASS_NAMES[idx_y]} ({prob_y[idx_y]*100:.2f}%)")
print(f"DAVID MODEL: {CLASS_NAMES[idx_d]} ({prob_d[idx_d]*100:.2f}%)")
print("="*40)

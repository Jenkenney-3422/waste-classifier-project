import tensorflow as tf
import numpy as np
from PIL import Image

# 1. LOAD THE TFLITE MODEL
# This uses the Interpreter, which is different from standard Keras loading
interpreter = tf.lite.Interpreter(model_path="model_mobilenetV2_trash_weights.tflite")
interpreter.allocate_tensors()

# 2. IDENTIFY WHAT THE MODEL EXPECTS
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# MobileNet usually expects 224x224
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]
print(f"📐 David's model requires input size: {128}x{128}")

# 3. PREPROCESS THE IMAGE
# Replace 'test.jpg' with the name of a real image in your folder
img_path = "DAVID_glasst1.jpeg" 
img = Image.open(img_path).resize((width, height))

# Convert to a format the GPU understands
# MobileNetV2 usually wants pixels between -1 and 1
input_data = np.expand_dims(img, axis=0).astype(np.float32)
input_data = (input_data / 127.5) - 1.0 

# 4. RUN INFERENCE
interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()

# 5. SHOW RESULTS
output_data = interpreter.get_tensor(output_details[0]['index'])
results = np.squeeze(output_data)
top_choice = np.argmax(results)

print("-" * 30)
print(f"🎯 Prediction Class Index: {top_choice}")
print(f"📊 Confidence: {results[top_choice] * 100:.2f}%")
print("-" * 30)

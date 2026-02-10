import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Load the model you just saved
model = tf.keras.models.load_model('waste_model_2gb_finetuned.keras')

# Load a new image to test (give it a path to a real image)
img_path = '/mnt/c/MYproj/Data/Processed/4PHASE_glasst2.jpeg'
img = image.load_img(img_path, target_size=(128, 128))
img_array = image.img_to_array(img)
img_array = tf.expand_dims(img_array, 0) # Create a batch

# Predict!
predictions = model.predict(img_array)
score = tf.nn.softmax(predictions[0])

print(f"This image is likely {np.argmax(score)} with a {100 * np.max(score):.2f} percent confidence.")
# 1. Define the class names in alphabetical order
class_names = ['battery', 'biological', 'cardboard', 'clothes', 'glass', 
               'metal', 'paper', 'plastic', 'shoes', 'trash']

# 2. Get the prediction
predictions = model.predict(img_array)
score = tf.nn.softmax(predictions[0])

# 3. Print the name and the confidence
predicted_class = class_names[np.argmax(score)]
confidence = 100 * np.max(score)

print(f"This item is likely '{predicted_class}' with {confidence:.2f}% confidence.")

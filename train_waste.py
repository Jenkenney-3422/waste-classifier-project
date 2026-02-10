import tensorflow as tf
from tensorflow.keras import layers, models

# --- STEP 1: GPU MEMORY GUARD ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU Ready")
    except RuntimeError as e:
        print(e)

# --- STEP 2: DATA AUGMENTATION LAYER ---
# These layers only run during training, not during prediction.
data_augmentation = tf.keras.Sequential([
  layers.RandomFlip("horizontal_and_vertical"),
  layers.RandomRotation(0.2),
  layers.RandomZoom(0.1),
  layers.RandomContrast(0.1),
])

# --- STEP 3: PATHS & LOADING ---
data_dir = "/mnt/c/MYproj/Data/Raw/Garbage_raw"
batch_size = 32 # If you get "OOM" error, change to 16
img_height, img_width = 180, 180

train_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir, validation_split=0.2, subset="training", seed=123,
  image_size=(img_height, img_width), batch_size=batch_size)

val_ds = tf.keras.utils.image_dataset_from_directory(
  data_dir, validation_split=0.2, subset="validation", seed=123,
  image_size=(img_height, img_width), batch_size=batch_size)

# --- STEP 4: ENHANCED MODEL ---
model = models.Sequential([
  # Add the augmentation here at the very beginning
  layers.Input(shape=(img_height, img_width, 3)),
  data_augmentation, 
  
  layers.Rescaling(1./255),
  layers.Conv2D(32, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  layers.Conv2D(64, 3, padding='same', activation='relu'),
  layers.MaxPooling2D(),
  layers.Dropout(0.2), # Helps prevent the 1650 from overheating/overfitting
  layers.Flatten(),
  layers.Dense(128, activation='relu'),
  layers.Dense(10) # Your 10 waste categories
])

model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

# --- STEP 5: TRAIN ---
model.fit(train_ds, validation_data=val_ds, epochs=15)
# --- STEP 6: SAVE MODEL ---
model.save('waste_classifier.keras')

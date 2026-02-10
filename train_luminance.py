import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os

# --- HARDWARE OPTIMIZATION: GPU GUARD ---
# Essential for GTX 1650 4GB to prevent OOM (Out Of Memory) crashes
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU Ready: {len(gpus)} device(s) active")
    except RuntimeError as e:
        print(e)

# --- CONFIGURATION ---
DATASET_PATH = "/mnt/c/MYproj/Data/Processed_4Phase_Luminance"
BATCH_SIZE = 8     # Optimal for GTX 1650. If crash, lower to 16.
IMG_SIZE = (180, 180)
EPOCHS = 10         # Increased to 20 to fully utilize the clean data

# --- STEP 1: LOAD DATASET (80/20 SPLIT) ---
print("🚀 Loading Processed_4Phase_Luminance Dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
print(f"📂 Found Classes: {class_names}")

# --- STEP 2: PIPELINE OPTIMIZATION (RAM BUFFERING) ---
# This is where your 16GB RAM shines. We cache data in RAM so disk I/O is zero.
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# --- STEP 3: MODEL ARCHITECTURE ---
# Included Geometric Augmentation (Flip/Rotate) to help with shapes
# Removed Contrast Augmentation because Phase 4 handled it.
data_augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
    layers.RandomZoom(0.1),
])

model = models.Sequential([
    layers.Input(shape=(180, 180, 3)),
    data_augmentation,
    
    # Normalization (0-255 -> 0-1) is crucial for Neural Networks
    layers.Rescaling(1./255),

    # CNN Block 1
    layers.Conv2D(32, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    # CNN Block 2
    layers.Conv2D(64, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),

    # CNN Block 3
    layers.Conv2D(128, 3, padding='same', activation='relu'),
    layers.MaxPooling2D(),
    
    # Dropout to prevent overfitting on the clean data
    layers.Dropout(0.3), 

    # Dense Layers (The Decision Maker)
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names)) # Output layer
])

# --- STEP 4: COMPILE ---
model.compile(optimizer='adam',
              loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=['accuracy'])

model.summary()

# --- STEP 5: TRAIN WITH SAFETY CALLBACKS ---
# 1. ModelCheckpoint: Saves ONLY the best model (highest validation accuracy)
# 2. EarlyStopping: Stops training if accuracy stops improving for 5 epochs
checkpoint_cb = callbacks.ModelCheckpoint(
    'waste_classifier_luminance.keras', 
    save_best_only=True, 
    monitor='val_accuracy', 
    mode='max',
    verbose=1
)

early_stopping_cb = callbacks.EarlyStopping(
    monitor='val_accuracy', 
    patience=5, 
    restore_best_weights=True
)

print("\n🔥 Starting Training on GTX 1650...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb, early_stopping_cb]
)

print("\n✅ Training Complete. Best model saved as 'waste_classifier_luminance.keras'")

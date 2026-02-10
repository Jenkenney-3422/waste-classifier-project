import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, mixed_precision
import os
import matplotlib.pyplot as plt
from collections import Counter
import gc

# --- CRITICAL: MIXED PRECISION FOR LOW VRAM ---
mixed_precision.set_global_policy('mixed_float16')

# --- HARDWARE OPTIMIZATION (2.2GB VRAM SAFE) ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"✅ GPU Config: {len(gpus)} physical, {len(logical_gpus)} logical")
    except RuntimeError as e:
        print(f"⚠️ GPU Error: {e}")

# --- ULTRA-LOW VRAM CONFIG (2.2GB SAFE) ---
DATASET_PATH = "/mnt/c/MYproj/Data/Processed_4Phase_Luminance"
BATCH_SIZE = 4        # Safe for 2.2GB VRAM
IMG_SIZE = (96, 96)   # Reduced from 128x128 to save ~40% memory
INITIAL_EPOCHS = 15

print(f"🛡️ Low-VRAM Mode: Batch={BATCH_SIZE}, Size={IMG_SIZE}, Mixed Precision=ON")

# --- MEMORY-EFFICIENT DATA LOADING ---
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
num_classes = len(class_names)
print(f"✅ Classes: {class_names} ({num_classes})")

# Class balance check
for images, labels in train_ds.take(1):
    print("📊 Labels:", Counter(labels.numpy().flatten()))

# --- MEMORY EFFICIENT PIPELINE ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)  # Smaller shuffle buffer
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# --- LIGHTWEIGHT MODEL (Optimized for 2.2GB) ---
model = models.Sequential([
    layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
    
    layers.Rescaling(1./255, dtype='float32'),  # Before mixed precision
    
    # Minimal augmentation (memory light)
    layers.RandomFlip("horizontal"),
    
    # Block 1 - Reduced filters
    layers.Conv2D(24, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    
    # Block 2
    layers.Conv2D(48, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2),
    
    # Block 3 - Smaller
    layers.Conv2D(96, 3, padding='same', activation='relu'),
    layers.BatchNormalization(),
    layers.GlobalAveragePooling2D(),
    
    # Head - Compact
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(num_classes, dtype='float32')  # For mixed precision
])

model.summary()  # Verify ~2-3M params

# --- COMPILER ---
optimizer = optimizers.Adam(1e-3)
model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# --- AGGRESSIVE MEMORY CALLBACKS ---
callbacks_list = [
    callbacks.ModelCheckpoint(
        'waste_model_2gb.keras', save_best_only=True, monitor='val_accuracy'
    ),
    callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6)
]

# --- TRAINING WITH MEMORY CLEANUP ---
print("🚀 Starting 2.2GB VRAM Training...")
history = model.fit(
    train_ds, epochs=INITIAL_EPOCHS,
    validation_data=val_ds,
    callbacks=callbacks_list,
    verbose=1
)

# Cleanup
tf.keras.backend.clear_session()
gc.collect()
print("🧹 Memory cleaned")

# --- QUICK PLOT ---
plt.figure(figsize=(10, 3))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='train')
plt.plot(history.history['val_accuracy'], label='val')
plt.legend(); plt.title('Accuracy')

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='val')
plt.legend(); plt.title('Loss')
plt.savefig('2gb_training.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Complete! Model: 'waste_model_2gb.keras' | Plot: '2gb_training.png'")

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os

# --- HARDWARE OPTIMIZATION ---
# This prevents TensorFlow from hogging all 4GB VRAM immediately
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU Memory Growth Enabled")
    except RuntimeError as e:
        print(e)

# --- THE SAFETY CONFIG ---
DATASET_PATH = "/mnt/c/MYproj/Data/Processed_4Phase_Luminance"
BATCH_SIZE = 16       # Optimized for 4GB VRAM
IMG_SIZE = (128, 128) # 50% lighter than 180x180
EPOCHS = 15           
LEARNING_RATE = 0.001 # Standard stable rate for Adam optimizer

# --- DATA LOADING (STREAMING MODE) ---
print("🚀 Loading Dataset at 128x128...")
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

#--- [FIXED] CAPTURE CLASS NAMES HERE BEFORE PREFETCHING ---
class_names = train_ds.class_names
num_classes = len(class_names)
print(f"Found {num_classes} classes :{class_names}")

# Prefetching ONLY  --- CONFIGURE PERFORMANCE ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# --- MODEL ARCHITECTURE ---
model = models.Sequential([
    # Input must match IMG_SIZE
    layers.Input(shape=(128, 128, 3)),
    
    # Simple geometric augmentation for shape learning
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    
    layers.Rescaling(1./255),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Helps prevent overfitting
    layers.Dense(num_classes)
])

# --- COMPILING WITH CUSTOM LEARNING RATE ---
# This is how you manually set the Learning_rate
optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# --- TRAINING CALLBACKS ---
checkpoint = callbacks.ModelCheckpoint(
    'waste_model_safe.keras',
    save_best_only=True,
    monitor='val_accuracy'
)

# Stop early if the model stops improving to save electricity/heat
early_stop = callbacks.EarlyStopping(patience=3, restore_best_weights=True)

# --- RUN TRAINING ---
print(f"\n🔥 Training started. Monitor Task Manager for GPU/RAM usage.")
model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint, early_stop]
)

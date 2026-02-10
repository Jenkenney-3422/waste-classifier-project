import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, mixed_precision
import os
import matplotlib.pyplot as plt
from collections import Counter
import gc

# --- LOAD PRE-TRAINED MODEL FIRST ---
PRETRAINED_MODEL_PATH = 'waste_model_safe.keras'

try:
    print("📂 Loading pre-trained model...")
    pretrained_model = tf.keras.models.load_model(PRETRAINED_MODEL_PATH)
    print("✅ Pre-trained model loaded successfully!")
    print("Model summary:")
    pretrained_model.summary()
    
    # Extract original input shape and num_classes
    ORIGINAL_INPUT_SHAPE = pretrained_model.input_shape[1:]  # e.g., (128,128,3)
    NUM_CLASSES = pretrained_model.output_shape[-1]
    print(f"📏 Original input: {ORIGINAL_INPUT_SHAPE}, Classes: {NUM_CLASSES}")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Falling back to new model creation...")
    pretrained_model = None

# --- CRITICAL: MIXED PRECISION FOR 2.2GB VRAM ---
mixed_precision.set_global_policy('mixed_float16')

# --- HARDWARE OPTIMIZATION ---
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ GPU Memory Growth Enabled")
    except RuntimeError as e:
        print(f"⚠️ GPU Error: {e}")

# --- ULTRA-LOW VRAM CONFIG ---
DATASET_PATH = "/mnt/c/MYproj/Data/Processed_4Phase_Luminance"
BATCH_SIZE = 8
IMG_SIZE = (128, 128)  # Safe size
EPOCHS = 15

print(f"🛡️ Low-VRAM Mode: Batch={BATCH_SIZE}, Size={IMG_SIZE}")

# --- DATA LOADING (Adapt to pre-trained input if available) ---
input_size = ORIGINAL_INPUT_SHAPE if pretrained_model else IMG_SIZE
print(f"📐 Using input size: {input_size}")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(128, 128),
    batch_size=BATCH_SIZE
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(128, 128),
    batch_size=BATCH_SIZE
)

class_names = train_ds.class_names
assert len(class_names) == NUM_CLASSES, f"Classes mismatch: got {len(class_names)}, expected {NUM_CLASSES}"
print(f"✅ Classes match: {class_names}")

# --- MEMORY EFFICIENT PIPELINE ---
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(500).prefetch(AUTOTUNE)
val_ds = val_ds.cache().prefetch(AUTOTUNE)

# --- CONTINUE TRAINING WITH PRE-TRAINED WEIGHTS ---
if pretrained_model:
    # Fine-tune: Freeze early layers, train top
    for layer in pretrained_model.layers[:-3]:  # Freeze all but last 3 layers
        layer.trainable = False
    
    model = pretrained_model
    print("🔄 Fine-tuning pre-trained model (early layers frozen)")
else:
    # Fallback: New lightweight model
    model = models.Sequential([
        layers.Input(shape=(input_size[0], input_size[1], 3)),
        layers.Rescaling(1./255, dtype='float32'),
        layers.Conv2D(24, 3, padding='same', activation='relu'),
        layers.BatchNormalization(), layers.MaxPooling2D(2),
        layers.Conv2D(48, 3, padding='same', activation='relu'),
        layers.BatchNormalization(), layers.MaxPooling2D(2),
        layers.Conv2D(96, 3, padding='same', activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation='relu'), layers.Dropout(0.4),
        layers.Dense(NUM_CLASSES, dtype='float32')
    ])
    print("🆕 Creating new model (pre-trained not found)")

# --- COMPILE FOR FINE-TUNING ---
optimizer = optimizers.Adam(learning_rate=1e-4)  # Lower LR for fine-tuning
model.compile(
    optimizer=optimizer,
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy']
)

# --- CALLBACKS ---
callbacks_list = [
    callbacks.ModelCheckpoint('waste_model_2gb_finetuned.keras', 
                            save_best_only=True, monitor='val_accuracy'),
    callbacks.EarlyStopping(patience=5, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(factor=0.5, patience=2, min_lr=1e-6)
]

# --- TRAIN ---
print("🚀 Starting fine-tuning...")
history = model.fit(train_ds, epochs=EPOCHS, validation_data=val_ds, 
                   callbacks=callbacks_list)

# Cleanup
tf.keras.backend.clear_session()
gc.collect()

# Plot
plt.figure(figsize=(10,3))
plt.subplot(1,2,1); plt.plot(history.history['accuracy'],label='train'); plt.plot(history.history['val_accuracy'],label='val'); plt.legend(); plt.title('Accuracy')
plt.subplot(1,2,2); plt.plot(history.history['loss'],label='train'); plt.plot(history.history['val_loss'],label='val'); plt.legend(); plt.title('Loss')
plt.savefig('finetune_history.png', dpi=150, bbox_inches='tight')
plt.close()

print("✅ Done! Saved: 'waste_model_2gb_finetuned.keras'")
print("Use model.predict() for inference on new images!")

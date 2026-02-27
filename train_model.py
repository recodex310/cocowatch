# train_model.py
# Run this ONCE to train your coconut leaf classifier.
# After it finishes, model.h5 will appear in your project folder.

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE   = 224
BATCH_SIZE = 32
EPOCHS     = 10
TRAIN_DIR  = 'dataset/train'
TEST_DIR   = 'dataset/test'
MODEL_PATH = 'model.h5'

train_gen = ImageDataGenerator(
    rescale=1./255, horizontal_flip=True,
    zoom_range=0.2, rotation_range=20,
    width_shift_range=0.2, height_shift_range=0.2,
)
test_gen = ImageDataGenerator(rescale=1./255)

train_data = train_gen.flow_from_directory(
    TRAIN_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='binary'
)
test_data = test_gen.flow_from_directory(
    TEST_DIR, target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE, class_mode='binary'
)

print("Classes:", train_data.class_indices)

base = MobileNetV2(input_shape=(IMG_SIZE,IMG_SIZE,3), include_top=False, weights='imagenet')
base.trainable = False

x      = base.output
x      = GlobalAveragePooling2D()(x)
x      = Dropout(0.3)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base.input, outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("\n Starting training...\n")
history = model.fit(train_data, epochs=EPOCHS, validation_data=test_data)
model.save(MODEL_PATH)
print(f"\n Model saved as '{MODEL_PATH}'")
print(f"Training accuracy:   {history.history['accuracy'][-1]*100:.1f}%")
print(f"Validation accuracy: {history.history['val_accuracy'][-1]*100:.1f}%")

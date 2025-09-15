import os
import shutil
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

# Original data directories
train_root = "../cats_and_dogs_dataset/archive/train/train"  # contains all training images (cats + dogs)
test_root = "../cats_and_dogs_dataset/archive/test/test"    # contains all test images (cats + dogs)

# New directories for splitting
base_dir = "../cats_and_dogs_dataset/split_data"
train_dir = os.path.join(base_dir, 'train')
val_dir = os.path.join(base_dir, 'val')

# Create train/val subfolders for cats and dogs
for category in ['cats', 'dogs']:
    os.makedirs(os.path.join(train_dir, category), exist_ok=True)
    os.makedirs(os.path.join(val_dir, category), exist_ok=True)

# List all training files
cat_files = [f for f in os.listdir(train_root) if f.startswith("cat")]
dog_files = [f for f in os.listdir(train_root) if f.startswith("dog")]


# Split into train and validation sets (80/20)
cat_train, cat_val = train_test_split(cat_files, test_size=0.2, random_state=123)
dog_train, dog_val = train_test_split(dog_files, test_size=0.2, random_state=123)


# Move files to train/val directories
for f in cat_train:
    shutil.move(os.path.join(train_root, f), os.path.join(train_dir, 'cats', f))
for f in cat_val:
    shutil.move(os.path.join(train_root, f), os.path.join(val_dir, 'cats', f))

for f in dog_train:
    shutil.move(os.path.join(train_root, f), os.path.join(train_dir, 'dogs', f))
for f in dog_val:
    shutil.move(os.path.join(train_root, f), os.path.join(val_dir, 'dogs', f))

print("✅ Training data split into train/val with cats and dogs classified")

# Load datasets
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=(150, 150),
    batch_size=32
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=(150, 150),
    batch_size=32
)

normalization_layer = tf.keras.layers.Rescaling(1./255)

train_ds = train_ds.map(lambda x, y: (normalization_layer(x), tf.one_hot(y, depth=2)))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), tf.one_hot(y, depth=2)))

model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(150, 150, 3)),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(2, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=10
)

test_files = os.listdir(test_root)
test_dir = "../cats_and_dogs_dataset/test_ds"
os.makedirs(test_dir, exist_ok=True)

# Move all test images into a single folder for TensorFlow
for f in test_files:
    shutil.copy(os.path.join(test_root, f), os.path.join(test_dir, f))

test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    labels=None,
    image_size=(150, 150),
    batch_size=32
)

# Normalize test images
test_ds = test_ds.map(lambda x: normalization_layer(x))

# Predict
predictions = model.predict(test_ds)
predicted_labels = np.argmax(predictions, axis=1)

submission = pd.DataFrame({
    "id": [f.split('.')[0] for f in test_files],
    "label": predicted_labels
})

submission.to_csv("../cats_and_dogs_dataset/submission.csv", index=False)
print("Submission file created")

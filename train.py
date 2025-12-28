import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split

# ---------------- CONFIG ----------------
DATA_DIR = "data/dog_emotions"
IMG_SIZE = (160, 160)
BATCH_SIZE = 4
EPOCHS = 4

# Dataset folder → final mood mapping
LABEL_MAP = {
    "happy": "happy",
    "alert": "alert",
    "angry": "alert",
    "frown": "sleepy",
    "relax": "sleepy"
}

FINAL_CLASSES = ["happy", "alert", "sleepy"]
CLASS_TO_INDEX = {c: i for i, c in enumerate(FINAL_CLASSES)}

# ---------------- LOAD DATA ----------------
images = []
labels = []

for folder in os.listdir(DATA_DIR):
    if folder not in LABEL_MAP:
        continue

    folder_path = os.path.join(DATA_DIR, folder)
    final_label = LABEL_MAP[folder]

    for img_name in os.listdir(folder_path):
        try:
            img_path = os.path.join(folder_path, img_name)
            img = tf.keras.preprocessing.image.load_img(
                img_path, target_size=IMG_SIZE
            )
            img = tf.keras.preprocessing.image.img_to_array(img) / 255.0
            images.append(img)
            labels.append(CLASS_TO_INDEX[final_label])
        except:
            pass

X = np.array(images, dtype="float32")
y = tf.keras.utils.to_categorical(labels, num_classes=3)

print("Total images:", len(X))
print("Class distribution:", np.bincount(labels))

# ---------------- TRAIN / VAL SPLIT ----------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=labels
)

# ---------------- MODEL ----------------
base_model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    input_shape=(160, 160, 3)
)
base_model.trainable = False

x = GlobalAveragePooling2D()(base_model.output)
output = Dense(3, activation="softmax")(x)
model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=Adam(learning_rate=0.0003),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ---------------- TRAIN ----------------
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# ---------------- SAVE ----------------
model.save("pet_mood_model.h5")
print("Model saved at:", os.path.abspath("pet_mood_model.h5"))

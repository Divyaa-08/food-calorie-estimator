# Food classifier: small 10-class subset of Food-101, EfficientNetB0 transfer learning.
# In Colab: Runtime > Change runtime type > GPU, then paste this into a cell.
import json
import pathlib

import tensorflow as tf
from tensorflow.keras import layers

IMG_SIZE = 224
BATCH = 32
AUTO = tf.data.AUTOTUNE

# 1. Load data (small ready-made subset of Food-101)
URL = "https://storage.googleapis.com/ztm_tf_course/food_vision/10_food_classes_10_percent.zip"
tf.keras.utils.get_file("food.zip", URL, extract=True, cache_dir=".", cache_subdir="data")
root = next(p for p in pathlib.Path("data").rglob("train")
            if "__MACOSX" not in p.parts).parent

common = dict(image_size=(IMG_SIZE, IMG_SIZE), batch_size=BATCH, label_mode="int")
train_ds = tf.keras.utils.image_dataset_from_directory(
    root / "train", validation_split=0.15, subset="training", seed=42, **common)
val_ds = tf.keras.utils.image_dataset_from_directory(
    root / "train", validation_split=0.15, subset="validation", seed=42, **common)
test_ds = tf.keras.utils.image_dataset_from_directory(
    root / "test", shuffle=False, **common)

CLASSES = train_ds.class_names
print(CLASSES)
train_ds, val_ds, test_ds = [d.prefetch(AUTO) for d in (train_ds, val_ds, test_ds)]


# 2. Build the model
augment = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.1),
])

base = tf.keras.applications.EfficientNetB0(
    include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
base.trainable = False

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augment(inputs)
x = base(x, training=False)  # keeps BatchNorm layers in inference mode
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASSES), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)


def compile_model(lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy",
                 tf.keras.metrics.SparseTopKCategoricalAccuracy(3, name="top3")],
    )


stop = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)

# 3. Train the new output layer
compile_model(1e-3)
model.fit(train_ds, validation_data=val_ds, epochs=8, callbacks=[stop])

# 4. Fine-tune the top 30 layers
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
compile_model(1e-5)
model.fit(train_ds, validation_data=val_ds, epochs=5, callbacks=[stop])

# 5. Test and save
print(model.evaluate(test_ds, return_dict=True))
model.save("food_model.keras")
with open("class_names.json", "w") as f:
    json.dump(CLASSES, f)
print("Saved food_model.keras and class_names.json")
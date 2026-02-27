import tensorflow as tf

# ===== DATASET =====
train = tf.keras.preprocessing.image_dataset_from_directory(
    "data_no_pepper/train",
    image_size=(224,224),
    batch_size=32
)

val = tf.keras.preprocessing.image_dataset_from_directory(
    "data_no_pepper/train",
    image_size=(224,224),
    batch_size=32
)

# ===== PRINT CLASS ORDER (VERY IMPORTANT) =====
class_names = train.class_names
print("\n✅ Class order used during training:")
print(class_names)

# ===== PERFORMANCE BOOST =====
AUTOTUNE = tf.data.AUTOTUNE
train = train.prefetch(AUTOTUNE)
val = val.prefetch(AUTOTUNE)

# ===== FOUNDATION MODEL =====
base = tf.keras.applications.MobileNetV2(
    input_shape=(224,224,3),
    include_top=False,
    weights="imagenet"
)

base.trainable = False

# ===== CLASSIFIER HEAD =====
x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
x = tf.keras.layers.Dropout(0.3)(x)
output = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)

model = tf.keras.Model(base.input, output)

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# ===== TRAIN (IMPORTANT — MORE EPOCHS) =====
history = model.fit(
    train,
    validation_data=val,
    epochs=15
)

# ===== SAVE MODEL =====
model.save("model.h5")

print("\n✅ Model saved successfully")
import json
from pathlib import Path
import seaborn as sb 
import tensorflow as tf
import matplotlib.pyplot as plt 
from tensorflow.keras import layers, models

ROOT_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = ROOT_DIR / "data" / "frames" / "train"
VALIDATION_DIR = ROOT_DIR / "data" / "frames" / "validation"
MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 17
SEED = 42

def plot_performe(history):
    sb.set_theme(style="darkgrid")

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    figure.patch.set_facecolor("#D1D5DB")

    # Accuracy graph
    axes[0].set_facecolor("#E5E7EB")
    axes[0].plot(
        history.history["accuracy"],
        color="#277DF5",
        linewidth=2.5,
        label="Training accuracy",
    )
    axes[0].plot(
        history.history["val_accuracy"],
        color="#224B78",
        linewidth=2.5,
        label="Validation accuracy",
    )
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    # Loss graph
    axes[1].set_facecolor("#E5E7EB")
    axes[1].plot(
        history.history["loss"],
        color="#277DF5",
        linewidth=2.5,
        label="Training loss",
    )
    axes[1].plot(
        history.history["val_loss"],
        color="#224B78",
        linewidth=2.5,
        label="Validation loss",
    )
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

def main():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        seed=SEED,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VALIDATION_DIR,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = train_ds.class_names
    if class_names != val_ds.class_names:
        raise ValueError(
            "Training and validation folders must contain the same room classes."
        )

    print("Classes:", class_names)

    with open(MODEL_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(class_names, f)

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

    data_augmentation = tf.keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
        layers.RandomBrightness(0.1),
    ])

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )

    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(class_names), activation="softmax")(x)

    model = models.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "room_model.keras",
            save_best_only=True,
            monitor="val_accuracy",
            mode="max",
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=4,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )

    plot_performe(history)

    model.save(MODEL_DIR / "room_model.keras")
    print("Model saved to models/room_model.keras")

if __name__ == "__main__":
    main()





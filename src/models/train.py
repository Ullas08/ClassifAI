import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from pathlib import Path

# Import preprocessing pipeline
from src.data.preprocess import load_datasets, build_pipeline

# Paths
MODEL_DIR = Path("artifacts/models")
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Config
IMG_SIZE = (224, 224)
EPOCHS_HEAD = 10
EPOCHS_FINE = 10
LEARNING_RATE = 1e-3
FINE_TUNE_LR = 1e-4

def build_model(num_classes):
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=IMG_SIZE + (3,)
    )

    base_model.trainable = False  # freeze backbone

    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.5)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base_model.input, outputs=outputs)
    return model, base_model


def main():
    # Load & preprocess data
    train_ds_raw, val_ds_raw = load_datasets()

    class_names = train_ds_raw.class_names
    num_classes = len(class_names)

    train_ds, val_ds = build_pipeline(train_ds_raw, val_ds_raw)

    print("Classes:", class_names)

    # Build model
    model, base_model = build_model(num_classes)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    print("🚀 Training classifier head...")
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_HEAD
    )

    # Fine-tuning
    #print("🔓 Fine-tuning top layers of MobileNetV2...")
    #base_model.trainable = True

    #for layer in base_model.layers[:-40]:
    #    layer.trainable = False

    EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
    )


    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=FINE_TUNE_LR),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=2,                 # stop quickly
        min_delta=0.001,             # require real improvement
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath="artifacts/models/garbage_classifier.h5",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]



    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_FINE,
        callbacks=callbacks
    )

    print("✅ Model training complete")
    print(f"📦 Model saved to {MODEL_DIR / 'garbage_classifier.h5'}")


if __name__ == "__main__":
    main()

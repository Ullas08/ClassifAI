"""Dataset loading and MobileNetV2 preprocessing for ClassifAI training.

Supply a directory containing one subdirectory per class via
CLASSIFAI_DATASET_DIR (defaults to data/ relative to the repository root).
The original training dataset is not bundled with this repository.
"""

import os
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
VALIDATION_SPLIT = 0.2


def load_datasets():
    """Return reproducibly split training and validation image datasets."""
    dataset_dir = Path(os.environ.get("CLASSIFAI_DATASET_DIR", "data"))
    missing = [name for name in CLASS_NAMES if not (dataset_dir / name).is_dir()]
    if missing:
        raise FileNotFoundError(
            f"Dataset directory {dataset_dir} is missing class folders: {', '.join(missing)}. "
            "Set CLASSIFAI_DATASET_DIR to a directory with all six classes."
        )
    options = dict(
        directory=str(dataset_dir),
        labels="inferred",
        label_mode="int",
        class_names=CLASS_NAMES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        seed=SEED,
        shuffle=True,
    )
    train = tf.keras.utils.image_dataset_from_directory(subset="training", **options)
    validation = tf.keras.utils.image_dataset_from_directory(subset="validation", **options)
    return train, validation


def build_pipeline(train_ds, val_ds):
    """Normalize images consistently with the inference application."""
    def normalize(images, labels):
        images = preprocess_input(tf.cast(images, tf.float32))
        return images, labels

    def prepare(dataset):
        return dataset.map(normalize, num_parallel_calls=tf.data.AUTOTUNE).prefetch(
            tf.data.AUTOTUNE
        )

    return prepare(train_ds), prepare(val_ds)

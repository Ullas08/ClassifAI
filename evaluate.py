"""Evaluate saved ClassifAI weights on locally supplied labeled images.
Run from the repository root; no training or dataset upload is performed.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

CLASSES = ('cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash')
REALWASTE = ('Cardboard', 'Glass', 'Metal', 'Paper', 'Plastic', 'Miscellaneous Trash')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def collect(root, layout):
    folders = REALWASTE if layout == 'realwaste' else CLASSES
    rows = []
    for label, name in enumerate(folders):
        folder = root / name
        paths = sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if not paths:
            raise ValueError(f'No labeled images in {folder}')
        rows.extend((p, label) for p in paths)
    return rows


def metrics(matrix):
    matrix = np.asarray(matrix, dtype=np.int64)
    if matrix.shape != (6, 6) or matrix.sum() == 0:
        raise ValueError('Expected nonempty 6 × 6 confusion matrix')
    tp = np.diag(matrix).astype(float)
    divide = lambda a, b: np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)
    precision = divide(tp, matrix.sum(axis=0))
    recall = divide(tp, matrix.sum(axis=1))
    f1 = divide(2 * precision * recall, precision + recall)
    return {'n_images': int(matrix.sum()), 'accuracy': float(tp.sum() / matrix.sum()),
            'macro_f1': float(f1.mean()), 'class_order': list(CLASSES),
            'confusion_matrix': matrix.tolist(), 'per_class': {
                name: {'precision': float(precision[i]), 'recall': float(recall[i]),
                       'f1': float(f1[i]), 'support': int(matrix[i].sum())}
                for i, name in enumerate(CLASSES)}}


def evaluate(model, rows, batch_size):
    matrix = np.zeros((6, 6), dtype=np.int64)
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        images = []
        for path, _ in batch:
            with Image.open(path) as img:
                images.append(np.asarray(img.convert('RGB').resize((224, 224)), dtype=np.float32))
        # Same transformation as MobileNetV2 preprocess_input in the app.
        inputs = np.stack(images) / 127.5 - 1.0
        scores = np.asarray(model(inputs, training=False))
        if scores.shape != (len(batch), 6) or not np.isfinite(scores).all():
            raise ValueError('Invalid model output')
        if (scores < 0).any() or (scores > 1).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
            raise ValueError('Model output is not a normalized probability distribution')
        for (_, actual), predicted in zip(batch, scores.argmax(axis=1)):
            matrix[actual, predicted] += 1
    return metrics(matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--layout', choices=('realwaste', 'classifai'), default='realwaste')
    parser.add_argument('--model', type=Path, default=Path('artifacts/models/garbage_classifier.h5'))
    parser.add_argument('--output', type=Path, default=Path('evaluation_results.json'))
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    rows = collect(args.dataset, args.layout)
    import tensorflow as tf
    class LegacyDepthwiseConv2D(tf.keras.layers.DepthwiseConv2D):
        @classmethod
        def from_config(cls, config):
            config = dict(config)
            if config.get('groups') == 1:
                config.pop('groups')
            return super().from_config(config)
    import hashlib
    model = tf.keras.models.load_model(args.model, compile=False,
        custom_objects={'DepthwiseConv2D': LegacyDepthwiseConv2D})
    result = evaluate(model, rows, args.batch_size)
    result.update({'dataset_layout': args.layout, 'dataset_root': args.dataset.name,
        'model_sha256': hashlib.sha256(args.model.read_bytes()).hexdigest(),
        'qualification': 'External benchmark; training dataset provenance is unknown, so training overlap cannot be excluded.'})
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

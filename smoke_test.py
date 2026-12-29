"""Run from the repository root: python smoke_test.py.

Synthetic inputs verify inference mechanics, not classification accuracy.
"""
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from streamlit.testing.v1 import AppTest
from src.inference.app import load_model

def main():
    app = AppTest.from_file("src/inference/app.py", default_timeout=60).run()
    assert not app.exception, str(app.exception)
    print("PASS: Streamlit startup")
    model = load_model()
    rng = np.random.default_rng(42)
    inputs = np.stack([
        np.zeros((224, 224, 3)),
        np.full((224, 224, 3), 127),
        np.full((224, 224, 3), 255),
        rng.integers(0, 256, (224, 224, 3)),
    ]).astype(np.float32)
    scores = model(preprocess_input(inputs), training=False).numpy()
    assert scores.shape == (4, 6)
    assert np.isfinite(scores).all() and (scores >= 0).all() and (scores <= 1).all()
    assert np.allclose(scores.sum(axis=1), 1, atol=1e-5)
    print("PASS: four deterministic synthetic inputs, six finite normalized scores each.")
    print("No labeled images or accuracy evaluation.")

if __name__ == "__main__":
    main()

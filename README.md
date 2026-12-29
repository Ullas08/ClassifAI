# ClassifAI — AI-Powered Garbage Classifier

> Six-class image classification | MobileNetV2 · TensorFlow · Streamlit

**Verified evidence:** application startup and four synthetic inference inputs passed. Independent labeled-test accuracy is not available.

## 1. Problem statement
Manual waste sorting can be confusing, and inaccurate sorting makes recycling more difficult. ClassifAI explores how image classification and environmental education can help users identify common waste categories and understand relevant sustainability concepts.

## 2. Dataset and objective
The application classifies uploaded RGB images into six categories: cardboard, glass, metal, paper, plastic and trash. It uses a MobileNetV2-based model and maps predicted categories to relevant United Nations Sustainable Development Goals (SDGs). The original training dataset and its provenance are not included in this repository; classification quality cannot be inferred from individual confidence scores.

## 3. Methodology
1. Upload a JPG, JPEG or PNG image through the Streamlit interface.
2. Resize the RGB image to 224 × 224 pixels and apply MobileNetV2 input preprocessing.
3. Run the saved classifier and identify the class with the highest predicted score.
4. Display the class, model confidence, associated SDG icons and illustrative environmental impact information.

The training code builds a MobileNetV2 transfer-learning classifier with global average pooling, a dense layer, dropout and a six-class softmax head. The supplied training code keeps the backbone frozen; true fine-tuning is a future improvement.

### Project workflow

```mermaid
flowchart LR
    A["Upload waste image"] --> B["Resize and normalize"]
    B --> C["Saved MobileNetV2 classifier"]
    C --> D["Six class scores"]
    D --> E["Category and confidence"]
    E --> F["SDG and illustrative impact information"]
```

## 4. Technologies
Python, TensorFlow/Keras, MobileNetV2, NumPy, Pillow and Streamlit.

## 5. Implementation and reproducibility

### Run inference locally

```bash
git clone https://github.com/Ullas08/ClassifAI.git
cd ClassifAI
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/inference/app.py
```

The inference application expects `artifacts/models/garbage_classifier.h5` and SDG images under `assets/sdg/`.

### Training from a supplied dataset
The preprocessing module loads an image dataset with a reproducible 80/20 split and the same six-class order and normalization used by inference. Supply your own legally authorized dataset with one subdirectory per class:

```text
data/
  cardboard/
  glass/
  metal/
  paper/
  plastic/
  trash/
```

Set the optional environment variable `CLASSIFAI_DATASET_DIR` to a different dataset location. To train from the repository root, run:

```bash
python -m src.models.train
```

Training writes a model artifact to `artifacts/models/garbage_classifier.h5`. Preserve the existing artifact before retraining if it is needed for comparison. The new preprocessing module has not been executed against the original training dataset in this documentation update.

## 6. Results and environmental interpretation
The [LinkedIn project media](https://www.linkedin.com/in/ullast/details/projects/) shows the application's initial upload interface, rendered locally using compatibility handling for the saved H5 model. It is not a classification test or measured accuracy result.

The application source implements a six-class prediction interface, image upload, confidence display and SDG mapping. No independent held-out test results, confusion matrix, training history or validated accuracy figure are currently documented in this repository. The displayed confidence score is not a measured model accuracy.

| Predicted category | SDGs shown in the app |
| --- | --- |
| Cardboard | 12, 15 |
| Glass | 12, 13 |
| Metal | 7, 12, 13 |
| Paper | 12, 13, 15 |
| Plastic | 6, 12, 14 |
| Trash | 7, 12 |

The environmental impact estimates displayed in the app are illustrative, not project-measured emissions. They should be paired with traceable life-cycle assessment sources before being used for quantitative conclusions.

### Application screenshot

<img src="docs/screenshots/ClassifAI_Application.png" alt="ClassifAI initial image upload interface" width="800">

*Initial upload screen from the locally run application; no classification result is shown.*

### Local functional verification (29 December 2026)
The saved H5 artifact was loaded using a compatibility layer for historical depthwise-convolution configuration and `compile=False`. No model weights were changed.

Run `python smoke_test.py` from the repository root. The Streamlit app startup and saved model loading passed; four deterministic synthetic RGB inputs returned six finite, normalized scores each. Tested with Python 3.12, TensorFlow CPU 2.16.1, Keras 3.16.0, NumPy 1.26.4 and Streamlit 1.60.0.

This is a functional inference smoke test, not classification accuracy. A documented, independently labeled dataset is still needed to measure accuracy, precision, recall and F1.

### External benchmark evaluation (prepared, not run)

A candidate academic benchmark is [RealWaste (UCI)](https://archive.ics.uci.edu/dataset/908/realwaste), Single, Iranmanesh and Raad (2023), DOI: [10.24432/C5SS4G](https://doi.org/10.24432/C5SS4G). The evaluator maps Cardboard, Glass, Metal, Paper, Plastic and Miscellaneous Trash to the app's six classes; the remaining three RealWaste classes are excluded. Dataset source: [authors' repository](https://github.com/sam-single/realwaste). UCI and the authors' repository list different license terms; review both and follow the stricter noncommercial terms for academic testing until clarified. Images are not redistributed here.

Download and extract the dataset locally, then point the evaluator to the directory containing those six source class folders:

```bash
python evaluate.py --dataset /path/to/RealWaste --layout realwaste --output evaluation_results.json
```

The script preserves the saved weights, uses the application input preprocessing, and reports accuracy, per-class precision/recall/F1, macro F1, and a labeled confusion matrix. A local logic test with simulated predictions passed; no real benchmark inference has yet been run. The original model training dataset is undocumented, so train/test overlap cannot be ruled out. Do not describe this as independently measured accuracy until the real benchmark is evaluated and its provenance assessed.

## 7. Limitations and next steps
- Document dataset source, license, class counts, split strategy and model artifact provenance.
- Evaluate on held-out images and report per-class precision, recall, F1, confusion matrix and accuracy.
- Test real-world variability in lighting, backgrounds and mixed-material waste; include an uncertainty or unknown-category option.
- Cite reliable environmental-impact sources and account for differences by material and location.
- Add automated inference tests and a recorded demonstration after successfully running the application.

## 8. Repository structure

| Path | Purpose |
| --- | --- |
| `artifacts/models/` | Trained classifier artifact |
| `assets/sdg/` | SDG icon assets |
| `src/data/preprocess.py` | Dataset loading and image preparation |
| `src/models/train.py` | Model definition and training |
| `src/inference/app.py` | Streamlit inference interface |
| `requirements.txt` | Dependencies |

## 9. References and contribution history

Original collaborative contribution records are preserved in the [archived Git history](https://github.com/Ullas08/ClassifAI/tree/archive/original-history-2026-12-29). The current main branch is a consolidated project snapshot; it should not be interpreted as evidence of sole authorship.
- [MobileNetV2 (Keras documentation)](https://keras.io/api/applications/mobilenet/)
- [United Nations Sustainable Development Goals](https://sdgs.un.org/goals)

License: no explicit license file was identified in this repository. Confirm usage and redistribution rights before reusing code, data or model artifacts.

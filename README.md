# ♻️ ClassifAI - AI-Powered Garbage Classifier

ClassifAI is an intelligent, deep-learning-powered waste classification application designed to identify different types of garbage and raise ecological awareness by displaying their associated carbon footprint and mapping them to the UN's Sustainable Development Goals (SDGs).

---

## 🚀 Features

- **Deep Learning Classifier**: Leverages a pre-trained model built on **MobileNetV2** to classify waste into six classes:
  - `cardboard`
  - `glass`
  - `metal`
  - `paper`
  - `plastic`
  - `trash`
- **Carbon Footprint Insights**: Educates users about the carbon footprint difference between virgin materials and recycled materials for each specific garbage category.
- **SDG Mapping**: Displays relevant United Nations Sustainable Development Goals (SDGs) icons such as:
  - Clean Water & Sanitation (Goal 6)
  - Affordable & Clean Energy (Goal 7)
  - Responsible Consumption & Production (Goal 12)
  - Climate Action (Goal 13)
  - Life Below Water (Goal 14)
  - Life on Land (Goal 15)
- **Stunning UI**: Responsive, fully custom dark-mode theme built in Streamlit.

---

## 📂 Project Structure

```text
Garbage-Classifier/
├── artifacts/
│   └── models/
│       └── garbage_classifier.h5  # Trained classification model
├── assets/
│   └── sdg/                       # United Nations SDG icons
├── src/
│   ├── data/
│   │   └── preprocess.py          # Data preprocessing scripts
│   ├── inference/
│   │   └── app.py                 # Streamlit UI implementation
│   └── models/
│       └── train.py               # Model training script
├── README.md                      # Documentation
├── requirements.txt               # Application dependencies
└── how to run.txt                 # Quickstart guide
```

---

## 🛠️ Installation & Setup

### 1. Prerequisite
Ensure you have Python 3.8+ installed on your system.

### 2. Clone the Repository
```bash
git clone https://github.com/Ullas08/ClassifAI.git
cd ClassifAI
```

### 3. Install Dependencies
It is recommended to use a virtual environment:
```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 4. Run the Streamlit Application
Start the interactive application locally:
```bash
streamlit run src/inference/app.py
```

---

## 📊 SDG & Environmental Impact Reference

| Waste Class | Associated SDGs | Key Ecological Insight |
| :--- | :--- | :--- |
| **Plastic** | SDG 6, 12, 14 | PET bottle production emits ~2.1-3.5 kg CO₂/kg. Recycling saves up to 60% emissions and prevents ocean contamination. |
| **Paper** | SDG 12, 13, 15 | Virgin paper produces ~2.5 kg CO₂/kg. Recycling reduces landfill methane emissions and preserves global forests. |
| **Glass** | SDG 12, 13 | Glass is 100% infinitely recyclable. Recycled glass requires lower melting temperatures, saving energy and carbon. |
| **Metal** | SDG 7, 12, 13 | Virgin aluminum emits ~10-13 kg CO₂/kg. Recycling uses 95% less energy and produces less than 1 kg CO₂/kg. |
| **Cardboard**| SDG 12, 15 | Recycling cardboard reduces deforestation and cuts production carbon footprint in half. |
| **Trash** | SDG 7, 12 | General mixed landfill trash decays to produce methane. Proper sorting is crucial for reducing planetary impact. |

---

## 📝 License
This project is open-source. Feel free to contribute or adapt it for local community recycling projects!
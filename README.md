# 🧬 SAIRA: Skin Analysis & Intelligent Recommendation Agent

> **An end-to-end Deep Learning + Agentic AI system** that analyzes facial skin images and intelligently recommends personalized, conflict-free skincare routines using real products from Sephora.

---

## 🎯 Project Overview

SAIRA combines **computer vision**, **multi-task deep learning**, and **agentic AI** into a unified pipeline that:

1. **Analyzes** a selfie to detect skin concerns and classify skin type
2. **Maps** detected concerns to dermatologically-backed active ingredients
3. **Retrieves** matching products from an 8,000+ Sephora product database
4. **Filters** products through a safety agent that prevents chemical conflicts
5. **Builds** personalized AM/PM skincare routines with explanations

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        SAIRA PIPELINE                               │
│                                                                     │
│  ┌──────────┐   ┌──────────────┐   ┌───────────────┐               │
│  │  Image   │──▶│ Face Detect  │──▶│  CLAHE        │               │
│  │  Upload  │   │ (Haar)       │   │  Enhancement  │               │
│  └──────────┘   └──────────────┘   └───────┬───────┘               │
│                                            │                        │
│                                            ▼                        │
│                        ┌───────────────────────────────┐            │
│                        │      SAIRANet (EfficientNet-B3)│            │
│                        │      Multi-Task CNN            │            │
│                        ├───────────┬──────────┬────────┤            │
│                        │           │          │        │            │
│                        ▼           ▼          ▼        ▼            │
│                    ┌──────┐  ┌────────┐ ┌───────┐ ┌────────┐       │
│                    │ Acne │  │Pigment.│ │Redness│ │Wrinkles│       │
│                    │0.0-1 │  │ 0.0-1  │ │0.0-1  │ │ 0.0-1  │       │
│                    └──┬───┘  └───┬────┘ └──┬────┘ └───┬────┘       │
│                       └──────────┼─────────┘          │            │
│                                  ▼                    │            │
│                    ┌─────────────────────┐            │            │
│                    │ Skin Type Classifier │◀───────────┘            │
│                    │  (5 classes)         │                          │
│                    └─────────┬───────────┘                          │
│                              ▼                                      │
│              ┌───────────────────────────────┐                      │
│              │    Agentic AI Layer            │                      │
│              ├───────────┬───────────────────┤                      │
│              │           │                   │                      │
│              ▼           ▼                   ▼                      │
│         ┌─────────┐ ┌──────────┐    ┌──────────────┐               │
│         │ Safety  │ │ Routine  │    │Explainability│               │
│         │ Agent   │ │ Agent    │    │   Agent      │               │
│         └─────────┘ └──────────┘    └──────────────┘               │
│                              │                                      │
│                              ▼                                      │
│              ┌───────────────────────────────┐                      │
│              │  Personalized AM/PM Routine   │                      │
│              │  with Safety-Checked Products │                      │
│              └───────────────────────────────┘                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Key Features

### 🧠 Multi-Task Deep Learning Model (SAIRANet)
- **Backbone:** EfficientNet-B3 pretrained on ImageNet (12.6M parameters)
- **Transfer Learning:** Frozen early layers + fine-tuned task heads
- **4 Regression Heads:** Predict severity (0.0–1.0) for Acne, Pigmentation, Redness, Wrinkles
- **1 Classification Head:** Predicts skin type (5-class head; the current dataset covers Normal, Oily and Sensitive)
- **Loss Function:** Weighted Multi-Task Focal Loss + CrossEntropy
- **Optimizer:** AdamW with Cosine Annealing LR scheduler

### 🔬 Preprocessing Pipeline
- **Face Detection:** OpenCV Haar Cascades for automatic face cropping
- **CLAHE Enhancement:** Contrast-Limited Adaptive Histogram Equalization
- **Data Augmentation:** Albumentations (RandomFlip, BrightnessContrast, GaussNoise, HueSaturationValue, GridDistortion)

### 💊 Ingredient Knowledge Base
- **153 canonical ingredients** with 413 known names/aliases
- Dermatologically-backed mapping of concerns → active ingredients
- Conflict detection (e.g., Retinol + AHAs, Vitamin C + Niacinamide)

### 🤖 Agentic AI Layer
| Agent | Role |
|-------|------|
| **Safety Agent** | Filters irritants, detects chemical conflicts, enforces skin-type blacklists |
| **Routine Agent** | Structures products into ordered AM/PM steps (Cleanser → Serum → Moisturizer → SPF) |
| **Explainability Agent** | Generates human-readable reasoning for every recommendation |

### 🔍 Product Retrieval Engine
- **Inverted Index** over 7,500+ Sephora products
- Ingredient-based retrieval using Overlap Coefficient scoring
- Sub-second query performance

### 🖥️ Full-Stack Deployment
- **Backend:** FastAPI REST API with automatic pipeline initialization
- **Frontend:** Premium dark-mode Streamlit UI with real-time analysis

---

## 📊 Model Performance

Trained for 5 epochs with transfer learning on 10,146 images (70% / 15% / 15% train/val/test split). All numbers below are on the held-out test set of 1,522 images.

### Skin Type Classification

| Metric | Value |
|--------|-------|
| **Accuracy** | 96.1% |
| **F1 Score (weighted)** | 0.961 |

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| Normal | 0.96 | 0.94 | 0.95 | 545 |
| Oily | 0.97 | 0.97 | 0.97 | 798 |
| Sensitive | 0.93 | 0.98 | 0.96 | 179 |

### Concern Severity Regression (lower is better)

| Concern | MAE | RMSE |
|---------|-----|------|
| Acne | 0.164 | 0.218 |
| Pigmentation | 0.196 | 0.270 |
| Redness | 0.095 | 0.161 |
| Wrinkles | 0.102 | 0.166 |

### Training

| Metric | Value |
|--------|-------|
| Final Train Loss | 0.652 |
| Final Val Loss | 0.223 |

<p align="center">
  <img src="results/training_curves.png" width="45%" />
  <img src="results/confusion_matrix.png" width="45%" />
</p>

---

## 📂 Repository Structure

```text
saira/
├── api/
│   └── main.py                  # FastAPI backend server
├── checkpoints/                 # Put best_model.pth here (not committed, see below)
├── data/
│   ├── processed/               # Generated CSVs (not committed, run prepare_saira.py)
│   └── ingredient_kb.json       # 153-ingredient knowledge base
├── notebooks/
│   ├── 01_eda.ipynb             # Data cleaning & ingredient parsing
│   ├── 02_model_training.ipynb  # Model training + evaluation + confusion matrix
│   └── 03_evaluation.ipynb      # Grad-CAM and advanced metrics
├── results/                     # Training curves, confusion matrix, training history
├── src/
│   ├── agents/                  # Safety, Routine, Recommendation, Explainability agents
│   ├── knowledge/               # KB interface & concern-to-ingredient mapping
│   ├── model/
│   │   ├── backbone.py          # SAIRANet architecture (EfficientNet-B3)
│   │   ├── trainer.py           # Training loop with Focal Loss & AMP
│   │   └── evaluator.py         # Metrics, confusion matrix, Grad-CAM
│   ├── preprocessing/
│   │   ├── face_detector.py     # OpenCV Haar Cascade face detection
│   │   ├── image_pipeline.py    # Dataset, DataLoaders, splits
│   │   └── augmentation.py      # Albumentations pipelines
│   ├── retrieval/
│   │   └── product_retriever.py # Inverted index product search
│   └── pipeline.py              # Master orchestrator class
├── ui/
│   └── app.py                   # Streamlit frontend
├── config.yaml                  # Centralized hyperparameters & paths
├── prepare_saira.py             # Data preparation script
└── requirements.txt             # Python dependencies
```

### 📦 Model Weights & Data

The trained weights (`best_model.pth`, ~70 MB), the image dataset and the processed product CSV are **not included** in this repository because of size limits.

- **Model weights:** available on request, or download here: _link coming soon_. Save as `checkpoints/best_model.pth`.
- **Data:** place the image dataset at `../dataset/` and the Sephora CSV at `../Ingrediants/product_info.csv`, then run `python prepare_saira.py`.

---

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11+
- pip

### 1. Clone and Install
```bash
git clone https://github.com/<your-username>/saira.git
cd saira
python -m venv venv
venv\Scripts\activate        # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

### 2. Prepare Data
```bash
# Ensure dataset is at ../dataset/ and Sephora CSV at ../Ingrediants/product_info.csv
python prepare_saira.py
```

### 3. Get the Model Weights (or train your own)
Download `best_model.pth` (see *Model Weights & Data* above) into `checkpoints/`, or train from scratch:
```bash
# Open Jupyter and run the training notebook
jupyter notebook notebooks/02_model_training.ipynb
```

### 4. Run the Application
```bash
# Terminal 1: Start the backend
uvicorn api.main:app --reload --port 8000

# Terminal 2: Start the frontend
streamlit run ui/app.py
```

Navigate to **http://localhost:8501** to interact with SAIRA!

---

## 🔄 How It Works

```
User uploads selfie → Face Detection → CLAHE Enhancement
                                            ↓
                              SAIRANet Multi-Task Inference
                                            ↓
                    ┌──────────────────────────────────────┐
                    │  Concern Severities + Skin Type      │
                    │  Acne: 0.82, Pigmentation: 0.45      │
                    │  Skin Type: Oily                      │
                    └──────────────────┬───────────────────┘
                                       ↓
                    ConcernMapper → Active Ingredients Needed
                    (Salicylic Acid, Niacinamide, Retinol...)
                                       ↓
                    ProductRetriever → Top 20 matching products
                                       ↓
                    SafetyAgent → Filter conflicts & irritants
                                       ↓
                    RoutineAgent → Build AM/PM routine
                                       ↓
                    ExplainabilityAgent → Add reasoning
                                       ↓
                    ┌──────────────────────────────────────┐
                    │  Personalized Skincare Routine        │
                    │  AM: Cleanser → Serum → Moisturizer   │
                    │  PM: Cleanser → Treatment → Night Cream│
                    └──────────────────────────────────────┘
```

---

## 🧪 Technologies Used

| Category | Technology |
|----------|-----------|
| **Deep Learning** | PyTorch, timm (EfficientNet-B3) |
| **Computer Vision** | OpenCV (Haar Cascades, CLAHE) |
| **Data Augmentation** | Albumentations |
| **Data Science** | Pandas, NumPy, Scikit-learn |
| **Visualization** | Matplotlib, Seaborn |
| **Backend** | FastAPI, Uvicorn |
| **Frontend** | Streamlit |
| **Configuration** | YAML |
| **NLP/Matching** | RapidFuzz (fuzzy ingredient matching) |

---

## 🔮 Future Work

- **Grad-CAM Heatmaps:** Visual explainability showing which facial regions the model focuses on
- **Extended Training:** More epochs with hyperparameter tuning for improved accuracy
- **Mobile Deployment:** ONNX/TFLite export for mobile applications
- **User Feedback Loop:** Collect user ratings to continuously improve recommendations
- **Expanded Dataset:** Include more diverse skin tones and conditions
- **Real-time Video Analysis:** Live webcam skin analysis

---

## 👥 Authors

Built as an end-to-end **Deep Learning & Agentic AI** project showcasing the full ML lifecycle: data preprocessing, model architecture design, training, evaluation, deployment, and user-facing application.

---

*© 2026 Sreehitha Challam. All rights reserved.*

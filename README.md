# CodeAlpha_HandwrittenCharacterRecognition

An end-to-end, modular Handwritten Character & Word Recognition application built for the **CodeAlpha Machine Learning Internship (Task 3: Handwritten Character Recognition)**. The system uses image processing and a PyTorch Convolutional Neural Network (**`HandwrittenCharCNN`**) trained on the **EMNIST Balanced** dataset (47 classes: `0–9`, `A–Z`, and 11 distinct lowercase letters), with connected-component word segmentation and a documented **CRNN** sequence-modeling extension.

---

## 1. Project Overview

Handwritten character recognition requires translating raw pixel strokes across variable pen thicknesses, slants, and backgrounds into clean character predictions. This project delivers:
- Automatic ingestion and orientation correction of the **EMNIST Balanced** benchmark (`112,800` training / `18,800` test images across 47 balanced classes).
- Classical image preprocessing (alpha compositing, auto background inversion, bounding-box cropping, aspect-preserving `20x20 -> 28x28` center-of-mass centering) plus connected-component **word/number segmentation**.
- A lightweight ~170K-parameter **`HandwrittenCharCNN`** classifier trained with Label Smoothing, AdamW, Cosine Annealing LR, and spatial affine augmentations.
- A **`HandwrittenCRNN`** (CNN + Bidirectional GRU + CTC) module in `src/model.py` ready for segmentation-free full word/sentence training.
- An interactive multi-page **Streamlit** web dashboard (`app.py`) with a built-in HTML5 drawing pad, image upload, and one-click EMNIST test samples.

---

## 2. Key Features

- **47-Class Character Coverage:** Recognizes digits (`0–9`), uppercase (`A–Z`), and distinct lowercase letters (`a, b, d, e, f, g, h, n, q, r, t`).
- **Single Character & Word Modes:** Supports both isolated character classification (Top-5 probabilities) and multi-character word/number recognition (`predict_word`).
- **Orientation & Background Normalization:** Automatically fixes NIST's transposed EMNIST format during training and handles both dark-ink-on-white and light-ink-on-dark user images at inference time.
- **CRNN Sequence Extension:** Includes `HandwrittenCRNN` (`(seq_len, batch, num_classes + 1)`) for CTC-based sequence modeling.
- **Automated Testing:** `pytest` suite covering orientation, preprocessing, blank-image rejection, segmentation, CNN/CRNN tensor shapes, training smoke test, and inference.

---

## 3. Technology Stack

- **Language:** Python 3.13
- **Deep Learning:** `torch`, `torchvision`
- **Image Processing:** `pillow`, `scipy`, `numpy`
- **Evaluation & Visualization:** `scikit-learn`, `matplotlib`, `seaborn`
- **Web Interface:** `streamlit`
- **Testing & Exploration:** `pytest`, `jupyter`

---

## 4. Dataset Source & Summary

- **Dataset:** EMNIST Balanced (Extended MNIST)
- **Source URL:** https://www.nist.gov/itl/products-and-services/emnist-dataset
- **Citation:** Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). *EMNIST: Extending MNIST to handwritten letters.* IJCNN 2017.
- **Splits Used:**
  - **Training:** `101,520` images (90% stratified split)
  - **Validation:** `11,280` images (10% stratified split)
  - **Held-Out Test:** `18,800` images (`400` samples per class across 47 classes)

---

## 5. Project Folder Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
│
├── app.py                              # Multi-page Streamlit web dashboard
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── .gitignore                          # Git ignore rules
│
├── data/
│   ├── raw/                            # EMNIST Balanced raw data (downloaded via torchvision)
│   └── processed/                      # Dataset summary JSON & authentic single/word test samples
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb # Class gallery, balance check, and mean pixel intensity EDA
│
├── models/
│   ├── char_cnn.pt                     # Trained PyTorch HandwrittenCharCNN checkpoint
│   └── model_metadata.json             # Saved classes, normalization stats, and training metadata
│
├── src/
│   ├── __init__.py                     # Package initializer
│   ├── dataset.py                      # EMNIST loader, upright orientation fix, DataLoaders, sample builder
│   ├── preprocessing.py                # Grayscale normalization, 28x28 centering, word segmentation
│   ├── model.py                        # HandwrittenCharCNN & HandwrittenCRNN architectures
│   ├── train.py                        # Reproducible training loop, LR scheduling, checkpointing
│   ├── evaluate.py                     # Test evaluation, confusion matrix, training curves, JSON metrics
│   └── predict.py                      # Single-character and multi-character word inference APIs
│
├── reports/
│   ├── figures/                        # Training curves, confusion matrix, per-class accuracy, sample grid
│   └── model_metrics.json              # Full held-out test metrics and training history
│
└── tests/
    ├── __init__.py                     # Test package initializer
    └── test_recognition.py             # Pytest unit and integration tests
```

---

## 6. Installation & How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train & Evaluate the Model
Downloads EMNIST Balanced (if not cached), trains `HandwrittenCharCNN` for 10 epochs, saves `models/char_cnn.pt`, and writes reports under `reports/`:
```bash
python -m src.train
```

### 3. Run Automated Tests
```bash
pytest -v
```

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```

---

## 7. Held-Out Test Evaluation Results

Evaluated on the official **18,800-image EMNIST Balanced test split** (47 classes):

| Metric | Score |
| :--- | :---: |
| **Test Accuracy** | **88.18%** (`0.8818`) |
| **Top-3 Accuracy** | **98.82%** (`0.9882`) |
| **Top-5 Accuracy** | **99.38%** (`0.9938`) |
| **Macro Precision** | `0.8892` |
| **Macro Recall** | `0.8818` |
| **Macro F1-Score** | `0.8789` |

### Evaluation Plots (`reports/figures/`)

![Training Curves](reports/figures/training_curves.png)

![Sample Predictions](reports/figures/sample_predictions.png)

![Per-Class Accuracy](reports/figures/per_class_accuracy.png)

![Normalized Confusion Matrix](reports/figures/confusion_matrix.png)

---

## 8. Limitations & Future Improvements

- **Ambiguous Isolated Glyphs:** Without word context, isolated characters such as `1`/`I`/`l`, `0`/`O`, and `q`/`9` share nearly identical shapes.
- **Connected Cursive Script:** Connected-component segmentation assumes separated characters; overlapping cursive script requires end-to-end training of the included `HandwrittenCRNN` with `nn.CTCLoss` on word-level datasets (e.g., IAM Handwriting Database).
- **Future Work:** Add CTC training pipeline for `HandwrittenCRNN`, beam-search + dictionary language decoding, and live server-side canvas capture.

---

## 9. Author & Internship Information

- **Program:** CodeAlpha Machine Learning Internship
- **Task:** Task 3 — Handwritten Character Recognition
- **Repository:** `CodeAlpha_HandwrittenCharacterRecognition`

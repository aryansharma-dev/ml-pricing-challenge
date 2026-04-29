# 🛒 Smart Product Pricing Challenge — ML Challenge 2025

> **Unstop ML Challenge 2025** | E-Commerce Price Prediction  
> **Team:** AIChampions | **Score (SMAPE):** 54.07 | **Rank:** 2946 / 3000+

---

## 📌 Problem Statement

In e-commerce, determining the optimal price for a product is crucial. Given a product's **catalog content** (title + description + item pack quantity) and **product image**, the goal is to predict the **price** of the product.

- **Dataset:** 75,000 training products + 75,000 test products
- **Evaluation Metric:** SMAPE (Symmetric Mean Absolute Percentage Error)
- **Input:** `catalog_content` (text) + `image_link` (URL)
- **Output:** Predicted `price` (float)

---

## 🧠 Approach

We experimented with two different pipelines:

### ✅ Pipeline 1 — Deep Learning (try.py)
A text-only Neural Network baseline:
- **TF-IDF Vectorization** (5000 features, bigrams, sublinear TF)
- **Dense Neural Network** with BatchNorm + Dropout for regularization
- **Log1p target transformation** to handle price skewness
- **Custom SMAPE metric** implemented in Keras
- Early stopping to prevent overfitting

### ✅ Pipeline 2 — Multimodal ML (solution.ipynb)
A more advanced multimodal pipeline:
- **Text Features:** TF-IDF (15,000 features) + TruncatedSVD (500 components)
- **Image Features:** ResNet18 pretrained CNN → 512-D embeddings per image
- **Numeric Features:** IPQ extraction, description length, material tokens, unit tokens
- **Model:** `HistGradientBoostingRegressor` with `absolute_error` loss
- **Validation:** Stratified 5-Fold Cross Validation
- **Target:** Log1p transformed price with global mean centering

---

## 🏗️ Architecture Overview

```
catalog_content (text)
      │
  TF-IDF (15k) ──► TruncatedSVD (500-D)
                                          ┐
image_link (URL)                          ├──► Concatenate ──► StandardScaler ──► HistGBR ──► price
      │                                   │
  ResNet18 ──► 512-D embeddings           │
                                          │
  Numeric Features (IPQ, length, etc.) ──┘
```

---

## 📁 Repository Structure

```
ml-pricing-challenge/
│
├── solution.ipynb       # Main multimodal pipeline (Google Colab)
├── try.py               # Deep learning baseline (TF-IDF + Neural Network)
├── requirements.txt     # Python dependencies
└── README.md            # This file
```

---

## ⚙️ Setup & Usage

### For `try.py` (Local)
```bash
pip install -r requirements.txt

# Update DATASET_FOLDER path in try.py, then:
python try.py
```

### For `solution.ipynb` (Google Colab)
1. Upload notebook to Google Colab
2. Mount Google Drive
3. Place dataset files at: `MyDrive/68e8d1d70b66d_student_resource/student_resource/dataset/`
4. Run cells sequentially

---

## 📊 Results

| Model | SMAPE Score |
|-------|------------|
| Neural Network (try.py) | ~60+ |
| Multimodal HistGBR (solution.ipynb) | **54.07** |

> 🏆 Top 1 team achieved SMAPE of **39.28** (Antrix, TIET Patiala)

---

## 🔧 Key Techniques Used

- **Log1p transformation** on target to reduce price range skewness
- **Stratified K-Fold CV** using quantile bins for balanced folds
- **TruncatedSVD** for dimensionality reduction of sparse TF-IDF matrix
- **ResNet18 embeddings** for visual product understanding
- **Checkpointing** image embeddings in 4 batches (37.5k each) for Colab stability
- **Material & unit token flags** as lightweight semantic features

---

## 👥 Team — AIChampions

| Name | Institution |
|------|------------|
| Aryan | Indraprastha Institute of Management & Technology (IIMT), Saharanpur |
| Yashwanth Ram | Sardar Vallabhbhai National Institute of Technology (SVNIT), Surat |
| Arun Kumar | Sardar Beant Singh State University, Gurdaspur, Punjab |

---

## 📜 License

This project is for educational purposes. Models used are under MIT/Apache 2.0 license (ResNet18 via PyTorch, scikit-learn).
